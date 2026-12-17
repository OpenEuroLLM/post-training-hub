"""Read-only, bounded views of a shared artifact store; no mutable search index."""
from __future__ import annotations

from collections import Counter
from datetime import datetime
import json
from pathlib import Path
from time import perf_counter

from .errors import HubError
from .verification import verification_operation

INSPECT_FILE_BYTES = 1024 * 1024


@verification_operation
def inspect_file(hub, reference: str, name: str) -> dict:
    """Read one small retained text file through the verified artifact boundary."""
    artifact_id = hub.resolve(reference)
    manifest = hub.store.get(artifact_id)
    raw = hub.store.read_file(artifact_id, name, max_bytes=INSPECT_FILE_BYTES)
    try:
        content = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise HubError("INSPECT_FILE_ENCODING", "This retained file is not UTF-8 text.", name,
                       "Use its consuming adapter for binary data; inspect the artifact for its file inventory.") from exc
    if any(ord(char) < 32 and char not in "\t\n\r" or ord(char) == 127 for char in content):
        raise HubError("INSPECT_FILE_ENCODING", "This retained file contains binary or terminal control bytes.", name,
                       "Use its consuming adapter for binary data; inspect the artifact for its file inventory.")
    format_name = "text"
    if Path(name).suffix.lower() == ".json":
        try:
            content = json.loads(content)
            json.dumps(content, allow_nan=False)
        except (ValueError, RecursionError) as exc:
            raise HubError("INSPECT_FILE_JSON", "This retained .json file is not valid finite JSON.", name,
                           "Check the producing adapter; do not edit retained evidence in place.") from exc
        format_name = "json"
    return {"id": artifact_id, "kind": manifest["kind"], "file": name,
            **manifest["files"][name], "format": format_name, "content": content}

OUTCOMES = {"succeeded", "failed", "incomplete", "unknown", "unresolved"}
ATTEMPTS = {"run": "run_request", "evaluation_run": "evaluation_request", "merge_run": "merge_request"}
REQUESTS = set(ATTEMPTS.values())


def _text_filter(value, name):
    if value is not None and (not isinstance(value, str) or not value.strip()):
        raise HubError("STATUS_QUERY", "Use a nonempty exact " + name + " or omit the filter.", name)


def _timestamp(payload):
    training = payload.get("training")
    execution = payload.get("execution") or (training.get("execution") if isinstance(training, dict) else None)
    execution = execution if isinstance(execution, dict) else {}
    candidates = [execution.get("finished_at"), execution.get("started_at"), payload.get("created_at")]
    for value in candidates:
        if isinstance(value, str):
            try:
                parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
            except ValueError:
                continue
            if parsed.tzinfo is not None:
                return value, parsed.timestamp()
    return None, float("-inf")


def _payload(index, reference, kind):
    item = index.get(reference, {}) if isinstance(reference, str) else {}
    return item.get("payload", {}) if item.get("kind") == kind else {}


def _checkpoint_locks(index, reference, active, cache):
    """Find native training scopes; missing or cyclic ancestry stays unscoped."""
    if not isinstance(reference, str) or reference in active:
        return {None}
    if reference in cache:
        return cache[reference]
    value = _payload(index, reference, "checkpoint")
    native = value.get("checkpoint")
    if isinstance(native, dict):
        lock = native.get("lock_id")
        result = {lock if isinstance(lock, str) else None}
    else:
        parents = value.get("parents")
        result = set().union(*(_checkpoint_locks(index, parent, active | {reference}, cache) for parent in parents)) if isinstance(parents, list) and parents else {None}
    cache[reference] = result
    return result


def _attempt_scope(index, kind, payload, request, cache):
    if kind in {"run", "run_request"}:
        reference = payload.get("lock")
        return reference, _payload(index, reference, "lock")
    if kind in {"evaluation_run", "evaluation_request"}:
        spec = _payload(index, payload.get("evaluation_spec", request.get("evaluation_spec")), "evaluation_spec")
        parents = [spec.get("subject")]
    else:
        parents = (request if kind == "merge_run" else payload).get("parents", [])
    parents = parents if isinstance(parents, list) else []
    locks = set().union(*(_checkpoint_locks(index, parent, set(), cache) for parent in parents))
    labels = [_payload(index, reference, "lock") for reference in locks]
    scopes = {(label.get("model_home"), label.get("experiment_id")) for label in labels}
    if len(scopes) != 1 or not all(next(iter(scopes))):
        return None, {}
    arms = {label.get("arm") for label in labels}
    return next(iter(locks)) if len(locks) == 1 else None, {
        **labels[0], "arm": next(iter(arms)) if len(arms) == 1 else None}


def _attempt_time(index, kind, payload, request):
    stamp, order = _timestamp(payload)
    if stamp is None and kind == "evaluation_run":
        result = _payload(index, payload.get("evaluation"), "evaluation")
        stamp, order = _timestamp(result.get("bundle", {}))
    if stamp is None and kind == "merge_run":
        result = _payload(index, payload.get("checkpoint"), "checkpoint")
        stamp, order = _timestamp({"execution": result.get("merge_execution")})
    return _timestamp(request) if stamp is None else (stamp, order)


def inspect_summary(artifact):
    """Expose useful labels and references without dumping datasets or traces."""
    payload, kind = artifact["payload"], artifact["kind"]
    names = {"lock": ("experiment_id", "model_home", "arm", "data_build", "base_model"),
             "run": ("state", "lock", "checkpoint", "evaluation"),
             "run_request": ("lock", "created_at"),
             "evaluation_run": ("state", "request", "evaluation_spec", "evaluation"),
             "evaluation_request": ("evaluation_spec", "site"),
             "merge_run": ("state", "request", "checkpoint"),
             "merge_request": ("parents", "weights", "created_at"),
             "decision": ("scope", "action", "target", "candidate", "previous"),
             "note": ("scope", "decision"),
             "model": ("name", "tokenizer", "template"),
             "recipe": ("name",), "suite": ("name",),
             "source": ("dataset", "revision"),
             "canonical": ("source", "adapter"),
             "selection": ("population", "judge"),
             "comparison": ("model_home", "experiment_id", "purpose"),
             "checkpoint": ("lock", "parent", "parents", "committed_steps"),
             "evaluation": ("checkpoint", "planned_steps", "committed_steps")}
    labels = {key: payload[key] for key in names.get(kind, ()) if key in payload}
    if kind == "checkpoint":
        labels.update({key: payload[key] for key in ("planned_steps", "complete", "subject_complete", "operation") if key in payload})
        if "checkpoint" in payload:
            labels.update(lock=payload["checkpoint"].get("lock_id"),
                          committed_steps=payload.get("total_consumption", {}).get("committed_steps"))
        if "merge_receipt" in payload:
            labels["coefficients"] = payload["merge_receipt"]["coefficients"]
    if kind in {"selection", "canonical"}:
        labels["rows"] = len(payload.get("records", []))
        labels["rejected_rows"] = len(payload.get("rejected", [])) if kind == "canonical" else payload.get("selection", {}).get("rejected_count")
        if "admission" in payload:
            labels["final_candidate"] = payload["admission"]["final_candidate"]
        if isinstance(labels.get("judge"), dict):
            labels["judge"] = labels["judge"]["id"]
        policy = payload.get("selection", {}).get("policy", {})
        if "min_score" in policy:
            labels["threshold"] = policy["min_score"]
    return {"id": artifact["id"], "kind": kind, "simulation": payload.get("simulation"),
            "labels": labels,
            "inputs": list(payload.get("inputs", [])),
            **({"files": artifact["files"]} if artifact.get("files") else {})}


def status(hub, release=None, experiment=None, outcome=None, limit=20, offset=0):
    """Page newest retained attempts while keeping every scoped issue count visible."""
    _text_filter(release, "release")
    _text_filter(experiment, "experiment")
    if (outcome is not None and (not isinstance(outcome, str) or outcome not in OUTCOMES)) or type(limit) is not int or not 1 <= limit <= 500 or type(offset) is not int or offset < 0:
        raise HubError("STATUS_QUERY", "Use an available outcome, limit 1–500 and nonnegative offset.",
                       hint="Outcomes: " + ", ".join(sorted(OUTCOMES)))
    started = perf_counter()
    artifacts = hub.store.list()
    index = {item["id"]: item for item in artifacts}
    terminal = {(ATTEMPTS[item["kind"]], item["payload"].get("request"))
                for item in artifacts if item["kind"] in ATTEMPTS}
    scoped, unscoped = [], set()
    lineage_cache = {}
    for item in artifacts:
        kind, payload = item["kind"], item["payload"]
        if kind not in ATTEMPTS and kind not in REQUESTS or (kind, item["id"]) in terminal:
            continue
        request = _payload(index, payload.get("request"), ATTEMPTS.get(kind))
        lock, labels = _attempt_scope(index, kind, payload, request, lineage_cache)
        if not labels.get("model_home") or not labels.get("experiment_id"):
            unscoped.add(item["id"])
        if (release is not None and labels.get("model_home") != release) or (experiment is not None and labels.get("experiment_id") != experiment):
            continue
        stamp, order = _attempt_time(index, kind, payload, request)
        state = "unresolved" if kind in REQUESTS else payload.get("state", "unknown")
        if state not in OUTCOMES:
            state = "unknown"
        scoped.append({"id": item["id"], "kind": kind, "state": state, "lock": lock,
                       "model_home": labels.get("model_home"), "experiment_id": labels.get("experiment_id"),
                       "arm": labels.get("arm"), "timestamp": stamp, "timestamp_available": stamp is not None,
                       "simulation": payload.get("simulation"), "_order": order,
                       **{key: payload[key] for key in ("checkpoint", "evaluation", "evaluation_spec", "error", "request") if key in payload}})
    scoped.sort(key=lambda item: (item["_order"], item["id"]), reverse=True)
    for item in scoped:
        item.pop("_order")
    summary = {name: 0 for name in sorted(OUTCOMES)}
    summary.update(Counter(item["state"] for item in scoped))
    summary.update(total=len(scoped), timestamps_unavailable=sum(not item["timestamp_available"] for item in scoped))
    filtered = [item for item in scoped if outcome is None or item["state"] == outcome]
    page = filtered[offset:offset + limit]
    visible = Counter(item["state"] for item in page)
    attention = {name: {"total": summary[name], "outside_page": summary[name] - visible[name]}
                 for name in ("failed", "incomplete", "unknown", "unresolved")}
    attention["unscoped"] = {"total": len(unscoped), "outside_page": len(unscoped - {item["id"] for item in page}),
                             "scope": "all retained attempts; remove release/experiment filters to inspect"}
    next_offset = offset + limit if offset + limit < len(filtered) else None
    return {"items": page, "runs": [item for item in page if item["kind"] in ATTEMPTS],
            "unresolved_requests": [item["id"] for item in page if item["state"] == "unresolved"],
            "unresolved_state": "unknown; inspect worker evidence before retrying",
            "corrupt_artifacts": [item["id"] for item in artifacts if item["kind"] == "corrupt"],
            "filters": {"release": release, "experiment": experiment, "outcome": outcome},
            "page": {"offset": offset, "limit": limit, "total": len(filtered), "next_offset": next_offset},
            "summary": summary, "attention": attention,
            "scan": {"artifacts": len(artifacts), "seconds": round(perf_counter() - started, 6), "index": "verified manifests; no mutable cache"},
            "next": "hub status --outcome failed; hub status --outcome unresolved; hub inspect <artifact>"}


def list_scopes(hub, prefix=None):
    """List local history and Git outcomes, including a fresh Git-only checkout."""
    from .decisions import recommendation, team_scopes
    _text_filter(prefix, "scope prefix")
    groups = {}
    for item in hub.store.list():
        if item["kind"] not in {"decision", "note"}:
            continue
        scope = item["payload"].get("scope")
        if not isinstance(scope, str) or (prefix is not None and not scope.startswith(prefix)):
            continue
        group = groups.setdefault(scope, {"scope": scope, "decisions": set(), "notes": 0})
        if item["kind"] == "decision":
            group["decisions"].add(item["id"])
        else:
            group["notes"] += 1
    for scope in team_scopes(hub):
        if prefix is None or scope.startswith(prefix):
            groups.setdefault(scope, {"scope": scope, "decisions": set(), "notes": 0})
    result = []
    for scope, counts in sorted(groups.items()):
        resolved = recommendation(hub, scope)
        current = resolved["current"]
        decisions = counts["decisions"] | {entry["decision_id"] for entry in resolved["history"]}
        result.append({**counts, "decisions": len(decisions), "current": current["decision_id"] if current else None,
                       "target": current.get("target") if current else None,
                       "source": resolved["source"], "local_proposal_differs": resolved["local_proposal_differs"]})
    return result
