"""Git-scoped team decisions, separate from each execution store's proposals."""
import json
import os
import re
from uuid import uuid4

from .errors import HubError
from .identity import digest
from .store import ArtifactStore, _read_regular, _sync, _write

SCOPE_PATTERN = r"simulation/([A-Za-z0-9][A-Za-z0-9_.-]*)/([A-Za-z0-9][A-Za-z0-9_.-]*)/(sft|rl|eval|data)"

def _path(hub, scope):
    match = re.fullmatch(SCOPE_PATTERN, scope)
    if not match:
        raise HubError("UNKNOWN_SCOPE", "Use simulation/<line>/<release>/<sft|rl|eval|data>.", scope)
    line, release, stage = match.groups()
    target = hub.workspace / "models" / line / release / "release" / "decisions" / (stage + ".json")
    if any(path.is_symlink() for path in [target, *target.parents] if path == hub.workspace or hub.workspace in path.parents):
        raise HubError("DECISION_PATH", "Team decision paths must not follow symlinks.", str(target))
    return target


def read_team_decision(hub, scope):
    # Notes and historical local pointers can use broader scopes. Only the
    # release-stage scopes have a corresponding Git decision file.
    if re.fullmatch(SCOPE_PATTERN, scope) is None:
        return None
    target = _path(hub, scope)
    if not target.exists():
        return None
    try:
        document = json.loads(_read_regular(target))
    except (ValueError, OSError) as exc:
        raise HubError("DECISION_FILE", "Restore the valid scoped Git decision file before using it.", str(target)) from exc
    if (not isinstance(document, dict) or type(document.get("schema_version")) is not int
            or document["schema_version"] not in (1, 2) or document.get("scope") != scope
            or not isinstance(document.get("history"), list) or not document["history"]):
        raise HubError("DECISION_FILE", "Unsupported or incomplete Git decision history.", str(target))
    seen = set()
    for entry in document["history"]:
        if not isinstance(entry, dict):
            raise HubError("DECISION_FILE", "Decision history entries must be immutable records.", str(target))
        payload = {k: v for k, v in entry.items() if k != "id"}
        expected_id = digest({"schema_version": 1, "kind": "decision", "payload": payload, "files": {}})
        if (entry.get("id") != expected_id or entry["id"] in seen or entry.get("scope") != scope
                or not isinstance(entry.get("evidence"), list) or not entry["evidence"]
                or (entry.get("previous") is not None and entry["previous"] not in seen)):
            raise HubError("DECISION_FILE", "Git decision identities, evidence pins or ancestry are inconsistent.", str(target))
        seen.add(entry["id"])
    if document.get("decision_id") not in seen:
        raise HubError("DECISION_FILE", "The selected Git decision is absent from its retained history.", str(target))
    return document


def recommendation(hub, scope):
    document = read_team_decision(hub, scope)
    local = hub.store.recommendation(scope)
    if document is not None:
        chosen = next(entry for entry in document["history"] if entry["id"] == document["decision_id"])
        current = {"decision_id": chosen["id"], **{k: v for k, v in chosen.items() if k != "id"}}
        history = [{"decision_id": entry["id"], **{k: v for k, v in entry.items() if k != "id"}} for entry in reversed(document["history"])]
    else:
        current, history, cursor = local, [], local
        while cursor is not None:
            history.append(cursor)
            previous = cursor["previous"]
            cursor = {"decision_id": previous, **hub.store.get(previous)["payload"]} if previous else None
    return {"scope": scope, "current": current, "history": history, "source": "git_record" if document else "local_proposal",
            "local_proposal": local, "local_proposal_differs": bool(document and local and local["decision_id"] != document["decision_id"]),
            "next": "Use the local proposal ID for recommend --expected; use the Git record ID for decision export --expected. Team acceptance requires review and merge."}


def team_scopes(hub):
    return ["simulation/" + "/".join((path.parts[-5], path.parts[-4], path.stem))
            for path in sorted((hub.workspace / "models").glob("*/*/release/decisions/*.json"))]


def decision_root(hub, scope):
    document = read_team_decision(hub, scope)
    if document is not None:
        for entry in document["history"]:
            payload = {k: v for k, v in entry.items() if k != "id"}
            try:
                hub.store.put("decision", payload)
            except HubError as exc:
                raise HubError("DECISION_EVIDENCE_MISSING", "Import the retained review packets named by the Git decision before producing its report.", scope) from exc
        return document["decision_id"]
    local = hub.store.recommendation(scope)
    return local["decision_id"] if local else None


def _verify_evidence(hub, history, scope):
    home = "/".join(scope.split("/")[1:3])
    for entry in history:
        if not entry.get("evidence"):
            raise HubError("MISSING_EVIDENCE", "Every exported decision needs retained comparison evidence.", entry["id"])
        for reference in entry["evidence"]:
            item = hub.store.get(reference)
            comparison = item["payload"]
            if (item["kind"] != "comparison" or not isinstance(comparison.get("inputs"), list) or len(comparison["inputs"]) != 2
                    or comparison != hub.comparison_payload(*comparison["inputs"]) or comparison["model_home"] != home):
                raise HubError("INELIGIBLE_EVIDENCE", "Decision evidence differs from retained release execution.", reference)
            choices = comparison.get("data_builds", []) + [c[key] for c in comparison.get("candidates", []) for key in ("lock", "checkpoint")]
            if entry["candidate"] not in choices:
                raise HubError("UNRELATED_EVIDENCE", "Decision candidate does not occur in its comparison.", entry["id"])
            if (comparison.get("schema_version") == 2 and entry["candidate"] in comparison["data_builds"]
                    and "data_build" not in comparison["realized_changes"]):
                raise HubError("AMBIGUOUS_DECISION_TARGET", "A recipe/framework decision must name its winning lock or checkpoint.", entry["id"])


def export_decision(hub, scope: str, *, expected: str | None = None, reconcile: bool = False) -> dict:
    target = _path(hub, scope)
    current = hub.store.recommendation(scope)
    if current is None:
        raise HubError("MISSING_DECISION", "Create an evidence-backed local recommendation before exporting its team decision.", scope)
    history, visited, cursor = [], set(), current["decision_id"]
    while cursor:
        if cursor in visited:
            raise HubError("DECISION_HISTORY", "Decision history contains a cycle.", cursor)
        visited.add(cursor)
        item = hub.store.get(cursor)
        decision = item["payload"]
        if item["kind"] != "decision" or decision.get("scope") != scope:
            raise HubError("DECISION_HISTORY", "Decision history crosses scope or artifact kind.", cursor)
        history.append({"id": cursor, **decision})
        cursor = decision["previous"]
    history.reverse()
    with ArtifactStore(hub.workspace / ".hub").transaction():
        prior = read_team_decision(hub, scope)
        if prior and prior["decision_id"] == current["decision_id"]:
            _verify_evidence(hub, prior["history"], scope)
            return {"path": str(target), "decision": current["decision_id"], "unchanged": True}
        prior_id = prior["decision_id"] if prior else None
        if (prior_id and isinstance(expected, str) and re.fullmatch(r"decision:[0-9a-f]{6,64}", expected)
                and prior_id.startswith("sha256:" + expected.split(":", 1)[1])):
            expected = prior_id
        if prior_id != expected:
            raise HubError("STALE_TEAM_DECISION", "The scoped Git decision differs from --expected.", str(target),
                           "Read the Git record and local proposals, then pass the current Git decision ID.")
        if prior and prior_id not in visited and not reconcile:
            raise HubError("DECISION_RECONCILIATION", "This proposal does not descend from the current Git decision.", str(target),
                           "Import and review both evidence packets; use --reconcile to explicitly supersede it while preserving both histories.")
        prior_history = prior["history"] if prior else []
        retained = {entry["id"] for entry in prior_history}
        combined = [*prior_history, *[entry for entry in history if entry["id"] not in retained]]
        _verify_evidence(hub, combined, scope)
        document = {"schema_version": 2, "scope": scope, "decision_id": current["decision_id"], "history": combined,
                    "supersedes": prior_id, "reconciled_from": [prior_id] if prior and prior_id not in visited else [],
                    "simulation": any(entry.get("simulation", True) for entry in combined),
                    "acceptance": "Team outcome only after review and merge of this scoped file; local recommendations are proposals."}
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.parent / ("." + uuid4().hex + ".pending")
        try:
            _write(temporary, (json.dumps(document, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode())
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)
        _sync(target.parent)
    return {"path": str(target), "decision": current["decision_id"], "unchanged": False,
            "next": "Commit this scoped file with authored changes and evidence summaries, then review and merge the team outcome."}
