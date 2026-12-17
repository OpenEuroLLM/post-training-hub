"""Private local evidence packets and small, independently verifiable review reports."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import subprocess
import tempfile
from urllib.parse import urlsplit

from .admission import DEFAULT_POLICY
from .errors import HubError
from .identity import bytes_digest, canonical_json, digest
from .execution import Site
from .evaluation import validate_bundle
from .service import Hub, _validate_adapter_execution
from .training import _request, validate_training_result
from .store import ArtifactStore, _read_regular, _sync, _write


CLASSIFICATION = "PRIVATE_NOT_CLEARED_FOR_REDISTRIBUTION"
ID_PATTERN = r"sha256:[0-9a-f]{64}"
VERIFICATION_SCOPE = "retained_bytes_and_claims_consistency"


def _need(condition: bool, code: str, message: str, location: str = "") -> None:
    if not condition:
        raise HubError(code, message, location)


def _json(path: Path) -> dict:
    try:
        result = json.loads(_read_regular(path))
    except (OSError, ValueError) as exc:
        raise HubError("REVIEW_READ", "Review metadata is missing or invalid JSON.", str(path)) from exc
    _need(isinstance(result, dict), "REVIEW_SCHEMA", "Review metadata must be a mapping.", path.name)
    return result


def _tree(root: Path) -> tuple[set[str], set[str]]:
    _need(not root.is_symlink() and root.is_dir(), "REVIEW_PATH", "A packet must be a regular local directory.", str(root))
    files, directories = set(), set()
    for path in root.rglob("*"):
        mode = path.lstat().st_mode
        _need(stat.S_ISREG(mode) or stat.S_ISDIR(mode), "REVIEW_PATH", "Packets cannot contain links, pipes or devices.", str(path))
        target = directories if stat.S_ISDIR(mode) else files
        target.add(path.relative_to(root).as_posix())
    return files, directories


def _closure(store: ArtifactStore, roots: list[str]) -> list[str]:
    ordered, visited, active = [], set(), set()
    def visit(artifact: str) -> None:
        _need(artifact not in active, "REVIEW_CYCLE", "Review dependencies contain a cycle.", artifact)
        if artifact in visited:
            return
        active.add(artifact)
        payload = store.get(artifact)["payload"]
        parents = payload.get("parents", [])
        _need(isinstance(parents, list), "REVIEW_DEPENDENCY", "Checkpoint parents must be an explicit list.", artifact)
        inputs = payload.get("inputs", [])
        _need(isinstance(inputs, list) and all(isinstance(item, str) and re.fullmatch(ID_PATTERN, item) for item in inputs + parents),
              "REVIEW_DEPENDENCY", "Dependencies must be lists of full artifact identities.", artifact)
        for parent in sorted(set(inputs + parents)):
            visit(parent)
        active.remove(artifact)
        visited.add(artifact)
        ordered.append(artifact)
    for root in roots:
        visit(root)
    return ordered


def _payload(hub: Hub, reference: str, kind: str) -> dict:
    _need(isinstance(reference, str) and bool(re.fullmatch(ID_PATTERN, reference)), "REVIEW_DEPENDENCY", "Retain full artifact identities for every binding.")
    return hub.store.get(hub.resolve(reference, kind))["payload"]


class _ReplayVerifier:
    """Reuse the registered replay service while replacing its publication port."""
    def __init__(self, source: ArtifactStore):
        self.get = source.get

    def put(self, kind: str, payload: dict) -> str:
        self.produced = payload
        return digest({"schema_version": 1, "kind": kind, "payload": payload, "files": {}})


def _generation_facts(bundle: dict) -> dict:
    omitted = {"channels", "verdict", "score", "output_hash", "view_hash"}
    return {**{key: bundle[key] for key in ("lock_id", "checkpoint_id", "data_build", "simulation")},
            "context_evidence": {key: value for key, value in bundle["context_evidence"].items() if key != "protocol_digest"} if "context_evidence" in bundle else None,
            "attempts": sorted([{**{key: value for key, value in attempt.items() if key not in omitted},
                                 "tools": attempt["channels"]["tools"]} for attempt in bundle["attempts"]],
                               key=lambda attempt: attempt["attempt_id"])}


def _validate_repairs(hub: Hub, ordered: list[str], accepted: list[str], run_evaluations: set[str]) -> None:
    reader = Hub(hub.workspace)
    verifier = _ReplayVerifier(hub.store)
    reader._store = verifier
    pending = {}
    for artifact in ordered:
        item = hub.store.get(artifact)
        if item["kind"] != "evaluation":
            continue
        payload = item["payload"]
        bundle = payload["bundle"]
        validate_bundle(bundle)
        if bundle["repair"] is None:
            _need(artifact in run_evaluations, "REVIEW_REPAIR", "An evaluation without repair metadata must be the exact run-bound runtime evaluation.", artifact)
            pending[artifact] = False
            continue
        repair = bundle["repair"]
        _need(isinstance(repair, dict) and set(repair) == {"level", "changed_fields", "rejudged", "adapter"}
              and isinstance(repair["changed_fields"], list) and all(isinstance(key, str) for key in repair["changed_fields"])
              and repair["changed_fields"] == sorted(set(repair["changed_fields"])) and len(payload["inputs"]) == 1,
              "REVIEW_REPAIR", "A repaired evaluation must retain exact repair metadata and one evaluation parent.", artifact)
        parent_id = payload["inputs"][0]
        parent = _payload(hub, parent_id, "evaluation")
        protocol = bundle["effective"]["protocol"]
        parent_protocol = parent["bundle"]["effective"]["protocol"]
        _need(bundle["parent_bundle_id"] == parent["bundle"]["bundle_id"] and all(key in protocol for key in repair["changed_fields"]),
              "REVIEW_REPAIR", "Evaluation repair parent or changed fields are inconsistent.", artifact)
        _need({key: value for key, value in payload.items() if key not in {"inputs", "bundle"}} ==
              {key: value for key, value in parent.items() if key not in {"inputs", "bundle"}}
              and _generation_facts(bundle) == _generation_facts(parent["bundle"])
              and all(protocol[key] == parent_protocol[key] for key in protocol if key not in repair["changed_fields"]),
              "REVIEW_REPAIR", "Repair changed generation facts, undeclared protocol settings or inherited training bindings.", artifact)
        changes = {key: protocol[key] for key in repair["changed_fields"]}
        try:
            result = reader.replay(parent_id, repair["level"], changes)
        except HubError as exc:
            if exc.code != "EXTRACTOR_UNAVAILABLE" or repair["level"] != "extraction" or artifact in accepted:
                raise
            allowed = {"scorer", "metrics", "uncertainty", "judge", "rubric", "judge_view", "extractor", "scored_channel"}
            _need(set(changes) <= allowed, "REVIEW_REPAIR", "An unavailable historical extractor cannot change generation or population settings.", artifact)
            pending[artifact] = True
            continue
        _need(result["evaluation"] == artifact, "REVIEW_REPAIR", "Replaying a retained repair does not reproduce its evaluation.", artifact)
        unresolved = pending.get(parent_id, False)
        if unresolved and repair["level"] == "extraction":
            # Rejudge every successful item: merely re-extracting an unchanged view
            # must not carry an unverifiable historical verdict into acceptance.
            reader.replay(parent_id, "extraction", {**changes, "judge": protocol["judge"]})
            _need(verifier.produced["bundle"]["attempts"] == bundle["attempts"],
                  "REVIEW_REPAIR", "Correction of an unavailable extractor must reproduce all current judgments.", artifact)
            unresolved = False
        pending[artifact] = unresolved
        _need(artifact not in accepted or not unresolved, "REVIEW_REPAIR", "Accepted evidence still depends on an unverified historical extraction.", artifact)


def _validate_run(hub: Hub, run_id: str) -> None:
    """Reconstruct controller expectations from immutable inputs, never receipt claims."""
    run = _payload(hub, run_id, "run")
    state = run.get("state")
    base = {"inputs", "request", "lock", "checkpoint", "state", "training", "simulation"}
    fields = base | ({"evaluation"} if state == "succeeded" else {"error"} if state == "failed" else set())
    _need(isinstance(state, str) and state in {"succeeded", "incomplete", "failed"} and set(run) == fields and run["simulation"] is True,
          "REVIEW_RUN", "Retained checkpoint runs need complete terminal and training receipts.", run_id)
    request = _payload(hub, run["request"], "run_request")
    request_fields = {"inputs", "request_id", "lock", "site", "site_config", "start", "origin", "run_identity", "simulation"}
    if "operational" in request:
        request_fields.add("operational")
        controls = request["operational"]
        _need(isinstance(controls, dict) and set(controls) == {"stop_after_steps"}
              and type(controls["stop_after_steps"]) is int and controls["stop_after_steps"] > 0,
              "REVIEW_REQUEST", "Retain an explicit positive operational step bound.", run_id)
    if "schema_version" in request:
        request_fields |= {"schema_version", "created_at"}
        try:
            timestamp = datetime.fromisoformat(request["created_at"])
        except (KeyError, TypeError, ValueError) as exc:
            raise HubError("REVIEW_REQUEST", "Run request needs its retained ISO timestamp.", run_id) from exc
        _need(type(request["schema_version"]) is int and request["schema_version"] == 2 and timestamp.tzinfo is not None,
              "REVIEW_REQUEST", "Only version 2 requests with timezone-aware timestamps are supported.", run_id)
    _need(set(request) == request_fields and request["lock"] == run["lock"] and request["simulation"] is True
          and isinstance(request["request_id"], str) and bool(request["request_id"]),
          "REVIEW_REQUEST", "Run request metadata or lock binding is inconsistent.", run_id)
    start = request["start"]
    _need(isinstance(start, dict) and set(start) == {"parent", "continuation", "granularity"}
          and (start["parent"] is None or isinstance(start["parent"], str))
          and isinstance(start["continuation"], str) and isinstance(start["granularity"], str),
          "REVIEW_REQUEST", "Retain the exact starting state.", run_id)
    parents = [start["parent"]] if start["parent"] else []
    parent = _payload(hub, parents[0], "checkpoint") if parents else None
    _need(parent is None or {"origin", "checkpoint", "total_consumption"} <= set(parent)
          or ("model_state" in parent and start["continuation"] == "fork"),
          "REVIEW_CHECKPOINT", "Parent checkpoint lacks runtime state or cumulative accounting.", run_id)
    origin = parent["origin"] if start["continuation"] == "resume" and parent else start
    identity = digest({"lock": run["lock"], **start})
    _need(request["inputs"] == [run["lock"], *parents] and request["origin"] == origin
          and request["run_identity"] == identity, "REVIEW_REQUEST", "Starting-state ancestry or identity differs.", run_id)
    lock = {**_payload(hub, run["lock"], "lock"), "lock_id": run["lock"], "run_identity": identity, "starting_state": start}
    hub._lock_admission(lock)
    hub._validate_lock_configuration(lock)
    hub._continuation_admission(lock, start["parent"], start["continuation"])
    prepared = _payload(hub, lock["data_build"], "selection")["preparation"]
    training = run["training"]
    _need(isinstance(training, dict) and isinstance(training.get("attempt_id"), str) and bool(training["attempt_id"]),
          "REVIEW_RUN", "Training evidence needs its runtime attempt identity.", run_id)
    training_simulation = lock["adapters"]["training"]["simulation"]
    evaluation_simulation = lock["adapters"]["evaluation"]["simulation"]
    if "operational" in request:
        _need(not training_simulation and training["consumption"]["committed_steps"] == request["operational"]["stop_after_steps"],
              "REVIEW_REQUEST", "The real optimizer commitment differs from its retained operational stop bound.", run_id)
    expected = _request(lock, prepared, training["attempt_id"], start["granularity"],
                        hub._training_parent(parent, start["continuation"]), start["continuation"], None, training_simulation)
    validate_training_result(expected, {key: value for key, value in training.items() if key not in {"execution", "attempt_directory"}})
    site = Site.from_dict(request["site_config"])
    _need(site.identity() == request["site"], "REVIEW_REQUEST", "Site metadata differs from its retained identity.", run_id)
    _validate_adapter_execution(training, site, [run["lock"], expected["preparation_id"]], simulation=training_simulation)
    if not training_simulation:
        from .gpu_adapters import retained_checkpoint
        retained_checkpoint(hub.store, run["checkpoint"])
        _need(training["checkpoint"]["runtime"]["runtime_id"] == lock.get("gpu_runtime"),
              "REVIEW_CHECKPOINT", "Native model runtime differs from its frozen scientific identity.", run_id)
    prior = parent["total_consumption"] if start["continuation"] == "resume" and parent else {}
    total = {key: training["consumption"][key] + prior.get(key, 0)
             for key in ("committed_steps", "input_tokens", "supervised_tokens")}
    complete = total["committed_steps"] == lock["steps"]
    checkpoint = _payload(hub, run["checkpoint"], "checkpoint")
    expected_checkpoint = {"inputs": [run["lock"], run["request"], *parents], "parents": parents,
                           "checkpoint": training["checkpoint"], "consumption": training["consumption"],
                           "planned_steps": lock["steps"], "complete": complete, "total_consumption": total,
                           "start": start, "origin": origin, "run_identity": identity,
                           "model_signature": digest({key: lock[key] for key in ("base_model", "tokenizer", "template")}),
                           "simulation": True}
    _need(checkpoint == expected_checkpoint, "REVIEW_CHECKPOINT", "Checkpoint differs from its request and validated runtime evidence.", run_id)
    expected_inputs = [run["request"], run["lock"], run["checkpoint"]]
    if state == "succeeded":
        expected_inputs.append(run["evaluation"])
        evaluation = _payload(hub, run["evaluation"], "evaluation")
        bundle = evaluation.get("bundle")
        validate_bundle(bundle)
        if not evaluation_simulation:
            from .gpu_adapters import validate_evaluation_files
            validate_evaluation_files(hub.store, run["evaluation"], training["checkpoint"])
        _validate_adapter_execution(bundle, site, [run["lock"], training["checkpoint"]["checkpoint_id"]], simulation=evaluation_simulation)
        expected_evaluation = {"inputs": [run["lock"], run["checkpoint"]], "bundle": bundle, "simulation": True,
                               "data_build": lock["data_build"], "checkpoint": run["checkpoint"], "planned_steps": lock["steps"],
                               "committed_steps": total["committed_steps"], "training_consumption": total,
                               "start": start, "origin": origin, "run_identity": identity}
        _need(complete and evaluation == expected_evaluation and bundle["lock_id"] == run["lock"]
              and bundle["checkpoint_id"] == training["checkpoint"]["checkpoint_id"]
              and bundle["data_build"] == lock["data_build"] and bundle["simulation"] is evaluation_simulation
              and bundle["effective"]["protocol"] == lock["eval_protocol"],
              "REVIEW_EVALUATION", "Successful run evaluation differs from its frozen inputs or runtime state.", run_id)
    elif state == "incomplete":
        _need(not complete, "REVIEW_RUN", "An incomplete receipt cannot claim a complete checkpoint.", run_id)
    else:
        _need(isinstance(run["error"], dict) and set(run["error"]) == {"code", "message", "location", "hint"}
              and all(isinstance(value, str) for value in run["error"].values()) and bool(run["error"]["code"]),
              "REVIEW_RUN", "A failed receipt must preserve explicit error metadata.", run_id)
    _need(run["inputs"] == expected_inputs, "REVIEW_RUN", "Run dependencies differ from its runtime bindings.", run_id)


def validate_evaluation_evidence(hub: Hub, inputs: list[str]) -> tuple[list[str], list[str], list[str]]:
    """Validate execution and every repair edge without calculating a comparison."""
    runs = hub.store.list("run")
    successful, observation_runs, observation_roots = set(), set(), set()
    for evaluation in inputs:
        payload = _payload(hub, evaluation, "evaluation")
        ancestry = set(_closure(hub.store, [evaluation]))
        if payload.get("mode") == "observational":
            from .observation import validate_observation
            roots = [artifact for artifact in ancestry if hub.store.get(artifact)["kind"] == "evaluation"
                     and hub.store.get(artifact)["payload"].get("mode") == "observational"
                     and hub.store.get(artifact)["payload"]["bundle"]["repair"] is None]
            _need(len(roots) == 1, "REVIEW_OBSERVATION", "An observational repair chain needs one verified runtime root.", evaluation)
            observation_roots.update(roots)
            observation_runs.update(validate_observation(hub, roots[0]))
            continue
        matches = [run["id"] for run in runs if run["payload"].get("state") == "succeeded"
                   and run["payload"].get("checkpoint") == payload["checkpoint"]
                   and run["payload"].get("lock") == payload["bundle"]["lock_id"]
                   and isinstance(run["payload"].get("evaluation"), str)
                   and run["payload"].get("evaluation") in ancestry]
        _need(bool(matches), "REVIEW_RUN_MISSING", "Each reviewed evaluation needs its matching successful run receipt.", evaluation)
        successful.update(matches)
    selected = set(successful)
    while True:
        ordered = _closure(hub.store, [*inputs, *sorted(selected), *sorted(observation_runs)])
        checkpoints = {item for item in ordered if hub.store.get(item)["kind"] == "checkpoint"}
        relevant = {run["id"] for run in runs if isinstance(run["payload"].get("checkpoint"), str) and run["payload"]["checkpoint"] in checkpoints
                    and isinstance(run["payload"].get("state"), str) and run["payload"]["state"] in {"succeeded", "incomplete", "failed"}}
        if relevant <= selected:
            break
        selected.update(relevant)
    from .scan_evidence import verify_scan_evidence
    for artifact in ordered:
        item = hub.store.get(artifact)
        if item["kind"] == "annotation" and "scan_evidence" in item["payload"]:
            verify_scan_evidence(hub, artifact, item["payload"])
    run_evaluations = set(observation_roots)
    for run in sorted(selected):
        _validate_run(hub, run)
        payload = hub.store.get(run)["payload"]
        if payload["state"] == "succeeded":
            run_evaluations.add(payload["evaluation"])
    _validate_repairs(hub, ordered, inputs, run_evaluations)
    recorded_checkpoints = {hub.store.get(run)["payload"]["checkpoint"] for run in selected}
    runtime_checkpoints = {item for item in checkpoints if "checkpoint" in hub.store.get(item)["payload"]}
    _need(runtime_checkpoints <= recorded_checkpoints, "REVIEW_RUN_MISSING", "Every runtime ancestor checkpoint needs a retained terminal run receipt.")
    return ordered, sorted(selected), sorted(successful | observation_runs)


def _context(hub: Hub, comparison: str) -> tuple[dict, dict, list[str], list[str]]:
    comparison = hub.resolve(comparison, "comparison")
    stored = hub.store.get(comparison)["payload"]
    inputs = stored.get("inputs")
    _need(isinstance(inputs, list) and len(inputs) == 2 and all(isinstance(item, str) and re.fullmatch(ID_PATTERN, item) for item in inputs),
          "REVIEW_COMPARISON", "A review requires a comparison with two evaluation inputs.")
    verified = hub.comparison_payload(*inputs)
    _need(stored == verified, "REVIEW_COMPARISON", "Comparison claims differ from retained evidence.")
    ordered, runs, successful = validate_evaluation_evidence(hub, inputs)
    roots = {"comparison": comparison, "runs": runs}
    return verified, roots, [*ordered, comparison], successful


def _source_checkout(root: Path | None = None) -> dict:
    root = Path(root) if root is not None else Path(__file__).resolve().parents[2]
    try:
        commit = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], check=True, capture_output=True, text=True, timeout=5).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"], check=True, capture_output=True, text=True, timeout=5).stdout
        _need(bool(re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", commit)), "REVIEW_GIT", "Git returned an invalid commit identity.")
        untracked = subprocess.run(["git", "-C", str(root), "ls-files", "--others", "--exclude-standard", "-z"], check=True, capture_output=True, text=True, timeout=5).stdout
        return {"commit": commit, "tracked_dirty": bool(dirty),
                "untracked_code": any(name.endswith(".py") or name in {"uv.lock", "pyproject.toml"} for name in untracked.split("\0") if name)}
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "tracked_dirty": None, "untracked_code": None}


def _policy_identity(assessment: dict) -> dict:
    if assessment.get("status") == "mixed":
        return {"id": None, "policy_digest": None, "builtin": False,
                "members": [_policy_identity(member) for member in assessment["members"]]}
    identity = {"id": assessment.get("policy", {}).get("id"), "policy_digest": assessment.get("policy_digest")}
    return {**identity, "builtin": identity == {"id": DEFAULT_POLICY["id"], "policy_digest": digest(DEFAULT_POLICY)}}


def _report(hub: Hub, manifest: dict, verified: dict, successful: list[str]) -> dict:
    evaluations = verified["inputs"]
    locks = {}
    for item in evaluations:
        lock_id = hub.store.get(item)["payload"]["bundle"]["lock_id"]
        lock = hub.store.get(lock_id)["payload"]
        locks[lock["arm"]] = lock_id
    identifier = verified["experiment_id"]
    safe_identifier = identifier if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", identifier) else "[redacted; see experiment_digest]"
    result = {
        "schema_version": manifest["schema_version"], "kind": "review_report", "classification": CLASSIFICATION,
        "producer_authenticated": False, "verification_scope": VERIFICATION_SCOPE,
        "simulation": verified["simulation"], "model_home": verified["model_home"],
        "experiment_id": safe_identifier, "experiment_digest": digest(identifier),
        "spec_digest": verified["spec_digest"], "code_digest": lock["code_digest"],
        "dependency_digest": lock["dependency_digest"], "adapter_digest": digest(lock["adapters"]),
        "evaluation_protocol_digest": digest(lock["eval_protocol"]),
        "purpose": verified["purpose"],
        "final_data_candidate": verified["final_data_candidate"],
        "admission_policies": [_policy_identity(item) for item in verified["data_admission"]],
        "ancestry_admission_policies": [[{"checkpoint": entry["checkpoint"],
                                          **_policy_identity(entry["assessment"]),
                                          "final_candidate": entry["assessment"]["final_candidate"]}
                                         for entry in sorted(ancestry, key=lambda item: item["checkpoint"])]
                                        for ancestry in verified["ancestry_data_admission"]],
        "outcomes": {task if task in {"nlp", "fluency", "translation", "drift"} else digest(task):
                     {**{key: metric[key] for key in ("attempts", "left_mean", "right_mean")},
                      "metric_digest": digest({key: metric[key] for key in ("name", "units")})}
                     for task, metric in verified["metrics"].items()},
        "training_budgets": [{key: budget[key] for key in ("optimizer_steps", "scheduled_rows", "selected_rows", "input_tokens", "supervised_tokens")}
                             for budget in verified["realized_training_budgets"]],
        "comparison": manifest["roots"]["comparison"], "locks": locks, "evaluations": evaluations,
        "runs": manifest["roots"]["runs"], "successful_runs": successful,
        "object_count": len(manifest["objects"]), "packet_id": manifest["packet_id"],
        "source_checkout": manifest["source_checkout"],
        "rerun": {"requires": "Restore the exact code and dependency identities, import the private packet, then run each lock with its declared adapters and an explicit site. Reapply the retained immutable evaluation repairs before comparing.",
                  "locks": [locks["baseline"], locks["treatment"]]},
    }
    if manifest["schema_version"] == 2:
        result["tool_checkout"] = result.pop("source_checkout")
        result["workspace_checkout"] = manifest["workspace_checkout"]
        repairs = []
        for reference in _closure(hub.store, evaluations):
            item = hub.store.get(reference)
            if item["kind"] == "evaluation" and item["payload"]["bundle"]["repair"] is not None:
                payload = item["payload"]
                metadata = payload["bundle"]["repair"]
                changes = {key: payload["bundle"]["effective"]["protocol"][key] for key in metadata["changed_fields"]}
                public = {key: value for key, value in changes.items() if isinstance(value, str)
                          and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.@/-]{0,100}", value)}
                repairs.append({"evaluation": reference, "parent": payload["inputs"][0], "repair": metadata["level"],
                                "changes": public, "changes_digest": digest(changes),
                                "private_fields": sorted(set(changes) - set(public)), "rejudged": metadata["rejudged"]})
        starts = []
        for reference in evaluations:
            payload = hub.store.get(reference)["payload"]
            bound_lock = hub.store.get(payload["bundle"]["lock_id"])["payload"]
            starts.append({"arm": bound_lock["arm"], "lock": payload["bundle"]["lock_id"], **payload.get("origin", payload["start"])})
        result["rerun"].update(starts=starts, repairs=repairs,
            requires="Restore the pinned tool checkout, import the private packet, then run each arm from its recorded origin with an explicit site. "
                     + ("Apply the listed repairs in dependency order; private change fields are retained in the referenced evaluations." if repairs else "No evaluation repairs were applied."))
    return result


@contextmanager
def _publication_lock(path: Path):
    descriptor = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    with os.fdopen(descriptor, "r+") as stream:
        _need(stat.S_ISREG(os.fstat(stream.fileno()).st_mode), "REVIEW_PATH", "Publication lock must be a regular file.")
        fcntl.flock(stream, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def _validate_locations(locations: list, packet_id: str) -> None:
    """Check retention declarations without fetching or claiming remote access."""
    _need(isinstance(locations, list), "REVIEW_LOCATION", "Report locations must be a list; omit it or use [] for local-only evidence.")
    shared = {"backend", "retention_owner", "retention", "access"}
    for index, location in enumerate(locations):
        field = f"locations[{index}]"
        _need(isinstance(location, dict) and isinstance(location.get("backend"), str)
              and location["backend"] in {"huggingface", "internal"},
              "REVIEW_LOCATION", "Choose a huggingface or internal retention descriptor.", field)
        specific = {"repo", "revision", "subdir"} if location["backend"] == "huggingface" else {"uri", "version"}
        _need(set(location) == shared | specific
              and all(isinstance(value, str) and bool(value.strip()) and not re.search(r"[\x00-\x1f\x7f]", value) for value in location.values()),
              "REVIEW_LOCATION", "Declare exact location fields and nonempty retention_owner, retention and access information.", field)
        if location["backend"] == "huggingface":
            path = PurePosixPath(location["subdir"])
            _need(bool(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*", location["repo"]))
                  and bool(re.fullmatch(r"[0-9a-f]{40}", location["revision"]))
                  and bool(path.parts) and not path.is_absolute() and ".." not in path.parts
                  and "\\" not in location["subdir"] and str(path) == location["subdir"],
                  "REVIEW_LOCATION", "Pin org/repository, a full 40-character commit and a normalized relative packet subdirectory.", field)
        else:
            try:
                uri = urlsplit(location["uri"])
                valid = (uri.scheme in {"https", "internal", "artifact", "s3", "gs", "az"}
                         and bool(uri.hostname) and not (uri.username or uri.password)
                         and not re.search(r"[\s\\?#]", location["uri"]))
            except ValueError:
                valid = False
            _need(valid and location["version"] == packet_id,
                  "REVIEW_LOCATION", "Use a stable URI without credentials, query strings or fragments; version must equal the report packet_id content digest.", field)


def prepare_review(hub: Hub, comparison_ref: str, output: Path) -> dict:
    output = Path(output).absolute()
    _need(not output.exists() and not output.is_symlink(), "REVIEW_EXISTS", "Choose a new packet directory; existing evidence is never overwritten.", str(output))
    verified, roots, ordered, successful = _context(hub, comparison_ref)
    files = {}
    for artifact in ordered:
        manifest = hub.store.get(artifact)
        prefix = "objects/" + artifact[7:] + "/"
        files[prefix + "manifest.json"] = canonical_json(manifest)
        for name in manifest["files"]:
            files[prefix + name] = hub.store.read_file(artifact, name)
    body = {"schema_version": 2, "kind": "review_packet", "classification": CLASSIFICATION,
            "roots": roots, "objects": sorted(ordered), "source_checkout": _source_checkout(), "workspace_checkout": _source_checkout(hub.workspace),
            "files": {name: {"sha256": bytes_digest(raw), "size": len(raw)} for name, raw in sorted(files.items())}}
    manifest = {**body, "packet_id": digest(body)}
    report = _report(hub, manifest, verified, successful)
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".pending-review-", dir=output.parent))
    try:
        for name, raw in files.items():
            _write(stage / name, raw)
        _write(stage / "packet.json", canonical_json(manifest))
        _write(stage / "review.json", (json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode())
        for directory in sorted((path for path in stage.rglob("*") if path.is_dir()), reverse=True):
            _sync(directory)
        _sync(stage)
        with _publication_lock(output.parent / ("." + output.name + ".review.lock")):
            _need(not output.exists() and not output.is_symlink(), "REVIEW_EXISTS", "Another publisher created this packet directory.", str(output))
            os.rename(stage, output)
            _sync(output.parent)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    return {"packet": str(output), "report": report}


def _verified_packet(packet: Path, committed_report: dict | None = None) -> tuple[dict, dict, list[tuple[str, dict, dict[str, bytes]]]]:
    packet = Path(packet)
    found_files, found_dirs = _tree(packet)
    manifest = _json(packet / "packet.json")
    fields = {"schema_version", "kind", "classification", "roots", "objects", "source_checkout", "files", "packet_id"}
    if manifest.get("schema_version") == 2:
        fields.add("workspace_checkout")
    _need(set(manifest) == fields and type(manifest["schema_version"]) is int and manifest["schema_version"] in (1, 2)
          and manifest["kind"] == "review_packet" and manifest["classification"] == CLASSIFICATION,
          "REVIEW_SCHEMA", "Unsupported review packet schema or redistribution classification.")
    _need(manifest["packet_id"] == digest({key: value for key, value in manifest.items() if key != "packet_id"}),
          "REVIEW_DIGEST", "Packet manifest identity differs from its content.")
    objects, roots, source = manifest["objects"], manifest["roots"], manifest["source_checkout"]
    _need(isinstance(objects, list) and bool(objects) and all(isinstance(item, str) and re.fullmatch(ID_PATTERN, item) for item in objects)
          and len(objects) == len(set(objects)), "REVIEW_SCHEMA", "Declare unique full object identities.")
    _need(isinstance(roots, dict) and set(roots) == {"comparison", "runs"} and roots["comparison"] in objects
          and isinstance(roots["runs"], list) and bool(roots["runs"]) and all(item in objects for item in roots["runs"]),
          "REVIEW_SCHEMA", "Packet roots must name its comparison and retained runs.")
    for source in [source, *([manifest["workspace_checkout"]] if manifest["schema_version"] == 2 else [])]:
        _need(isinstance(source, dict) and set(source) == {"commit", "tracked_dirty", "untracked_code"}
          and (source["commit"] is None or isinstance(source["commit"], str) and re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", source["commit"]))
          and all(source[key] is None or type(source[key]) is bool for key in ("tracked_dirty", "untracked_code")),
          "REVIEW_SCHEMA", "Source checkout is a commit/dirty claim or explicit unknowns.")
    entries = manifest["files"]
    _need(isinstance(entries, dict) and bool(entries), "REVIEW_SCHEMA", "Packet must declare retained object bytes.")
    raw_files = {}
    for name, metadata in entries.items():
        _need(isinstance(name, str), "REVIEW_PATH", "Retained filenames must be strings.")
        path = PurePosixPath(name)
        _need(not path.is_absolute() and ".." not in path.parts and "\\" not in name and str(path) == name
              and len(path.parts) >= 3 and path.parts[0] == "objects" and "sha256:" + path.parts[1] in objects,
              "REVIEW_PATH", "Object paths must stay inside their declared object directory.", name)
        _need(isinstance(metadata, dict) and set(metadata) == {"sha256", "size"}
              and isinstance(metadata["sha256"], str) and re.fullmatch(ID_PATTERN, metadata["sha256"])
              and type(metadata["size"]) is int and metadata["size"] >= 0,
              "REVIEW_SCHEMA", "Each file needs a content digest and nonnegative byte size.", name)
        _need(name in found_files, "REVIEW_FILES", "A declared packet file is missing.", name)
        raw = _read_regular(packet / name)
        _need(metadata == {"sha256": bytes_digest(raw), "size": len(raw)}, "REVIEW_BYTES", "Retained file differs from its declared bytes.", name)
        raw_files[name] = raw
    expected_files = {"packet.json", "review.json", *entries}
    expected_dirs = {str(parent) for name in entries for parent in PurePosixPath(name).parents if str(parent) != "."}
    _need(found_files == expected_files and found_dirs == expected_dirs, "REVIEW_FILES", "Packet has extra or missing files/directories.")
    with tempfile.TemporaryDirectory(prefix="hub-review-verify-") as scratch:
        state = Path(scratch) / "state"
        for name, raw in raw_files.items():
            _write(state / name, raw)
        hub = Hub(Path(scratch), state)
        verified, actual_roots, ordered, successful = _context(hub, roots["comparison"])
        _need(actual_roots == roots and set(ordered) == set(objects), "REVIEW_CLOSURE", "Packet objects/roots differ from the complete evidence closure.")
        report = _report(hub, manifest, verified, successful)
        retained = _json(packet / "review.json")
        _need(retained == report, "REVIEW_REPORT", "Retained review report differs from its verified packet.")
        if committed_report is not None:
            _need(isinstance(committed_report, dict) and {key: value for key, value in committed_report.items() if key != "locations"} == report,
                  "REVIEW_REPORT", "Committed report does not pin this exact evidence packet.")
            _validate_locations(committed_report.get("locations", []), report["packet_id"])
        imported = []
        for artifact in ordered:
            item = hub.store.get(artifact)
            imported.append((artifact, item, {name: hub.store.read_file(artifact, name) for name in item["files"]}))
    return manifest, report, imported


def verify_review(packet: Path, report: dict | None = None) -> dict:
    _, verified, _ = _verified_packet(packet, report)
    return {"verified": True, "locations_verified": False, "producer_authenticated": False,
            "verification_scope": VERIFICATION_SCOPE, "report": verified}


def import_review(hub: Hub, packet: Path) -> dict:
    manifest, report, objects = _verified_packet(packet)
    imported = []
    for expected, item, files in objects:
        actual = hub.store.put(item["kind"], item["payload"], files)
        _need(actual == expected, "REVIEW_IMPORT", "Repository import changed an artifact identity.", expected)
        imported.append(actual)
    return {"imported": imported, "count": len(imported), "roots": manifest["roots"], "locks": report["locks"], "report": report}
