"""A CPU merge producer with retained state and receipts; no real weight arithmetic."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import sys
from uuid import uuid4

from .errors import HubError
from .execution import JobSpec, LocalBackend, Site, SlurmShimBackend
from .identity import canonical_json, digest
from .store import _read_regular

METHOD = "weighted_linear@1"
ID = re.compile(r"sha256:[0-9a-f]{64}")


def _need(condition, message, code="MERGE_EVIDENCE"):
    if not condition:
        raise HubError(code, message, hint="Keep the original parents and receipts; create a new merge attempt to correct its inputs.")


def _weights(weights, count):
    values = [1.0] * count if weights is None else weights
    _need(isinstance(values, list) and len(values) == count
          and all(type(value) in (int, float) and 0 < value <= sys.float_info.max for value in values),
          "Give one finite positive weight for each ordered parent.", "MERGE_WEIGHTS")
    scale = max(values)
    scaled = [value / scale for value in values]
    total = math.fsum(scaled)
    coefficients = [value / total for value in scaled]
    _need(all(value > 0 for value in coefficients), "Weights exceed the precision of the supported CPU merge contract.", "MERGE_WEIGHTS")
    return list(values), coefficients


def _request_valid(request):
    fields = {"schema_version", "kind", "method", "request_id", "created_at", "parents", "parent_states", "model_binding",
              "weights", "coefficients", "site", "site_config", "code_digest", "dependency_digest", "simulation", "inputs",
              "parent_complete", "allow_partial"}
    _need(isinstance(request, dict) and set(request) == fields and type(request["schema_version"]) is int
          and request["schema_version"] == 1 and request["kind"] == "merge_request" and request["method"] == METHOD
          and request["simulation"] is True, "Unsupported merge request contract.")
    parents = request["parents"]
    _need(isinstance(parents, list) and len(parents) >= 2 and all(isinstance(parent, str) and ID.fullmatch(parent) for parent in parents)
          and len(set(parents)) == len(parents) and request["inputs"] == parents, "Merge request needs distinct ordered checkpoint inputs.")
    _need(isinstance(request["parent_states"], list) and len(request["parent_states"]) == len(parents)
          and all(isinstance(state, str) and ID.fullmatch(state) for state in request["parent_states"]), "Merge parent state identities are missing.")
    _need(isinstance(request["parent_complete"], list) and len(request["parent_complete"]) == len(parents)
          and all(type(value) is bool for value in request["parent_complete"]) and type(request["allow_partial"]) is bool,
          "Merge parent completeness and partial-input policy are missing.")
    _need(request["allow_partial"] or all(request["parent_complete"]),
          "Partial parents require explicit allow_partial; finish their original locks or pass --allow-partial.", "MERGE_PARTIAL")
    _need(isinstance(request["model_binding"], dict) and set(request["model_binding"]) == {"base_model", "tokenizer", "template"}
          and all(isinstance(value, str) and value for value in request["model_binding"].values()), "Merge model/tokenizer/template binding is missing.")
    _need(_weights(request["weights"], len(parents))[1] == request["coefficients"], "Merge coefficients do not normalize the declared weights.")
    _need(all(isinstance(request[key], str) and ID.fullmatch(request[key]) for key in ("code_digest", "dependency_digest", "site"))
          and isinstance(request["request_id"], str) and bool(request["request_id"])
          and isinstance(request["created_at"], str), "Merge execution and implementation pins are missing.")
    site = Site.from_dict(request["site_config"])
    _need(site.identity() == request["site"], "Merge site binding differs from its authored template.")


def worker_result(request):
    """Deterministic fake model state; invocation still crosses a process boundary."""
    _request_valid(request)
    state = {key: request[key] for key in ("method", "parent_states", "coefficients", "model_binding", "simulation")}
    result = {"schema_version": 1, "kind": "merge_result", "request_digest": digest(request),
              "parents": request["parents"], "parent_complete": request["parent_complete"],
              "subject_complete": all(request["parent_complete"]), **state, "state_id": digest(state)}
    return {**result, "result_digest": digest(result)}


def _parent(hub, reference, active):
    _need(reference not in active, "Merge ancestry contains a cycle.", "LINEAGE_CYCLE")
    active.add(reference)
    value = hub.store.get(hub.resolve(reference, "checkpoint"))["payload"]
    _need(value.get("simulation") is True, "The CPU merge requires explicitly simulated parents.")
    if "model_state" in value:
        _validate_merge(hub, value, active)
        binding, state, complete = value["model_binding"], value["model_state"]["state_id"], value["subject_complete"]
    else:
        native = value.get("checkpoint")
        _need(isinstance(native, dict), "This parent records ancestry without model state.", "MERGE_RUNTIME_UNAVAILABLE")
        _need({"lock_id", "checkpoint_id", "consumption", "simulation"} <= set(native), "Parent native checkpoint fields are missing.")
        lock = hub.store.get(hub.resolve(native["lock_id"], "lock"))["payload"]
        binding = {key: lock[key] for key in ("base_model", "tokenizer", "template")}
        state = native.get("checkpoint_id")
        _need(state == digest({key: item for key, item in native.items() if key != "checkpoint_id"})
              and value.get("consumption") == native.get("consumption") and native.get("simulation") is True,
              "Parent native state or consumption differs from its checkpoint receipt.")
        full_state = native.get("full_state")
        _need(isinstance(full_state, dict) and isinstance(full_state.get("optimizer"), dict),
              "Parent native state is missing optimizer progress.")
        steps = full_state["optimizer"].get("steps")
        planned = lock.get("steps")
        _need(type(steps) is int and type(planned) is int and 0 <= steps <= planned
              and value.get("planned_steps") == planned
              and isinstance(value.get("total_consumption"), dict)
              and value.get("total_consumption", {}).get("committed_steps") == steps,
              "Parent optimizer progress differs from its frozen target or cumulative commitment.")
        complete = steps == planned
        _need(type(value.get("complete")) is bool and value["complete"] == complete,
              "Parent completeness differs from its frozen target and optimizer progress.")
    _need(value.get("model_signature") == digest(binding), "Parent model binding differs from its signature.", "MERGE_INCOMPATIBLE")
    hub._checkpoint_admission(reference)
    active.remove(reference)
    return binding, state, complete


def checkpoint_complete(hub, reference):
    """Verify native/merged progress before exposing a subject's completeness."""
    return _parent(hub, reference, set())[2]


def _validate_merge(hub, payload, active):
    from .service import _validate_adapter_execution
    fields = {"schema_version", "operation", "parents", "inputs", "simulation", "model_binding", "model_signature",
              "model_state", "merge_request", "merge_receipt", "merge_execution", "full_state", "consumption", "subject_complete"}
    _need(isinstance(payload, dict) and set(payload) == fields and type(payload["schema_version"]) is int
          and payload["schema_version"] == 2 and payload["operation"] == "weight_merge_simulation"
          and payload["simulation"] is True and payload["full_state"] is None
          and payload["consumption"] == {"granularity": "row", "committed_record_ids": []}, "Unsupported merged checkpoint contract.")
    request = hub.store.get(hub.resolve(payload["merge_request"], "merge_request"))["payload"]
    _request_valid(request)
    parents = request["parents"]
    bindings = [_parent(hub, parent, active) for parent in parents]
    _need(all(binding == request["model_binding"] for binding, _, _ in bindings)
          and [state for _, state, _ in bindings] == request["parent_states"]
          and [complete for _, _, complete in bindings] == request["parent_complete"],
          "Merged state or completeness differs from its retained parents.")
    expected = worker_result(request)
    _need(payload["parents"] == parents and payload["inputs"] == [*parents, payload["merge_request"]]
          and payload["model_binding"] == request["model_binding"] and payload["model_signature"] == digest(request["model_binding"])
          and payload["merge_receipt"] == expected
          and type(payload["subject_complete"]) is bool and payload["subject_complete"] == expected["subject_complete"]
          and payload["model_state"] == {"schema_version": 1, "kind": "merged", "state_id": expected["state_id"], "simulation": True},
          "Merged checkpoint differs from its worker request/result bindings.")
    _validate_adapter_execution({"execution": payload["merge_execution"]}, Site.from_dict(request["site_config"]), [*parents, payload["merge_request"]])
    return expected


def validate_merge(hub, checkpoint_payload):
    """Re-derive a merge from retained inputs, including nested merges and admission."""
    return _validate_merge(hub, checkpoint_payload, set())


def merge_checkpoints(hub, parents, *, weights=None, site=None, allow_partial=False):
    from .service import _validate_adapter_execution, implementation_identity
    _need(isinstance(parents, list) and len(parents) >= 2, "A weighted merge needs at least two distinct parents.", "MERGE_PARENTS")
    parents = [hub.resolve(parent, "checkpoint") for parent in parents]
    _need(len(set(parents)) == len(parents), "A weighted merge needs distinct parents.", "MERGE_PARENTS")
    authored, coefficients = _weights(weights, len(parents))
    bindings = [_parent(hub, parent, set()) for parent in parents]
    binding = bindings[0][0]
    _need(all(item == binding for item, _, _ in bindings), "Parent model/tokenizer/template identities differ.", "MERGE_INCOMPATIBLE")
    site = site or Site.local(hub.store.root / "work")
    site_config = asdict(site)
    site_config.update(schema_version=1, work_root=str(site.work_root), storage_root=str(site.storage_root), modules=list(site.modules),
                      container_options=list(site.container_options), container_binds=list(site.container_binds),
                      container_overlays=list(site.container_overlays))
    request = {"schema_version": 1, "kind": "merge_request", "method": METHOD, "request_id": uuid4().hex,
               "created_at": datetime.now(timezone.utc).isoformat(), "parents": parents,
               "parent_states": [state for _, state, _ in bindings], "model_binding": binding,
               "parent_complete": [complete for _, _, complete in bindings], "allow_partial": allow_partial,
               "weights": authored, "coefficients": coefficients, "site": site.identity(), "site_config": site_config,
               **implementation_identity(), "simulation": True, "inputs": parents}
    _request_valid(request)
    request_id = hub.store.put("merge_request", request)
    attempt = Path(site.work_root).resolve() / ("merge-" + request["request_id"])
    attempt.mkdir(parents=True)
    request_path, output_path = attempt / "request.json", attempt / "result.json"
    request_path.write_bytes(canonical_json(request))
    job = JobSpec((sys.executable, "-m", "prelude_hub.merging", "--request", str(request_path), "--output", str(output_path)), attempt,
                  env={"PYTHONPATH": str(Path(__file__).resolve().parents[1])}, input_ids=tuple([*parents, request_id]),
                  expected_outputs=("result.json",), simulation=True)
    executor = SlurmShimBackend(site) if site.scheduler == "slurm-shim" else LocalBackend(site)
    execution = None
    try:
        execution = executor.run(job)
        (attempt / "execution.json").write_bytes(canonical_json(execution))
        _validate_adapter_execution({"execution": execution}, site, [*parents, request_id])
        result = json.loads(_read_regular(output_path))
        _need(result == worker_result(request), "Merge worker did not preserve the frozen parent states and coefficients.")
        payload = {"schema_version": 2, "operation": "weight_merge_simulation", "parents": parents, "inputs": [*parents, request_id],
                   "simulation": True, "model_binding": binding, "model_signature": digest(binding),
                   "model_state": {"schema_version": 1, "kind": "merged", "state_id": result["state_id"], "simulation": True},
                   "merge_request": request_id, "merge_receipt": result, "merge_execution": execution,
                   "subject_complete": result["subject_complete"],
                   "full_state": None, "consumption": {"granularity": "row", "committed_record_ids": []}}
        validate_merge(hub, payload)
        checkpoint = hub.store.put("checkpoint", payload)
        run = hub.store.put("merge_run", {"schema_version": 1, "state": "succeeded", "request": request_id,
            "checkpoint": checkpoint, "simulation": True, "inputs": [request_id, checkpoint]})
    except (HubError, OSError, ValueError) as exc:
        error = exc if isinstance(exc, HubError) else HubError("MERGE_OUTPUT", "Merge worker output is missing or unreadable.", str(attempt))
        hub.store.put("merge_run", {"schema_version": 1, "state": "failed", "request": request_id,
            "execution": execution, "error": error.as_dict(), "simulation": True, "inputs": [request_id]})
        (attempt / "failure.json").write_bytes(canonical_json(error.as_dict()))
        raise error from exc
    return {"checkpoint": checkpoint, "merge_run": run, "simulation": True, "receipt": result,
            "claim": "CPU merge state and workflow only; no real weight arithmetic or numerical quality qualification."}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    result = worker_result(json.loads(_read_regular(args.request)))
    args.output.write_bytes(canonical_json(result))


if __name__ == "__main__":
    main()
