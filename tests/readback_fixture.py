"""Synthetic native readback evidence emitted by an actual CPU subprocess."""
import hashlib
import json
import os
from pathlib import Path
import socket
import time


def native(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def pin(path, content=False):
    value = {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "bytes": path.stat().st_size}
    if content:
        value["content_sha256"] = native(json.loads(path.read_text()))
    return value


def materialize(spec):
    root, export = Path(spec["output"]), Path(spec["export"])
    root.mkdir()
    owner, observation = "11111111-1111-4111-8111-111111111111", "22222222-2222-4222-8222-222222222222"
    host, pid = spec.get("host", socket.gethostname()), os.getpid()
    files = {p.name: {"sha256": pin(p)["sha256"], "bytes": p.stat().st_size} for p in export.iterdir()
             if p.suffix == ".safetensors" or p.name in {"config.json", "model.safetensors.index.json"}}
    checkpoint = {"directory": str(export), "files": {k: {**v, "stat": [1, 2, 3, 4, 5]} for k, v in files.items()},
                  "content_sha256": native(files)}
    effective = root / "effective-inference.toml"
    effective.write_text("# synthetic native effective configuration\n")
    reports, states = [], []
    fault = spec.get("fault")
    for generation in (0, 1):
        state = {"rank": 0, "tensor_parallel_size": 1, "generation": generation, "checkpoint_sha256": native(files),
                 "weight_dir": str(export), "reload_id": "reload-final" if generation else None,
                 "owner": owner, "complete": True}
        tensors = [{"name": "model.norm.weight", "resident_name": "model.norm.weight", "shape": [2],
                    "resident_shape": [2], "elements": 2, "source_dtype": "F32", "resident_dtype": "F32",
                    "source_sha256": "a" * 64, "expected_fp32_sha256": "a" * 64,
                    "resident_fp32_sha256": "a" * 64, "padding_rows": 0, "padding_bytes": 0,
                    "padding_sha256": hashlib.sha256(b"").hexdigest(), "mapping": "synthetic identity"}]
        worker = {"schema_version": 1, "status": "passed", "scope": "post_update_fp32" if generation else "released_parent_upcast",
                  "artifact_kind": "hf_export", "before": state, "after": dict(state), "host": host, "pid": pid,
                  "rank": 0, "physical_load": {"generation": generation, "complete": True}, "checkpoint": checkpoint,
                  "comparison_dtype": "float32", "tensors": tensors, "tensor_count": 1,
                  "expected_tensor_schema": {"model.norm.weight": [2]}, "tensor_records_sha256": native(tensors)}
        if generation:
            if fault == "resident_bytes":
                tensors[0]["resident_fp32_sha256"] = "b" * 64
                worker["tensor_records_sha256"] = native(tensors)
            elif fault == "generation":
                worker["before"]["generation"] = worker["after"]["generation"] = 0
            elif fault == "physical_load":
                worker["physical_load"]["complete"] = False
            elif fault == "scope":
                worker["scope"] = "released_parent_upcast"
            elif fault == "dtype":
                tensors[0]["source_dtype"] = "BF16"
                worker["tensor_records_sha256"] = native(tensors)
            elif fault == "omitted_tensor":
                worker["tensors"] = []
                worker["tensor_count"] = 0
                worker["tensor_records_sha256"] = native([])
            elif fault == "tensor_stream":
                worker["tensor_records_sha256"] = "f" * 64
            elif fault == "after_state":
                worker["after"]["generation"] = 2
            elif fault == "worker_pid":
                worker["pid"] += 1
        path = root / f"generation-{generation}/report.json"
        save(path, worker)
        reports.append(pin(path, True))
        states.append(state)
    request = {"reload_id": "reload-final", "weight_dir": str(export), "checkpoint_sha256": native(files),
               "step": 7, "expected_generation": 0}
    rows = []

    def emit(event, payload):
        row = {"schema_version": 1, "observation_id": observation, "host": host, "pid": pid,
               "sequence": len(rows), "monotonic_ns": time.monotonic_ns(), "time_ns": time.time_ns(),
               "previous": rows[-1]["receipt"] if rows else None, "event": event, "payload": payload}
        if fault == "old_process_time":
            row["time_ns"] = 1
        row["receipt"] = native(row)
        rows.append(row)
        return row["receipt"]

    previous = None
    for generation, worker_pin in enumerate(reports):
        observed = {"host": host, "pid": pid, "rank": 0, "tensor_parallel_size": 1,
                    "generation": generation, "checkpoint": checkpoint}
        observed["receipt"] = emit("worker_initial_state" if generation == 0 else "worker_load_completed", dict(observed))
        scope = "released_parent_upcast" if generation == 0 else "post_update_fp32"
        payload = {"weight_update_consistency": "request_drain", "engine_id": owner,
                   "workers": [states[generation]], "observed_workers": [observed],
                   "exact_weight_readback": {"report": worker_pin["path"], "report_content_sha256": worker_pin["content_sha256"],
                                             "scope": scope, "artifact_kind": "hf_export", "generation": generation,
                                             "checkpoint_sha256": native(files)}}
        if generation:
            payload.update(request=request, generation=1, cache_reset=True, previous_reload_receipt=previous)
            if fault == "cache_reset":
                payload["cache_reset"] = False
            elif fault == "physical_observation":
                payload["observed_workers"] = []
        previous = emit("request_consistency_initialized" if generation == 0 else "request_consistent_reload_completed", payload)
    closure_hash = emit("request_consistency_closed", {"weight_update_consistency": "request_drain", "engine_id": owner,
                        "close_id": "33333333-3333-4333-8333-333333333333", "generation": 1, "previous_reload_receipt": previous})
    closure = {"close_id": "33333333-3333-4333-8333-333333333333", "expected_generation": 1,
               "status": "closed", "generation": 1, "closure_receipt": closure_hash}
    ack = emit("sampler_readback_close_acknowledged", {"engine_id": owner, "generation": 1,
               "closure_receipt": closure_hash, "reload_id": request["reload_id"],
               "worker_report_content_sha256": reports[1]["content_sha256"], "checkpoint_sha256": native(files)})
    if fault == "journal_chain":
        rows[-1]["previous"] = "f" * 64
    elif fault == "missing_ack":
        rows.pop()
    journal = root / "observations.jsonl"
    journal.write_text("".join(json.dumps(row) + "\n" for row in rows))
    binding = {"config_sha256": hashlib.sha256(Path(spec["config"]).read_bytes()).hexdigest(),
               "effective_config_sha256": pin(effective)["sha256"], "checkpoint_sha256": native(files),
               "observation_id": observation, "step": 7}
    supervisor = {"outcome": "awaiting_independent_completion_checks", "native_exit_code": 0,
                  "owned_processes_stopped": True, "cleanup_error": None, "final_drain_error": None,
                  "qualification": "UNQUALIFIED_DIAGNOSTIC", "release_eligible": False, "descendant_reuse": False,
                  "binding": binding, "native_command": ["python", "--native-operation", "--config", str(effective),
                      "--export", str(export), "--step", "7", "--output", str(root)]}
    if fault == "cleanup":
        supervisor["cleanup_error"] = "unknown child"
    elif fault == "native_command":
        supervisor["native_command"][-1] += "-other"
    supervisor_path = root / "supervisor.json"
    save(supervisor_path, supervisor)
    result = {"schema_version": 1, "kind": "prime_rl_final_sampler_readback", "status": "passed",
              "classification": "UNQUALIFIED_DIAGNOSTIC", "release_eligible": False, "descendant_reuse_allowed": False,
              "export_directory": str(export), **binding, "effective_config": pin(effective), "supervisor": pin(supervisor_path),
              "checkpoint_manifest": checkpoint, "initial_report": reports[0], "worker_report": reports[1],
              "engine_id": owner, "reload_request": request, "closure": closure, "acknowledgement_receipt": ack,
              "journals": [pin(journal)]}
    if fault == "step":
        result["step"] = 6
    elif fault == "changed_pin":
        Path(reports[1]["path"]).write_text("{}")
    elif fault == "source":
        result["checkpoint_manifest"]["files"]["model.safetensors"]["sha256"] = "f" * 64
    elif fault == "reused_lifetime":
        result["observation_id"] = spec["training_observation"]
    elif fault == "effective_config":
        result["effective_config_sha256"] = "f" * 64
    elif fault == "observation_uuid":
        result["observation_id"] = "not-a-uuid"
    elif fault == "duplicate_journal":
        result["journals"] *= 2
    elif fault == "reload_request":
        result["reload_request"]["expected_generation"] = 1
    elif fault == "outside_evidence":
        result["effective_config"]["path"] = spec["config"]
    elif fault == "missing_worker_report":
        result.pop("worker_report")
    elif fault == "malformed_report":
        result = []
    save(root / "report.json", result)
