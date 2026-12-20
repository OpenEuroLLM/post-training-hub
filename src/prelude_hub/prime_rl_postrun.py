"""Join successful native RL shutdown, checkpoint audit and retention evaluation.

Native repositories own the producers. This adapter consumes their existing
reports and the existing execution port; it does not qualify numerical parity.
"""
from __future__ import annotations

import json
import math
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
import re
import sys
from time import monotonic
import tomllib

from .errors import HubError
from .execution import ExecutionBackend, JobSpec
from .execution_evidence import validate_allocation, validate_terminal_step
from .identity import bytes_digest, digest
from .pinned_files import file_entry
from .store import _read_regular

_RUNTIME_POLICY = "hf-resident-v1"
_RESIDENT_SCOPE = "checkpoint_backed_resident_weights_after_declared_cast"
_UNQUALIFIED = ("config_semantics_verified", "tokenizer_semantics_verified",
                "numerical_equivalence_verified", "runtime_qualified")


def _need(condition, message):
    if not condition:
        raise HubError("PRIME_POSTRUN", message,
                       hint="Retain this attempt and correct the missing evidence; do not relabel a failed run.")


def _read(path):
    raw = Path(path).read_bytes()
    return json.loads(raw), bytes_digest(raw)


def _save(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def _value(argv, name):
    _need(isinstance(argv, (list, tuple)) and argv.count(name) == 1,
          f"Native command must name exactly one {name}.")
    index = argv.index(name) + 1
    _need(index < len(argv) and not argv[index].startswith("--"), f"Missing native {name} argument.")
    return argv[index]


def _argument(argv, name, cwd):
    return (Path(cwd) / _value(argv, name)).resolve()


def require_execution(receipt, *, simulation, terminal=None):
    """Validate successful process evidence and join its exact scheduler step."""
    _need(receipt.get("schema_version") == 2 and receipt.get("kind") == "execution_receipt"
          and receipt.get("state") == "completed" and type(receipt.get("exit_code")) is int
          and receipt["exit_code"] == 0 and receipt.get("simulation") is simulation
          and receipt.get("missing_outputs") == [], "Native process evidence is unsuccessful or incomplete.")
    validate_allocation(receipt["allocation"], receipt)
    if receipt.get("backend") == "slurm-allocation":
        validate_terminal_step(terminal)
        scheduler = receipt["scheduler"]
        step = scheduler["step"]
        hosts = [row["node_name"] for row in step["nodes"]] if "nodes" in step else [step["node_list"]]
        _need(terminal["state"] == "COMPLETED" and terminal["job_id"] == scheduler["allocation_id"]
              and terminal["step_id"] == step["step_id"]
              and terminal["restart_count"] == scheduler["allocation"]["restart_count"]
              and sorted(terminal["node_names"]) == sorted(hosts),
              "Successful terminal evidence belongs to a different native step.")
    else:
        _need(simulation is True and terminal is None,
              "Real site postrun requires observed Slurm terminal evidence; CPU workflows remain simulated.")


def require_training(decision, config, report, receipt, *, decision_sha256, config_sha256,
                     simulation, terminal=None):
    """Return the exact final native paths; exports alone do not prove updates."""
    require_execution(receipt, simulation=simulation, terminal=terminal)
    binding = report.get("binding") or {}
    _need(binding.get("decision_sha256") == decision_sha256.removeprefix("sha256:")
          and binding.get("config_sha256") == config_sha256.removeprefix("sha256:")
          and decision.get("config_sha256") == binding.get("config_sha256")
          and binding.get("observation_id") == decision.get("expected_verification_id")
          and {decision_sha256, config_sha256} <= set(receipt.get("input_ids", [])),
          "Native report, executed inputs and selected configuration do not bind the same attempt.")
    _need(report.get("outcome") == "awaiting_independent_completion_checks"
          and type(report.get("native_exit_code")) is int and report["native_exit_code"] == 0
          and report.get("owned_processes_stopped") is True
          and report.get("cleanup_error") is None and report.get("final_drain_error") is None
          and report.get("qualification") == "UNQUALIFIED_DIAGNOSTIC"
          and report.get("release_eligible") is False and report.get("descendant_reuse") is False,
          "Native training did not complete shutdown and collection successfully.")
    observation = report.get("observation") or {}
    consistency = observation.get("request_consistency") or {}
    _need(observation.get("weight_update_consistency") == "request_drain"
          and observation.get("status") == "observed_sampler_to_trainer_token_flow"
          and all(isinstance(consistency.get(key), str)
                  and re.fullmatch(r"[0-9a-f]{64}", consistency[key])
                  for key in ("terminal_closure_receipt", "terminal_acknowledgement_receipt")),
          "Native observation lacks verified request-drain terminal closure and acknowledgement.")
    root = Path(decision["run_directory"])
    steps = decision["max_optimizer_updates"]
    _need(root.is_absolute() and type(steps) is int and steps > 0
          and config.get("max_steps") == config.get("trainer", {}).get("max_steps") == steps
          and Path(config["output_dir"]).resolve() == root.resolve(),
          "Selected run and final update differ from the executed native configuration.")
    for part in (config, config["trainer"]):
        checkpoint_root = part.get("ckpt", {}).get("output_dir")
        _need(checkpoint_root is None or Path(checkpoint_root).resolve() == root.resolve(),
              "Separate checkpoint roots need an explicit native adapter; do not guess their paths.")
    return {"checkpoint": root / "checkpoints" / f"step_{steps}" / "trainer",
            "export": root / "weights" / f"step_{steps}", "updates": steps}


def require_audit(report, *, config_sha256, updates):
    _need(report.get("status") == "passed" and report.get("failed_tensors") == []
          and report.get("config_sha256") == config_sha256.removeprefix("sha256:")
          and report.get("all_saved_model_tensors_have_optimizer_state") is True
          and report.get("classification") == "UNQUALIFIED_DIAGNOSTIC"
          and report.get("release_eligible") is False and report.get("descendant_reuse_allowed") is False,
          "Native artifact audit failed or refers to a different configuration.")
    counters = report.get("optimizer_counters") or {}
    _need(counters.get("expected_updates") == counters.get("all_optimizer_counters_equal") == updates
          and counters.get("all_declared_optimizer_parameters_covered") is True,
          "Final saved optimizer updates are not established by the native audit.")
    return report["hf_export_files"]


def _native_digest(value):
    return bytes_digest(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())[7:]


def _retained(root, pin):
    path = Path(pin["path"])
    _need(path.is_absolute() and path == path.resolve() and path.is_relative_to(root.resolve())
          and all(not item.is_symlink() for item in (path, *path.parents)),
          "Sampler readback evidence must remain inside its fresh output directory.")
    entry = file_entry(path)
    raw = path.read_bytes()
    _need(entry["sha256"] == bytes_digest(raw) == "sha256:" + pin["sha256"]
          and ("bytes" not in pin or pin["bytes"] == len(raw)), "Sampler readback evidence changed.")
    return raw


def require_sampler_readback(report, root, selected, audited_files, *, config_sha256, training_observation,
                            execution_receipt):
    """Join the native full-weight report and closed diagnostic engine lifetime."""
    try:
        return _join_sampler_readback(report, root, selected, audited_files, config_sha256=config_sha256,
                                      training_observation=training_observation, execution_receipt=execution_receipt)
    except (KeyError, TypeError, ValueError, AttributeError, IndexError) as error:
        raise HubError("PRIME_POSTRUN", "Malformed native sampler readback evidence.",
                       hint="Retain the original report and journals; require complete native producer output.") from error


def _join_sampler_readback(report, root, selected, audited_files, *, config_sha256, training_observation,
                           execution_receipt):
    _need(type(report.get("schema_version")) is int and report["schema_version"] == 1
          and report.get("kind") == "prime_rl_final_sampler_readback"
          and report.get("status") == "passed" and report.get("classification") == "UNQUALIFIED_DIAGNOSTIC"
          and report.get("release_eligible") is False and report.get("descendant_reuse_allowed") is False
          and report.get("export_directory") == str(selected["export"].resolve())
          and type(report.get("step")) is int and report["step"] == selected["updates"]
          and report.get("config_sha256") == config_sha256[7:],
          "Sampler readback does not bind the selected diagnostic, configuration and final step.")
    for key in ("observation_id", "engine_id"):
        _need(isinstance(report.get(key), str)
              and re.fullmatch(r"[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}", report[key]),
              "Sampler readback requires fresh native observation and engine identities.")
    _need(report["observation_id"] != training_observation, "Sampler readback reused the training lifetime.")
    effective = _retained(root, report["effective_config"])
    _need(bytes_digest(effective)[7:] == report["effective_config_sha256"],
          "Effective sampler configuration identity differs.")
    supervisor = json.loads(_retained(root, report["supervisor"]))
    binding = supervisor.get("binding") or {}
    _need(supervisor.get("outcome") == "awaiting_independent_completion_checks"
          and type(supervisor.get("native_exit_code")) is int and supervisor["native_exit_code"] == 0
          and supervisor.get("owned_processes_stopped") is True
          and supervisor.get("cleanup_error") is None and supervisor.get("final_drain_error") is None
          and supervisor.get("qualification") == "UNQUALIFIED_DIAGNOSTIC"
          and supervisor.get("release_eligible") is False and supervisor.get("descendant_reuse") is False
          and all(binding.get(key) == report[key] for key in
                  ("config_sha256", "effective_config_sha256", "observation_id", "step")),
          "Sampler readback lacks successful bound native shutdown and cleanup.")
    command = supervisor.get("native_command", [])
    _need(command.count("--native-operation") == 1
          and _argument(command, "--config", root) == Path(report["effective_config"]["path"])
          and _argument(command, "--export", root) == selected["export"].resolve()
          and _argument(command, "--output", root) == root and _value(command, "--step") == str(selected["updates"]),
          "Supervised native sampler command differs from the retained readback.")
    source_files = {name: entry for name, entry in audited_files.items()
                    if Path(name).parent == Path(".")
                    and (Path(name).suffix == ".safetensors" or name in {"config.json", "model.safetensors.index.json"})}
    manifest = report["checkpoint_manifest"]
    manifest_files = {name: {key: entry[key] for key in ("sha256", "bytes")}
                      for name, entry in manifest["files"].items()}
    checkpoint_sha = _native_digest(source_files)
    _need(bool(source_files) and manifest_files == source_files
          and manifest["directory"] == str(selected["export"].resolve())
          and manifest["content_sha256"] == binding.get("checkpoint_sha256") == checkpoint_sha,
          "Sampler readback source is not the audited export.")
    workers = []
    for key, scope, generation in (("initial_report", "released_parent_upcast", 0),
                                   ("worker_report", "post_update_fp32", 1)):
        worker = json.loads(_retained(root, report[key]))
        state = worker.get("before") or {}
        _need(_native_digest(worker) == report[key]["content_sha256"]
              and worker.get("status") == "passed" and worker.get("scope") == scope
              and worker.get("artifact_kind") == "hf_export" and worker.get("comparison_dtype") == "float32"
              and worker.get("checkpoint") == manifest and worker.get("after") == state
              and type(state.get("generation")) is int and state["generation"] == generation
              and state.get("complete") is True and state.get("owner") == report["engine_id"]
              and state.get("rank") == 0 and state.get("tensor_parallel_size") == 1
              and state.get("weight_dir") == manifest["directory"] and state.get("checkpoint_sha256") == checkpoint_sha
              and worker.get("physical_load") == {"generation": generation, "complete": True},
              "Sampler report does not establish the completed physical load and exact source equality.")
        tensors = worker["tensors"]
        names = [row["name"] for row in tensors]
        _need(bool(tensors) and type(worker["tensor_count"]) is int
              and len(names) == len(set(names)) == worker["tensor_count"]
              and set(names) == set(worker["expected_tensor_schema"])
              and _native_digest(tensors) == worker["tensor_records_sha256"]
              and all(row["resident_name"] == row["name"]
                      and row["shape"] == worker["expected_tensor_schema"][row["name"]]
                      and row["resident_dtype"] == "F32" and row["source_dtype"] == "F32"
                      and isinstance(row["source_sha256"], str) and re.fullmatch(r"[0-9a-f]{64}", row["source_sha256"])
                      and row["source_sha256"] == row["expected_fp32_sha256"] == row["resident_fp32_sha256"]
                      for row in tensors), "Sampler tensor records omit weights or change the audited FP32 bytes.")
        workers.append(worker)
    request = report["reload_request"]
    _need(request.get("expected_generation") == 0 and type(request.get("step")) is int
          and request["step"] == selected["updates"] and request.get("checkpoint_sha256") == checkpoint_sha
          and request.get("weight_dir") == manifest["directory"]
          and isinstance(request.get("reload_id"), str) and bool(request["reload_id"])
          and workers[0]["before"].get("reload_id") is None
          and workers[1]["before"].get("reload_id") == request["reload_id"],
          "Sampler readback did not reload the audited final update from generation zero.")
    rows = {}
    started, finished = (datetime.fromisoformat(execution_receipt[key]).timestamp() * 1e9
                         for key in ("started_at", "finished_at"))
    step = execution_receipt.get("scheduler", {}).get("step")
    hosts = ({node["node_name"] for node in step["nodes"]} if step and "nodes" in step
             else {step["node_list"]} if step else None)
    journal_paths = [pin["path"] for pin in report["journals"]]
    _need(bool(journal_paths) and len(set(journal_paths)) == len(journal_paths),
          "Sampler readback needs distinct retained process journals.")
    for pin in report["journals"]:
        previous, process, clock = None, None, -1
        for sequence, raw in enumerate(_retained(root, pin).splitlines()):
            row = json.loads(raw)
            identity = (row["host"], row["pid"])
            _need(row["observation_id"] == report["observation_id"] and row["schema_version"] == 1
                  and row["sequence"] == sequence and row["previous"] == previous
                  and type(row["monotonic_ns"]) is int and row["monotonic_ns"] > clock
                  and type(row["time_ns"]) is int and started <= row["time_ns"] <= finished
                  and (hosts is None or row["host"] in hosts)
                  and (process is None or process == identity)
                  and row["receipt"] == _native_digest({k: v for k, v in row.items() if k != "receipt"})
                  and row["receipt"] not in rows
                  and row["event"] not in {"request_consistency_poisoned", "worker_load_failed"},
                  "Sampler journal has a broken process chain, changed identity or failed lifetime.")
            rows[row["receipt"]] = row
            previous, process, clock = row["receipt"], identity, row["monotonic_ns"]
    events = {}
    for event in ("request_consistency_initialized", "request_consistent_reload_completed",
                  "request_consistency_closed", "sampler_readback_close_acknowledged"):
        matches = [row for row in rows.values() if row["event"] == event]
        _need(len(matches) == 1, "Sampler readback requires exactly one initialization, reload, closure and acknowledgement.")
        events[event] = matches[0]
    initial, reload, closed, ack = events.values()
    for row, worker, key in ((initial, workers[0], "initial_report"), (reload, workers[1], "worker_report")):
        payload = row["payload"]
        exact = payload["exact_weight_readback"]
        _need(payload["engine_id"] == report["engine_id"]
              and payload["weight_update_consistency"] == "request_drain"
              and payload["workers"] == [worker["before"]]
              and exact == {"report": report[key]["path"], "report_content_sha256": report[key]["content_sha256"],
                            "scope": worker["scope"], "artifact_kind": "hf_export",
                            "generation": worker["before"]["generation"], "checkpoint_sha256": checkpoint_sha},
              "Sampler journal does not identify the retained full-weight report.")
        observed = payload["observed_workers"]
        _need(len(observed) == 1 and observed[0]["receipt"] in rows,
              "Sampler journal omits its physical worker observation.")
        physical = rows[observed[0]["receipt"]]
        _need(physical["event"] == ("worker_initial_state" if key == "initial_report" else "worker_load_completed")
              and (physical["host"], physical["pid"]) == (worker["host"], worker["pid"])
              and all(physical["payload"].get(k) == v for k, v in observed[0].items() if k != "receipt")
              and observed[0]["generation"] == worker["before"]["generation"]
              and observed[0]["rank"] == 0 and observed[0]["tensor_parallel_size"] == 1
              and observed[0]["checkpoint"] == manifest,
              "Sampler report belongs to another physical worker or checkpoint generation.")
    closure = report["closure"]
    _need(reload["payload"]["request"] == request and reload["payload"]["generation"] == 1
          and reload["payload"]["cache_reset"] is True
          and reload["payload"]["previous_reload_receipt"] == initial["receipt"]
          and closed["payload"] == {"weight_update_consistency": "request_drain", "engine_id": report["engine_id"],
                                    "close_id": closure["close_id"], "generation": 1,
                                    "previous_reload_receipt": reload["receipt"]}
          and closure == {"close_id": closure["close_id"], "expected_generation": 1, "status": "closed",
                          "generation": 1, "closure_receipt": closed["receipt"]}
          and ack["receipt"] == report["acknowledgement_receipt"]
          and ack["payload"] == {"engine_id": report["engine_id"], "generation": 1,
                                "closure_receipt": closed["receipt"], "reload_id": request["reload_id"],
                                "worker_report_content_sha256": report["worker_report"]["content_sha256"],
                                "checkpoint_sha256": checkpoint_sha}
          and len({(row["host"], row["pid"]) for row in events.values()}) == 1
          and [row["sequence"] for row in events.values()] == sorted(row["sequence"] for row in events.values()),
          "Sampler readback lacks the exact completed reload, terminal closure and acknowledgement.")
    return {"checkpoint_sha256": checkpoint_sha, "generation": 1, "scope": "post_update_fp32",
            "artifact_kind": "hf_export", "step": selected["updates"], "engine_id": report["engine_id"],
            "observation_id": report["observation_id"], "worker_report": report["worker_report"],
            "closure_receipt": closed["receipt"], "acknowledgement_receipt": ack["receipt"]}


def require_evaluation(candidate, audited_files, request, *, simulation):
    evidence = candidate.get("model_evidence") or {}
    identity = digest({"format": "hf", "files": audited_files})
    _need(candidate.get("simulation") is simulation and candidate.get("process_succeeded") is True
          and evidence.get("format") == "hf" and evidence.get("kind") == "local_files"
          and evidence.get("files") == audited_files and evidence.get("identity") == identity
          and candidate.get("model_identity") == identity,
          "Evaluation did not use the exact audited export or its processes failed.")
    benchmarks = candidate.get("benchmarks") or {}
    jobs = request.get("jobs") or []
    receipt = candidate.get("evidence") or {}
    _need(all(isinstance(value.get(key), str) and value[key]
              for value in (candidate, request) for key in ("candidate", "round_id", "protocol_id", "population_id"))
          and all(re.fullmatch(r"sha256:[0-9a-f]{64}", candidate[key])
                  for key in ("protocol_id", "population_id"))
          and candidate["population_id"] == request["population_id"]
          and receipt.get("request_id") == digest(request)
          and receipt.get("declared_protocol_id") == request.get("protocol_id")
          and receipt.get("declared_population_id") == request.get("population_id")
          and candidate.get("candidate") == request.get("candidate")
          and candidate.get("round_id") == request.get("round_id")
          and request.get("simulation") is simulation,
          "Native candidate does not bind its retained request and declared protocol/population.")
    _need(bool(jobs) and len(jobs) == len(benchmarks)
          and {job["benchmark"] for job in jobs} == set(benchmarks)
          and all(value.get("infra_loss_rate") == 0
                                 and value.get("process_succeeded") is True for value in benchmarks.values()),
          "Native evaluation has incomplete benchmark coverage.")
    for job in jobs:
        ids = [sample["item_id"] for sample in job["samples"]]
        value = benchmarks[job["benchmark"]]
        _need(bool(ids) and len(set(ids)) == len(ids)
              and value.get("expected_problem_ids") == ids
              and set(value.get("per_problem", {}).get("full", {})) == set(ids)
              and all(type(score) in (int, float) and math.isfinite(score)
                      for score in value["per_problem"]["full"].values())
              and value.get("item_hashes") == {sample["item_id"]: sample["document_sha256"]
                                               for sample in job["samples"]},
              "Native evaluation omitted or changed requested item evidence.")
    return identity


def _evaluation_policy(argv):
    _need(not any(value.startswith("--runtime-verification=") for value in argv),
          "Use a separate --runtime-verification value in the native command.")
    policy = _value(argv, "--runtime-verification") if "--runtime-verification" in argv else None
    _need(policy in (None, _RUNTIME_POLICY), "Unsupported native evaluation runtime policy.")
    return policy


def _evaluation_inventory(root):
    """Retain all evaluation files, including empty logs; stream large outputs."""
    _need(root.is_dir() and not root.is_symlink(), "Native evaluation directory is missing or unsafe.")
    result = {}
    for path in sorted(root.rglob("*")):
        _need(not path.is_symlink(), "Native evaluation evidence must not contain symlinks.")
        if not path.is_dir():
            result[path.relative_to(root).as_posix()] = file_entry(path)
    return result


def require_evaluation_runtime(candidate, request, root, *, policy, simulation):
    """Join native verification records and bytes; native owners verify their semantics."""
    _need(request.get("runtime_verification") == policy,
          "Evaluator changed or omitted the requested runtime-verification policy.")
    verified = candidate.get("runtime_model_verified")
    observation = candidate.get("runtime_evidence")
    if policy is None:
        _need((verified is False or verified is None) and observation is None,
              "Unrequested native evaluation cannot claim runtime model verification.")
        return None
    try:
        return _join_evaluation_runtime(candidate, request, Path(root), policy, simulation)
    except (KeyError, TypeError, ValueError, AttributeError, IndexError, OSError) as error:
        raise HubError("PRIME_POSTRUN", "Malformed or missing native evaluation runtime evidence.",
                       hint="Keep the failed attempt; restore original evidence or rerun into a fresh output directory.") from error


def _join_evaluation_runtime(candidate, request, root, policy, simulation):
    observation = candidate["runtime_evidence"]
    _need(policy == _RUNTIME_POLICY and candidate.get("runtime_model_verified") is (not simulation)
          and observation["policy"] == policy
          and observation["status"] == ("verified_simulated_fixture" if simulation else "verified")
          and all(observation.get(flag) is False for flag in _UNQUALIFIED),
          "Native evaluation runtime evidence is incomplete or exceeds its verification scope.")
    pins = _evaluation_inventory(root)

    def retained(name, pin=None, *, parse=True):
        _need(name in pins and (pin is None or pins[name] == pin),
              f"Native evaluation evidence is missing or differs from its producer pin: {name}.")
        if not parse:
            return None
        raw = _read_regular(root / name)
        _need(pins[name] == {"sha256": bytes_digest(raw), "bytes": len(raw)},
              "Native evaluation evidence changed while reading.")
        return json.loads(raw)

    _need(retained("candidate.json") == candidate and retained("request.json") == request
          and retained("attempt/request.json") == request,
          "Native evaluation request or candidate copies disagree.")
    attempt = retained("attempt/attempt.json")
    model = retained("attempt/model-artifact.json")
    _need(attempt["request_id"] == candidate["evidence"]["request_id"] == digest(request)
          and candidate["evidence"]["attempt_id"] == digest(attempt)
          and attempt["simulation"] is simulation
          and attempt["model_evidence"] == model == candidate["model_evidence"]
          and attempt["model_artifact_sha256"] == pins["attempt/model-artifact.json"]["sha256"]
          and isinstance(attempt["runtime_nonce"], str)
          and re.fullmatch(r"[0-9a-f]{32}", attempt["runtime_nonce"])
          and isinstance(attempt["runtime_root"], str) and Path(attempt["runtime_root"]).is_absolute(),
          "Native evaluation runtime records refer to another attempt or model artifact.")
    jobs, proofs = request["jobs"], observation["jobs"]
    _need(isinstance(proofs, list) and len(proofs) == len(jobs) == len(attempt["jobs"]),
          "Native runtime evidence omitted or added an evaluation job.")
    native_files = {}
    for index, (job, proof) in enumerate(zip(jobs, proofs, strict=True)):
        directory = f"job-{index:03d}"
        prefix = f"attempt/{directory}/"
        process = retained(prefix + "process.json")
        _need(process == attempt["jobs"][index] and process["directory"] == directory
              and process["benchmark"] == job["benchmark"] == proof["benchmark"]
              and type(process["exit_code"]) is int and process["exit_code"] == 0
              and process["error"] is None and proof["report"] == process["runtime_report"],
              "Native runtime job or successful process evidence differs.")
        _need(all(isinstance(process.get(key), dict) for key in ("runtime_spec", "runtime_report")),
              "Native runtime specification and report require explicit producer pins.")
        spec = retained(prefix + "runtime-spec.json", process["runtime_spec"])
        report = retained(prefix + "runtime-report.json", process["runtime_report"])
        command = retained(prefix + "command.json")
        historical = Path(attempt["runtime_root"]) / directory
        _need(retained(prefix + "samples.json") == {job["task"]: spec["samples"]}
              and spec["output_directory"] == str(historical / "outputs")
              and isinstance(command, list) and command and isinstance(command[0], str)
              and command == [command[0], "-m", "oellm.posttrain_hf_runtime", "--runtime-spec",
                              str(historical / "runtime-spec.json"), "--", *spec["cli_argv"]],
              "Native scoring command, selected samples or historical output directory differs.")
        for log in ("stdout.log", "stderr.log"):
            retained(prefix + log, parse=False)
        _need(spec["schema_version"] == report["schema_version"] == 1
              and spec["policy"] == report["policy"] == policy
              and report["kind"] == "hf_resident_runtime" and report["status"] == "verified"
              and report["spec_sha256"] == process["runtime_spec"]["sha256"]
              and spec["model_evidence"] == model and spec["model"] == request["model"]
              and spec["model_args"] == request["model_args"]
              and spec["samples"] == [sample["doc_id"] for sample in job["samples"]]
              and report["requested_model_path"] == spec["model"],
              "Native worker specification differs from the selected evaluation request.")
        for key, expected in (("request_id", digest(request)), ("job_id", digest(job)),
                              ("attempt_nonce", attempt["runtime_nonce"]), ("task", job["task"]),
                              ("model_artifact_sha256", attempt["model_artifact_sha256"])):
            _need(spec[key] == report[key] == expected, "Native worker report belongs to another job or attempt.")
        _need(spec["simulation"] is report["simulation"] is proof["simulation"] is simulation
              and proof["model_identity"] == report["model_identity"] == model["identity"]
              and proof["weights_observed"] is True
              and proof["scope"] == report["comparison_scope"] == _RESIDENT_SCOPE
              and report["persistent_state_unchanged"] is True
              and report["output_directory"] == spec["output_directory"]
              and all(report.get(flag) is False for flag in (*_UNQUALIFIED, "remote_attestation", "response_cache", "logits_cache")),
              "Native runtime observation changed model, simulation or verification scope.")
        for phase in ("before", "after"):
            entry = report[phase]
            _need(entry["path"] == f"resident-{phase}.json", "Unexpected resident observation filename.")
            state = retained(prefix + entry["path"], {key: entry[key] for key in ("sha256", "bytes")})
            _need(state["phase"] == phase and state["model_identity"] == model["identity"]
                  and state["resident_state_identity"] == proof["resident_state_identity"],
                  "Native resident observation identity differs from its result.")
        scoring, scored = report["scoring"], proof["scoring"]
        journal = scoring["journal"]
        _need(journal["path"] == "runtime-calls.jsonl"
              and scored["requests"] == scoring["requests"]
              and scored["public_operations"] == scoring["public_operations"]
              and type(scored["documents"]) is int and scored["documents"] == len(job["samples"])
              and scored["journal_sha256"] == journal["sha256"],
              "Native scoring summary differs from its retained report.")
        retained(prefix + journal["path"], {key: journal[key] for key in ("sha256", "bytes")}, parse=False)
        outputs = {name.removeprefix(prefix + "outputs/"): pin for name, pin in pins.items()
                   if name.startswith(prefix + "outputs/")}
        _need(bool(outputs) and outputs == report["native_files"],
              "Native evaluation output membership or bytes changed.")
        native_files.update({f"{directory}/outputs/{name}": pin["sha256"] for name, pin in outputs.items()
                             if Path(name).name.startswith("samples_") and name.endswith(".jsonl")})
    _need(candidate["evidence"]["native_files"] == native_files,
          "Native candidate sample evidence differs from verified worker outputs.")
    _need(_evaluation_inventory(root) == pins, "Native evaluation evidence changed during collection.")
    return {"observation": observation, "files": pins}


def _require_files(root, expected):
    root = Path(root)
    _need(root.is_dir() and not root.is_symlink(), f"Artifact must be a retained directory: {root}.")
    actual = {}
    for path in root.rglob("*"):
        _need(not path.is_symlink(), f"Artifact inputs must not contain symlinks: {path}.")
        if path.is_dir():
            continue
        entry = file_entry(path)
        actual[path.relative_to(root).as_posix()] = {**entry, "sha256": entry["sha256"].removeprefix("sha256:")}
    _need(bool(actual) and actual == expected, f"Retained artifact files differ from the expected inventory: {root}.")


def _progress(message):
    """Progress is observational, including when stderr is absent or disconnected."""
    stream = sys.stderr
    if stream is None:
        return
    try:
        stream.write(message + "\n")
        stream.flush()
    except (OSError, ValueError):
        pass


@contextmanager
def _stage_progress(name, job, output):
    """Report execution and validation together; process exit alone is insufficient."""
    started = monotonic()
    location = (f"logs={job.log_directory}" if job.log_directory is not None
                else f"receipt={output / (name + '-execution.json')}")
    _progress(f"[postrun] {name} checking retained inputs; {location}")
    try:
        yield
    except BaseException as error:
        _progress(f"[postrun] {name} failed after {monotonic() - started:.1f}s "
                  f"({type(error).__name__}); {location}")
        raise
    else:
        _progress(f"[postrun] {name} evidence checks passed after {monotonic() - started:.1f}s; "
                  f"{location}")


def load_training(*, training_receipt_path, terminal_path=None, decision_path=None, config_path=None,
                  supervisor_path=None, completion_path=None):
    """Read one native completion contract, retaining the historical diagnostic reader."""
    if completion_path is not None:
        from .prime_rl_completion import load_completion
        _need(Path(completion_path).name == "run-completion.json"
              and decision_path is config_path is supervisor_path is None,
              "Ordinary completion cannot be combined with diagnostic control records.")
        return load_completion(Path(completion_path).parent, training_receipt_path, terminal_path)
    decision, decision_pin = _read(decision_path)
    config_raw = Path(config_path).read_bytes()
    config, config_pin = tomllib.loads(config_raw.decode()), bytes_digest(config_raw)
    report, report_pin = _read(supervisor_path)
    receipt, receipt_pin = _read(training_receipt_path)
    terminal = _read(terminal_path)[0] if terminal_path is not None else None
    simulation = receipt.get("simulation")
    _need(type(simulation) is bool, "Execution must retain its simulation scope.")
    selected = require_training(decision, config, report, receipt, decision_sha256=decision_pin,
                                config_sha256=config_pin, simulation=simulation, terminal=terminal)
    for option, path in (("--decision", decision_path), ("--config", config_path), ("--report", supervisor_path)):
        _need(_argument(receipt["argv"], option, receipt["cwd"]) == Path(path).resolve(),
              "Executed native control command differs from retained inputs/report.")
    return {"config": config, "config_path": Path(config_path), "config_pin": config_pin,
            "selected": selected, "observation_id": decision["expected_verification_id"],
            "simulation": simulation, "source_root": Path(decision.get("native_source_root", "")),
            "inference": None, "pins": {str(Path(path)): file_entry(Path(path)) for path in
                (decision_path, config_path, supervisor_path, training_receipt_path, terminal_path) if path is not None},
            "summary": {"classification": "UNQUALIFIED_DIAGNOSTIC", "training_supervisor_sha256": report_pin,
                        "training_receipt_sha256": receipt_pin, "decision_sha256": decision_pin}}


def run_postrun(*, training_receipt_path, terminal_path, output, audit_job: JobSpec, evaluation_job: JobSpec,
                audit_backend: ExecutionBackend, evaluation_backend: ExecutionBackend,
                decision_path=None, config_path=None, supervisor_path=None, completion_path=None,
                readback_job: JobSpec | None = None, readback_backend: ExecutionBackend | None = None):
    """Run the native audit, readback and evaluator after either completion contract."""
    training = load_training(decision_path=decision_path, config_path=config_path, supervisor_path=supervisor_path,
                             completion_path=completion_path, training_receipt_path=training_receipt_path,
                             terminal_path=terminal_path)
    config, config_path, config_pin = training["config"], training["config_path"], training["config_pin"]
    selected, simulation = training["selected"], training["simulation"]
    evaluation_policy = _evaluation_policy(evaluation_job.argv)
    output = Path(output).resolve()
    audit_output, eval_output = output / "audit", output / "evaluation"
    fp32 = config.get("trainer", {}).get("model", {}).get("compute_dtype") == "float32"
    _need((readback_job is None) == (readback_backend is None)
          and (not fp32 or readback_job is not None),
          "FP32 diagnostics require a native sampler readback job and execution backend.")
    if readback_job is not None:
        readback_job.validate()
        readback_config = _argument(readback_job.argv, "--config", readback_job.cwd)
        readback_config_pin = bytes_digest(readback_config.read_bytes())
        _need(readback_job.simulation is simulation
              and _argument(readback_job.argv, "--export", readback_job.cwd) == selected["export"].resolve()
              and _argument(readback_job.argv, "--output", readback_job.cwd) == output / "readback"
              and _value(readback_job.argv, "--step") == str(selected["updates"])
              and readback_config_pin in readback_job.input_ids,
              "Sampler readback command must pin its configuration and select the final export, step and output.")
    for job, paths in ((audit_job, {"--checkpoint": selected["checkpoint"], "--export": selected["export"],
                                   "--config": config_path, "--output": audit_output}),
                       (evaluation_job, {"--model": selected["export"], "--output": eval_output})):
        job.validate()
        _need(job.simulation is simulation, "Postrun jobs cannot change simulation scope.")
        for option, path in paths.items():
            _need(_argument(job.argv, option, job.cwd) == Path(path).resolve(),
                  f"Postrun {option} differs from the selected native attempt.")
    output.mkdir(parents=True, exist_ok=False)
    summary = {**training["summary"], "release_eligible": False,
               "descendant_reuse_allowed": False, "simulation": simulation, "config_sha256": config_pin,
               "checkpoint": str(selected["checkpoint"]), "export": str(selected["export"]),
               "optimizer_updates": selected["updates"], "status": "started"}
    _save(output / "handoff.json", summary)
    _progress(f"[postrun] checkpoint={selected['checkpoint']}; export={selected['export']}; "
              f"output={output}; simulation={simulation}")

    def verify_training():
        for path, expected in training["pins"].items():
            _need(file_entry(Path(path)) == expected, "Native training completion evidence changed.")

    def execute(name, backend, job):
        verify_training()
        stage_receipt = backend.run(job)
        _save(output / f"{name}-execution.json", stage_receipt)
        stage_terminal = None
        if stage_receipt.get("backend") == "slurm-allocation":
            stage_terminal = backend.terminal_step(stage_receipt["job_id"])
            _save(output / f"{name}-terminal.json", stage_terminal)
        require_execution(stage_receipt, simulation=simulation, terminal=stage_terminal)
        _need(stage_receipt.get("argv") == list(job.argv)
              and Path(stage_receipt["cwd"]).resolve() == Path(job.cwd).resolve()
              and stage_receipt.get("input_ids") == list(job.input_ids)
              and all(stage_receipt.get("resources", {}).get(key) == value for key, value in job.resources.items()),
              "Execution receipt changed its native command, directory, inputs or requested resources.")
        verify_training()
        return stage_receipt

    with _stage_progress("audit", audit_job, output):
        execute("audit", audit_backend, audit_job)
        audit, audit_pin = _read(audit_output / "report.json")
        files = require_audit(audit, config_sha256=config_pin, updates=selected["updates"])
        if completion_path is not None:
            _need(audit["checkpoint_files"] == training["artifact_files"]["checkpoint"]
                  and files == training["artifact_files"]["export"],
                  "Audited artifacts differ from the native completed run.")
        _need(file_entry(audit_output / "tensor-records.jsonl")["sha256"]
              == "sha256:" + audit["tensor_records_sha256"], "Native tensor record stream changed.")
        _require_files(selected["checkpoint"], audit["checkpoint_files"])
        _require_files(selected["export"], files)
        _need(bytes_digest(Path(config_path).read_bytes()) == config_pin, "Audited configuration changed.")
    if readback_job is not None:
        with _stage_progress("readback", readback_job, output):
            _need(digest({"format": "hf", "files": files}) in readback_job.input_ids,
                  "Sampler readback job must pin the audited HF export identity.")
            readback_execution = execute("readback", readback_backend, readback_job)
            readback, readback_pin = _read(output / "readback/report.json")
            readback_evidence = require_sampler_readback(
                readback, output / "readback", selected, files, config_sha256=readback_config_pin,
                training_observation=training["observation_id"],
                execution_receipt=readback_execution,
            )
            _need(bytes_digest(readback_config.read_bytes()) == readback_config_pin,
                  "Sampler readback configuration changed during execution.")
            _require_files(selected["export"], files)
            summary.update(sampler_readback_sha256=readback_pin, sampler_readback=readback_evidence)
    else:
        _progress("[postrun] readback skipped; not requested and FP32 readback is not required")
    with _stage_progress("evaluation", evaluation_job, output):
        execute("evaluation", evaluation_backend, evaluation_job)
        candidate, candidate_pin = _read(eval_output / "candidate.json")
        request, request_pin = _read(eval_output / "request.json")
        model_identity = require_evaluation(candidate, files, request, simulation=simulation)
        runtime = require_evaluation_runtime(candidate, request, eval_output,
                                             policy=evaluation_policy, simulation=simulation)
        _require_files(selected["export"], files)
        if readback_job is not None:
            _need(_read(output / "readback/report.json")[1] == readback_pin,
                  "Sampler readback report changed during evaluation.")
            for pin in [readback["effective_config"], readback["supervisor"], readback["initial_report"],
                        readback["worker_report"], *readback["journals"]]:
                _retained(output / "readback", pin)
        _need(Path(request["model"]).resolve() == selected["export"].resolve(), "Evaluator request selected another export.")
        summary.update(status="complete", audit_sha256=audit_pin, candidate_sha256=candidate_pin,
                       request_sha256=request_pin, model_identity=model_identity,
                       protocol_id=candidate["protocol_id"], population_id=candidate["population_id"],
                       evaluation_model_args=request["model_args"],
                       runtime_model_verified=candidate.get("runtime_model_verified") is True)
        if runtime is not None:
            _need(_evaluation_inventory(eval_output) == runtime["files"],
                  "Native evaluation evidence changed before publishing the postrun result.")
            summary.update(runtime_evidence=runtime["observation"], evaluation_files=runtime["files"])
        verify_training()
        _save(output / "result.json", summary)
    return summary
