"""Join successful native RL shutdown, checkpoint audit and retention evaluation.

Native repositories own the producers. This adapter consumes their existing
reports and the existing execution port; it does not qualify numerical parity.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import re
import tomllib

from .errors import HubError
from .execution import ExecutionBackend, JobSpec
from .execution_evidence import validate_allocation, validate_terminal_step
from .identity import bytes_digest, digest
from .pinned_files import file_entry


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


def _argument(argv, name, cwd):
    _need(isinstance(argv, (list, tuple)) and argv.count(name) == 1,
          f"Native command must name exactly one {name}.")
    index = argv.index(name) + 1
    _need(index < len(argv) and not argv[index].startswith("--"), f"Missing native {name} argument.")
    return (Path(cwd) / argv[index]).resolve()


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


def _require_files(root, expected):
    root = Path(root)
    _need(root.is_dir() and not root.is_symlink(), "Audited artifact must be a retained directory.")
    actual = {}
    for path in root.rglob("*"):
        _need(not path.is_symlink(), "Audited inputs must not contain symlinks.")
        if path.is_dir():
            continue
        entry = file_entry(path)
        actual[path.relative_to(root).as_posix()] = {**entry, "sha256": entry["sha256"].removeprefix("sha256:")}
    _need(bool(actual) and actual == expected, "Selected checkpoint or export changed after native audit.")


def run_postrun(*, decision_path, config_path, supervisor_path, training_receipt_path,
                terminal_path, output, audit_job: JobSpec, evaluation_job: JobSpec,
                audit_backend: ExecutionBackend, evaluation_backend: ExecutionBackend):
    """Run owner CLIs in order, retaining independent receipts and diagnostic scope.

    Jobs use the native audit and retention entrypoints. Container, resource and
    allocation choices stay in their existing execution backends and JobSpecs.
    """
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
    output = Path(output).resolve()
    audit_output, eval_output = output / "audit", output / "evaluation"
    for job, paths in ((audit_job, {"--checkpoint": selected["checkpoint"], "--export": selected["export"],
                                   "--config": config_path, "--output": audit_output}),
                       (evaluation_job, {"--model": selected["export"], "--output": eval_output})):
        job.validate()
        _need(job.simulation is simulation, "Postrun jobs cannot change simulation scope.")
        for option, path in paths.items():
            _need(_argument(job.argv, option, job.cwd) == Path(path).resolve(),
                  f"Postrun {option} differs from the selected native attempt.")
    output.mkdir(parents=True, exist_ok=False)
    summary = {"classification": "UNQUALIFIED_DIAGNOSTIC", "release_eligible": False,
               "descendant_reuse_allowed": False, "simulation": simulation,
               "training_supervisor_sha256": report_pin, "training_receipt_sha256": receipt_pin,
               "config_sha256": config_pin, "decision_sha256": decision_pin,
               "checkpoint": str(selected["checkpoint"]), "export": str(selected["export"]),
               "optimizer_updates": selected["updates"], "status": "started"}
    _save(output / "handoff.json", summary)

    def execute(name, backend, job):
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

    execute("audit", audit_backend, audit_job)
    audit, audit_pin = _read(audit_output / "report.json")
    files = require_audit(audit, config_sha256=config_pin, updates=selected["updates"])
    _need(file_entry(audit_output / "tensor-records.jsonl")["sha256"]
          == "sha256:" + audit["tensor_records_sha256"], "Native tensor record stream changed.")
    _require_files(selected["checkpoint"], audit["checkpoint_files"])
    _require_files(selected["export"], files)
    _need(bytes_digest(Path(config_path).read_bytes()) == config_pin, "Audited configuration changed.")
    execute("evaluation", evaluation_backend, evaluation_job)
    candidate, candidate_pin = _read(eval_output / "candidate.json")
    request, request_pin = _read(eval_output / "request.json")
    model_identity = require_evaluation(candidate, files, request, simulation=simulation)
    _require_files(selected["export"], files)
    _need(Path(request["model"]).resolve() == selected["export"].resolve(), "Evaluator request selected another export.")
    summary.update(status="complete", audit_sha256=audit_pin, candidate_sha256=candidate_pin,
                   request_sha256=request_pin, model_identity=model_identity,
                   protocol_id=candidate["protocol_id"], population_id=candidate["population_id"],
                   evaluation_model_args=request["model_args"],
                   runtime_model_verified=candidate.get("runtime_model_verified"))
    _save(output / "result.json", summary)
    return summary
