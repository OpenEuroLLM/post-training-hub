"""CPU subprocess handoffs; training/evaluation payloads remain simulated."""
from copy import deepcopy
from dataclasses import replace
import io
import json
from pathlib import Path
import sys

import pytest

from prelude_hub.errors import HubError
from test_execution_gpu_slurm import cluster as cluster_fixture
from prelude_hub.execution import JobSpec, LocalBackend
from prelude_hub.identity import bytes_digest, digest
from prelude_hub import prime_rl_postrun as postrun


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def native_files(path):
    return {p.relative_to(path).as_posix(): {"sha256": bytes_digest(p.read_bytes())[7:], "bytes": p.stat().st_size}
            for p in path.rglob("*") if p.is_file()}


@pytest.fixture
def cluster(tmp_path):
    return cluster_fixture.__wrapped__(tmp_path)


@pytest.fixture
def case(tmp_path):
    root = tmp_path / "run"
    config = tmp_path / "rl.toml"
    config.write_text(f'output_dir = "{root}"\nmax_steps = 7\n[trainer]\nmax_steps = 7\n')
    config_pin = bytes_digest(config.read_bytes())
    decision = {"config_sha256": config_pin[7:], "expected_verification_id": "fixture-observation",
                "run_directory": str(root), "max_optimizer_updates": 7}
    decision_path = tmp_path / "decision.json"
    save(decision_path, decision)
    decision_pin = bytes_digest(decision_path.read_bytes())
    report = {"binding": {"decision_sha256": decision_pin[7:], "config_sha256": config_pin[7:],
                          "observation_id": "fixture-observation"},
              "outcome": "awaiting_independent_completion_checks", "native_exit_code": 0,
              "owned_processes_stopped": True, "cleanup_error": None, "final_drain_error": None,
              "qualification": "UNQUALIFIED_DIAGNOSTIC", "release_eligible": False, "descendant_reuse": False,
              "observation": {"weight_update_consistency": "request_drain",
                              "status": "observed_sampler_to_trainer_token_flow",
                              "request_consistency": {"terminal_closure_receipt": "a" * 64,
                                                      "terminal_acknowledgement_receipt": "b" * 64}}}
    producer = tmp_path / "producer.py"
    producer.write_text('''import json, pathlib, sys
payload = json.loads(pathlib.Path(sys.argv[sys.argv.index('--payload') + 1]).read_text())
for name, value in payload['files'].items():
    path = pathlib.Path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value if isinstance(value, str) else json.dumps(value))
sys.exit(payload.get('exit_code', 0))
''')
    supervisor = tmp_path / "supervisor.json"
    payload = tmp_path / "training-payload.json"
    save(payload, {"files": {str(supervisor): report}})
    training_argv = (sys.executable, str(producer), "--payload", str(payload), "--decision", str(decision_path),
                     "--config", str(config), "--report", str(supervisor))
    receipt = LocalBackend().run(JobSpec(training_argv, tmp_path, input_ids=(decision_pin, config_pin)))
    receipt_path = tmp_path / "training-receipt.json"
    save(receipt_path, receipt)
    checkpoint, export = root / "checkpoints/step_7/trainer", root / "weights/step_7"
    checkpoint.mkdir(parents=True)
    export.mkdir(parents=True)
    (checkpoint / "checkpoint.bin").write_bytes(b"synthetic checkpoint")
    (export / "model.safetensors").write_bytes(b"synthetic weights")
    (export / "STABLE").touch()
    files = native_files(export)
    output = tmp_path / "postrun"
    tensor_records = "{\"fixture\": true}\n"
    audit = {"status": "passed", "failed_tensors": [], "config_sha256": config_pin[7:],
             "all_saved_model_tensors_have_optimizer_state": True, "classification": "UNQUALIFIED_DIAGNOSTIC",
             "release_eligible": False, "descendant_reuse_allowed": False,
             "optimizer_counters": {"expected_updates": 7, "all_optimizer_counters_equal": 7,
                                    "all_declared_optimizer_parameters_covered": True},
             "hf_export_files": files, "checkpoint_files": native_files(checkpoint),
             "tensor_records_sha256": bytes_digest(tensor_records.encode())[7:]}
    model_identity = digest({"format": "hf", "files": files})
    candidate = {"simulation": True, "process_succeeded": True, "model_identity": model_identity,
                 "model_evidence": {"identity": model_identity, "kind": "local_files", "format": "hf", "files": files},
                 "runtime_model_verified": False,
                 "benchmarks": {"fixture": {"process_succeeded": True, "infra_loss_rate": 0,
                                            "expected_problem_ids": ["item-1"],
                                            "per_problem": {"full": {"item-1": 1.0}},
                                            "item_hashes": {"item-1": "sha256:" + "d" * 64}}}}
    request = {"model": str(export), "model_args": {"dtype": "bfloat16"}, "simulation": True,
               "candidate": "fixture", "round_id": "fixture-round", "protocol_id": "fixture-protocol",
               "population_id": "sha256:" + "e" * 64,
               "jobs": [{"benchmark": "fixture", "samples": [{"item_id": "item-1",
                                                               "document_sha256": "sha256:" + "d" * 64}]}]}
    candidate.update(candidate="fixture", round_id="fixture-round", protocol_id="sha256:" + "f" * 64,
                     population_id=request["population_id"], evidence={
        "request_id": digest(request), "declared_protocol_id": request["protocol_id"],
        "declared_population_id": request["population_id"]})
    audit_payload, eval_payload = tmp_path / "audit-payload.json", tmp_path / "eval-payload.json"
    save(audit_payload, {"files": {str(output / "audit/report.json"): audit,
                                   str(output / "audit/tensor-records.jsonl"): tensor_records}})
    save(eval_payload, {"files": {str(output / "evaluation/candidate.json"): candidate,
                                  str(output / "evaluation/request.json"): request}})
    audit_job = JobSpec((sys.executable, str(producer), "--payload", str(audit_payload),
                        "--checkpoint", str(checkpoint), "--export", str(export), "--config", str(config),
                        "--output", str(output / "audit")), tmp_path)
    eval_job = JobSpec((sys.executable, str(producer), "--payload", str(eval_payload), "--model", str(export),
                       "--output", str(output / "evaluation")), tmp_path)
    options = dict(decision_path=decision_path, config_path=config, supervisor_path=supervisor,
                   training_receipt_path=receipt_path, terminal_path=None, output=output,
                   audit_job=audit_job, evaluation_job=eval_job,
                   audit_backend=LocalBackend(), evaluation_backend=LocalBackend())
    return {"options": options, "audit": audit, "candidate": candidate, "report": report, "receipt": receipt,
            "decision": decision, "config": {"output_dir": str(root), "max_steps": 7, "trainer": {"max_steps": 7}},
            "audit_payload": audit_payload, "eval_payload": eval_payload, "request": request, "checkpoint": checkpoint, "export": export,
            "pins": {"config_sha256": config_pin, "decision_sha256": decision_pin}, "producer": producer}


def training_gate(case, **changes):
    return postrun.require_training(case["decision"], case["config"], case["report"], case["receipt"],
                                    **case["pins"], simulation=True, **changes)


def test_actual_subprocess_sequence_keeps_simulation_and_runtime_uncertainty(case):
    result = postrun.run_postrun(**case["options"])
    assert result["status"] == "complete"
    assert result["simulation"] is True
    assert result["runtime_model_verified"] is False
    assert result["evaluation_model_args"] == {"dtype": "bfloat16"}
    assert result["release_eligible"] is result["descendant_reuse_allowed"] is False
    output = case["options"]["output"]
    assert json.loads((output / "audit-execution.json").read_text())["exit_code"] == 0
    assert json.loads((output / "evaluation-execution.json").read_text())["exit_code"] == 0
    assert json.loads((output / "result.json").read_text()) == result


@pytest.mark.parametrize("field,value", [("native_exit_code", None), ("native_exit_code", False),
    ("outcome", "failed"), ("owned_processes_stopped", None), ("cleanup_error", "unknown syscall"),
    ("final_drain_error", "timeout"), ("release_eligible", True)])
def test_failed_native_tail_blocks_both_subprocesses(case, field, value):
    case["report"][field] = value
    save(case["options"]["supervisor_path"], case["report"])
    with pytest.raises(HubError, match="shutdown"):
        postrun.run_postrun(**case["options"])
    assert not case["options"]["output"].exists()


@pytest.mark.parametrize("fault", ["binding", "config", "horizon", "closure", "ack", "checkpoint_root", "scope"])
def test_training_identity_and_closure_are_required(case, fault):
    if fault == "binding":
        case["report"]["binding"]["decision_sha256"] = "changed"
    elif fault == "config":
        case["config"]["output_dir"] += "-different"
    elif fault == "horizon":
        case["decision"]["max_optimizer_updates"] = 6
    elif fault in {"closure", "ack"}:
        key = "terminal_closure_receipt" if fault == "closure" else "terminal_acknowledgement_receipt"
        case["report"]["observation"]["request_consistency"].pop(key)
    elif fault == "checkpoint_root":
        case["config"]["trainer"]["ckpt"] = {"output_dir": "/different"}
    else:
        case["receipt"]["simulation"] = False
    with pytest.raises(HubError):
        training_gate(case)


@pytest.mark.parametrize("field,value", [("exit_code", None), ("exit_code", 1), ("state", "timed_out"),
                                          ("missing_outputs", ["missing"]), ("schema_version", 1)])
def test_process_failures_are_not_training_success(case, field, value):
    case["receipt"][field] = value
    with pytest.raises(HubError, match="process evidence"):
        training_gate(case)


@pytest.mark.parametrize("stage", ["audit", "evaluation"])
def test_native_nonzero_stops_handoff_with_receipt(case, stage):
    path = case["audit_payload"] if stage == "audit" else case["eval_payload"]
    payload = json.loads(path.read_text())
    payload["exit_code"] = 2
    save(path, payload)
    with pytest.raises(HubError, match="process evidence"):
        postrun.run_postrun(**case["options"])
    output = case["options"]["output"]
    assert json.loads((output / f"{stage}-execution.json").read_text())["exit_code"] == 2
    assert not (output / "result.json").exists()
    if stage == "audit":
        assert not (output / "evaluation").exists()


@pytest.mark.parametrize("fault", ["status", "config", "counter", "stream", "checkpoint", "export", "symlink"])
def test_invalid_audit_blocks_evaluation(case, fault):
    path = case["audit_payload"]
    payload = json.loads(path.read_text())
    audit = payload["files"][str(case["options"]["output"] / "audit/report.json")]
    if fault == "status":
        audit["status"] = "failed"
    elif fault == "config":
        audit["config_sha256"] = "different"
    elif fault == "counter":
        audit["optimizer_counters"]["all_optimizer_counters_equal"] = 6
    elif fault == "stream":
        audit["tensor_records_sha256"] = "c" * 64
    elif fault in {"checkpoint", "export"}:
        (case[fault] / "extra").write_text("changed")
    else:
        (case["export"] / "link").symlink_to(case["export"] / "STABLE")
    save(path, payload)
    with pytest.raises(HubError):
        postrun.run_postrun(**case["options"])
    assert not (case["options"]["output"] / "evaluation").exists()


@pytest.mark.parametrize("fault", ["model", "failure", "missing", "identity", "scope"])
def test_evaluation_binds_exact_audited_files(case, fault):
    candidate = deepcopy(case["candidate"])
    if fault == "model":
        candidate["model_evidence"]["files"]["STABLE"]["bytes"] = 1
    elif fault == "failure":
        candidate["process_succeeded"] = False
    elif fault == "missing":
        candidate["benchmarks"]["fixture"]["infra_loss_rate"] = 0.1
    elif fault == "identity":
        candidate["model_identity"] = "sha256:" + "c" * 64
    else:
        candidate["simulation"] = False
    with pytest.raises(HubError):
        postrun.require_evaluation(candidate, case["audit"]["hf_export_files"], case["request"], simulation=True)


@pytest.mark.parametrize("argv", [[], ["--model"], ["--model", "--output"], ["--model", "x", "--model", "y"]])
def test_missing_or_duplicate_native_selector_is_rejected(argv, tmp_path):
    with pytest.raises(HubError):
        postrun._argument(argv, "--model", tmp_path)


def test_nested_empty_markers_and_missing_artifact(case, tmp_path):
    nested = case["export"] / "nested"
    nested.mkdir()
    (nested / "marker").touch()
    postrun._require_files(case["export"], native_files(case["export"]))
    with pytest.raises(HubError, match="retained directory"):
        postrun._require_files(tmp_path / "missing", {})


@pytest.mark.parametrize("readback", [False, True])
def test_actual_fake_slurm_steps_reuse_terminal_observation(request, cluster, monkeypatch, readback):
    from types import SimpleNamespace
    from test_execution_gpu_slurm import facts

    case = request.getfixturevalue("readback_case" if readback else "case")
    (cluster.site.work_root / "scontrol.out").write_text(facts(Restarts="0"))
    control = cluster._control

    def observe(argv):
        if argv[0] == "sacct":
            return SimpleNamespace(returncode=0, stderr="", stdout="42.3|COMPLETED|0:0|2026-12-19T12:00:00|nodeA|1|1\n")
        if argv == ["scontrol", "show", "hostnames", "nodeA"]:
            return SimpleNamespace(returncode=0, stderr="", stdout="nodeA\n")
        if argv == ["scontrol", "show", "config"]:
            return SimpleNamespace(returncode=0, stderr="", stdout="ProctrackType = proctrack/cgroup\n")
        return control(argv)

    monkeypatch.setattr(cluster, "_control", observe)
    case["options"].update(audit_backend=cluster, evaluation_backend=cluster)
    if readback:
        case["options"]["readback_backend"] = cluster
        payload = json.loads(case["readback_payload"].read_text())
        payload["host"] = "nodeA"
        save(case["readback_payload"], payload)
    result = postrun.run_postrun(**case["options"])
    assert result["simulation"] is True
    output = case["options"]["output"]
    receipt = json.loads((output / "audit-execution.json").read_text())
    terminal = json.loads((output / "audit-terminal.json").read_text())
    for key, value in [("job_id", "43"), ("step_id", "4"), ("restart_count", 1), ("node_names", ["other"]),
                       ("state", "FAILED")]:
        with pytest.raises(HubError):
            postrun.require_execution(receipt, simulation=True, terminal={**terminal, key: value})
    assert (output / "evaluation-terminal.json").is_file()


@pytest.mark.parametrize("fault", ["training_command", "postrun_command", "scope", "missing_scope", "request"])
def test_command_and_scope_bindings_fail_explicitly(case, fault):
    from dataclasses import replace

    if fault == "training_command":
        case["receipt"]["argv"][-1] += "-other"
        save(case["options"]["training_receipt_path"], case["receipt"])
    elif fault == "postrun_command":
        job = case["options"]["evaluation_job"]
        case["options"]["evaluation_job"] = replace(job, argv=(*job.argv[:-1], "/wrong-output"))
    elif fault == "scope":
        case["options"]["audit_job"] = replace(case["options"]["audit_job"], simulation=False)
    elif fault == "missing_scope":
        case["receipt"].pop("simulation")
        save(case["options"]["training_receipt_path"], case["receipt"])
    else:
        payload = json.loads(case["eval_payload"].read_text())
        payload["files"][str(case["options"]["output"] / "evaluation/request.json")]["model"] = "/different"
        save(case["eval_payload"], payload)
    with pytest.raises(HubError):
        postrun.run_postrun(**case["options"])
    assert not (case["options"]["output"] / "result.json").exists()


@pytest.mark.parametrize("fault", ["benchmark", "zero_items", "missing_item", "doc_hash", "protocol", "request"])
def test_native_request_completeness_cannot_be_erased(case, fault):
    candidate, request = deepcopy(case["candidate"]), deepcopy(case["request"])
    if fault == "benchmark":
        candidate["benchmarks"] = {}
    elif fault == "zero_items":
        request["jobs"][0]["samples"] = []
        candidate["evidence"]["request_id"] = digest(request)
        candidate["benchmarks"]["fixture"].update(expected_problem_ids=[], per_problem={"full": {}}, item_hashes={})
    elif fault == "missing_item":
        candidate["benchmarks"]["fixture"]["per_problem"]["full"] = {}
    elif fault == "doc_hash":
        candidate["benchmarks"]["fixture"]["item_hashes"]["item-1"] = "sha256:" + "f" * 64
    elif fault == "protocol":
        candidate["evidence"]["declared_protocol_id"] = "different"
    else:
        candidate["evidence"]["request_id"] = "sha256:" + "f" * 64
    with pytest.raises(HubError):
        postrun.require_evaluation(candidate, case["audit"]["hf_export_files"], request, simulation=True)


@pytest.mark.parametrize("field", ["candidate", "round_id", "protocol_id", "population_id"])
def test_omitted_matching_identity_fields_are_not_proof(case, field):
    candidate, request = deepcopy(case["candidate"]), deepcopy(case["request"])
    candidate.pop(field)
    request.pop(field)
    candidate["evidence"]["request_id"] = digest(request)
    if field in {"protocol_id", "population_id"}:
        candidate["evidence"].pop("declared_" + field)
    with pytest.raises(HubError):
        postrun.require_evaluation(candidate, case["audit"]["hf_export_files"], request, simulation=True)


@pytest.mark.parametrize("value", [None, True, "1.0", float("nan"), float("inf")])
def test_incomplete_native_item_metrics_rejected(case, value):
    candidate = deepcopy(case["candidate"])
    candidate["benchmarks"]["fixture"]["per_problem"]["full"]["item-1"] = value
    with pytest.raises(HubError):
        postrun.require_evaluation(candidate, case["audit"]["hf_export_files"], case["request"], simulation=True)


@pytest.mark.parametrize("field", ["cwd", "input_ids", "resources"])
def test_stage_receipt_must_preserve_authored_job_inputs(case, field):
    from dataclasses import replace

    class ChangedReceipt(LocalBackend):
        def run(self, job):
            receipt = super().run(job)
            if field == "cwd":
                receipt[field] = "/another-directory"
            elif field == "input_ids":
                receipt[field] = ["sha256:" + "0" * 64]
            else:
                receipt[field]["cpus"] += 1
                from prelude_hub.execution_evidence import observed_allocation
                receipt["allocation"] = observed_allocation(receipt)
            return receipt

    case["options"]["audit_job"] = replace(case["options"]["audit_job"], resources={"cpus": 1})
    case["options"]["audit_backend"] = ChangedReceipt()
    with pytest.raises(HubError):
        postrun.run_postrun(**case["options"])
    assert not (case["options"]["output"] / "evaluation").exists()


def set_compute_dtype(case, dtype):
    config = case["options"]["config_path"]
    config.write_text(config.read_text() + f'\n[trainer.model]\ncompute_dtype = "{dtype}"\n')
    config_pin = bytes_digest(config.read_bytes())
    case["decision"]["config_sha256"] = config_pin[7:]
    save(case["options"]["decision_path"], case["decision"])
    decision_pin = bytes_digest(case["options"]["decision_path"].read_bytes())
    case["report"]["binding"].update(config_sha256=config_pin[7:], decision_sha256=decision_pin[7:])
    save(case["options"]["supervisor_path"], case["report"])
    case["receipt"]["input_ids"] = [decision_pin, config_pin]
    save(case["options"]["training_receipt_path"], case["receipt"])
    payload = json.loads(case["audit_payload"].read_text())
    payload["files"][str(case["options"]["output"] / "audit/report.json")]["config_sha256"] = config_pin[7:]
    save(case["audit_payload"], payload)


@pytest.fixture
def readback_case(case, tmp_path):
    set_compute_dtype(case, "float32")
    inference = tmp_path / "inference.toml"
    inference.write_text("# synthetic native FP32 inference configuration\n")
    spec = {"output": str(case["options"]["output"] / "readback"), "export": str(case["export"]),
            "config": str(inference), "training_observation": case["decision"]["expected_verification_id"]}
    spec_path = tmp_path / "readback-payload.json"
    save(spec_path, spec)
    producer = tmp_path / "readback-producer.py"
    producer.write_text(f"import json,sys\nsys.path.insert(0, {str(Path(__file__).parent)!r})\n"
                        "from readback_fixture import materialize\n"
                        "materialize(json.load(open(sys.argv[1])))\n")
    readback_job = JobSpec((sys.executable, str(producer), str(spec_path), "--config", str(inference),
                           "--export", str(case["export"]), "--step", "7", "--output", spec["output"]), tmp_path,
                          input_ids=(bytes_digest(inference.read_bytes()), case["candidate"]["model_identity"]))
    case["options"].update(readback_job=readback_job, readback_backend=LocalBackend())
    case.update(readback_payload=spec_path, inference=inference)
    return case


def test_fp32_real_subprocess_stage_precedes_evaluation_and_keeps_scope(readback_case):
    result = postrun.run_postrun(**readback_case["options"])
    assert result["sampler_readback"]["generation"] == 1
    assert result["sampler_readback"]["step"] == 7
    assert result["sampler_readback"]["scope"] == "post_update_fp32"
    assert result["runtime_model_verified"] is False
    assert result["release_eligible"] is result["descendant_reuse_allowed"] is False
    out = readback_case["options"]["output"]
    assert (out / "readback-execution.json").is_file()
    assert (out / "evaluation-execution.json").stat().st_mtime_ns >= (out / "readback-execution.json").stat().st_mtime_ns


@pytest.mark.parametrize("fault", ["resident_bytes", "generation", "physical_load", "scope", "dtype", "omitted_tensor",
    "tensor_stream", "after_state", "worker_pid", "cache_reset", "physical_observation", "old_process_time", "journal_chain",
    "missing_ack", "cleanup", "native_command", "step", "changed_pin", "source", "reused_lifetime", "effective_config",
    "observation_uuid", "duplicate_journal", "reload_request", "outside_evidence", "missing_worker_report", "malformed_report"])
def test_readback_faults_retain_attempt_and_block_evaluation(readback_case, fault):
    path = readback_case["readback_payload"]
    payload = json.loads(path.read_text())
    payload["fault"] = fault
    save(path, payload)
    with pytest.raises(HubError):
        postrun.run_postrun(**readback_case["options"])
    output = readback_case["options"]["output"]
    assert (output / "readback-execution.json").is_file()
    assert not (output / "evaluation").exists()
    assert not (output / "result.json").exists()


@pytest.mark.parametrize("fault", ["missing_job", "missing_backend", "step", "config_pin", "export_pin"])
def test_fp32_cannot_skip_or_redirect_readback(readback_case, fault):
    from dataclasses import replace

    options = readback_case["options"]
    if fault == "missing_job":
        options.pop("readback_job")
        options.pop("readback_backend")
    elif fault == "missing_backend":
        options.pop("readback_backend")
    elif fault == "step":
        argv = list(options["readback_job"].argv)
        argv[argv.index("--step") + 1] = "6"
        options["readback_job"] = replace(options["readback_job"], argv=tuple(argv))
    else:
        ids = options["readback_job"].input_ids
        options["readback_job"] = replace(options["readback_job"], input_ids=(ids[1 if fault == "config_pin" else 0],))
    with pytest.raises(HubError):
        postrun.run_postrun(**options)
    assert not (options["output"] / "evaluation").exists()


@pytest.mark.parametrize("target", ["report", "journal"])
def test_evaluation_cannot_rewrite_accepted_readback(readback_case, target):
    payload = json.loads(readback_case["eval_payload"].read_text())
    name = "report.json" if target == "report" else "observations.jsonl"
    payload["files"][str(readback_case["options"]["output"] / "readback" / name)] = "{}"
    save(readback_case["eval_payload"], payload)
    with pytest.raises(HubError, match="changed"):
        postrun.run_postrun(**readback_case["options"])
    assert not (readback_case["options"]["output"] / "result.json").exists()


def test_readback_retention_rejects_lexical_parent_traversal(tmp_path):
    root = tmp_path / "readback"
    root.mkdir()
    outside = tmp_path / "outside.json"
    outside.write_text("{}")
    pin = {"path": str(root / ".." / outside.name), "sha256": bytes_digest(outside.read_bytes())[7:]}
    with pytest.raises(HubError, match="inside"):
        postrun._retained(root, pin)


def test_fp32_progress_reports_checked_stages_without_changing_stdout(readback_case, capsys, monkeypatch):
    ticks = iter([10, 11.5, 20, 22, 30, 33])
    monkeypatch.setattr(postrun, "monotonic", lambda: next(ticks))
    result = postrun.run_postrun(**readback_case["options"])
    captured = capsys.readouterr()
    assert captured.out == ""
    lines = captured.err.splitlines()
    output = readback_case["options"]["output"]
    assert str(readback_case["checkpoint"]) in lines[0]
    assert str(readback_case["export"]) in lines[0]
    assert f"output={output}; simulation=True" in lines[0]
    for index, (name, elapsed) in enumerate([("audit", "1.5"), ("readback", "2.0"), ("evaluation", "3.0")]):
        assert lines[1 + index * 2] == f"[postrun] {name} checking retained inputs; receipt={output / (name + '-execution.json')}"
        assert lines[2 + index * 2] == (f"[postrun] {name} evidence checks passed after {elapsed}s; "
                                         f"receipt={output / (name + '-execution.json')}")
    assert len(lines) == 7
    assert "--payload" not in captured.err and "item-1" not in captured.err
    # A caller can still emit the returned JSON on stdout without progress contaminating it.
    print(json.dumps(result))
    assert json.loads(capsys.readouterr().out) == result
    assert result["release_eligible"] is result["descendant_reuse_allowed"] is False
    assert result["runtime_model_verified"] is False


def test_bf16_progress_marks_unrequested_readback_skipped(case, capsys):
    set_compute_dtype(case, "bfloat16")
    postrun.run_postrun(**case["options"])
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "readback skipped; not requested and FP32 readback is not required" in captured.err
    assert "readback checking retained inputs" not in captured.err
    assert "readback evidence checks passed" not in captured.err
    assert not (case["options"]["output"] / "readback-execution.json").exists()


@pytest.mark.parametrize("stage", ["audit", "readback", "evaluation"])
def test_zero_exit_invalid_evidence_reports_failure_and_retains_attempt(readback_case, capsys, stage):
    options = readback_case["options"]
    if stage == "readback":
        path = readback_case["readback_payload"]
        payload = json.loads(path.read_text())
        payload["fault"] = "resident_bytes"
    else:
        path = readback_case["audit_payload" if stage == "audit" else "eval_payload"]
        payload = json.loads(path.read_text())
        name = "report.json" if stage == "audit" else "candidate.json"
        value = payload["files"][str(options["output"] / stage / name)]
        value["status" if stage == "audit" else "process_succeeded"] = "failed" if stage == "audit" else False
    save(path, payload)
    with pytest.raises(HubError):
        postrun.run_postrun(**options)
    captured = capsys.readouterr()
    assert captured.out == ""
    assert f"{stage} checking retained inputs" in captured.err and f"{stage} failed after " in captured.err
    assert f"{stage} evidence checks passed" not in captured.err
    assert "(HubError)" in captured.err
    output = options["output"]
    assert json.loads((output / f"{stage}-execution.json").read_text())["exit_code"] == 0
    assert (output / "handoff.json").exists() and not (output / "result.json").exists()
    if stage != "evaluation":
        assert "evaluation checking retained inputs" not in captured.err
        assert not (output / "evaluation-execution.json").exists()


@pytest.mark.parametrize("failure", [RuntimeError("private payload should stay out of progress"), KeyboardInterrupt()])
def test_backend_exception_is_reraised_unchanged_with_stage_and_log_location(case, capsys, failure):
    output = case["options"]["output"]
    logs = output / "audit-logs"
    case["options"]["audit_job"] = replace(case["options"]["audit_job"], log_directory=logs)

    class FailingBackend:
        def run(self, job):
            assert job.log_directory == logs
            raise failure

    case["options"]["audit_backend"] = FailingBackend()
    with pytest.raises(type(failure)) as error:
        postrun.run_postrun(**case["options"])
    assert error.value is failure
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err.count(f"logs={logs}") == 2
    assert "audit failed after " in captured.err
    assert f"({type(failure).__name__})" in captured.err
    assert "private payload" not in captured.err
    assert "audit evidence checks passed" not in captured.err
    assert "evaluation checking retained inputs" not in captured.err
    assert (output / "handoff.json").exists()
    assert not (output / "audit-execution.json").exists()
    assert not (output / "result.json").exists()


@pytest.mark.parametrize("fault", ["none", "closed", "write", "flush"])
def test_unavailable_stderr_cannot_abort_postrun_or_leak_to_stdout(case, capsys, monkeypatch, fault):
    class BrokenStream(io.StringIO):
        def write(self, value):
            if fault == "write":
                raise BrokenPipeError("write disconnected")
            return super().write(value)

        def flush(self):
            if fault == "flush":
                raise OSError("flush disconnected")
            return super().flush()

    stream = None if fault == "none" else BrokenStream()
    if fault == "closed":
        stream.close()
    with monkeypatch.context() as patch:
        patch.setattr(sys, "stderr", stream)
        result = postrun.run_postrun(**case["options"])
    assert capsys.readouterr().out == ""
    output = case["options"]["output"]
    assert json.loads((output / "result.json").read_text()) == result
    assert result["status"] == "complete"
    assert (output / "audit-execution.json").is_file()
    assert (output / "evaluation-execution.json").is_file()


@pytest.mark.parametrize("operation", ["write", "flush"])
@pytest.mark.parametrize("failure", [RuntimeError("original backend failure"), KeyboardInterrupt()])
def test_failure_progress_io_cannot_replace_backend_exception(case, capsys, monkeypatch, operation, failure):
    class BrokenFailureStream(io.StringIO):
        def write(self, value):
            self.reporting_failure = "failed after" in value
            if operation == "write" and self.reporting_failure:
                raise BrokenPipeError("failure progress disconnected")
            return super().write(value)

        def flush(self):
            if operation == "flush" and self.reporting_failure:
                raise BrokenPipeError("failure progress disconnected")
            return super().flush()

    class FailingBackend:
        def run(self, job):
            raise failure

    case["options"]["audit_backend"] = FailingBackend()
    with monkeypatch.context() as patch:
        patch.setattr(sys, "stderr", BrokenFailureStream())
        with pytest.raises(type(failure)) as caught:
            postrun.run_postrun(**case["options"])
    assert caught.value is failure
    assert capsys.readouterr().out == ""
    output = case["options"]["output"]
    assert (output / "handoff.json").is_file()
    assert not (output / "audit-execution.json").exists()
    assert not (output / "evaluation-execution.json").exists()
    assert not (output / "result.json").exists()


@pytest.mark.parametrize("operation", ["write", "flush"])
def test_final_progress_io_cannot_invalidate_completed_result(readback_case, capsys, monkeypatch, operation):
    class BrokenSuccessStream(io.StringIO):
        def write(self, value):
            self.reporting_success = "evaluation evidence checks passed" in value
            if operation == "write" and self.reporting_success:
                raise BrokenPipeError("final progress disconnected")
            return super().write(value)

        def flush(self):
            if operation == "flush" and self.reporting_success:
                raise ValueError("final progress stream closed")
            return super().flush()

    with monkeypatch.context() as patch:
        patch.setattr(sys, "stderr", BrokenSuccessStream())
        result = postrun.run_postrun(**readback_case["options"])
    assert capsys.readouterr().out == ""
    output = readback_case["options"]["output"]
    assert json.loads((output / "result.json").read_text()) == result
    assert result["status"] == "complete"
    assert result["release_eligible"] is result["descendant_reuse_allowed"] is False
    assert result["runtime_model_verified"] is False


def test_missing_stderr_does_not_suppress_validation_failure(case, capsys, monkeypatch):
    payload = json.loads(case["audit_payload"].read_text())
    output = case["options"]["output"]
    payload["files"][str(output / "audit/report.json")]["status"] = "failed"
    save(case["audit_payload"], payload)
    with monkeypatch.context() as patch:
        patch.setattr(sys, "stderr", None)
        with pytest.raises(HubError, match="artifact audit failed"):
            postrun.run_postrun(**case["options"])
    assert capsys.readouterr().out == ""
    assert json.loads((output / "audit-execution.json").read_text())["exit_code"] == 0
    assert not (output / "evaluation-execution.json").exists()
    assert not (output / "result.json").exists()


def test_unexpected_progress_error_is_not_swallowed(case, monkeypatch):
    failure = RuntimeError("unexpected output implementation error")

    class UnexpectedStream(io.StringIO):
        def write(self, value):
            raise failure

    with monkeypatch.context() as patch:
        patch.setattr(sys, "stderr", UnexpectedStream())
        with pytest.raises(RuntimeError) as caught:
            postrun.run_postrun(**case["options"])
    assert caught.value is failure
    assert not (case["options"]["output"] / "audit-execution.json").exists()
