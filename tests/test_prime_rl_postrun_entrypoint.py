"""Actual CPU owner processes for the public native postrun assembly boundary."""

from copy import deepcopy
from pathlib import Path
import json
import os
import sys
from types import SimpleNamespace

import pytest

from prelude_hub.errors import HubError
from prelude_hub.identity import bytes_digest
from prelude_hub.pinned_files import file_entry
from prelude_hub import prime_rl_postrun_entrypoint as entry
from test_prime_rl_postrun import case as service_case, set_compute_dtype, save
from test_execution_gpu_slurm import cluster as slurm_cluster, facts


@pytest.fixture
def assembled(tmp_path):
    case = service_case.__wrapped__(tmp_path)
    set_compute_dtype(case, "float32")
    attempt = tmp_path / "attempts" / "ordinary-fixture"
    config = attempt / "configs/rl.toml"
    config.parent.mkdir(parents=True)
    config.write_bytes(case["options"]["config_path"].read_bytes())
    inference = config.with_name("final-readback.toml")
    inference.write_text("# synthetic inference configuration\n")
    native = tmp_path / "native"
    native.mkdir()
    case["decision"]["native_source_root"] = str(native)
    decision = attempt / "ordinary-bound/decision.AUTHORIZED.json"
    save(decision, case["decision"])
    report = deepcopy(case["report"])
    report["binding"]["decision_sha256"] = bytes_digest(decision.read_bytes())[7:]
    supervisor = attempt / "ordinary-supervisor.json"
    save(supervisor, report)
    receipt = deepcopy(case["receipt"])
    receipt["argv"] = [
        "synthetic-native-controller",
        "--decision",
        str(decision),
        "--config",
        str(config),
        "--report",
        str(supervisor),
    ]
    receipt["input_ids"] = [bytes_digest(decision.read_bytes()), bytes_digest(config.read_bytes())]
    receipt_path = tmp_path / "execution" / attempt.name / "receipt.json"
    save(receipt_path, receipt)
    for role, target in (
        ("audit", native / "scripts/parity_diagnostics/checkpoint_audit/audit_tensors.py"),
        ("evaluation", native / "oellm/posttrain_retention.py"),
    ):
        original = case["audit_payload"] if role == "audit" else case["eval_payload"]
        payload = native / (role + "-payload.json")
        payload.write_bytes(original.read_bytes())
        target.parent.mkdir(parents=True, exist_ok=True)
        if role == "evaluation":
            (target.parent / "__init__.py").write_text("")
        target.write_text(f"""import json,pathlib,sys
payload=json.loads(pathlib.Path({str(payload)!r}).read_text())
root=pathlib.Path(sys.argv[sys.argv.index('--output')+1])
for name,value in payload['files'].items():
    target=root/pathlib.Path(name).name
    target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(value if isinstance(value,str) else json.dumps(value))
sys.exit(payload.get('exit_code',0))
""")
    (native / "readback_fixture.py").write_bytes(
        Path(__file__).with_name("readback_fixture.py").read_bytes()
    )
    readback = native / "scripts/parity_diagnostics/sampler_readback.py"
    readback.write_text(f"""import os,sys
from readback_fixture import materialize
args=sys.argv
spec={{'output':args[args.index('--output')+1], 'config':args[args.index('--config')+1],
'export':args[args.index('--export')+1], 'training_observation':{case["decision"]["expected_verification_id"]!r}}}
if 'SLURMD_NODENAME' in os.environ: spec['host']=os.environ['SLURMD_NODENAME']
materialize(spec)
""")
    source = tmp_path / "retained-eval-source"
    source.mkdir()
    (source / "manifest.json").write_text('{"simulation":true}')
    options = tmp_path / "evaluation-options.json"
    save(
        options,
        [
            "--source",
            str(source),
            "--candidate",
            "fixture",
            "--round-id",
            "fixture-round",
            "--subset-items",
            "1",
            "--seed",
            "464",
        ],
    )
    profile = {
        "schema_version": 1,
        "site": {
            "schema_version": 1,
            "name": "postrun-fixture",
            "scheduler": "local",
            "work_root": str(tmp_path),
            "storage_root": str(tmp_path),
            "environment": {"PYTHONPATH": str(native)},
        },
        "controller_environment": {},
        "pinned_files": {
            str(Path(sys.executable).resolve()): file_entry(Path(sys.executable).resolve())
        },
        "source_roots": {str(native): entry._inventory(native, links=True)},
        "stages": {},
    }
    for role in entry._ROLES:
        spec = {
            "argv_prefix": [sys.executable, "-B"],
            "resources": {"cpus": 1, "gpus": 0, "memory_mb": 128},
            "timeout_seconds": 30,
        }
        if role != "audit":
            spec["native_timeout_seconds"] = 20
        profile["stages"][role] = spec
    bindings = tmp_path / "operational.json"
    save(bindings, profile)
    return {
        "attempt": attempt,
        "bindings": bindings,
        "evaluation_options": options,
        "output": tmp_path / "result",
        "profile": profile,
        "native": native,
        "case": case,
        "source": source,
        "receipt": receipt_path,
        "config": config,
        "decision": decision,
        "supervisor": supervisor,
        "inference": inference,
    }


def run(case, **changes):
    args = {key: case[key] for key in ("bindings", "evaluation_options", "output")}
    args.update(changes)
    return entry.run_native_postrun(case["attempt"], **args)


def repin(case):
    case["profile"]["source_roots"][str(case["native"])] = entry._inventory(
        case["native"], links=True
    )
    save(case["bindings"], case["profile"])


def test_actual_native_suffixes_complete_fp32_with_scope_and_hashes(assembled):
    result = run(assembled)
    assert result["kind"] == "native_prime_postrun" and result["status"] == "complete"
    assert result["simulation"] is True and result["release_eligible"] is False
    assert result["runtime_model_verified"] is False
    assert Path(result["result_path"]).is_file()
    jobs = json.loads((assembled["output"] / "jobs.json").read_text())
    assert jobs["readback"]["argv"][-4:] == [
        "--output",
        str(assembled["output"] / "postrun/readback"),
        "--timeout-seconds",
        "20",
    ]
    assert "--simulation" in jobs["evaluation"]["argv"]
    assert jobs["audit"]["simulation"] is True
    assert (assembled["output"] / "execution/audit/receipt.json").is_file()
    assert (
        json.loads((assembled["output"] / "inputs.json").read_text())["export_inventory"]["STABLE"][
            "bytes"
        ]
        == 0
    )


@pytest.mark.parametrize("position", [0, 4, 10])
def test_resident_policy_is_optional_and_preserves_authored_options(assembled, position):
    path = assembled["evaluation_options"]
    options = json.loads(path.read_text())
    assert entry._options(path)[0] == options
    options[1] = assembled["source"].name
    options[position:position] = ["--runtime-verification", "hf-resident-v1"]
    save(path, options)
    normalized, pin, source, original = entry._options(path)
    assert original == options
    assert source == assembled["source"]
    assert pin == file_entry(path)
    expected = list(options)
    expected[expected.index("--source") + 1] = str(source)
    assert normalized == expected


@pytest.mark.parametrize("requested", [False, True])
def test_cli_forwards_policy_to_native_fixture_without_claiming_acceptance(
    assembled, monkeypatch, capsys, requested
):
    """Exercise CLI and subprocess transport; service acceptance has its own tests."""
    from prelude_hub import entrypoint

    options_path = assembled["evaluation_options"]
    options = json.loads(options_path.read_text())
    if requested:
        options += ["--runtime-verification", "hf-resident-v1"]
    save(options_path, options)
    script = assembled["native"] / "oellm/posttrain_retention.py"
    script.write_text(
        script.read_text().replace(
            "sys.exit(payload.get('exit_code',0))",
            "(root/'fixture-argv.json').write_text(json.dumps(sys.argv))\n"
            "sys.exit(payload.get('exit_code',0))",
        )
    )
    repin(assembled)
    captured_jobs = []

    def capture_service_boundary(**kwargs):
        job = kwargs["evaluation_job"]
        captured_jobs.append(job)
        receipt = kwargs["evaluation_backend"].run(job)
        assert receipt["exit_code"] == 0
        result = {
            "status": "fixture_transport_only",
            "simulation": True,
            "runtime_model_verified": False,
            "release_eligible": False,
        }
        save(kwargs["output"] / "result.json", result)
        return result

    monkeypatch.setattr(entry.service, "run_postrun", capture_service_boundary)
    assert entrypoint.main(
        [
            "--json", "prime-rl", "postrun", str(assembled["attempt"]),
            "--bindings", str(assembled["bindings"]),
            "--evaluation-options", str(options_path),
            "--output", str(assembled["output"]),
        ]
    ) == 0
    document = json.loads(capsys.readouterr().out)
    assert document["result"]["status"] == "fixture_transport_only"
    assert document["result"]["runtime_model_verified"] is False
    retained = json.loads((assembled["output"] / "inputs.json").read_text())
    assert retained["evaluation_options"] == options
    jobs = json.loads((assembled["output"] / "jobs.json").read_text())
    argv = jobs["evaluation"]["argv"]
    assert argv == list(captured_jobs[0].argv)
    received = json.loads(
        (assembled["output"] / "postrun/evaluation/fixture-argv.json").read_text()
    )
    assert received[1:] == argv[argv.index("evaluate"):]
    assert argv.count("--runtime-verification") == int(requested)
    if requested:
        assert argv[argv.index("--runtime-verification") + 1] == "hf-resident-v1"


@pytest.mark.parametrize(
    "extra",
    [
        ["--runtime-verification"],
        ["--runtime-verification", "unknown-policy"],
        ["--runtime-verification", "none"],
        ["--runtime-verification", ""],
        ["--runtime-verification", True],
        ["--runtime-verification", "hf-resident-v1\n"],
        ["--runtime-verification", "hf-resident-v1\x00"],
        ["--runtime-verification", "--candidate"],
        ["--runtime-verification=hf-resident-v1", "ignored"],
        ["--unknown-verification", "hf-resident-v1"],
        ["--runtime-verification", "hf-resident-v1"] * 2,
        ["--seed", "465", "--runtime-verification", "hf-resident-v1"],
    ],
)
def test_invalid_resident_options_fail_before_output_or_allocation(
    assembled, monkeypatch, extra
):
    path = assembled["evaluation_options"]
    save(path, json.loads(path.read_text()) + extra)
    profile = assembled["profile"]
    profile["site"].update(scheduler="slurm", partition="gpu", account="project")
    save(assembled["bindings"], profile)

    def allocation_must_not_be_opened(*args, **kwargs):
        pytest.fail("Invalid scientific options must fail before allocation access")

    monkeypatch.setattr(entry, "SlurmAllocationBackend", allocation_must_not_be_opened)
    with pytest.raises(HubError):
        run(assembled, allocation="42")
    assert not assembled["output"].exists()


def test_optional_verification_does_not_replace_a_required_option(assembled):
    path = assembled["evaluation_options"]
    options = json.loads(path.read_text())
    options[-2:] = ["--runtime-verification", "hf-resident-v1"]
    save(path, options)
    with pytest.raises(HubError, match="exactly once"):
        run(assembled)
    assert not assembled["output"].exists()


@pytest.mark.parametrize("role", ["audit", "readback", "evaluation", "training"])
@pytest.mark.parametrize("joined", [False, True])
def test_runtime_prefix_cannot_inject_resident_policy(assembled, role, joined):
    stages = assembled["profile"]["stages"]
    if role == "training":
        stages[role] = deepcopy(stages["evaluation"])
    stages[role]["argv_prefix"] += (
        ["--runtime-verification=hf-resident-v1"]
        if joined
        else ["--runtime-verification", "hf-resident-v1"]
    )
    save(assembled["bindings"], assembled["profile"])
    with pytest.raises(HubError, match="native scientific selectors"):
        run(assembled)
    assert not assembled["output"].exists()


def test_failure_keeps_prior_evidence_and_fresh_retry_does_not_retrain(assembled):
    payload = assembled["native"] / "evaluation-payload.json"
    value = json.loads(payload.read_text())
    value["exit_code"] = 19
    save(payload, value)
    repin(assembled)
    with pytest.raises(HubError, match="unsuccessful"):
        run(assembled)
    old = assembled["output"] / "postrun"
    assert (old / "readback/report.json").is_file() and (
        old / "evaluation-execution.json"
    ).is_file()
    assert not (old / "result.json").exists()
    with pytest.raises(HubError, match="fresh"):
        run(assembled)
    value["exit_code"] = 0
    save(payload, value)
    repin(assembled)
    result = run(assembled, output=assembled["output"].with_name("retry"))
    assert result["status"] == "complete"
    assert json.loads((old / "evaluation-execution.json").read_text())["exit_code"] == 19


@pytest.mark.parametrize(
    "fault",
    [
        "incomplete",
        "command",
        "missing_simulation",
        "layout",
        "source_pin",
        "option_model",
        "option_duplicate",
        "option_type",
        "option_subset",
        "option_seed",
        "source_missing",
        "prefix_shell",
        "prefix_selector",
        "prefix_relative",
        "prefix_unknown_token",
        "prefix_empty",
        "profile_schema",
        "profile_pins",
        "timeout",
        "native_timeout",
        "source_root",
        "native_script",
    ],
)
def test_invalid_inputs_fail_before_reserving_output(assembled, fault):
    if fault == "incomplete":
        value = json.loads(assembled["supervisor"].read_text())
        value["owned_processes_stopped"] = False
        save(assembled["supervisor"], value)
    elif fault in {"command", "missing_simulation"}:
        value = json.loads(assembled["receipt"].read_text())
        if fault == "command":
            value["argv"][-1] = "/wrong"
        else:
            value.pop("simulation")
        save(assembled["receipt"], value)
    elif fault == "layout":
        assembled["attempt"] = assembled["attempt"].parent
    elif fault == "source_pin":
        (assembled["native"] / "new.py").write_text("# changed\n")
    elif fault.startswith("option_") or fault == "source_missing":
        value = json.loads(assembled["evaluation_options"].read_text())
        if fault == "option_model":
            value[0] = "--model"
        elif fault == "option_duplicate":
            value[2] = "--source"
        elif fault == "option_type":
            value[1] = 3
        elif fault == "option_subset":
            value[-3] = "0"
        elif fault == "option_seed":
            value[-1] = "four"
        else:
            value[1] = "/not-present"
        save(assembled["evaluation_options"], value)
    else:
        profile = assembled["profile"]
        stage = profile["stages"]["readback"]
        if fault == "prefix_shell":
            stage["argv_prefix"] = ["/bin/bash", "-c", "echo x"]
        elif fault == "prefix_selector":
            stage["argv_prefix"] += ["--model=/other"]
        elif fault == "prefix_relative":
            stage["argv_prefix"] = ["python"]
        elif fault == "prefix_unknown_token":
            stage["argv_prefix"] += ["{other}"]
        elif fault == "prefix_empty":
            stage["argv_prefix"] = []
        elif fault == "profile_schema":
            profile["schema_version"] = True
        elif fault == "profile_pins":
            profile["pinned_files"] = {}
        elif fault == "timeout":
            stage["timeout_seconds"] = -1
        elif fault == "native_timeout":
            stage["native_timeout_seconds"] = 40
        elif fault == "native_script":
            (assembled["native"] / "scripts/parity_diagnostics/sampler_readback.py").unlink()
            repin(assembled)
        elif fault == "source_root":
            profile["source_roots"] = {
                str(assembled["source"]): entry._inventory(assembled["source"])
            }
        save(assembled["bindings"], profile)
    with pytest.raises(HubError):
        run(assembled)
    assert not assembled["output"].exists()


def no_readback(case):
    config = case["config"]
    config.write_text(
        config.read_text().replace('compute_dtype = "float32"', 'compute_dtype = "bfloat16"')
    )
    new_pin = bytes_digest(config.read_bytes())
    decision = json.loads(case["decision"].read_text())
    decision["config_sha256"] = new_pin[7:]
    save(case["decision"], decision)
    supervisor = json.loads(case["supervisor"].read_text())
    supervisor["binding"].update(
        config_sha256=new_pin[7:], decision_sha256=bytes_digest(case["decision"].read_bytes())[7:]
    )
    save(case["supervisor"], supervisor)
    receipt = json.loads(case["receipt"].read_text())
    receipt["input_ids"] = [new_pin, bytes_digest(case["decision"].read_bytes())]
    save(case["receipt"], receipt)
    payload = case["native"] / "audit-payload.json"
    value = json.loads(payload.read_text())
    next(item for item in value["files"].values() if isinstance(item, dict))["config_sha256"] = (
        new_pin[7:]
    )
    save(payload, value)
    repin(case)


@pytest.mark.parametrize("explicit", [False, True])
def test_bf16_readback_is_optional_and_inference_override_is_explicit(assembled, explicit):
    no_readback(assembled)
    result = run(assembled, **({"inference": assembled["inference"]} if explicit else {}))
    assert ("sampler_readback" in result) is explicit


def test_native_control_parse_errors_are_actionable(assembled):
    assembled["config"].write_text("broken = [")
    with pytest.raises(HubError, match="Cannot assemble"):
        run(assembled)
    assert not assembled["output"].exists()


def test_options_must_be_json_and_source_inventories_pin_symlink_bytes(assembled, tmp_path):
    assembled["evaluation_options"].write_text("not json")
    with pytest.raises(HubError, match="JSON"):
        run(assembled)
    root = tmp_path / "source-links"
    root.mkdir()
    (root / "empty").touch()
    (root / "link").symlink_to("empty")
    inventory = entry._inventory(root, links=True)
    assert inventory["link"]["target"] == "empty" and inventory["empty"]["bytes"] == 0
    with pytest.raises(HubError, match="Symbolic"):
        entry._inventory(root)
    entry._verify({}, {str(root): inventory})
    (root / "link").unlink()
    (root / "link").symlink_to("different")
    with pytest.raises(HubError, match="missing or cyclic"):
        entry._verify({}, {str(root): inventory})


def test_pin_mutation_after_native_work_retains_raw_receipt_and_blocks_next_stage(assembled):
    script = assembled["native"] / "scripts/parity_diagnostics/checkpoint_audit/audit_tensors.py"
    original = script.read_text().replace("sys.exit(payload.get('exit_code',0))", "")
    script.write_text(
        original
        + f"\npathlib.Path({str(assembled['inference'])!r}).write_text('# changed during audit')\n"
    )
    repin(assembled)
    with pytest.raises(HubError, match="Pinned input changed"):
        run(assembled)
    assert (assembled["output"] / "execution/audit/receipt.json").is_file()
    assert not (assembled["output"] / "postrun/result.json").exists()
    assert not (assembled["output"] / "execution/readback/receipt.json").exists()
    failure = json.loads((assembled["output"] / "failure.json").read_text())
    assert failure["classification"] == "UNQUALIFIED_DIAGNOSTIC"
    assert failure["simulation"] is True and "fresh --output" in failure["next"]


@pytest.mark.parametrize(
    "fault", ["unpinned", "missing_executable", "local_gpu", "bad_resources", "allocation"]
)
def test_runtime_and_allocation_errors_are_rejected_before_reservation(assembled, fault):
    profile = assembled["profile"]
    if fault == "unpinned":
        script = assembled["attempt"] / "unpinned.py"
        script.write_text("pass")
        profile["stages"]["audit"]["argv_prefix"].append(str(script))
    elif fault == "missing_executable":
        profile["stages"]["audit"]["argv_prefix"] = ["/missing-python"]
    elif fault == "local_gpu":
        profile["stages"]["audit"]["resources"]["gpus"] = 1
    elif fault == "bad_resources":
        profile["stages"]["audit"]["resources"]["cpus"] = 0
    save(assembled["bindings"], profile)
    with pytest.raises(HubError):
        run(assembled, **({"allocation": "42"} if fault == "allocation" else {}))
    assert not assembled["output"].exists()


def configure_cluster(assembled, tmp_path, monkeypatch):
    cluster = slurm_cluster.__wrapped__(tmp_path)
    control = cluster._control
    (tmp_path / "scontrol.out").write_text(facts(Restarts="0", EndTime="2099-12-19T12:00:00"))

    def observe(self, argv, **kwargs):
        if argv[0] == "sacct":
            return SimpleNamespace(
                returncode=0, stderr="", stdout="42.3|COMPLETED|0:0|2026-12-19T12:00:00|nodeA|1|1\n"
            )
        if argv == ["scontrol", "show", "hostnames", "nodeA"]:
            return SimpleNamespace(returncode=0, stderr="", stdout="nodeA\n")
        if argv == ["scontrol", "show", "config"]:
            return SimpleNamespace(
                returncode=0, stderr="", stdout="ProctrackType = proctrack/cgroup\n"
            )
        return control(argv, **kwargs)

    monkeypatch.setattr(entry.SlurmAllocationBackend, "_control", observe)
    profile = assembled["profile"]
    profile["site"].update(scheduler="slurm", partition="gpu", account="project", qos="normal")
    profile["controller_environment"] = {"PATH": f"{tmp_path / 'bin'}:{os.defpath}"}
    save(assembled["bindings"], profile)
    return cluster


def test_actual_fake_slurm_launches_and_terminal_joins_remain_simulated(
    assembled, tmp_path, monkeypatch
):
    configure_cluster(assembled, tmp_path, monkeypatch)
    result = run(assembled, allocation="42")
    assert result["simulation"] is True and result["status"] == "complete"
    assert (assembled["output"] / "execution/readback/terminal.json").is_file()
    assert (assembled["output"] / "postrun/evaluation-terminal.json").is_file()
    calls = [json.loads(line) for line in (tmp_path / "calls.jsonl").read_text().splitlines()]
    assert sum(call[0] == "srun" for call in calls) == 3


@pytest.mark.parametrize("deadline", [None, "Unknown", "2000-01-01T00:00:00"])
def test_live_allocation_budget_rejects_unknown_invalid_or_expired_deadline(
    assembled, tmp_path, monkeypatch, deadline
):
    configure_cluster(assembled, tmp_path, monkeypatch)
    (tmp_path / "scontrol.out").write_text(
        facts(Restarts="0", **({"EndTime": deadline} if deadline else {}))
    )
    with pytest.raises(HubError, match="end time|insufficient time"):
        run(assembled, allocation="42")
    calls = [json.loads(line) for line in (tmp_path / "calls.jsonl").read_text().splitlines()]
    assert not any(call[0] == "srun" for call in calls)
    assert (assembled["output"] / "postrun/handoff.json").exists()
    assert not (assembled["output"] / "postrun/result.json").exists()


def test_reference_training_receipt_and_terminal_live_outside_attempt(
    assembled, tmp_path, monkeypatch
):
    from prelude_hub.execution import JobSpec

    cluster = configure_cluster(assembled, tmp_path, monkeypatch)
    payload = tmp_path / "training-repeat-payload.json"
    save(
        payload,
        {"files": {str(assembled["supervisor"]): json.loads(assembled["supervisor"].read_text())}},
    )
    receipt = cluster.run(
        JobSpec(
            (
                sys.executable,
                str(assembled["case"]["producer"]),
                "--payload",
                str(payload),
                "--decision",
                str(assembled["decision"]),
                "--config",
                str(assembled["config"]),
                "--report",
                str(assembled["supervisor"]),
            ),
            tmp_path,
            input_ids=(
                bytes_digest(assembled["decision"].read_bytes()),
                bytes_digest(assembled["config"].read_bytes()),
            ),
        )
    )
    save(assembled["receipt"], receipt)
    terminal = cluster.terminal_step(receipt["job_id"])
    save(assembled["receipt"].with_name("terminal.json"), terminal)
    result = run(assembled, allocation="42")
    assert result["status"] == "complete" and result["simulation"] is True
    assert (
        str(assembled["receipt"].with_name("terminal.json"))
        in json.loads((assembled["output"] / "inputs.json").read_text())["pins"]
    )


def test_pinned_runtime_adapter_receives_distinct_fresh_stage_directories(assembled):
    adapter = assembled["native"] / "runtime_adapter.py"
    adapter.write_text("""import json,os,pathlib,sys
stage=pathlib.Path(sys.argv[sys.argv.index('--stage-directory')+1])
assert stage == pathlib.Path.cwd()
(stage/'adapter-observation.json').write_text(json.dumps({'stage':str(stage)}))
argv=sys.argv[sys.argv.index('--')+1:]
os.execv(sys.executable,[sys.executable,*argv])
""")
    for role, spec in assembled["profile"]["stages"].items():
        spec["argv_prefix"] = [
            sys.executable,
            str(adapter),
            "--stage-directory",
            "{stage_directory}",
            "--",
        ]
    repin(assembled)
    run(assembled)
    for role in entry._ROLES:
        directory = assembled["output"] / "execution" / role
        assert json.loads((directory / "adapter-observation.json").read_text()) == {
            "stage": str(directory)
        }


def test_two_controllers_cannot_overwrite_the_same_output(assembled):
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(run, assembled) for _ in range(2)]
        results = []
        failures = []
        for future in futures:
            try:
                results.append(future.result())
            except HubError as exc:
                failures.append(exc)
    assert len(results) == len(failures) == 1
    assert results[0]["status"] == "complete"
    assert Path(results[0]["result_path"]).is_file()


def test_relative_authored_source_is_resolved_without_rewriting_options(assembled):
    options = json.loads(assembled["evaluation_options"].read_text())
    options[1] = assembled["source"].name
    save(assembled["evaluation_options"], options)
    run(assembled)
    retained = json.loads((assembled["output"] / "inputs.json").read_text())
    jobs = json.loads((assembled["output"] / "jobs.json").read_text())
    assert retained["evaluation_options"] == options
    argv = jobs["evaluation"]["argv"]
    assert argv[argv.index("--source") + 1] == str(assembled["source"])


@pytest.mark.parametrize("root", ["native", "source", "export", "checkpoint"])
def test_output_cannot_modify_pinned_source_data_or_model_directories(assembled, root):
    directory = assembled.get(root, assembled["case"].get(root))
    with pytest.raises(HubError, match="outside the retained"):
        run(assembled, output=directory / "postrun-output")
    assert not (directory / "postrun-output").exists()


def test_lightweight_controller_import_and_profile_parse_need_no_site_packages(assembled):
    import subprocess

    code = (
        "import sys; from prelude_hub.prime_rl_postrun_entrypoint import _profile; "
        '_profile(sys.argv[1],readback=True); assert "yaml" not in sys.modules'
    )
    result = subprocess.run(
        [sys.executable, "-S", "-c", code, str(assembled["bindings"])],
        env={"PYTHONPATH": str(Path(entry.__file__).parents[1])},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "content", ['{"schema_version":1,"schema_version":2}', '{"value":NaN}', '{"value":1e400}', "[]"]
)
def test_profile_json_rejects_duplicate_nonfinite_or_nonobject_data(assembled, content):
    assembled["bindings"].write_text(content)
    with pytest.raises(HubError):
        run(assembled)
    assert not assembled["output"].exists()


def test_profile_cannot_replace_scientific_pins_captured_before_profile_load(
    assembled, monkeypatch
):
    original = entry._profile

    def changed(path, **kwargs):
        profile, pin, site, roles = original(path, **kwargs)
        assembled["inference"].write_text("# mutated between input read and profile load")
        profile["pinned_files"][str(assembled["inference"])] = file_entry(assembled["inference"])
        return profile, pin, site, roles

    monkeypatch.setattr(entry, "_profile", changed)
    with pytest.raises(HubError, match="pins disagree"):
        run(assembled)
    assert not assembled["output"].exists()


def test_profile_evaluation_source_pin_is_preserved_across_resnapshot(assembled, monkeypatch):
    profile = assembled["profile"]
    profile["source_roots"][str(assembled["source"])] = entry._inventory(assembled["source"])
    save(assembled["bindings"], profile)
    original = entry._profile

    def changed(path, **kwargs):
        result = original(path, **kwargs)
        (assembled["source"] / "manifest.json").write_text('{"changed":true}')
        return result

    monkeypatch.setattr(entry, "_profile", changed)
    with pytest.raises(HubError, match="pins disagree"):
        run(assembled)
    assert not assembled["output"].exists()


def test_source_symlinks_require_complete_target_inventory(tmp_path):
    source, other = tmp_path / "source", tmp_path / "other"
    source.mkdir()
    other.mkdir()
    target = other / "imported.py"
    target.write_text("VERSION = 1")
    (source / "module.py").symlink_to(target)
    with pytest.raises(HubError, match="escapes"):
        entry._inventory(source, links=True)
    roots = {
        str(source): entry._inventory(source, links=True, source_roots=[other]),
        str(other): entry._inventory(other),
    }
    entry._verify({}, roots)
    target.write_text("VERSION = 2")
    with pytest.raises(HubError, match="directory changed"):
        entry._verify({}, roots)


def test_explicit_slurm_shim_executes_its_rendered_script(assembled):
    assembled["profile"]["site"]["scheduler"] = "slurm-shim"
    save(assembled["bindings"], assembled["profile"])
    result = run(assembled)
    assert result["simulation"] is True
    assert list((assembled["output"] / "execution/audit").glob("submission-*.sh"))
