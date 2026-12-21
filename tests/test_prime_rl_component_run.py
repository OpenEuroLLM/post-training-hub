"""Component claim/preflight boundaries; no native training or site execution.

The portable controls below are synthetic native-schema fixtures. The same
preflight is also checked locally against an actual native producer bundle;
that optional dependency is not imported into the Hub unit suite.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import sys

import pytest

from prelude_hub import prime_rl_postrun_entrypoint as entry
from prelude_hub import prime_rl_run as runner
from prelude_hub.errors import HubError
from prelude_hub.pinned_files import file_entry
from prepared_rl_fixture import inventory, save
from test_execution_gpu_slurm import cluster as cluster, facts
from test_prime_rl_prepared import bundle, runtime_profile


def component_bundle(tmp_path):
    case = bundle(tmp_path)
    prepared, parent = case["prepared"], case["parent"]
    shutil.rmtree(prepared)
    prepared.mkdir()
    for role in ("trainer", "orchestrator", "inference", "deployment"):
        if role == "deployment":
            text = 'type="multi_node"\nnum_train_nodes=2\ngpus_per_node=2\nnum_infer_nodes=1\nnum_infer_replicas=1\norchestrator_on_inference=true\n'
        else:
            text = f'max_steps=4\n[model]\nname={json.dumps(str(parent))}\n'
        for suffix in (".template.toml", ".toml", ".effective.toml"):
            (prepared / (role + suffix)).write_text(text)
    save(prepared / "bindings.json", {})
    save(prepared / "parent.json", inventory(parent))
    plan = {"trainer_nodes": 2, "gpus_per_node": 2, "nodes": 3, "trainer_world_size": 4,
            "max_steps": 4, "parent_directory": str(parent), "policy_endpoint": "http://127.0.0.1:8000/v1",
            "tasks": [{"task": 0, "role": "trainer", "trainer_ranks": [0, 1]},
                      {"task": 1, "role": "trainer", "trainer_ranks": [2, 3]},
                      {"task": 2, "role": "policy_orchestrator", "trainer_ranks": []}]}
    handoff = {"schema_version": 2, "kind": "prime_rl_component_preparation", "status": "native_component_plan_validated",
               "scope": "configuration_only", "execution_supported": True, "run_dir": str(prepared / "run"),
               "files": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in prepared.iterdir()}, "plan": plan}
    save(prepared / "handoff.json", handoff)
    runtime_profile(case)
    case["profile"]["site"].update(scheduler="slurm", resources={"nodes": 3, "cpus": 4, "gpus": 2, "memory_mb": 256})
    case["profile"]["site"]["environment"]["PRIME_RL_TRAINER_RDZV_PORT"] = "29531"
    case["profile"]["stages"]["training"]["resources"] = {}
    return case


@pytest.fixture
def component_case(tmp_path, cluster, monkeypatch):
    case = component_bundle(tmp_path)
    case["profile"]["controller_environment"] = {"PATH": cluster.controller_environment["PATH"]}
    (tmp_path / "scontrol.out").write_text(facts(EndTime="2099-01-01T00:00:00"))
    save(case["bindings"], case["profile"])
    submitted = []

    def stop_before_worker(checked, job):
        submitted.append(job)
        assert checked.directory == case["prepared"] / "execution/training"
        assert (case["prepared"] / "inputs.json").is_file()
        assert not (checked.directory / "tasks").exists()
        raise HubError("TEST_STOP", "Stopped at the native worker port; no worker was submitted.")

    monkeypatch.setattr(entry._CheckedBackend, "run", stop_before_worker)
    return case, submitted


@pytest.mark.parametrize("authored", [{}, {"nodes": 3, "gpus": 2}, {"nodes": 3, "gpus": 2, "cpus": 1}])
def test_native_component_claim_retains_authored_and_resolved_resources_separately(component_case, authored, capsys):
    case, submitted = component_case
    case["profile"]["stages"]["training"]["resources"] = authored
    save(case["bindings"], case["profile"])
    before = (case["bindings"]).read_bytes()
    with pytest.raises(HubError, match="no worker was submitted"):
        runner.run_prepared(case["prepared"], bindings=case["bindings"], allocation="42")
    expected = {**case["profile"]["site"]["resources"], **authored}
    assert len(submitted) == 1 and submitted[0].resources == expected
    manifest = json.loads((case["prepared"] / "inputs.json").read_text())
    assert manifest["bindings"]["stages"]["training"]["resources"] == authored
    assert manifest["resolved_resources"] == expected
    assert manifest["simulation"] is False and manifest["qualification"] == "unassessed"
    assert case["bindings"].read_bytes() == before
    assert submitted[0].argv[-5:] == ("-m", "prime_rl.utils.run_prepared", str(case["prepared"]), "--timeout-seconds", "20")
    assert (case["prepared"] / "execution/failure.json").is_file()
    assert not (case["prepared"] / "execution/result.json").exists()
    captured = capsys.readouterr()
    assert captured.out == ""
    assert f"logs={case['prepared'] / 'component-execution/tasks'}/*/*.log" in captured.err


@pytest.mark.parametrize("fault,message", [
    ("nodes", "resources differ"), ("gpus", "resources differ"),
    ("capability", "executable native component"), ("boolean_task", "task placement"),
    ("boolean_rank", "task placement"), ("changed_config", "preparation changed"),
    ("shared_tmp", "escapes"), ("postrun_task_placeholder", "training"),
    ("allocation_time", "insufficient time"),
])
def test_component_refusals_do_not_claim_preparation_or_submit_a_worker(component_case, fault, message):
    case, submitted = component_case
    profile = deepcopy(case["profile"])
    handoff_path = case["prepared"] / "handoff.json"
    handoff = json.loads(handoff_path.read_text())
    if fault in {"nodes", "gpus"}:
        profile["stages"]["training"]["resources"][fault] = 2 if fault == "nodes" else 1
    elif fault == "capability":
        handoff["execution_supported"] = False
    elif fault == "boolean_task":
        handoff["plan"]["tasks"][0]["task"] = False
    elif fault == "boolean_rank":
        handoff["plan"]["tasks"][0]["trainer_ranks"][0] = False
    elif fault == "changed_config":
        with (case["prepared"] / "inference.toml").open("a") as stream:
            stream.write("\n# changed\n")
    elif fault == "shared_tmp":
        prefix = profile["stages"]["training"]["argv_prefix"]
        prefix[prefix.index("--") + 1:] = ["/usr/bin/env", "TMPDIR={stage_directory}/runtime/tmp", sys.executable, "-B"]
        profile["pinned_files"][str(Path("/usr/bin/env").resolve())] = file_entry(Path("/usr/bin/env").resolve())
    elif fault == "postrun_task_placeholder":
        profile["stages"]["evaluation"]["argv_prefix"].append("{task_directory}")
    else:
        (case["prepared"].parent / "scontrol.out").write_text(facts(EndTime="2000-01-01T00:00:00"))
    save(handoff_path, handoff)
    save(case["bindings"], profile)
    with pytest.raises(HubError, match=message):
        runner.run_prepared(case["prepared"], bindings=case["bindings"], allocation="42")
    assert not submitted
    assert not any((case["prepared"] / name).exists() for name in ("execution", "inputs.json", "run", "run-completion.json"))


def test_failed_allocation_preflight_can_retry_the_same_unchanged_preparation(component_case):
    case, submitted = component_case
    controller = case["prepared"].parent / "scontrol.out"
    controller.write_text(facts(EndTime="2000-01-01T00:00:00"))
    handoff_bytes = (case["prepared"] / "handoff.json").read_bytes()
    with pytest.raises(HubError) as failure:
        runner.run_prepared(case["prepared"], bindings=case["bindings"], allocation="42")
    assert "not claimed" in failure.value.hint
    assert not (case["prepared"] / "execution").exists()
    controller.write_text(facts(EndTime="2099-01-01T00:00:00"))
    with pytest.raises(HubError, match="no worker was submitted"):
        runner.run_prepared(case["prepared"], bindings=case["bindings"], allocation="42")
    assert len(submitted) == 1 and (case["prepared"] / "handoff.json").read_bytes() == handoff_bytes


def test_existing_claim_is_preserved_without_reusing_its_native_port(component_case):
    case, submitted = component_case
    claim = case["prepared"] / "execution"
    claim.mkdir()
    sentinel = claim / "owner"
    sentinel.write_text("original controller")
    with pytest.raises(HubError, match="already been attempted"):
        runner.run_prepared(case["prepared"], bindings=case["bindings"], allocation="42")
    assert sentinel.read_text() == "original controller" and not submitted


@pytest.mark.parametrize("value", [None, "invalid", "1023", "65536", "29531.0", "２９５３１"])
def test_native_rendezvous_port_must_be_valid_before_claim(component_case, value):
    case, submitted = component_case
    environment = case["profile"]["site"]["environment"]
    if value is None:
        environment.pop("PRIME_RL_TRAINER_RDZV_PORT")
    else:
        environment["PRIME_RL_TRAINER_RDZV_PORT"] = value
    save(case["bindings"], case["profile"])
    with pytest.raises(HubError, match="RDZV_PORT"):
        runner.run_prepared(case["prepared"], bindings=case["bindings"], allocation="42")
    assert not submitted and not (case["prepared"] / "execution").exists()
    assert not (case["prepared"] / "inputs.json").exists()


@pytest.mark.parametrize("port", ["1024", "65535", "029531"])
def test_valid_native_port_is_retained_without_rewriting_it(component_case, port):
    case, submitted = component_case
    case["profile"]["site"]["environment"]["PRIME_RL_TRAINER_RDZV_PORT"] = port
    prefix = case["profile"]["stages"]["training"]["argv_prefix"]
    prefix[prefix.index("--") + 1:] = ["/usr/bin/env", "PRIME_RL_TRAINER_RDZV_PORT=" + port, sys.executable, "-B"]
    case["profile"]["pinned_files"][str(Path("/usr/bin/env").resolve())] = file_entry(Path("/usr/bin/env").resolve())
    save(case["bindings"], case["profile"])
    with pytest.raises(HubError, match="no worker was submitted"):
        runner.run_prepared(case["prepared"], bindings=case["bindings"], allocation="42")
    manifest = json.loads((case["prepared"] / "inputs.json").read_text())
    assert len(submitted) == 1
    assert manifest["bindings"]["site"]["environment"]["PRIME_RL_TRAINER_RDZV_PORT"] == port
    assert "PRIME_RL_TRAINER_RDZV_PORT=" + port in submitted[0].argv


def test_prefix_cannot_replace_the_retained_component_port(component_case):
    case, submitted = component_case
    prefix = case["profile"]["stages"]["training"]["argv_prefix"]
    prefix[prefix.index("--") + 1:] = ["/usr/bin/env", "PRIME_RL_TRAINER_RDZV_PORT=29532", sys.executable, "-B"]
    case["profile"]["pinned_files"][str(Path("/usr/bin/env").resolve())] = file_entry(Path("/usr/bin/env").resolve())
    save(case["bindings"], case["profile"])
    with pytest.raises(HubError, match="replace.*rendezvous"):
        runner.run_prepared(case["prepared"], bindings=case["bindings"], allocation="42")
    assert not submitted and not (case["prepared"] / "execution").exists()
