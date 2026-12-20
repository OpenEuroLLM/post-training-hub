"""Full component readers and CPU dispatch across synthetic scheduler boundaries.

The real-mode replay cases below are deliberately constructed admission documents,
not evidence of real hosts, reserved GPUs, native training, or qualification.
"""
from copy import deepcopy
import json
import os
from pathlib import Path
import sys

import pytest

from prelude_hub import prime_rl_completion as completion
from prelude_hub import prime_rl_postrun_entrypoint as entry
from prelude_hub import prime_rl_postrun_runtime as runtime
from prelude_hub.errors import HubError
from prelude_hub.execution_evidence import observed_slurm_allocation, synthetic_allocation
from prelude_hub.identity import digest as hub_digest
from prelude_hub.pinned_files import file_entry
from prepared_rl_fixture import digest, inventory, pin, save
from test_execution_terminal import certificate
from test_prime_rl_component_completion import case as case, refresh
from test_prime_rl_runtime_tasks import (
    accept,
    assembled as assembled,
    bound_runtime as bound_runtime,
    cluster as cluster,
    task_runtime as task_runtime,
)


@pytest.fixture
def complete_component(case, tmp_path):
    """Extend the component producer fixture to the full public reader contract."""
    prepared, report, handoff = case["prepared"], case["report"], case["handoff"]
    plan = handoff["plan"]
    parent = Path(plan["parent_directory"])
    parent.mkdir()
    (parent / "model.safetensors").write_bytes(b"synthetic parent; not model weights")
    source = tmp_path / "synthetic-native-source"
    source.mkdir()
    (source / "owner.py").write_text("# Synthetic native producer inventory\n")
    source_record = {"checkout": str(source), "git_commit": None,
                     "files": inventory(source)["files"], "submodules": {}}
    source_record["content_sha256"] = digest({"files": source_record["files"], "submodules": {}})
    report.update(source=source_record, parent=inventory(parent))
    save(prepared / "parent.json", report["parent"])
    save(prepared / "bindings.json", {"simulation": True})
    records = {}
    for name in ("trainer", "orchestrator", "inference", "deployment"):
        if name == "deployment":
            text = ('type="multi_node"\nnum_train_nodes=2\ngpus_per_node=2\n'
                    'num_infer_nodes=1\nnum_infer_replicas=1\norchestrator_on_inference=true\n')
        else:
            suffix = {"trainer": "", "orchestrator": "/run_default", "inference": "/inference"}[name]
            text = (f'output_dir={json.dumps(str(prepared / "run") + suffix)}\n'
                    f'max_steps=7\nnum_train_workers=4\n[model]\nname={json.dumps(str(parent))}\n')
        for suffix in (".template.toml", ".toml", ".effective.toml"):
            (prepared / (name + suffix)).write_text(text)
        records[name] = {"submitted_config": pin(prepared / (name + ".toml")),
                         "effective_config": pin(prepared / (name + ".effective.toml"))}
    handoff["files"] = {name: pin(prepared / name)["sha256"] for name in handoff["files"]}
    save(prepared / "handoff.json", handoff)
    report["prepared"] = {"directory": str(prepared), "run_dir": str(prepared / "run"),
                          "handoff": pin(prepared / "handoff.json"), "files": handoff["files"],
                          "components": records}
    binding = {"prepared_handoff_sha256": report["prepared"]["handoff"]["sha256"],
               "source_content_sha256": source_record["content_sha256"],
               "parent_content_sha256": report["parent"]["content_sha256"], "plan_sha256": digest(plan)}
    for document in (case["bootstrap"], case["launch"], case["global_lifecycle"],
                     *case["preflights"], *case["lifecycles"]):
        document["binding"] = dict(binding)
        if "source" in document:
            document.update(source=report["source"], parent=report["parent"])
    refresh(case)
    artifacts = {}
    for role, path, name in (
        ("checkpoint", prepared / "run/checkpoints/step_7/trainer", "checkpoint.bin"),
        ("export", prepared / "run/weights/step_7", "model.safetensors"),
    ):
        path.mkdir(parents=True)
        (path / name).write_bytes(b"synthetic final artifact; not model weights")
        artifacts[role] = inventory(path)
    observations = prepared / "observations"
    observations.mkdir()
    (observations / "rank0.jsonl").write_text('{"simulation": true}\n')
    report.update(
        schema_version=2, kind="prime_rl_run_completion", status="completed", failure=None,
        simulation=True, qualification="unassessed", qualified=False, release_eligible=False,
        descendant_reuse=False, optimizer_completion_verified=False, export_and_evaluation_verified=False,
        configured={"max_steps": 7, "trainer_ranks": list(range(4)), "parent_directory": str(parent),
                    "checkpoint_path": artifacts["checkpoint"]["directory"],
                    "export_path": artifacts["export"]["directory"]},
        updates={"status": "observed_optimizer_steps", "steps": 7, "ranks": list(range(4)),
                 "receipts": [{"rank": rank, "step": step, "receipt": digest([rank, step])}
                              for rank in range(4) for step in range(1, 8)]},
        final_saves=[{"rank": rank, "step": 7, "checkpoint_receipt": digest(["checkpoint", rank]),
                      "export_receipt": digest(["export", rank])} for rank in range(4)],
        artifacts=artifacts, observation_directory=str(observations), observation_journals=inventory(observations),
        observation={"weight_update_consistency": "request_drain",
                     "status": "observed_sampler_to_trainer_token_flow",
                     "request_consistency": {"terminal_closure_receipt": "a" * 64,
                                             "terminal_acknowledgement_receipt": "b" * 64}},
    )
    receipt = case["receipt"]
    receipt.update(schema_version=2, kind="execution_receipt", state="completed", exit_code=0,
                   missing_outputs=[], job_id="synthetic-job", site_id="synthetic-site",
                   started_at="2026-12-20T00:00:00+00:00", finished_at="2026-12-20T00:00:01+00:00",
                   argv=[sys.executable, "-m", "prime_rl.utils.run_prepared", str(prepared)],
                   input_ids=["sha256:" + record["sha256"] for record in
                              [report["prepared"]["handoff"], *(value for row in records.values() for value in row.values())]])
    receipt["resources"].update(cpus=2, memory_mb=100)
    receipt["scheduler"].update(allocation_id="42", allocation={"restart_count": 0})
    receipt["scheduler"]["step"].update(job_id="42", step_id="7")
    receipt["allocation"] = synthetic_allocation(receipt, requested=[], allocated=[], consumed=[])
    terminal = certificate()
    terminal.update(step_id="7", node_names=["node0", "node1", "node2"])
    save(prepared / "run-completion.json", report)
    save(prepared / "execution/receipt.json", receipt)
    save(prepared / "execution/terminal.json", terminal)
    return case


def read_component(case):
    prepared = case["prepared"]
    return completion.load_completion(prepared, prepared / "execution/receipt.json",
                                      prepared / "execution/terminal.json")


def test_full_component_reader_binds_every_config_rank_worker_and_artifact(complete_component):
    case = complete_component
    actual = read_component(case)
    assert actual["simulation"] is True and actual["summary"]["qualification"] == "unassessed"
    assert actual["selected"]["updates"] == 7
    assert actual["config_path"] == case["prepared"] / "trainer.effective.toml"
    for task in range(3):
        assert str(case["prepared"] / f"component-execution/tasks/{task}/preflight.json") in actual["pins"]
    for name in ("trainer", "orchestrator", "inference", "deployment"):
        assert str(case["prepared"] / (name + ".effective.toml")) in actual["pins"]


@pytest.mark.parametrize("fault,message", [
    ("plan", "layout differs"), ("worker", "worker identity"),
    ("missing_update", "optimizer-step population"), ("artifact", "expected inventory"),
])
def test_full_component_reader_refuses_inconsistent_completion(complete_component, fault, message):
    case = complete_component
    if fault == "plan":
        case["report"]["plan"] = {**case["report"]["plan"], "max_steps": 8}
    elif fault == "worker":
        case["preflights"][1]["scheduler"]["hostname"] = "node0.example"
        refresh(case)  # Rehash controls: pin consistency cannot excuse a wrong worker.
    elif fault == "missing_update":
        case["report"]["updates"]["receipts"].pop()
    else:
        path = Path(case["report"]["artifacts"]["export"]["directory"]) / "model.safetensors"
        path.write_bytes(b"changed after completion")
    save(case["prepared"] / "run-completion.json", case["report"])
    with pytest.raises(HubError, match=message):
        read_component(case)


def task_environment(case, task):
    return {"PATH": os.defpath, "PYTHONPATH": case.manifest["native_source_root"], **case.job.env,
            "PRIME_RL_TRAINER_RDZV_PORT": "29531", "SLURM_JOB_ID": "42", "SLURM_STEP_ID": "3",
            "SLURM_PROCID": str(task), "SLURM_NODEID": str(task), "SLURM_LOCALID": "0",
            "SLURM_STEP_NUM_NODES": "2", "SLURM_STEP_NUM_TASKS": "2", "SLURM_CPUS_PER_TASK": "2",
            "SLURMD_NODENAME": "node" + chr(65 + task), "SLURM_STEP_GPUS": "0", "ROCR_VISIBLE_DEVICES": "0"}


@pytest.mark.parametrize("wrong_port", [False, True])
def test_outer_component_dispatch_enforces_port_and_creates_private_task_caches(task_runtime, monkeypatch, wrong_port):
    case = task_runtime
    monkeypatch.chdir(case.directory)
    args = runtime._parser().parse_args(case.job.argv[3:])
    for task in range(2):
        for key, value in task_environment(case, task).items():
            monkeypatch.setenv(key, value)
        if wrong_port:
            monkeypatch.setenv("PRIME_RL_TRAINER_RDZV_PORT", "29532")
            with pytest.raises(ValueError, match="Outer trainer rendezvous"):
                runtime.execute(args)
            assert not (case.directory / "tasks").exists()
            assert not list(case.prepared.glob("native-started-*"))
            return
        assert runtime.execute(args) == 0
        directory = case.directory / "tasks" / str(task)
        report = json.loads((directory / "runtime/runtime.json").read_text())
        assert report["simulation"] is True and report["component_rendezvous_port"] == "29531"
        assert report["task_identity"]["task"] == task
        assert report["cache_environment"]["HOME"] == str(directory / "runtime/home")
        assert sorted(path.name for path in (directory / "runtime/tmp").iterdir()) == ["owned-" + str(task)]
    assert len(list(case.prepared.glob("native-started-*"))) == 2
    assert not (case.directory / "runtime").exists()


def real_mode_replay_documents(case, *, shared_host):
    """Derive explicit synthetic real-mode claims from actual CPU runtime reports.

    This tests replay admission only. Rewriting fixture host identities here does
    not turn the CPU processes into actual distributed/native execution evidence.
    """
    receipt, accepted = accept(case)
    case.manifest["simulation"] = False
    save(case.inputs, case.manifest)
    receipt["simulation"] = accepted["simulation"] = False
    hosts = ["worker.a", "worker.b"] if shared_host else ["worker0", "worker1"]
    step = receipt["scheduler"]["step"]
    step["node_list"] = ",".join(hosts)
    receipt["scheduler"]["allocation"]["nodes"] = hosts
    for task, node in enumerate(step["nodes"]):
        node["node_name"] = hosts[task]
        node["observation_sha256"] = hub_digest({"synthetic_worker": task, "hostname": hosts[task]})
    step["observation_sha256"] = hub_digest([node["observation_sha256"] for node in step["nodes"]])
    receipt["allocation"] = observed_slurm_allocation(receipt)
    terminal = deepcopy(case.terminal)
    terminal["node_names"] = hosts
    save(case.prepared / "execution/terminal.json", terminal)
    save(case.prepared / "execution/receipt.json", receipt)
    for task in range(2):
        directory = case.directory / "tasks" / str(task)
        for name in ("runtime.json", "launch.json", "exit.json"):
            path = directory / "runtime" / name
            document = json.loads(path.read_text())
            document["simulation"] = False
            document["task_identity"].update(node_name=hosts[task], hostname="worker.example" if shared_host else hosts[task] + ".example")
            if name == "runtime.json":
                document["scheduler"]["SLURMD_NODENAME"] = hosts[task]
            elif name == "launch.json":
                document["binding"]["scheduler"]["SLURMD_NODENAME"] = hosts[task]
            save(path, document)
        (directory / "runtime-verification.json").unlink()
        accepted["runtime_proofs"].update(entry._verify_runtime(
            directory, "training", sys.executable, case.interpreter_hash, False,
            inputs_path=case.inputs, task=task, receipt=receipt, terminal=terminal))
    for key, path in (("inputs", case.inputs), ("receipt", case.prepared / "execution/receipt.json")):
        accepted[key] = {"path": str(path), **file_entry(path)}
    save(case.prepared / "execution/result.json", accepted)
    return accepted


@pytest.mark.parametrize("shared_host", [False, True])
def test_completed_run_replays_real_mode_host_uniqueness_from_synthetic_documents(task_runtime, shared_host):
    case = task_runtime
    accepted = real_mode_replay_documents(case, shared_host=shared_host)
    training = {"simulation": False, "pins": {}}
    if shared_host:
        with pytest.raises(HubError, match="Accepted task proofs reuse an actual worker hostname"):
            entry._completed_run(case.prepared, training)
        assert not training["pins"]
    else:
        entry._completed_run(case.prepared, training)
        assert set(accepted["runtime_proofs"]) <= training["pins"].keys()
