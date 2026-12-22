"""Real CPU worker processes under explicitly fake multi-node scheduler facts."""
from copy import deepcopy
from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from prelude_hub import prime_rl_postrun_entrypoint as entry
from prelude_hub import prime_rl_postrun_runtime as runtime
from prelude_hub.errors import HubError
from prelude_hub.execution import JobSpec
from prelude_hub.pinned_files import file_entry
from test_execution_gpu_slurm import cluster as cluster, facts
from test_execution_terminal import certificate
from test_prime_rl_postrun import save
from test_prime_rl_postrun_runtime import assembled as assembled, bound_runtime as bound_runtime
from test_prime_rl_component_run import component_case as component_case


@pytest.fixture
def task_runtime(bound_runtime, cluster, tmp_path, monkeypatch, request):
    selection = getattr(request, "param", 2)
    count, component_tasks = selection if isinstance(selection, tuple) else (selection, False)
    resources = {"nodes": count, "cpus": 2, "gpus": 1, "memory_mb": 100}
    native = bound_runtime["native"]
    (native / "prime_rl/utils/run_prepared.py").write_text(
        "import json,os,sys\nfrom pathlib import Path\n"
        "assert sys.argv[2:] == ['--timeout-seconds', '30']\n"
        "task=os.environ['SLURM_PROCID']\n"
        "Path(sys.argv[1], 'native-started-'+task+'.json').write_text(json.dumps({'simulation':True, 'task':task}))\n"
        "Path(os.environ['TMPDIR'], 'owned-'+task).write_text(task)\n"
    )
    cluster.site = replace(cluster.site, resources=resources,
                           environment={"PYTHONPATH": str(native), "PRIME_RL_TRAINER_RDZV_PORT": "29531"})
    hosts = ["node" + chr(65 + index) for index in range(count)]
    (tmp_path / "scontrol.out").write_text(facts(NumNodes=str(count), NodeList=",".join(hosts), Restarts="0",
        NumCPUs=str(114 * count), AllocTRES=f"cpu={114 * count},mem=400G,node={count},gres/gpu={8 * count}", EndTime="2099-01-01T00:00:00"))
    mode = {"hostnames": hosts}
    if component_tasks:
        mode["environment"] = {"SLURM_NODEID": "0", "SLURM_PROCID": "0", "SLURM_LOCALID": "0",
                               "SLURM_STEP_NUM_NODES": "1", "SLURM_STEP_NUM_TASKS": "1"}
    save(tmp_path / "mode.json", mode)
    terminal = certificate()
    terminal["node_names"] = hosts
    monkeypatch.setattr(cluster, "wait_terminal_step", lambda job_id: deepcopy(terminal))
    prepared = tmp_path / "multi-prepared"
    directory = prepared / "execution/training"
    directory.mkdir(parents=True)
    wrapper = str(Path(runtime.__file__).resolve())
    interpreter_hash = runtime._sha(Path(sys.executable).resolve())
    prefix = [sys.executable, "-B", wrapper, "--stage", "training", "--stage-directory", "{stage_directory}",
              "--interpreter", sys.executable, "--interpreter-sha256", interpreter_hash, "--", "/usr/bin/env",
              "TMPDIR={task_directory}/runtime/tmp", sys.executable, "-B"]
    pins = {str(Path(sys.executable).resolve()): file_entry(Path(sys.executable).resolve()),
            wrapper: file_entry(Path(wrapper)), str(Path('/usr/bin/env').resolve()): file_entry(Path('/usr/bin/env').resolve())}
    manifest = {"kind": "native_prime_run_inputs", "attempt": str(prepared), "simulation": True, "allocation": "42",
                "pins": dict(pins), "source_roots": {str(native): entry._inventory(native)},
                "bindings": {"site": {"environment": dict(cluster.site.environment)},
                             "stages": {"training": {"argv_prefix": prefix, "resources": resources}}},
                "owner_roots": {"training": str(native)}, "native_source_root": str(native), "worker_launchers": {"training": None}}
    handoff = ({"schema_version": 2, "kind": "prime_rl_component_preparation",
                "plan": {"nodes": count, **({"layout": "single_node"} if component_tasks else {})}}
               if count > 1 or component_tasks else {"schema_version": 1, "kind": "prime_rl_preparation"})
    save(prepared / "handoff.json", handoff)
    pins[str(prepared / "handoff.json")] = file_entry(prepared / "handoff.json")
    manifest["pins"] = dict(pins)
    if component_tasks:
        manifest["component_plan_sha256"] = entry.service._native_digest(handoff["plan"])
    inputs = prepared / "inputs.json"
    save(inputs, manifest)
    pins[str(inputs)] = file_entry(inputs)
    expanded = [arg.replace("{stage_directory}", str(directory)) for arg in prefix]
    job = JobSpec(tuple([*expanded, "-m", "prime_rl.utils.run_prepared", str(prepared), "--timeout-seconds", "30"]), directory,
                  env={"HUB_POSTRUN_INPUTS_SHA256": pins[str(inputs)]["sha256"], "PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1"},
                  resources=resources, timeout_seconds=40, simulation=True)
    checked = entry._CheckedBackend(cluster, pins, manifest["source_roots"], directory, sys.executable, interpreter_hash,
                                    failure_output=prepared / "execution", component_tasks=component_tasks)
    return SimpleNamespace(prepared=prepared, directory=directory, inputs=inputs, manifest=manifest, resources=resources,
                           prefix=prefix, job=job, backend=cluster, checked=checked, terminal=terminal,
                           interpreter_hash=interpreter_hash)


def accept(case):
    receipt = case.checked.run(case.job)
    execution = case.prepared / "execution"
    save(execution / "receipt.json", receipt)
    save(execution / "terminal.json", case.terminal)
    save(case.prepared / "run-completion.json", {"simulation": True})
    accepted = {"kind": "native_prime_run", "status": "completed", "prepared": str(case.prepared), "execution": str(execution),
                "simulation": True, "qualification": "unassessed", "release_eligible": False, "descendant_reuse_allowed": False,
                "runtime_proofs": case.checked.proofs, "runtime_provenance_verified": True}
    for key, path in (("completion", case.prepared / "run-completion.json"), ("inputs", case.inputs), ("receipt", execution / "receipt.json")):
        accepted[key] = {"path": str(path), **file_entry(path)}
    save(execution / "result.json", accepted)
    return receipt, accepted


@pytest.mark.parametrize("task_runtime", [(1, True), 2, 3], indirect=True)
def test_cpu_workers_have_independent_runtime_paths_and_complete_postrun_proofs(task_runtime):
    case = task_runtime
    assert runtime.deferred_binding(case.prefix, "training")["interpreter"] == sys.executable
    expected = runtime.preflight_prefix(case.prefix[case.prefix.index("--") + 1:], "training", sys.executable,
                                       case.manifest, case.directory, case.resources,
                                       component_tasks=runtime.component_runtime(case.manifest))
    assert len({record["HOME"] for record in expected}) == case.resources["nodes"]
    assert not (case.directory / "tasks").exists()
    receipt, _ = accept(case)
    assert receipt["simulation"] is True and receipt["state"] == "completed"
    assert len(case.checked.proofs) == case.resources["nodes"] * 4
    assert not (case.directory / "runtime").exists()
    for task in range(case.resources["nodes"]):
        directory = case.directory / "tasks" / str(task)
        report = json.loads((directory / "runtime/runtime.json").read_text())
        assert report["task_identity"]["task"] == task and report["task_identity"]["hostname"] == os.uname().nodename
        assert report["task_identity"]["node_name"] == "node" + chr(65 + task)
        assert report["simulation"] is True and report["device_identity_verified"] is False
        assert report["cache_environment"] == expected[task]
        assert sorted(path.name for path in (directory / "runtime/tmp").iterdir()) == ["owned-" + str(task)]
    training = {"simulation": True, "pins": {}}
    entry._completed_run(case.prepared, training)
    assert set(case.checked.proofs) <= training["pins"].keys()


def test_resolved_site_defaults_determine_workers_without_rewriting_authored_profile(task_runtime):
    case = task_runtime
    case.manifest["resolved_resources"] = dict(case.resources)
    case.manifest["bindings"]["stages"]["training"]["resources"] = {"gpus": 1}
    save(case.inputs, case.manifest)
    case.checked.pins[str(case.inputs)] = file_entry(case.inputs)
    case.job = replace(case.job, env={**case.job.env, "HUB_POSTRUN_INPUTS_SHA256": file_entry(case.inputs)["sha256"]})
    accept(case)
    assert len(case.checked.proofs) == 8
    entry._completed_run(case.prepared, {"simulation": True, "pins": {}})
    assert json.loads(case.inputs.read_text())["bindings"]["stages"]["training"]["resources"] == {"gpus": 1}


@pytest.mark.parametrize("task_runtime", [(1, True)], indirect=True)
@pytest.mark.parametrize("fault", ["digest", "downgrade", "pin", "both", "bytes", "schema", "symlink", "non-object", "null-plan", "bad-attempt"])
def test_single_node_component_mode_requires_the_pinned_native_plan(task_runtime, fault):
    case = task_runtime
    path = case.prepared / "handoff.json"
    if fault == "digest":
        case.manifest["component_plan_sha256"] = "0" * 64
    elif fault == "downgrade":
        case.manifest.pop("component_plan_sha256")
    elif fault in {"pin", "both"}:
        case.manifest["pins"].pop(str(path))
        if fault == "both":
            case.manifest.pop("component_plan_sha256")
    elif fault == "bytes":
        path.write_text(path.read_text() + "\n")
    elif fault in {"schema", "non-object", "null-plan"}:
        handoff = json.loads(path.read_text())
        if fault == "schema":
            handoff["schema_version"] = True
        elif fault == "non-object":
            handoff = []
        else:
            handoff["plan"] = None
            case.manifest.pop("component_plan_sha256")
        save(path, handoff)
        case.manifest["pins"][str(path)] = file_entry(path)
    elif fault == "bad-attempt":
        case.manifest["attempt"] = None
    else:
        target = path.with_name("other.json")
        path.rename(target)
        path.symlink_to(target)
    with pytest.raises(ValueError, match="Component|component"):
        runtime.component_runtime(case.manifest)
    assert not (case.directory / "tasks").exists()


@pytest.mark.parametrize("task_runtime", [(1, True)], indirect=True)
def test_single_node_component_failure_retains_its_actual_worker_exit(task_runtime):
    case = task_runtime
    path = case.directory / "tasks/0/runtime"
    path.mkdir(parents=True)
    save(path / "exit.json", {"exit_code": 17})
    _, details = entry._runtime_failure(case.directory,
        {"resources": case.resources, "exit_code": 17, "state": "failed"}, component_tasks=True)
    assert set(details["task_failures"]) == {"0"}
    assert details["task_failures"]["0"]["runtime_exit_code"] == 17
    assert details["native_outcome_verified"] is False


@pytest.mark.parametrize("task_runtime", [(1, True)], indirect=True)
def test_single_node_default_count_and_observed_restart_are_required(task_runtime):
    case = task_runtime
    case.resources.pop("nodes")
    save(case.inputs, case.manifest)
    case.checked.pins[str(case.inputs)] = file_entry(case.inputs)
    case.job = replace(case.job, env={**case.job.env, "HUB_POSTRUN_INPUTS_SHA256": file_entry(case.inputs)["sha256"]})
    receipt, _ = accept(case)
    assert runtime.runtime_step(receipt)["node_count"] == 1
    entry._completed_run(case.prepared, {"simulation": True, "pins": {}})
    receipt["scheduler"]["allocation"].pop("restart_count")
    with pytest.raises(ValueError, match="observed allocation restart"):
        runtime.runtime_step(receipt)


def test_nontraining_manifest_keeps_stage_proofs_but_cannot_launch_training(bound_runtime, tmp_path, monkeypatch):
    from test_prime_rl_postrun_runtime import stage_case

    args, _, directory = stage_case(bound_runtime, "readback", tmp_path, monkeypatch)
    manifest = json.loads((directory.parent.parent / "inputs.json").read_text())
    assert "attempt" not in manifest and "component_plan_sha256" not in manifest
    assert runtime.component_runtime(manifest) is False
    assert runtime.runtime_directories(directory, {}, component_tasks=False) == [directory]
    original_argv = list(sys.argv)
    try:
        assert runtime.execute(args) == 0
    finally:
        sys.argv = original_argv
    report = json.loads((directory / "runtime/runtime.json").read_text())
    assert report["simulation"] is True and "task_identity" not in report
    assert not (directory / "tasks").exists()

    training = directory.with_name("training")
    training.mkdir()
    training_args = SimpleNamespace(**{**vars(args), "stage": "training", "stage_directory": str(training),
        "argv": ["--", "-m", "prime_rl.utils.run_prepared", str(training.parent.parent), "--timeout-seconds", "30"]})
    with pytest.raises(ValueError, match="common prepared attempt"):
        runtime.execute(training_args)
    assert not (training / "runtime").exists() and not (training / "tasks").exists()
    assert not (training.parent.parent / "native-started.json").exists()


@pytest.mark.parametrize("task_runtime", [(1, True)], indirect=True)
@pytest.mark.parametrize("boundary", ["controller", "postrun"])
def test_single_node_component_cannot_use_stage_root_proofs(task_runtime, monkeypatch, boundary):
    case = task_runtime
    original = case.backend.run

    def forge():
        task = case.directory / "tasks/0"
        for path in task.iterdir():
            path.rename(case.directory / path.name)
        task.rmdir()
        task.parent.rmdir()

    if boundary == "controller":
        def run(job):
            receipt = original(job)
            forge()
            return receipt
        monkeypatch.setattr(case.backend, "run", run)
        with pytest.raises((HubError, FileNotFoundError)):
            case.checked.run(case.job)
    else:
        _, accepted = accept(case)
        forge()
        accepted["runtime_proofs"] = {str(case.directory / name): file_entry(case.directory / name)
            for name in ("runtime/runtime.json", "runtime/launch.json", "runtime/exit.json", "runtime-verification.json")}
        save(case.prepared / "execution/result.json", accepted)
        with pytest.raises(HubError, match="proof set"):
            entry._completed_run(case.prepared, {"simulation": True, "pins": {}})


def test_controller_rejects_a_changed_normalized_plan_before_claim(component_case, monkeypatch):
    from prelude_hub import prime_rl_component_completion as components, prime_rl_run as runner
    case, submitted = component_case
    original = components.preparation

    def changed(handoff, prepared):
        plan = deepcopy(original(handoff, prepared))
        plan["max_steps"] += 1
        return plan

    monkeypatch.setattr(components, "preparation", changed)
    with pytest.raises(HubError, match="pinned native plan"):
        runner.run_prepared(case["prepared"], bindings=case["bindings"], allocation="42")
    assert not submitted
    assert not (case["prepared"] / "execution").exists()
    assert not (case["prepared"] / "inputs.json").exists()


@pytest.mark.parametrize("task_runtime", [(1, True)], indirect=True)
def test_component_controller_requires_runtime_even_on_one_node(task_runtime):
    case = task_runtime
    case.checked.interpreter = None
    with pytest.raises(HubError, match="pinned runtime adapter"):
        case.checked.run(case.job)
    assert not (case.directory / "receipt.json").exists()


@pytest.mark.parametrize("key,value", [("SLURM_PROCID", "../0"), ("SLURM_PROCID", "01"), ("SLURM_PROCID", "2"),
    ("SLURM_NODEID", "1"), ("SLURM_LOCALID", "1"), ("SLURM_STEP_NUM_NODES", "1"), ("SLURM_STEP_NUM_TASKS", "3"),
    ("SLURM_RESTART_COUNT", "-1"), ("SLURM_STEP_ID", "batch"), ("SLURM_JOB_ID", "43"), ("SLURMD_NODENAME", "bad/name")])
def test_invalid_task_identity_fails_before_creating_any_runtime_path(task_runtime, key, value):
    case = task_runtime
    environment = {"PATH": os.defpath, "PYTHONPATH": str(case.manifest["native_source_root"]), **case.job.env,
                   "SLURM_JOB_ID": "42", "SLURM_STEP_ID": "3", "SLURM_PROCID": "0", "SLURM_NODEID": "0", "SLURM_LOCALID": "0",
                   "SLURM_STEP_NUM_NODES": "2", "SLURM_STEP_NUM_TASKS": "2", "SLURM_CPUS_PER_TASK": "2",
                   "SLURMD_NODENAME": "nodeA", "SLURM_STEP_GPUS": "0", "ROCR_VISIBLE_DEVICES": "0", key: value}
    completed = subprocess.run(case.job.argv, cwd=case.directory, env=environment, capture_output=True, text=True, check=False)
    assert completed.returncode == 2 and "Native postrun runtime" in completed.stderr
    assert not (case.directory / "tasks").exists()
    assert not list(case.prepared.glob("native-started-*"))


@pytest.mark.parametrize("fault", ["missing", "extra", "task", "step", "restart", "host", "selectors", "scheduler", "prefix", "cache", "terminal", "verification", "rendezvous"])
@pytest.mark.parametrize("task_runtime", [(1, True), 2], indirect=True)
def test_rehashed_postrun_proofs_cannot_change_worker_or_step_binding(task_runtime, fault):
    case = task_runtime
    _, accepted = accept(case)
    task = case.resources["nodes"] - 1
    directory = case.directory / "tasks" / str(task)
    if fault == "missing":
        accepted["runtime_proofs"].pop(str(directory / "runtime/runtime.json"))
    elif fault == "extra":
        (case.directory / "tasks/2").mkdir()
    else:
        path = directory / "runtime/runtime.json"
        report = json.loads(path.read_text())
        if fault in {"task", "step", "restart", "host"}:
            key, value = {"task": ("task", task + 1), "step": ("step_id", "4"), "restart": ("restart_count", 1), "host": ("node_name", "other-node")}[fault]
            for name in ("runtime.json", "launch.json", "exit.json"):
                changed = directory / "runtime" / name
                value_record = json.loads(changed.read_text())
                value_record["task_identity"][key] = value
                save(changed, value_record)
                accepted["runtime_proofs"][str(changed)] = file_entry(changed)
        else:
            if fault == "selectors":
                report["inherited_selectors"]["ROCR_VISIBLE_DEVICES"] = "9"
            elif fault == "scheduler":
                report["scheduler"]["SLURM_PROCID"] = str(task + 1)
            elif fault == "cache":
                report["cache_environment"]["HOME"] = "/shared"
            elif fault == "rendezvous":
                report["component_rendezvous_port"] = "29532"
            else:
                path = (case.prepared / "execution/terminal.json" if fault == "terminal" else
                        directory / ("runtime/launch.json" if fault == "prefix" else "runtime-verification.json"))
                report = json.loads(path.read_text())
                if fault == "terminal":
                    report["step_id"] = "9"
                elif fault == "prefix":
                    report["argv"][1] = "TMPDIR=/shared"
                else:
                    report["scheduler_observation"] = "sha256:" + "0" * 64
            save(path, report)
            if str(path) in accepted["runtime_proofs"]:
                accepted["runtime_proofs"][str(path)] = file_entry(path)
    save(case.prepared / "execution/result.json", accepted)
    with pytest.raises((HubError, ValueError)):
        entry._completed_run(case.prepared, {"simulation": True, "pins": {}})


@pytest.mark.parametrize("token", ["HOME={stage_directory}/runtime/home", "TMPDIR=/shared/tmp", "UV_OFFLINE=1 UV_CACHE_DIR=/shared/cache"])
def test_task_prefix_preflight_rejects_shared_mutable_paths_without_creating_them(task_runtime, token):
    case = task_runtime
    prefix = ["/usr/bin/env", *token.split(), sys.executable]
    with pytest.raises(ValueError, match="escapes"):
        runtime.preflight_prefix(prefix, "training", sys.executable, case.manifest, case.directory, case.resources)
    assert not (case.directory / "tasks").exists()


def test_task_placeholder_is_constrained_to_the_inner_training_prefix(task_runtime):
    case = task_runtime
    bad = list(case.prefix)
    bad[bad.index("--stage-directory") + 1] = "{task_directory}"
    with pytest.raises(ValueError, match="fresh"):
        runtime.deferred_binding(bad, "training")
    for stage, token in (("audit", "{task_directory}"), ("training", "{task_directory[0]}")):
        with pytest.raises(ValueError, match="training-only|literal"):
            runtime._expand_prefix([token], stage, case.directory, case.directory / "tasks/0")


def test_runtime_failure_retains_each_task_exit_including_missing_worker(task_runtime):
    case = task_runtime
    path = case.directory / "tasks/0/runtime"
    path.mkdir(parents=True)
    save(path / "exit.json", {"exit_code": 17})
    message, details = entry._runtime_failure(case.directory, {"resources": case.resources, "exit_code": 17, "state": "failed"})
    assert "every task" in message and details["native_outcome_verified"] is False
    assert details["task_failures"]["0"]["runtime_exit_code"] == 17
    assert details["task_failures"]["1"]["runtime_exit_code"] is None


def test_inner_scheduler_and_real_hostname_are_independent_checks(task_runtime):
    case = task_runtime
    accept(case)
    path = case.directory / "tasks/0/runtime/launch.json"
    launch = json.loads(path.read_text())
    environment = {**launch["binding"]["scheduler"], "SLURMD_NODENAME": "different-host"}
    with pytest.raises(ValueError, match="hostname"):
        runtime._task_identity(environment, case.resources, "42", False)
    identity = runtime._task_identity(launch["binding"]["scheduler"], case.resources, "42", True)
    assert identity["hostname"] == os.uname().nodename and identity["node_name"] == "nodeA"


@pytest.mark.parametrize("fault", ["boolean-task", "boolean-exit", "inner-step"])
def test_worker_identity_uses_exact_types_and_is_observed_again_inside(task_runtime, fault):
    case = task_runtime
    receipt, _ = accept(case)
    directory = case.directory / "tasks/0/runtime"
    report, launch, completed = [json.loads((directory / name).read_text()) for name in ("runtime.json", "launch.json", "exit.json")]
    if fault == "boolean-task":
        launch["task_identity"]["task"] = False
    elif fault == "boolean-exit":
        completed["exit_code"] = False
    else:
        identity = {**report["task_identity"], "step_id": "9"}
        args = SimpleNamespace(stage="training", interpreter=sys.executable, interpreter_sha256=case.interpreter_hash)
        with pytest.raises(ValueError, match="Inner runtime"):
            runtime._inside(args, [], case.manifest, directory, identity)
        return
    with pytest.raises(ValueError, match="exact task identity"):
        runtime.verify_task_runtime(report, launch, completed, case.manifest, 0, receipt, case.terminal)


def test_container_task_binds_use_distinct_host_paths_with_shared_inner_aliases(task_runtime, tmp_path):
    case = task_runtime
    container, image = tmp_path / "apptainer", tmp_path / "runtime.sif"
    container.write_text("synthetic container binary")
    image.write_text("synthetic image bytes")
    manifest = deepcopy(case.manifest)
    manifest["pins"].update({str(path): file_entry(path) for path in (container, image)})
    prefix = [str(container), "exec", "--home", "{task_directory}/runtime/home:/home/task",
              "--bind", "{task_directory}/runtime/tmp:/task-tmp", str(image), "/usr/bin/env",
              "TMPDIR=/task-tmp", "VLLM_RPC_BASE_PATH=/task-tmp", sys.executable]
    expected = runtime.preflight_prefix(prefix, "training", sys.executable, manifest, case.directory, case.resources)
    assert all(row["HOME"] == "/home/task" and row["TMPDIR"] == "/task-tmp" for row in expected)
    assert len({row["HF_HOME"] for row in expected}) == 2
    assert not (case.directory / "tasks").exists()
    bad = [part.replace("{task_directory}", "{stage_directory}") for part in prefix]
    with pytest.raises(ValueError, match="fresh stage"):
        runtime.preflight_prefix(bad, "training", sys.executable, manifest, case.directory, case.resources)


def test_task_shape_and_scheduler_override_are_rejected_in_controller_preflight(task_runtime):
    case = task_runtime
    for stage, resources in ((case.directory, {"nodes": True}), (case.directory, {"nodes": 0}),
                             (case.directory.with_name("evaluation"), {"nodes": 2})):
        with pytest.raises(ValueError, match="positive integer|training-only"):
            runtime.runtime_directories(stage, resources)
    with pytest.raises(ValueError, match="scheduler/device"):
        runtime.preflight_prefix(["/usr/bin/env", "SLURMD_NODENAME=wrong", sys.executable], "training", sys.executable,
                                 case.manifest, case.directory, case.resources)


def test_shared_worker_host_cannot_be_presented_as_two_real_nodes(task_runtime):
    case = task_runtime
    hostname = os.uname().nodename.split(".")[0]
    hosts = [hostname + ".a", hostname + ".b"]
    case.manifest["simulation"] = False
    save(case.inputs, case.manifest)
    case.checked.pins[str(case.inputs)] = file_entry(case.inputs)
    case.job = replace(case.job, simulation=False,
                       env={**case.job.env, "HUB_POSTRUN_INPUTS_SHA256": file_entry(case.inputs)["sha256"]})
    root = case.backend.site.work_root
    (root / "scontrol.out").write_text(facts(NumNodes="2", NodeList=",".join(hosts), Restarts="0", NumCPUs="228",
        AllocTRES="cpu=228,mem=400G,node=2,gres/gpu=16", EndTime="2099-01-01T00:00:00"))
    save(root / "mode.json", {"hostnames": hosts, "node_environments": {str(task): {"SLURMD_NODENAME": host} for task, host in enumerate(hosts)}})
    case.terminal["node_names"] = hosts
    with pytest.raises(HubError, match="reuse an actual worker hostname"):
        case.checked.run(case.job)
    assert not (case.prepared / "execution/result.json").exists()
    assert (case.directory / "failure.json").is_file()


def test_multi_worker_failure_is_collected_without_hiding_the_other_task(task_runtime):
    case = task_runtime
    owner = Path(case.manifest["native_source_root"]) / "prime_rl/utils/run_prepared.py"
    owner.write_text(owner.read_text() + "raise SystemExit(9 if task == '1' else 0)\n")
    roots = {case.manifest["native_source_root"]: entry._inventory(owner.parents[2])}
    case.manifest["source_roots"] = roots
    case.checked.roots = roots
    save(case.inputs, case.manifest)
    case.checked.pins[str(case.inputs)] = file_entry(case.inputs)
    case.job = replace(case.job, env={**case.job.env, "HUB_POSTRUN_INPUTS_SHA256": file_entry(case.inputs)["sha256"]})
    with pytest.raises(HubError, match="every task"):
        case.checked.run(case.job)
    failure = json.loads((case.directory / "failure.json").read_text())
    assert failure["task_failures"]["0"]["runtime_exit_code"] == 0
    assert failure["task_failures"]["1"]["runtime_exit_code"] == 9
    assert (case.prepared / "execution/training-execution.json").is_file()


@pytest.mark.parametrize("task_runtime,native_exit,error_code", [
    (1, 7, "execution_terminal_timeout"),
    (1, 0, "execution_terminal_timeout"),
    (1, 7, "execution_config"),
], indirect=["task_runtime"])
def test_terminal_observation_failure_preserves_runtime_exit_without_relaunch(task_runtime, native_exit, error_code, monkeypatch):
    case = task_runtime
    owner = Path(case.manifest["native_source_root"]) / "prime_rl/utils/run_prepared.py"
    source = owner.read_text().replace("os.environ['SLURM_PROCID']", "os.environ.get('SLURM_PROCID', '0')")
    owner.write_text(source + f"raise SystemExit({native_exit})\n")
    roots = {case.manifest["native_source_root"]: entry._inventory(owner.parents[2])}
    case.manifest["source_roots"] = case.checked.roots = roots
    save(case.inputs, case.manifest)
    case.checked.pins[str(case.inputs)] = file_entry(case.inputs)
    case.job = replace(case.job, env={**case.job.env, "HUB_POSTRUN_INPUTS_SHA256": file_entry(case.inputs)["sha256"]})
    error = HubError(error_code, "pending" if error_code.endswith("timeout") else "identity mismatch",
                     str(case.directory), "Retain the original receipt and observations.")
    submissions, observations = [], []
    submit = case.backend.submit
    runtime_failure = entry._runtime_failure

    def fresh_failure(directory, receipt, **options):
        assert len(observations) == 1
        return runtime_failure(directory, receipt, **options)

    def once(job):
        submissions.append(job)
        return submit(job)

    def unavailable(job_id):
        observations.append(job_id)
        raise error

    monkeypatch.setattr(case.backend, "submit", once)
    monkeypatch.setattr(case.backend, "wait_terminal_step", unavailable)
    monkeypatch.setattr(entry, "_runtime_failure", fresh_failure)
    with pytest.raises(HubError) as caught:
        case.checked.run(case.job)
    assert len(submissions) == len(observations) == 1
    receipt = json.loads((case.directory / "receipt.json").read_text())
    assert receipt["exit_code"] == native_exit
    assert json.loads((case.prepared / "execution/training-execution.json").read_text()) == receipt
    failure = json.loads((case.directory / "failure.json").read_text())
    if native_exit:
        assert failure["runtime_exit_code"] == native_exit and failure["native_outcome_verified"] is False
    if native_exit and error_code == "execution_terminal_timeout":
        assert "Runtime process for training exited 7" in str(caught.value)
        assert "Terminal observation remains incomplete" in str(caught.value)
        assert caught.value.__cause__ is error
        assert failure["terminal_observation_error"] == error.as_dict()
    else:
        assert caught.value is error
    assert not (case.directory / "terminal.json").exists()
    assert not (case.prepared / "execution/result.json").exists()


@pytest.mark.parametrize("fault,message", [("task_symlink", "symlink"), ("manifest_override", "common immutable"),
                                           ("another_attempt", "common prepared attempt")])
def test_task_path_and_common_manifest_are_checked_before_claim(task_runtime, tmp_path, fault, message):
    case = task_runtime
    environment = {"PATH": os.defpath, "PYTHONPATH": case.manifest["native_source_root"], **case.job.env,
                   "SLURM_JOB_ID": "42", "SLURM_STEP_ID": "3", "SLURM_PROCID": "0", "SLURM_NODEID": "0", "SLURM_LOCALID": "0",
                   "SLURM_STEP_NUM_NODES": "2", "SLURM_STEP_NUM_TASKS": "2", "SLURM_CPUS_PER_TASK": "2",
                   "SLURMD_NODENAME": "nodeA", "SLURM_STEP_GPUS": "0", "ROCR_VISIBLE_DEVICES": "0"}
    argv = list(case.job.argv)
    destination = tmp_path / "foreign-tasks"
    destination.mkdir()
    if fault == "task_symlink":
        (case.directory / "tasks").symlink_to(destination, target_is_directory=True)
    elif fault == "manifest_override":
        argv[argv.index("--"):argv.index("--")] = ["--inputs", str(case.inputs)]
    else:
        case.manifest["attempt"] = str(tmp_path / "other-prepared")
        save(case.inputs, case.manifest)
        environment["HUB_POSTRUN_INPUTS_SHA256"] = file_entry(case.inputs)["sha256"]
    result = subprocess.run(argv, cwd=case.directory, env=environment, capture_output=True, text=True, check=False)
    assert result.returncode == 2 and message in result.stderr
    assert not list(destination.iterdir())
    assert not (case.directory / "tasks/0").exists()
    assert not list(case.prepared.glob("native-started-*"))


def test_multiple_workers_without_runtime_proofs_fail_before_backend_submission(task_runtime):
    case = task_runtime
    case.checked.interpreter = None
    with pytest.raises(HubError, match="pinned runtime adapter"):
        case.checked.run(case.job)
    assert not (case.directory / "receipt.json").exists()
    assert not (case.directory / "tasks").exists()


def test_component_port_survives_clean_container_environment_and_inner_checks(task_runtime, monkeypatch):
    case = task_runtime
    accept(case)
    directory = case.directory / "tasks/0/runtime"
    launch = json.loads((directory / "launch.json").read_text())
    report = json.loads((directory / "runtime.json").read_text())
    inherited = {**launch["binding"]["scheduler"], **launch["binding"]["inherited_selectors"],
                 "HUB_POSTRUN_INPUTS_SHA256": file_entry(case.inputs)["sha256"], "PRIME_RL_TRAINER_RDZV_PORT": "29531"}
    forwarded, binding = runtime._environment("training", directory, inherited, True, expected_resources=case.resources)
    assert forwarded["APPTAINERENV_PRIME_RL_TRAINER_RDZV_PORT"] == "29531"
    assert forwarded["SINGULARITYENV_PRIME_RL_TRAINER_RDZV_PORT"] == "29531"
    assert binding["component_rendezvous_port"] == report["component_rendezvous_port"] == "29531"
    monkeypatch.setenv("PRIME_RL_TRAINER_RDZV_PORT", "29532")
    args = SimpleNamespace(stage="training", interpreter=sys.executable, interpreter_sha256=case.interpreter_hash)
    with pytest.raises(ValueError, match="Inner trainer rendezvous"):
        runtime._inside(args, [], case.manifest, directory, report["task_identity"])
