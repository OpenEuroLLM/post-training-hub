"""Independent refusal cases for cross-host component completion joins."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from prelude_hub import prime_rl_component_completion as components
from prelude_hub.errors import HubError
from prepared_rl_fixture import digest, pin, save


@pytest.fixture
def case(tmp_path):
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    tasks = [{"task": 0, "role": "trainer", "trainer_ranks": [0, 1]},
             {"task": 1, "role": "trainer", "trainer_ranks": [2, 3]},
             {"task": 2, "role": "policy_orchestrator", "trainer_ranks": []}]
    plan = {"trainer_nodes": 2, "gpus_per_node": 2, "nodes": 3, "trainer_world_size": 4,
            "max_steps": 7, "parent_directory": str(tmp_path / "parent"),
            "policy_endpoint": "http://127.0.0.1:18000/v1", "tasks": tasks}
    names = {"bindings.json", "parent.json"} | {
        name + suffix for name in ("trainer", "orchestrator", "inference", "deployment")
        for suffix in (".template.toml", ".toml", ".effective.toml")}
    handoff = {"schema_version": 2, "kind": "prime_rl_component_preparation",
               "status": "native_component_plan_validated", "scope": "configuration_only",
               "execution_supported": True, "run_dir": str(prepared / "run"),
               "files": dict.fromkeys(names, "a" * 64), "plan": plan}
    save(prepared / "handoff.json", handoff)
    report = {"plan": plan, "prepared": {"handoff": pin(prepared / "handoff.json")},
              "source": {"content_sha256": "b" * 64}, "parent": {"content_sha256": "c" * 64},
              "observation_id": "unique-observation", "readback_config": None, "task_receipts": []}
    binding = {"prepared_handoff_sha256": report["prepared"]["handoff"]["sha256"],
               "source_content_sha256": "b" * 64, "parent_content_sha256": "c" * 64,
               "plan_sha256": digest(plan)}
    common = {"binding": binding, "observation_id": report["observation_id"]}
    step = {"nodes": 3, "job_id": 42, "step_id": 7, "restart_count": 0, "rdzv_port": 29531}
    bootstrap = {**common, "step": step, "source": report["source"], "parent": report["parent"],
                 "readback_config": None}
    launch = {**common, "step": step, "rdzv_endpoint": "node0:29531", "tasks": []}
    preflights, lifecycles = [], []
    for task in tasks:
        index = task["task"]
        host = f"node{index}"
        selected = {"trainer": [0, 1]} if index < 2 else {"inference": [0], "orchestrator": []}
        preflight = {**common, "scheduler": {**step, "task": index, "node": index,
                     "local_task": 0, "hostname": host + ".example", "node_name": host},
                     "role": task["role"], "source": report["source"], "parent": report["parent"],
                     "assigned_devices": [0, 1], "selected_devices": selected,
                     "runtime": {"python_executable": "/python"}, "inherited_selectors": {"ROCR_VISIBLE_DEVICES": "0,1"}}
        save(prepared / "execution/training/tasks" / str(index) / "runtime/runtime.json", {
            "interpreter": "/python", "declared_interpreter": "/python",
            "component_rendezvous_port": "29531",
            "inherited_selectors": preflight["inherited_selectors"],
            "task_identity": {"task": index, "hostname": host + ".example", "node_name": host,
                              "nodes": 3, "local_rank": 0, "allocation_id": "42", "step_id": "7", "restart_count": 0}})
        directory = prepared / "component-execution/tasks" / str(index)
        save(directory / "preflight.json", preflight)
        commands = {name: ["/python", "-m", name, "@", str(prepared / (name + ".toml"))]
                    for name in selected}
        lifecycle = {**common, "task": index, "preflight": pin(directory / "preflight.json"),
                     "status": "stopped", "failure": None, "components": {
                         name: {"command": command, "owned_processes_stopped": True,
                                "cleanup_error": None, "exit_code": -15 if name == "inference" else 0,
                                "intentional_shutdown": name == "inference"}
                         for name, command in commands.items()}}
        save(directory / "lifecycle.json", lifecycle)
        preflights.append(preflight)
        lifecycles.append(lifecycle)
        report["task_receipts"].append({"task": index, "preflight": pin(directory / "preflight.json"),
                                         "lifecycle": pin(directory / "lifecycle.json")})
        launch["tasks"].append({**task, "hostname": host + ".example",
                                 "preflight": pin(directory / "preflight.json"), "commands": commands})
    control = prepared / "component-execution"
    save(control / "bootstrap.json", bootstrap)
    save(control / "launch.json", launch)
    report.update(bootstrap=pin(control / "bootstrap.json"), launch=pin(control / "launch.json"))
    global_lifecycle = {**common, "outcome": "awaiting_independent_completion_checks",
                        "native_exit_code": 0, "owned_processes_stopped": True,
                        "cleanup_error": None, "final_drain_error": None,
                        "task_receipts": report["task_receipts"], "launch": report["launch"]}
    save(prepared / "run-lifecycle.json", global_lifecycle)
    report["lifecycle"] = pin(prepared / "run-lifecycle.json")
    receipt = {"backend": "slurm-allocation", "simulation": True, "resources": {"nodes": 3, "gpus": 2},
               "scheduler": {"step": {"job_id": "42", "step_id": "7", "restart_count": 0,
                   "node_count": 3, "nodes": [{"node_id": i, "node_name": f"node{i}", "gpu_ids": ["0", "1"]}
                                               for i in range(3)]}}}
    return {"prepared": prepared, "handoff": handoff, "report": report, "preflights": preflights,
            "lifecycles": lifecycles, "global_lifecycle": global_lifecycle,
            "bootstrap": bootstrap, "launch": launch, "receipt": receipt,
            "terminal": {"node_names": ["node2", "node1", "node0"]}}


def refresh(case):
    """Retain internally consistent claims; tests must reject semantic mismatches."""
    report, prepared = case["report"], case["prepared"]
    for index, (preflight, local) in enumerate(zip(case["preflights"], case["lifecycles"], strict=True)):
        root = prepared / "component-execution/tasks" / str(index)
        save(root / "preflight.json", preflight)
        local["preflight"] = pin(root / "preflight.json")
        save(root / "lifecycle.json", local)
        report["task_receipts"][index].update(preflight=local["preflight"], lifecycle=pin(root / "lifecycle.json"))
        case["launch"]["tasks"][index]["preflight"] = local["preflight"]
    for key in ("bootstrap", "launch"):
        path = prepared / "component-execution" / (key + ".json")
        save(path, case[key])
        report[key] = pin(path)
    case["global_lifecycle"]["launch"] = report["launch"]
    save(prepared / "run-lifecycle.json", case["global_lifecycle"])
    report["lifecycle"] = pin(prepared / "run-lifecycle.json")


def check(case):
    def read(record):
        assert pin(record["path"]) == record
        return json.loads(Path(record["path"]).read_text())
    components.lifecycle(case["report"], case["prepared"], read, case["receipt"], case["terminal"],
                         lambda path: json.loads(path.read_text()))


def test_each_task_and_same_local_device_ids_on_distinct_hosts_are_required(case):
    assert components.preparation(case["handoff"], case["prepared"])["trainer_world_size"] == 4
    check(case)


def real_commands(case):
    case["receipt"]["simulation"] = False
    for index, local in enumerate(case["lifecycles"]):
        for name, child in local["components"].items():
            module = "prime_rl.trainer.rl.train" if name == "trainer" else f"prime_rl.entrypoints.{name}"
            command = ["/python", "-m", module, "@", str(case["prepared"] / (name + ".toml"))]
            if name == "trainer":
                command[1:1] = ["-m", "torch.distributed.run", "--nnodes=2", "--nproc-per-node=2",
                               f"--node-rank={index}", "--rdzv-backend=static",
                               "--rdzv-endpoint=" + case["launch"]["rdzv_endpoint"],
                               "--rdzv-id=" + case["report"]["observation_id"], "--max-restarts=0"]
            child["command"] = command
            case["launch"]["tasks"][index]["commands"][name] = command


@pytest.mark.parametrize("fault", [None, "shim", "interpreter", "config", "launcher", "extra_argument",
    "nnodes", "nproc-per-node", "node-rank", "rdzv-backend", "rdzv-endpoint", "rdzv-id", "max-restarts", "extra_trainer_argument"])
def test_real_components_cannot_promote_shim_or_other_commands(case, fault):
    real_commands(case)
    command = case["lifecycles"][0]["components"]["trainer"]["command"]
    if fault == "shim":
        command[-3] = "synthetic.trainer"
    elif fault == "interpreter":
        command[0] = "/other/python"
    elif fault == "config":
        command[-1] = str(case["prepared"] / "other.toml")
    elif fault == "launcher":
        command[2] = "custom.launcher"
    elif fault == "extra_argument":
        case["lifecycles"][2]["components"]["inference"]["command"].insert(1, "-B")
    elif fault == "extra_trainer_argument":
        command.insert(3, "--standalone")
    elif fault is not None:
        index = next(i for i, value in enumerate(command) if value.startswith("--" + fault + "="))
        command[index] = "--" + fault + "=changed"
    refresh(case)
    if fault:
        with pytest.raises(HubError, match="native module"):
            check(case)
    else:
        check(case)


@pytest.mark.parametrize("fault", [None, "missing_component", "path", "deployment", "boolean_deployment", "output", "workers"])
def test_standalone_configs_keep_native_component_output_paths(case, fault):
    import tomllib
    prepared, plan = case["prepared"], case["handoff"]["plan"]
    bundle = {"components": {}}
    documents = {"deployment": {
        "type": "multi_node", "num_train_nodes": 2, "gpus_per_node": 2,
        "num_infer_nodes": 1, "num_infer_replicas": 1, "orchestrator_on_inference": True}}
    for name, suffix in (("trainer", ""), ("orchestrator", "/run_default"), ("inference", "/inference")):
        documents[name] = {"output_dir": str(prepared / "run") + suffix,
                           "max_steps": 7, "num_train_workers": 4,
                           "model": {"name": plan["parent_directory"]}}
    if fault == "deployment":
        documents["deployment"]["num_infer_replicas"] = 2
    elif fault == "boolean_deployment":
        documents["deployment"]["num_infer_nodes"] = True
    elif fault == "output":
        documents["orchestrator"]["output_dir"] = str(prepared / "run")
    elif fault == "workers":
        documents["orchestrator"]["num_train_workers"] = 3
    for name, document in documents.items():
        text = "".join(f'{key} = {json.dumps(value).lower() if isinstance(value, bool) else json.dumps(value)}\n'
                       for key, value in document.items() if not isinstance(value, dict))
        if "model" in document:
            text += '[model]\nname = ' + json.dumps(document["model"]["name"]) + '\n'
        records = {}
        for key, suffix in (("submitted_config", ".toml"), ("effective_config", ".effective.toml")):
            path = prepared / (name + suffix)
            path.write_text(text)
            records[key] = pin(path)
        bundle["components"][name] = records
    if fault == "missing_component":
        del bundle["components"]["inference"]
    elif fault == "path":
        bundle["components"]["inference"]["effective_config"]["path"] = str(prepared / "trainer.effective.toml")
    def read(record, *, toml):
        assert toml and pin(record["path"]) == record
        return tomllib.loads(Path(record["path"]).read_text())
    if fault:
        with pytest.raises(HubError):
            components.configurations(prepared, bundle, case["handoff"], read)
    else:
        actual, actual_plan = components.configurations(prepared, bundle, case["handoff"], read)
        assert actual == documents and actual_plan == plan


@pytest.mark.parametrize("fault", ["schema", "capability", "file", "nodes", "ranks", "tasks", "relocated"])
def test_preparation_refuses_unsupported_or_ambiguous_layout_before_launch(case, fault):
    handoff = deepcopy(case["handoff"])
    if fault == "schema":
        handoff["schema_version"] = True
    elif fault == "capability":
        handoff["execution_supported"] = False
    elif fault == "file":
        del handoff["files"]["parent.json"]
    elif fault in ("nodes", "ranks"):
        handoff["plan"]["nodes" if fault == "nodes" else "trainer_world_size"] += 1
    elif fault == "tasks":
        handoff["plan"]["tasks"][1]["trainer_ranks"] = [0, 1]
    else:
        handoff["run_dir"] = str(case["prepared"].parent / "another")
    with pytest.raises(HubError):
        components.preparation(handoff, case["prepared"])


@pytest.mark.parametrize("fault", ["binding", "failed", "source", "backend", "terminal", "resources",
    "step", "host", "rank", "physical_gpu", "child_gpu", "local_failure", "survivor", "exit", "shutdown",
    "runtime_interpreter", "runtime_devices"])
def test_rehashed_worker_claims_do_not_override_other_workers_or_scheduler(case, fault):
    preflight, local = case["preflights"][1], case["lifecycles"][1]
    if fault == "binding":
        case["bootstrap"]["observation_id"] = "other"
    elif fault == "failed":
        case["global_lifecycle"]["cleanup_error"] = "remaining trainer"
    elif fault == "source":
        preflight["source"] = {"content_sha256": "f" * 64}
    elif fault == "backend":
        case["receipt"]["backend"] = "local"
    elif fault == "terminal":
        case["terminal"]["node_names"] = ["node0", "node1", "node1"]
    elif fault == "resources":
        case["receipt"]["resources"]["nodes"] = 2
    elif fault == "step":
        case["receipt"]["scheduler"]["step"]["restart_count"] = 1
    elif fault == "host":
        preflight["scheduler"]["hostname"] = "node0.example"
    elif fault == "rank":
        case["launch"]["tasks"][1]["trainer_ranks"] = [0, 1]
    elif fault == "physical_gpu":
        preflight["assigned_devices"] = [1, 2]
    elif fault == "child_gpu":
        preflight["selected_devices"]["trainer"] = [0]
    elif fault == "local_failure":
        local["failure"] = "trainer interrupted"
    elif fault == "survivor":
        local["components"]["trainer"]["owned_processes_stopped"] = False
    elif fault == "exit":
        local["components"]["trainer"]["exit_code"] = 1
    elif fault == "shutdown":
        local["components"]["trainer"]["intentional_shutdown"] = True
    elif fault == "runtime_interpreter":
        preflight["runtime"]["python_executable"] = "/another/python"
    else:
        preflight["inherited_selectors"]["ROCR_VISIBLE_DEVICES"] = "3,4"
    refresh(case)
    with pytest.raises(HubError):
        check(case)


@pytest.mark.parametrize("fault", ["task_receipt", "scheduler_task", "scheduler_node", "local_rank", "local_task",
    "placement_task", "trainer_rank", "selected_device", "launch_restart", "plan_task"])
def test_boolean_aliases_cannot_join_integer_component_identities(case, fault):
    if fault == "task_receipt":
        case["report"]["task_receipts"][0]["task"] = False
    elif fault in {"scheduler_task", "scheduler_node", "local_rank"}:
        key = {"scheduler_task": "task", "scheduler_node": "node", "local_rank": "local_task"}[fault]
        case["preflights"][0]["scheduler"][key] = False
    elif fault == "local_task":
        case["lifecycles"][0]["task"] = False
    elif fault == "placement_task":
        case["launch"]["tasks"][0]["task"] = False
    elif fault == "trainer_rank":
        case["launch"]["tasks"][0]["trainer_ranks"] = [False, True]
    elif fault == "selected_device":
        case["preflights"][0]["selected_devices"]["trainer"] = [False, True]
    elif fault == "launch_restart":
        case["launch"]["step"] = {**case["launch"]["step"], "restart_count": False}
    else:
        case["report"]["plan"] = deepcopy(case["report"]["plan"])
        case["report"]["plan"]["tasks"][0]["task"] = False
    refresh(case)
    with pytest.raises(HubError):
        check(case)


@pytest.mark.parametrize("fault", ["endpoint", "port", "missing_runtime_port", "invalid_runtime_port", "boolean_port"])
def test_native_rendezvous_must_match_task_zero_and_every_runtime_proof(case, fault):
    if fault == "endpoint":
        case["launch"]["rdzv_endpoint"] = "unrelated-host:29531"
    elif fault in {"port", "boolean_port"}:
        port = 29532 if fault == "port" else True
        case["bootstrap"]["step"]["rdzv_port"] = port
        case["launch"]["step"]["rdzv_port"] = port
        case["launch"]["rdzv_endpoint"] = f"node0:{port}"
        for preflight in case["preflights"]:
            preflight["scheduler"]["rdzv_port"] = port
    else:
        path = case["prepared"] / "execution/training/tasks/1/runtime/runtime.json"
        report = json.loads(path.read_text())
        if fault == "missing_runtime_port":
            report.pop("component_rendezvous_port")
        else:
            report["component_rendezvous_port"] = "invalid"
        save(path, report)
    refresh(case)
    with pytest.raises(HubError):
        check(case)


@pytest.mark.parametrize("host,port", [("node0", "29531"), ("node0.cluster", "029531"), ("127.0.0.1", "65535")])
def test_native_rendezvous_preserves_supported_host_spelling_and_authored_port(case, host, port):
    case["receipt"]["scheduler"]["step"]["nodes"][0]["node_name"] = host
    case["terminal"]["node_names"] = [host, "node1", "node2"]
    case["preflights"][0]["scheduler"].update(hostname=host, node_name=host)
    case["launch"]["tasks"][0]["hostname"] = host
    case["bootstrap"]["step"]["rdzv_port"] = int(port)
    case["launch"]["step"]["rdzv_port"] = int(port)
    case["launch"]["rdzv_endpoint"] = f"{host}:{int(port)}"
    for index, preflight in enumerate(case["preflights"]):
        preflight["scheduler"]["rdzv_port"] = int(port)
        path = case["prepared"] / f"execution/training/tasks/{index}/runtime/runtime.json"
        report = json.loads(path.read_text())
        report["component_rendezvous_port"] = port
        if index == 0:
            report["task_identity"].update(hostname=host, node_name=host)
        save(path, report)
    real_commands(case)
    refresh(case)
    check(case)
