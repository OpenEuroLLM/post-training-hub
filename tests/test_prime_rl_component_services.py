"""Exact metadata joins for native replicas and a frozen judge; synthetic fixtures."""

from copy import deepcopy
import hashlib
import json
import tomllib

import pytest

from prelude_hub import prime_rl_component_completion as components
from prelude_hub import prime_rl_run as runner
from prelude_hub.errors import HubError
from prelude_hub.execution_evidence import synthetic_allocation
from prepared_rl_fixture import digest, inventory, pin, save
from test_prime_rl_component_completion import case as case, check, refresh
from test_prime_rl_component_boundaries import complete_component as complete_component, read_component
from test_execution_gpu_slurm import cluster as cluster
from test_prime_rl_component_run import component_case as component_case


def toml(value, prefix=""):
    lines = [f"{key} = {json.dumps(item)}" for key, item in value.items() if not isinstance(item, dict)]
    for key, item in value.items():
        if isinstance(item, dict):
            name = prefix + key
            lines += [f"[{name}]", toml(item, name + ".")]
    return "\n".join(lines) + "\n"


def retain(case):
    report, prepared = case["report"], case["prepared"]
    refresh(case)
    for task, ready in case["ready"].items():
        ready["launch"] = report["launch"]
        path = prepared / f"component-execution/tasks/{task}/services-ready.json"
        save(path, ready)
        report["task_receipts"][task]["services_ready"] = pin(path)
    save(prepared / "run-lifecycle.json", case["global_lifecycle"])
    report["lifecycle"] = pin(prepared / "run-lifecycle.json")
    save(prepared / "run-completion.json", report)
    save(prepared / "execution/receipt.json", case["receipt"])
    save(prepared / "execution/terminal.json", case["terminal"])


def services(case, *, replicas=3, per_node=2, judge=True, bf16=True):
    prepared, report, plan = case["prepared"], case["report"], case["handoff"]["plan"]
    case["terminal"] = json.loads((prepared / "execution/terminal.json").read_text())
    policy_nodes = (replicas + per_node - 1) // per_node
    plan["nodes"] = 2 + policy_nodes + int(judge)
    policy_rows = [{"name": "inference" if replicas == 1 else f"inference-{i}",
                    "task": 2 + i // per_node, "gpu": i % per_node,
                    "endpoint": f"http://node{2 + i // per_node}:{18000 + i % per_node}/v1", "port": 18000 + i % per_node}
                   for i in range(replicas)]
    plan["policy_endpoint"] = policy_rows[0]["endpoint"]
    if replicas > 1:
        plan["policies"] = policy_rows
    plan["tasks"] = plan["tasks"][:3] + [{"task": i, "role": "policy", "trainer_ranks": []}
                                         for i in range(3, 2 + policy_nodes)]
    report["judge_parent"] = None
    if judge:
        model = prepared.parent / "judge-parent"
        model.mkdir()
        (model / "model.safetensors").write_bytes(b"synthetic frozen judge")
        report["judge_parent"] = inventory(model)
        save(prepared / "judge-parent.json", report["judge_parent"])
        plan["judge"] = {"task": plan["nodes"] - 1, "endpoint": f"http://node{plan['nodes'] - 1}:19000",
                         "model": str(model), "gpus": 2}
        plan["tasks"].append({"task": plan["judge"]["task"], "role": "judge", "trainer_ranks": []})
    configs = {name: tomllib.loads((prepared / (name + ".toml")).read_text())
               for name in ("trainer", "orchestrator", "inference", "deployment")}
    configs["deployment"].update(num_infer_replicas=replicas, policy_replicas_per_node=per_node)
    options = {**{key: digest(key) for key in ("provider_sha256", "interface_sha256", "trainer_runtime_sha256", "sampler_runtime_sha256")},
               "blas_preference": "cublas", "sampler_linear": "torch"} if bf16 else "None"
    configs["trainer"]["native_bf16"] = configs["inference"]["native_bf16"] = options
    configs["inference"]["parallel"] = {"tp": 1, "dp": 1}
    configs["orchestrator"]["model"]["client"] = {"base_url": [p["endpoint"] for p in policy_rows],
                                                   "request_drain_replicas": replicas}
    for policy in plan.get("policies", []):
        configs[policy["name"]] = {**deepcopy(configs["inference"]), "server": {"port": policy["port"]},
                                   "output_dir": str(prepared / "run" / policy["name"])}
    if judge:
        configs["judge"] = {"output_dir": str(prepared / "run/judge"), "model": {"name": plan["judge"]["model"]},
                            "parallel": {"tp": 2, "dp": 1}, "server": {"port": 19000}}
    records, names = {}, {"bindings.json", "parent.json"} | ({"judge-parent.json"} if judge else set())
    for name, config in configs.items():
        suffixes = (".toml", ".effective.toml") + (() if name.startswith("inference-") else (".template.toml",))
        for suffix in suffixes:
            (prepared / (name + suffix)).write_text(toml(config))
            names.add(name + suffix)
        records[name] = {"submitted_config": pin(prepared / (name + ".toml")),
                         "effective_config": pin(prepared / (name + ".effective.toml"))}
    case["handoff"]["files"] = {name: pin(prepared / name)["sha256"] for name in names}
    save(prepared / "handoff.json", case["handoff"])
    report["prepared"].update(handoff=pin(prepared / "handoff.json"), files=case["handoff"]["files"], components=records)
    report["configured"].update(policy_replicas=replicas, native_bf16=options if bf16 else None)
    binding = {"prepared_handoff_sha256": report["prepared"]["handoff"]["sha256"],
               "source_content_sha256": report["source"]["content_sha256"],
               "parent_content_sha256": report["parent"]["content_sha256"], "plan_sha256": digest(plan),
               "judge_parent_sha256": digest(report["judge_parent"])}
    common = {"binding": binding, "observation_id": report["observation_id"]}
    service_preflight, service_local = deepcopy(case["preflights"][2]), deepcopy(case["lifecycles"][2])
    case["preflights"], case["lifecycles"] = case["preflights"][:2], case["lifecycles"][:2]
    case["launch"]["tasks"], report["task_receipts"], case["ready"] = [], [], {}
    for task in plan["tasks"]:
        index = task["task"]
        if index >= 2:
            case["preflights"].append(deepcopy(service_preflight))
            case["lifecycles"].append(deepcopy(service_local))
        preflight, local = case["preflights"][index], case["lifecycles"][index]
        preflight.update(common, role=task["role"])
        preflight["scheduler"].update(nodes=plan["nodes"], task=index, node=index,
                                       hostname=f"node{index}.example", node_name=f"node{index}")
        selected = ({"trainer": [0, 1]} if index < 2 else
                    {p["name"]: [p["gpu"]] for p in policy_rows if p["task"] == index})
        if index == 2:
            selected["orchestrator"] = []
        if judge and index == plan["judge"]["task"]:
            selected["judge"] = [0, 1]
        preflight["selected_devices"] = selected
        commands = {name: ["/python", "-m", name, "@", str(prepared / (name + ".toml"))] for name in selected}
        local.update(common, task=index, components={})
        ready = {**common, "services": {}}
        for child_index, (name, command) in enumerate(commands.items()):
            serving = name.startswith("inference") or name == "judge"
            pid = 1000 + index * 10 + child_index
            local["components"][name] = {"command": command, "owned_processes_stopped": True,
                "cleanup_error": None, "exit_code": -15 if serving else 0, "intentional_shutdown": serving,
                "owned_processes": {str(pid): 1234}}
            if name == "judge":
                ready["services"][name] = {"endpoint": plan["judge"]["endpoint"], "model": plan["judge"]["model"]}
            elif name.startswith("inference"):
                policy = next(p for p in policy_rows if p["name"] == name)
                ready["services"][name] = {"engine_id": "engine-" + name, "endpoint": policy["endpoint"],
                                           "frontend": {"host": f"node{index}.example", "pid": pid}}
        if index >= 2:
            case["ready"][index] = ready
        case["launch"]["tasks"].append({**task, "hostname": preflight["scheduler"]["hostname"], "commands": commands})
        report["task_receipts"].append({"task": index})
        runtime = prepared / f"execution/training/tasks/{index}/runtime/runtime.json"
        template = json.loads((prepared / "execution/training/tasks/0/runtime/runtime.json").read_text())
        template["task_identity"].update(task=index, nodes=plan["nodes"], hostname=f"node{index}.example", node_name=f"node{index}")
        save(runtime, template)
    case["global_lifecycle"].update(common, task_receipts=report["task_receipts"])
    for document in (case["bootstrap"], case["launch"]):
        document.update(common)
        document["step"]["nodes"] = plan["nodes"]
    closed = [{"engine_id": "engine-" + p["name"], "terminal_closure_receipt": digest([p["name"], "closure"]),
               "terminal_acknowledgement_receipt": digest([p["name"], "ack"])} for p in policy_rows]
    report["observation"]["request_consistency"] = {"engines": closed} if replicas > 1 else closed[0]
    bf16_record = {"qualification": "unassessed", "trainer_receipts": [digest("trainer")], "sampler_receipts": [digest("sampler")]}
    report["native_bf16"] = ({"qualification": "unassessed", "replicas": {r["engine_id"]: deepcopy(bf16_record) for r in closed}}
                              if replicas > 1 else bf16_record) if bf16 else None
    receipt = case["receipt"]
    receipt["resources"]["nodes"] = plan["nodes"]
    receipt["scheduler"]["step"].update(node_count=plan["nodes"], nodes=[
        {"node_id": i, "node_name": f"node{i}", "gpu_ids": ["0", "1"]} for i in range(plan["nodes"])])
    receipt["input_ids"] = ["sha256:" + p["sha256"] for p in [report["prepared"]["handoff"],
                             *(p for row in records.values() for p in row.values())]]
    receipt["allocation"] = synthetic_allocation(receipt, requested=[], allocated=[], consumed=[])
    case["terminal"]["node_names"] = [f"node{i}" for i in range(plan["nodes"])]
    retain(case)
    return case


@pytest.mark.parametrize("replicas,per_node,judge,bf16", [(1, 1, True, False), (1, 1, False, True),
    (2, 2, False, False), (3, 2, True, True), (2, 1, True, True)])
def test_full_reader_preserves_new_service_configs_and_bound_rosters(complete_component, replicas, per_node, judge, bf16):
    case = services(complete_component, replicas=replicas, per_node=per_node, judge=judge, bf16=bf16)
    result = read_component(case)
    assert result["simulation"] is True and result["summary"]["qualification"] == "unassessed"
    expected = {str(case["prepared"] / f"component-execution/tasks/{task}/services-ready.json") for task in case["ready"]}
    assert expected <= result["pins"].keys()
    assert ("judge" in result["config"]) is judge


@pytest.mark.parametrize("fault", ["engine", "endpoint", "frontend", "pid", "sibling_pid", "duplicate_engine", "ready_population",
    "ready_binding", "ready_observation", "ready_launch", "ready_path", "judge_model", "configured_count", "closed_engine", "missing_closure",
    "bf16_engine", "bf16_trainer", "surviving_judge", "failed_policy", "unintentional_judge"])
def test_rehashed_service_claims_cannot_override_ownership_or_closure(complete_component, fault):
    case = services(complete_component)
    ready = case["ready"][2]
    first = ready["services"]["inference-0"]
    if fault == "engine":
        first["engine_id"] = "foreign"
    elif fault == "endpoint":
        first["endpoint"] = "http://unowned:18000/v1"
    elif fault == "frontend":
        first["frontend"]["host"] = "another-host"
    elif fault == "pid":
        first["frontend"]["pid"] = 99999
    elif fault == "sibling_pid":
        first["frontend"]["pid"] = ready["services"]["inference-1"]["frontend"]["pid"]
    elif fault == "duplicate_engine":
        ready["services"]["inference-1"]["engine_id"] = first["engine_id"]
    elif fault == "ready_population":
        ready["services"].pop("inference-1")
    elif fault == "ready_binding":
        ready["binding"] = {}
    elif fault == "ready_observation":
        ready["observation_id"] = "other"
    elif fault == "judge_model":
        case["ready"][4]["services"]["judge"]["model"] = "/other-model"
    elif fault == "configured_count":
        case["report"]["configured"]["policy_replicas"] = 2
    elif fault == "closed_engine":
        case["report"]["observation"]["request_consistency"]["engines"][0]["engine_id"] = "foreign"
    elif fault == "missing_closure":
        case["report"]["observation"]["request_consistency"]["engines"][0]["terminal_closure_receipt"] = None
    elif fault == "bf16_engine":
        case["report"]["native_bf16"]["replicas"].pop("engine-inference-0")
    elif fault == "bf16_trainer":
        case["report"]["native_bf16"]["replicas"]["engine-inference-0"]["trainer_receipts"] = ["other"]
    elif fault == "surviving_judge":
        case["lifecycles"][4]["components"]["judge"]["owned_processes_stopped"] = False
    elif fault == "failed_policy":
        case["lifecycles"][3]["components"]["inference-2"]["exit_code"] = 4
    elif fault == "unintentional_judge":
        case["lifecycles"][4]["components"]["judge"]["intentional_shutdown"] = False
    retain(case)
    if fault == "ready_path":
        case["report"]["task_receipts"][2]["services_ready"]["path"] = str(case["prepared"] / "other.json")
        save(case["prepared"] / "run-completion.json", case["report"])
    elif fault == "ready_launch":
        ready["launch"] = {"path": "another-launch"}
        path = case["prepared"] / "component-execution/tasks/2/services-ready.json"
        save(path, ready)
        case["report"]["task_receipts"][2]["services_ready"] = pin(path)
        save(case["prepared"] / "run-lifecycle.json", case["global_lifecycle"])
        case["report"]["lifecycle"] = pin(case["prepared"] / "run-lifecycle.json")
        save(case["prepared"] / "run-completion.json", case["report"])
    with pytest.raises(HubError):
        read_component(case)


@pytest.mark.parametrize("fault", ["empty", "name", "gpu", "duplicate", "port", "task", "judge_gpu", "missing_file"])
def test_service_layout_refusals_before_execution(complete_component, fault):
    case = services(complete_component)
    plan = case["handoff"]["plan"]
    if fault == "empty":
        plan["policies"] = []
    elif fault == "name":
        plan["policies"][0]["name"] = "unowned"
    elif fault == "gpu":
        plan["policies"][0]["gpu"] = True
    elif fault == "duplicate":
        plan["policies"][1].update(endpoint=plan["policies"][0]["endpoint"], port=18000, gpu=0)
    elif fault == "port":
        plan["policies"][0]["port"] = 18001
    elif fault == "task":
        plan["policies"][2]["task"] = 4
    elif fault == "judge_gpu":
        plan["judge"]["gpus"] = 3
    else:
        case["handoff"]["files"].pop("inference-0.effective.toml")
    with pytest.raises(HubError):
        components.preparation(case["handoff"], case["prepared"])


@pytest.mark.parametrize("name,field,value", [
    ("deployment", "policy_replicas_per_node", 1),
    ("inference-0", "model", {"name": "/another-parent"}),
    ("judge", "parallel", {"tp": 1, "dp": 1}),
    ("judge", "parallel", {"tp": -2, "dp": -1}),
    ("judge", "server", {"port": 18000}),
    ("orchestrator", "model", {"name": "/parent", "client": {"base_url": [], "request_drain_replicas": 1}}),
])
def test_rehashed_native_configs_must_match_prepared_services(complete_component, name, field, value):
    case = services(complete_component)
    path = case["prepared"] / (name + ".effective.toml")
    config = tomllib.loads(path.read_text())
    config[field] = value
    path.write_text(toml(config))
    case["report"]["prepared"]["components"][name]["effective_config"] = pin(path)

    def read(record, *, toml):
        assert toml
        return tomllib.loads((case["prepared"] / record["path"]).read_text())

    with pytest.raises(HubError):
        components.configurations(case["prepared"], case["report"]["prepared"], case["handoff"], read)


@pytest.mark.parametrize("fault", ["parent", "trainer_ready", "absent_bf16", "unconfigured_bf16"])
def test_parent_readiness_and_native_command_requirements(complete_component, fault):
    case = services(complete_component, bf16=fault != "unconfigured_bf16")
    if fault == "parent":
        case["report"]["judge_parent"]["directory"] = "/different-parent"
    elif fault == "trainer_ready":
        case["report"]["task_receipts"][0]["services_ready"] = case["report"]["task_receipts"][2]["services_ready"]
    elif fault == "absent_bf16":
        case["report"]["native_bf16"] = None
    elif fault == "unconfigured_bf16":
        case["report"]["native_bf16"] = {}
    retain(case)
    with pytest.raises(HubError):
        read_component(case)


@pytest.mark.parametrize("fault", [None, "policy_config", "judge_module", "policy_override"])
def test_real_service_commands_use_only_their_pinned_native_configs(complete_component, fault):
    case = services(complete_component)
    case["receipt"]["simulation"] = False
    for task, local in enumerate(case["lifecycles"]):
        for name, child in local["components"].items():
            module = ("prime_rl.trainer.rl.train" if name == "trainer" else
                      "prime_rl.entrypoints.orchestrator" if name == "orchestrator" else "prime_rl.entrypoints.inference")
            args = (["-m", "torch.distributed.run", "--nnodes=2", "--nproc-per-node=2", f"--node-rank={task}",
                     "--rdzv-backend=static", "--rdzv-endpoint=node0:29531", "--rdzv-id=unique-observation",
                     "--max-restarts=0"] if name == "trainer" else [])
            command = ["/python", *args, "-m", module, "@", str(case["prepared"] / (name + ".toml"))]
            if fault == "policy_config" and name == "inference-0":
                command[-1] = str(case["prepared"] / "inference.toml")
            if fault == "judge_module" and name == "judge":
                command[-3] = "prime_rl.entrypoints.judge"
            if fault == "policy_override" and name == "inference-0":
                command += ["--server.port", "19000"]
            child["command"] = case["launch"]["tasks"][task]["commands"][name] = command
    retain(case)
    if fault:
        with pytest.raises(HubError, match="native module"):
            check(case)
    else:
        check(case)


@pytest.mark.parametrize("fault", ["missing_parent", "missing_ready", "wrapped_singleton", "mixed_wrapper", "wrong_bf16_config",
    "process_string", "missing_frontend", "bad_frontend", "bad_service_map", "bad_bf16_map", "bad_bf16_entry", "bad_closure_entry"])
def test_new_service_records_reject_ambiguous_or_malformed_shapes(complete_component, fault):
    multi = fault in ("missing_parent", "bad_bf16_map", "bad_bf16_entry", "bad_closure_entry", "mixed_wrapper")
    case = services(complete_component, replicas=2 if multi else 1, per_node=2 if multi else 1, judge=False)
    ready = case["ready"][2]
    if fault == "missing_parent":
        case["report"].pop("judge_parent")
    elif fault == "wrapped_singleton":
        old = case["report"]["observation"]["request_consistency"]
        case["report"]["observation"]["request_consistency"] = {"engines": [old]}
    elif fault == "wrong_bf16_config":
        case["report"]["configured"]["native_bf16"] = None
        case["report"]["native_bf16"] = None
    elif fault == "process_string":
        case["lifecycles"][2]["components"]["inference"]["owned_processes"] = "1020"
    elif fault == "missing_frontend":
        ready["services"]["inference"].pop("frontend")
    elif fault == "bad_frontend":
        ready["services"]["inference"]["frontend"] = None
    elif fault == "bad_service_map":
        ready["services"] = []
    elif fault == "bad_bf16_map":
        case["report"]["native_bf16"]["replicas"] = []
    elif fault == "bad_bf16_entry":
        case["report"]["native_bf16"]["replicas"]["engine-inference-0"] = None
    elif fault == "bad_closure_entry":
        case["report"]["observation"]["request_consistency"]["engines"][0] = None
    elif fault == "mixed_wrapper":
        case["report"]["observation"]["request_consistency"]["terminal_closure_receipt"] = "a" * 64
    retain(case)
    if fault == "missing_ready":
        case["report"]["task_receipts"][2].pop("services_ready")
        save(case["prepared"] / "run-lifecycle.json", case["global_lifecycle"])
        case["report"]["lifecycle"] = pin(case["prepared"] / "run-lifecycle.json")
        save(case["prepared"] / "run-completion.json", case["report"])
    with pytest.raises(HubError):
        read_component(case)


def test_run_claim_pins_every_new_native_config_and_resolves_all_service_tasks(component_case):
    case, submitted = component_case
    prepared = case["prepared"]
    handoff = json.loads((prepared / "handoff.json").read_text())
    plan = handoff["plan"]
    plan.update(nodes=4, policy_endpoint="http://node2:18000/v1", policies=[
        {"name": f"inference-{i}", "task": 2, "gpu": i, "endpoint": f"http://node2:{18000+i}/v1", "port": 18000+i}
        for i in range(2)], judge={"task": 3, "endpoint": "http://node3:19000", "model": str(case["parent"]), "gpus": 1})
    plan["tasks"].append({"task": 3, "role": "judge", "trainer_ranks": []})
    for name in ("inference-0", "inference-1", "judge"):
        for suffix in (".toml", ".effective.toml") + ((".template.toml",) if name == "judge" else ()):
            (prepared / (name + suffix)).write_bytes((prepared / "inference.toml").read_bytes())
    (prepared / "judge-parent.json").write_bytes((prepared / "parent.json").read_bytes())
    handoff["files"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in prepared.iterdir() if p.name != "handoff.json"}
    save(prepared / "handoff.json", handoff)
    case["profile"]["site"]["resources"]["nodes"] = 4
    save(case["bindings"], case["profile"])
    with pytest.raises(HubError, match="no worker was submitted"):
        runner.run_prepared(prepared, bindings=case["bindings"], allocation="42")
    assert len(submitted) == 1 and submitted[0].resources["nodes"] == 4
    assert {"sha256:" + value for value in handoff["files"].values()} <= set(submitted[0].input_ids)
    manifest = json.loads((prepared / "inputs.json").read_text())
    assert manifest["resolved_resources"]["nodes"] == 4
    assert all(str(prepared / name) in manifest["pins"] for name in handoff["files"])
