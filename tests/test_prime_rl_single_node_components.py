"""Single-host consumer joins; retained synthetic metadata is not GPU evidence."""

from copy import deepcopy
import json
from pathlib import Path
import tomllib

import pytest

from prelude_hub import prime_rl_component_completion as components
from prelude_hub import prime_rl_component_services as roles
from prelude_hub.prime_rl_recovery_evidence import retain_recovery
from prelude_hub.errors import HubError
from prelude_hub.execution_evidence import synthetic_allocation
from prepared_rl_fixture import digest, pin, save
from test_prime_rl_component_completion import case as case
from test_prime_rl_component_boundaries import (
    complete_component as complete_component,
    read_component,
)
from test_prime_rl_component_services import services, retain, toml
from test_prime_rl_component_run import component_case as component_case, cluster as cluster


def freeze(data):
    prepared, report, handoff = data["prepared"], data["report"], data["handoff"]
    names = {"bindings.json", "parent.json"} | (
        {"judge-parent.json"} if "judge" in handoff["plan"] else set()
    )
    records = {}
    for name, config in data["configs"].items():
        suffixes = (".toml", ".effective.toml") + (
            () if name.startswith("inference-") else (".template.toml",)
        )
        for suffix in suffixes:
            document = deepcopy(config)
            if (
                name == "deployment"
                and suffix != ".effective.toml"
                and "judge" not in handoff["plan"]
            ):
                document.pop("num_rm_gpus", None)
            (prepared / (name + suffix)).write_text(toml(document))
            names.add(name + suffix)
        records[name] = {
            "submitted_config": pin(prepared / (name + ".toml")),
            "effective_config": pin(prepared / (name + ".effective.toml")),
        }
    handoff["files"] = {name: pin(prepared / name)["sha256"] for name in names}
    save(prepared / "handoff.json", handoff)
    report["prepared"].update(
        handoff=pin(prepared / "handoff.json"), files=handoff["files"], components=records
    )
    common = {
        "prepared_handoff_sha256": report["prepared"]["handoff"]["sha256"],
        "source_content_sha256": report["source"]["content_sha256"],
        "parent_content_sha256": report["parent"]["content_sha256"],
        "plan_sha256": digest(handoff["plan"]),
        "judge_parent_sha256": digest(report["judge_parent"]),
    }
    for doc in (
        data["bootstrap"],
        data["launch"],
        data["global_lifecycle"],
        *data["preflights"],
        *data["lifecycles"],
        *data["ready"].values(),
    ):
        doc["binding"] = common
    data["receipt"]["input_ids"] = [
        "sha256:" + row["sha256"]
        for row in [
            report["prepared"]["handoff"],
            *(p for record in records.values() for p in record.values()),
        ]
    ]
    retain(data)


def colocated(data, replicas=2, judge=True, idle=0):
    services(data, replicas=replicas, per_node=2, judge=judge)
    report, plan, prepared = data["report"], data["handoff"]["plan"], data["prepared"]
    rows = [
        {
            "name": f"inference-{index}",
            "task": 0,
            "gpu": 4 + index,
            "endpoint": f"http://127.0.0.1:{18000 + index}/v1",
            "port": 18000 + index,
        }
        for index in range(replicas)
    ]
    slots = {"trainer": [0, 1, 2, 3], **{r["name"]: [r["gpu"]] for r in rows}, "orchestrator": []}
    if judge:
        plan["judge"].update(task=0, endpoint="http://127.0.0.1:19000")
        slots["judge"] = list(range(4 + replicas, 6 + replicas))
    plan.update(
        layout="single_node",
        coordinator_task=0,
        trainer_nodes=1,
        nodes=1,
        gpus_per_node=4 + replicas + (2 if judge else 0) + idle,
        policies=rows,
        policy_endpoint=rows[0]["endpoint"],
        tasks=[
            {
                "task": 0,
                "role": "colocated",
                "trainer_ranks": [0, 1, 2, 3],
                "component_devices": slots,
            }
        ],
    )
    configs = {
        name: tomllib.loads((prepared / (name + ".toml")).read_text())
        for name in ("trainer", "orchestrator", "inference", *(("judge",) if judge else ()))
    }
    configs["deployment"] = {
        "type": "single_node",
        "gpus_per_node": plan["gpus_per_node"],
        "num_train_gpus": 4,
        "num_infer_gpus": replicas,
        "num_rm_gpus": 2 if judge else "None",
    }
    configs["inference"].update(
        server={"host": "127.0.0.1", "port": 18000}, data_parallel_rpc_port=13361
    )
    configs["orchestrator"]["model"]["client"].update(base_url=[r["endpoint"] for r in rows])
    for index, row in enumerate(rows):
        configs[row["name"]] = {
            **deepcopy(configs["inference"]),
            "data_parallel_rpc_port": 13361 + index,
            "server": {"host": "127.0.0.1", "port": row["port"]},
            "output_dir": str(prepared / "run" / row["name"]),
        }
    if judge:
        configs["judge"].update(
            server={"host": "127.0.0.1", "port": 19000}, data_parallel_rpc_port=13345
        )
    data["configs"] = configs
    preflight, local = data["preflights"][0], data["lifecycles"][0]
    assigned = list(range(10, 10 + plan["gpus_per_node"]))
    selected = {name: [assigned[slot] for slot in indices] for name, indices in slots.items()}
    preflight.update(
        role="colocated",
        assigned_devices=assigned,
        selected_devices=selected,
        inherited_selectors={"ROCR_VISIBLE_DEVICES": ",".join(map(str, assigned))},
    )
    preflight["scheduler"]["nodes"] = 1
    commands, children, ready = {}, {}, {"services": {}, "observation_id": report["observation_id"]}
    for index, name in enumerate(slots):
        serving = name.startswith("inference") or name == "judge"
        command = [
            "/python",
            "-m",
            "prime_rl.entrypoints.inference"
            if serving
            else "prime_rl.trainer.rl.train"
            if name == "trainer"
            else "prime_rl.entrypoints.orchestrator",
            "@",
            str(prepared / (name + ".toml")),
        ]
        if name == "trainer":
            command[1:1] = [
                "-m",
                "torch.distributed.run",
                "--nnodes=1",
                "--nproc-per-node=4",
                "--node-rank=0",
                "--rdzv-backend=static",
                "--rdzv-endpoint=node0:29531",
                "--rdzv-id=" + report["observation_id"],
                "--max-restarts=0",
            ]
        commands[name] = command
        children[name] = {
            "command": command,
            "owned_processes_stopped": True,
            "cleanup_error": None,
            "exit_code": -15 if serving else 0,
            "intentional_shutdown": serving,
            "owned_processes": {str(1000 + index): 1234},
        }
        if name.startswith("inference"):
            row = next(r for r in rows if r["name"] == name)
            ready["services"][name] = {
                "engine_id": "engine-" + name,
                "endpoint": row["endpoint"],
                "frontend": {"host": "node0.example", "pid": 1000 + index},
            }
        if name == "judge":
            ready["services"][name] = {key: plan["judge"][key] for key in ("endpoint", "model")}
    local["components"] = children
    data["preflights"], data["lifecycles"], data["ready"] = [preflight], [local], {0: ready}
    data["launch"]["tasks"] = [
        {
            "task": 0,
            "role": "colocated",
            "trainer_ranks": [0, 1, 2, 3],
            "hostname": "node0.example",
            "commands": commands,
        }
    ]
    report["task_receipts"] = [{"task": 0}]
    data["global_lifecycle"]["task_receipts"] = report["task_receipts"]
    for doc in (data["launch"], data["bootstrap"]):
        doc["step"]["nodes"] = 1
    runtime_path = prepared / "execution/training/tasks/0/runtime/runtime.json"
    runtime = json.loads(runtime_path.read_text())
    runtime["task_identity"].update(nodes=1)
    runtime["inherited_selectors"] = preflight["inherited_selectors"]
    save(runtime_path, runtime)
    data["receipt"]["resources"].update(nodes=1, gpus=plan["gpus_per_node"])
    data["receipt"]["scheduler"]["step"] = {
        "job_id": "42",
        "step_id": "7",
        "node_list": "node0",
        "node_count": 1,
        "cpus": 2,
        "gpu_ids": list(map(str, assigned)),
        "observation_sha256": "sha256:" + "e" * 64,
    }
    data["receipt"]["allocation"] = synthetic_allocation(
        data["receipt"], requested=[], allocated=[], consumed=[]
    )
    data["terminal"]["node_names"] = ["node0"]
    closed = [
        {
            "engine_id": "engine-" + row["name"],
            "terminal_closure_receipt": digest([row["name"], "close"]),
            "terminal_acknowledgement_receipt": digest([row["name"], "ack"]),
        }
        for row in rows
    ]
    report["observation"]["request_consistency"] = (
        {"engines": closed} if replicas > 1 else closed[0]
    )
    bf16 = {
        "qualification": "unassessed",
        "trainer_receipts": [digest("trainer")],
        "sampler_receipts": [digest("sampler")],
    }
    report["native_bf16"] = (
        {
            "qualification": "unassessed",
            "replicas": {r["engine_id"]: deepcopy(bf16) for r in closed},
        }
        if replicas > 1
        else bf16
    )
    freeze(data)
    return data


@pytest.mark.parametrize(
    "replicas,judge,idle", [(1, False, 2), (1, True, 0), (2, False, 1), (2, True, 0)]
)
def test_full_consumer_accepts_singleton_or_multiple_colocated_services(
    complete_component, replicas, judge, idle
):
    data = colocated(complete_component, replicas, judge, idle)
    result = read_component(data)
    assert result["simulation"] is True and result["summary"]["qualification"] == "unassessed"
    assert result["config"]["inference-0"]["data_parallel_rpc_port"] == 13361
    assert (
        str(data["prepared"] / "component-execution/tasks/0/services-ready.json") in result["pins"]
    )


@pytest.mark.parametrize(
    "fault",
    [
        "layout",
        "mixed",
        "coordinator",
        "coordinator_bool",
        "ranks",
        "overlap",
        "judge_overlap",
        "slots",
        "bool_slot",
        "world",
        "absent_policies",
        "empty_policies",
        "singleton_fallback",
        "remote_policy",
        "remote_judge",
        "overflow",
        "extra",
    ],
)
def test_fixed_layout_refuses_ambiguous_or_overlapping_role_assignment(complete_component, fault):
    data = colocated(complete_component)
    plan = data["handoff"]["plan"]
    if fault == "layout":
        plan["layout"] = "other"
    elif fault == "mixed":
        plan.pop("layout")
    elif fault == "coordinator":
        plan["coordinator_task"] = 1
    elif fault == "coordinator_bool":
        plan["coordinator_task"] = False
    elif fault == "ranks":
        plan["tasks"][0]["trainer_ranks"] = [0, 1, 2, 2]
    elif fault == "overlap":
        plan["policies"][0]["gpu"] = 3
    elif fault == "judge_overlap":
        plan["tasks"][0]["component_devices"]["judge"] = [0, 1]
    elif fault == "slots":
        plan["tasks"][0]["component_devices"]["orchestrator"] = [7]
    elif fault == "bool_slot":
        plan["tasks"][0]["component_devices"]["trainer"][0] = False
    elif fault == "world":
        plan["trainer_world_size"] = 8
    elif fault == "absent_policies":
        plan.pop("policies")
    elif fault == "empty_policies":
        plan["policies"] = []
    elif fault == "singleton_fallback":
        plan["policies"][0]["name"] = "inference"
    elif fault == "remote_policy":
        plan["policies"][0]["endpoint"] = "http://elsewhere:18000/v1"
    elif fault == "remote_judge":
        plan["judge"]["endpoint"] = "http://elsewhere:19000"
    elif fault == "overflow":
        plan["gpus_per_node"] = 7
    else:
        plan["extra"] = 1
    with pytest.raises(HubError):
        components.preparation(data["handoff"], data["prepared"])


@pytest.mark.parametrize(
    "fault",
    [
        "workers",
        "bool_count",
        "rm",
        "rpc_shift",
        "port_shift",
        "collision",
        "judge_collision",
        "trainer_collision",
        "policy_listener",
        "judge_listener",
        "policy_tp",
        "client",
        "rpc_bool",
        "rpc_range",
    ],
)
def test_config_and_launch_ports_cannot_silently_change_science_or_share_listeners(
    complete_component, fault
):
    data = colocated(complete_component)
    configs = data["configs"]
    if fault == "workers":
        configs["deployment"]["num_train_gpus"] = 8
    elif fault == "bool_count":
        configs["deployment"]["num_train_gpus"] = True
    elif fault == "rm":
        configs["deployment"]["num_rm_gpus"] = 1
    elif fault == "rpc_shift":
        configs["inference-0"]["data_parallel_rpc_port"] += 1
    elif fault == "port_shift":
        configs["inference"]["server"]["port"] += 1
    elif fault == "collision":
        configs["inference-0"]["data_parallel_rpc_port"] = 18001
    elif fault == "judge_collision":
        configs["judge"]["data_parallel_rpc_port"] = 18000
    elif fault == "trainer_collision":
        for name in ("inference", "inference-0", "inference-1"):
            configs[name]["data_parallel_rpc_port"] = 29531 + (name == "inference-1")
    elif fault == "policy_listener":
        configs["inference"]["server"]["host"] = "other"
    elif fault == "judge_listener":
        configs["judge"]["server"]["host"] = "other"
    elif fault == "policy_tp":
        configs["inference"]["parallel"]["tp"] = 2
    elif fault == "client":
        configs["orchestrator"]["model"]["client"]["request_drain_replicas"] = 1
    elif fault == "rpc_bool":
        configs["inference"]["data_parallel_rpc_port"] = True
    else:
        configs["inference-0"]["data_parallel_rpc_port"] = 65536
    freeze(data)
    with pytest.raises(HubError):
        read_component(data)


def test_real_torchrun_uses_only_the_trainer_slice(complete_component):
    data = colocated(complete_component)
    data["receipt"]["simulation"] = False

    def read(record, toml=False):
        assert pin(record["path"]) == record
        return (
            tomllib.loads(Path(record["path"]).read_text())
            if toml
            else json.loads(Path(record["path"]).read_text())
        )

    def check():
        components.lifecycle(
            data["report"],
            data["prepared"],
            read,
            data["receipt"],
            data["terminal"],
            lambda path: json.loads(path.read_text()),
        )

    check()
    command = data["lifecycles"][0]["components"]["trainer"]["command"]
    command[command.index("--nproc-per-node=4")] = "--nproc-per-node=8"
    retain(data)
    with pytest.raises(HubError, match="native module"):
        check()


@pytest.mark.parametrize("judge", [False, True])
@pytest.mark.parametrize("fault", [None, "missing", "ranks", "judge", "policy", "slots"])
def test_native_restore_topology_must_join_the_frozen_role_plan(complete_component, fault, judge):
    data = colocated(complete_component, judge=judge)
    plan, report, prepared = data["handoff"]["plan"], data["report"], data["prepared"]
    topology = {
        key: deepcopy(plan[key])
        for key in (
            "layout",
            "coordinator_task",
            "nodes",
            "trainer_nodes",
            "gpus_per_node",
            "trainer_world_size",
            "tasks",
        )
    }
    topology.update(
        policies=[{key: row[key] for key in ("name", "task", "gpu")} for row in plan["policies"]],
        judge={key: plan["judge"][key] for key in ("task", "gpus")} if judge else None,
    )
    if fault == "ranks":
        topology["tasks"][0]["trainer_ranks"].reverse()
    elif fault == "judge":
        topology["judge"] = None if judge else {"task": 0, "gpus": 2}
    elif fault == "policy":
        topology["policies"][0]["gpu"] = 3
    elif fault == "slots":
        topology["tasks"][0]["component_devices"]["trainer"] = [4, 5, 6, 7]
    document = {
        "inputs": {},
        "restore": {
            "step": 3,
            "source": {
                "directory": str(prepared.parent / "stopped"),
                "native_source_sha256": report["source"]["content_sha256"],
            },
            **({} if fault == "missing" else {"topology": topology}),
        },
    }
    plan["recovery"] = {"sha256": digest(document), "resume_step": 3}
    data["handoff"]["files"]["recovery.json"] = digest(document)
    report["configured"]["recovery"] = document
    report["recovery"] = {
        "mode": "restored",
        "step": 3,
        "manifest_sha256": digest(document),
        "input_identity": {},
        "limits": ["native-owned checkpoint state"],
        "restore_receipts": [digest(i) for i in range(5)],
    }
    report["updates"].update(first_step=4, attempt_updates=4)

    def call():
        return retain_recovery(report, data["handoff"], prepared, lambda path: document)

    if fault:
        with pytest.raises(HubError, match="topology"):
            call()
    else:
        first, evidence = call()
        assert first == 4 and evidence["recovery"]["document"] == document


def test_physical_masks_resolve_slots_without_aliasing():
    plan = {
        "layout": "single_node",
        "tasks": [{"component_devices": {"trainer": [0, 1], "inference-0": [2]}}],
    }
    assert roles.selected_devices(plan, 0, [10, 12, 15]) == {
        "trainer": [10, 12],
        "inference-0": [15],
    }
    plan["tasks"][0]["component_devices"]["inference-0"] = [1]
    with pytest.raises(HubError, match="overlap"):
        roles.selected_devices(plan, 0, [10, 12, 15])


@pytest.mark.parametrize("host", [None, "None", "0.0.0.0", "::", "localhost", "::1"])
def test_native_wildcard_and_loopback_listener_encodings(complete_component, host):
    data = colocated(complete_component)
    for name, config in data["configs"].items():
        if name.startswith("inference") or name == "judge":
            if host is None:
                config["server"].pop("host")
            else:
                config["server"]["host"] = host
    freeze(data)
    assert read_component(data)["simulation"] is True


@pytest.mark.parametrize("fault", [None, "collision", "bool", "range"])
def test_single_host_reserves_the_native_weight_broadcast_port(complete_component, fault):
    data = colocated(complete_component)
    plan = data["handoff"]["plan"]
    port = {None: 29501, "collision": 18000, "bool": True, "range": 65536}[fault]
    plan["nccl"] = {"port": port}
    if fault:
        with pytest.raises(HubError, match="ports"):
            components._single_node_configuration(plan, data["configs"], data["configs"])
    else:
        assert port in components._single_node_configuration(plan, data["configs"], data["configs"])


@pytest.mark.parametrize("fault", ["extra", "mismatch", "missing", "rm", "authored_rm"])
def test_effective_deployment_cannot_add_or_change_role_counts(complete_component, fault):
    data = colocated(complete_component, judge=False)
    effective = data["configs"]
    submitted = deepcopy(effective)
    submitted["deployment"].pop("num_rm_gpus")
    if fault == "extra":
        effective["deployment"]["policy_replicas_per_node"] = 2
    elif fault == "mismatch":
        submitted["deployment"]["num_train_gpus"] = 3
    elif fault == "missing":
        submitted["deployment"].pop("num_infer_gpus")
    elif fault == "rm":
        effective["deployment"]["num_rm_gpus"] = 1
    else:
        submitted["deployment"]["num_rm_gpus"] = "None"
    with pytest.raises(HubError, match="counts"):
        components._single_node_configuration(data["handoff"]["plan"], effective, submitted)


def test_separated_recovery_cannot_inject_a_single_host_topology(complete_component):
    from test_prime_rl_recovery_evidence import recovered

    data = recovered(complete_component)
    document = data["report"]["configured"]["recovery"]
    document["restore"]["topology"] = {"layout": "single_node"}
    identity = digest(document)
    data["handoff"]["plan"]["recovery"]["sha256"] = identity
    data["report"]["recovery"]["manifest_sha256"] = identity
    with pytest.raises(HubError, match="Separated"):
        retain_recovery(data["report"], data["handoff"], data["prepared"], lambda path: document)


@pytest.mark.parametrize("host", [None, "invalid", "example.com", "192.0.2.4"])
def test_only_loopback_hosts_are_local(host):
    assert roles.loopback(host) is False


def test_colocated_completion_defaults_an_omitted_resource_node_count(complete_component):
    data = colocated(complete_component)
    data["receipt"]["resources"].pop("nodes")
    retain(data)
    assert read_component(data)["simulation"] is True


@pytest.mark.parametrize("implicit_nodes", [False, True])
def test_complete_single_node_preparation_roundtrips_the_controller_plan_digest(
    component_case, implicit_nodes
):
    from prelude_hub import prime_rl_postrun_runtime as runtime
    from prelude_hub import prime_rl_run as runner

    data, submitted = component_case
    prepared = data["prepared"]
    handoff = json.loads((prepared / "handoff.json").read_text())
    rows = [
        {
            "name": f"inference-{index}",
            "task": 0,
            "gpu": 4 + index,
            "endpoint": f"http://127.0.0.1:{18000 + index}/v1",
            "port": 18000 + index,
        }
        for index in range(2)
    ]
    handoff["plan"].update(
        layout="single_node",
        coordinator_task=0,
        nodes=1,
        trainer_nodes=1,
        gpus_per_node=8,
        policies=rows,
        policy_endpoint=rows[0]["endpoint"],
        tasks=[
            {
                "task": 0,
                "role": "colocated",
                "trainer_ranks": [0, 1, 2, 3],
                "component_devices": {
                    "trainer": [0, 1, 2, 3],
                    "inference-0": [4],
                    "inference-1": [5],
                    "orchestrator": [],
                },
            }
        ],
    )
    deployment = {
        "type": "single_node",
        "gpus_per_node": 8,
        "num_train_gpus": 4,
        "num_infer_gpus": 2,
    }
    for suffix in (".template.toml", ".toml", ".effective.toml"):
        (prepared / ("deployment" + suffix)).write_text(toml(deployment))
        for name, output in (
            ("trainer", ""),
            ("orchestrator", "run_default"),
            ("inference", "inference"),
        ):
            path = prepared / (name + suffix)
            config = tomllib.loads(path.read_text())
            config["output_dir"] = str(prepared / "run" / output)
            if name == "inference":
                config.pop("max_steps")
                config.update(
                    server={"host": "127.0.0.1", "port": 18000},
                    data_parallel_rpc_port=13361,
                    parallel={"tp": 1, "dp": 1},
                )
            elif name == "orchestrator":
                config["num_train_workers"] = 4
                config["model"]["client"] = {
                    "base_url": [row["endpoint"] for row in rows],
                    "request_drain_replicas": 2,
                }
            path.write_text(toml(config))
    for row in rows:
        for suffix in (".toml", ".effective.toml"):
            config = tomllib.loads((prepared / ("inference" + suffix)).read_text())
            config.update(
                server={"host": "127.0.0.1", "port": row["port"]},
                data_parallel_rpc_port=13361 + row["gpu"] - 4,
                output_dir=str(prepared / "run" / row["name"]),
            )
            (prepared / (row["name"] + suffix)).write_text(toml(config))
    handoff["files"] = {
        path.name: pin(path)["sha256"] for path in prepared.iterdir() if path.name != "handoff.json"
    }
    save(prepared / "handoff.json", handoff)
    records = {
        name: {
            "submitted_config": pin(prepared / (name + ".toml")),
            "effective_config": pin(prepared / (name + ".effective.toml")),
        }
        for name in (
            "trainer",
            "orchestrator",
            "inference",
            "deployment",
            "inference-0",
            "inference-1",
        )
    }

    def pinned_toml(record, toml=False):
        assert toml and record == pin(record["path"])
        return tomllib.loads(Path(record["path"]).read_text())

    _, validated_plan = components.configurations(
        prepared, {"components": records}, handoff, pinned_toml
    )
    assert validated_plan == handoff["plan"]
    resources = data["profile"]["site"]["resources"]
    resources.update(nodes=1, gpus=8)
    if implicit_nodes:
        resources.pop("nodes")
    save(data["bindings"], data["profile"])
    with pytest.raises(HubError, match="no worker was submitted"):
        runner.run_prepared(prepared, bindings=data["bindings"], allocation="42")
    manifest = json.loads((prepared / "inputs.json").read_text())
    assert len(submitted) == 1 and submitted[0].resources.get("nodes", 1) == 1
    assert manifest["component_plan_sha256"] == digest(handoff["plan"])
    assert runtime.component_runtime(manifest) is True
    assert (
        manifest["pins"][str(prepared / "handoff.json")]["sha256"]
        == "sha256:" + pin(prepared / "handoff.json")["sha256"]
    )
    assert {str(prepared / name) for name in handoff["files"]} <= manifest["pins"].keys()
