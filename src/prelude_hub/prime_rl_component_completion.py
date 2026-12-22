"""Join native component completion to the Hub's observed Slurm step."""
from pathlib import Path
from copy import deepcopy
from urllib.parse import urlsplit

from . import prime_rl_postrun as service
from .prime_rl_component_services import policies, selected_devices, service_roster

_COMPONENTS = {"trainer", "orchestrator", "inference", "deployment"}


def preparation(handoff, prepared):
    """Check the native layout contract without importing a training framework."""
    need = service._need
    need(type(handoff.get("schema_version")) is int and handoff["schema_version"] == 2
         and handoff.get("kind") == "prime_rl_component_preparation"
         and handoff.get("status") == "native_component_plan_validated"
         and handoff.get("scope") == "configuration_only"
         and handoff.get("execution_supported") is True
         and handoff.get("run_dir") == str(prepared / "run"),
         "Expected an executable native component preparation, separate from qualification.")
    plan = _layout(handoff["plan"])
    names = {"bindings.json", "parent.json"} | {
        name + suffix for name in _COMPONENTS | ({"judge"} if "judge" in plan else set())
        for suffix in (".template.toml", ".toml", ".effective.toml")}
    names.update(row["name"] + suffix for row in plan.get("policies", [])
                 for suffix in (".toml", ".effective.toml"))
    if "judge" in plan:
        names.add("judge-parent.json")
    from .prime_rl_recovery_evidence import preparation as recovery_preparation
    if recovery_preparation(plan) is not None:
        names.add("recovery.json")
    need(set(handoff["files"]) == names, "Native component preparation file set differs.")
    return plan


def _layout(plan):
    need = service._need
    need(all(type(plan.get(key)) is int and plan[key] > 0
             for key in ("trainer_nodes", "gpus_per_node", "nodes", "trainer_world_size", "max_steps"))
         and plan["trainer_world_size"] == plan["trainer_nodes"] * plan["gpus_per_node"],
         "Native component layout has inconsistent node or trainer-rank counts.")
    policy_tasks = sorted({row["task"] for row in policies(plan)})
    need(policy_tasks == list(range(plan["trainer_nodes"], plan["trainer_nodes"] + len(policy_tasks)))
         and plan["nodes"] == plan["trainer_nodes"] + len(policy_tasks) + int("judge" in plan),
         "Native component layout has inconsistent service node counts.")
    expected = [{"task": i, "role": "trainer", "trainer_ranks": list(range(
        i * plan["gpus_per_node"], (i + 1) * plan["gpus_per_node"]))}
        for i in range(plan["trainer_nodes"])]
    expected.append({"task": plan["trainer_nodes"], "role": "policy_orchestrator", "trainer_ranks": []})
    expected.extend({"task": task, "role": "policy", "trainer_ranks": []} for task in policy_tasks[1:])
    if "judge" in plan:
        judge = plan["judge"]
        need(isinstance(judge, dict) and set(judge) == {"task", "endpoint", "model", "gpus"}
             and type(judge["task"]) is type(judge["gpus"]) is int
             and judge["task"] == plan["nodes"] - 1 and 0 < judge["gpus"] <= plan["gpus_per_node"]
             and isinstance(judge["endpoint"], str) and bool(judge["endpoint"])
             and Path(judge["model"]).is_absolute(), "Native judge task, model or device count differs.")
        expected.append({"task": judge["task"], "role": "judge", "trainer_ranks": []})
    need(service._native_digest(plan["tasks"]) == service._native_digest(expected),
         "Native component task placement differs from its fixed layout.")
    return plan


def configurations(prepared, bundle, handoff, pinned):
    """Return a read-only component view; the audit consumes the native trainer TOML."""
    plan = preparation(handoff, prepared)
    names = _COMPONENTS | {row["name"] for row in plan.get("policies", [])} | ({"judge"} if "judge" in plan else set())
    service._need(set(bundle["components"]) == names,
                  "Native completion must retain every component configuration.")
    configs, submitted = {}, {}
    for name in sorted(names):
        record = bundle["components"][name]
        for key, suffix, target in (("submitted_config", ".toml", submitted),
                                    ("effective_config", ".effective.toml", configs)):
            service._need(Path(record[key]["path"]) == prepared / (name + suffix),
                          "Native component configuration path differs.")
            target[name] = pinned(record[key], toml=True)
    deploy = configs["deployment"]
    service._need(all(type(deploy[key]) is int for key in
                      ("num_train_nodes", "gpus_per_node", "num_infer_nodes", "num_infer_replicas"))
                  and deploy["type"] == "multi_node"
                  and deploy["num_train_nodes"] == plan["trainer_nodes"]
                  and deploy["gpus_per_node"] == plan["gpus_per_node"]
                  and deploy["num_infer_nodes"] == 1 and deploy["num_infer_replicas"] == len(policies(plan))
                  and deploy["orchestrator_on_inference"] is True,
                  "Native component configuration and prepared layout disagree.")
    per_node = deploy.get("policy_replicas_per_node", 1)
    service._need(type(per_node) is int and 0 < per_node <= plan["gpus_per_node"]
                  and all(row["task"] == plan["trainer_nodes"] + index // per_node and row["gpu"] == index % per_node
                          for index, row in enumerate(policies(plan))),
                  "Native policy placement differs from the authored replicas per node.")
    outputs = {"trainer": prepared / "run", "orchestrator": prepared / "run/run_default",
               "inference": prepared / "run/inference"}
    if "judge" in plan:
        outputs["judge"] = prepared / "run/judge"
        judge = configs["judge"]
        endpoint = urlsplit(plan["judge"]["endpoint"])
        service._need(endpoint.scheme == "http" and bool(endpoint.hostname) and endpoint.path == ""
                      and endpoint.port == judge["server"]["port"] and not endpoint.query and not endpoint.fragment
                      and endpoint.username is None and endpoint.password is None,
                      "Native judge endpoint differs from its pinned server configuration.")
        service._need(judge["model"]["name"] == submitted["judge"]["model"]["name"] == plan["judge"]["model"]
                      and type(judge["parallel"]["tp"]) is type(judge["parallel"]["dp"]) is int
                      and judge["parallel"]["tp"] > 0 and judge["parallel"]["dp"] > 0
                      and judge["parallel"]["tp"] * judge["parallel"]["dp"] == plan["judge"]["gpus"],
                      "Native judge configuration differs from its prepared model or parallelism.")
    for policy in plan.get("policies", []):
        for documents in (submitted, configs):
            expected = deepcopy(documents["inference"])
            expected.setdefault("server", {})["port"] = policy["port"]
            expected["output_dir"] = str(prepared / "run" / policy["name"])
            service._need(documents[policy["name"]] == expected,
                          "Native replica config must preserve the policy with only its port and output changed.")
    if "policies" in plan:
        parallel = configs["inference"].get("parallel", {})
        service._need(type(parallel.get("tp")) is type(parallel.get("dp")) is int
                      and parallel["tp"] == parallel["dp"] == 1,
                      "Native policy replicas require TP1/DP1 within each assigned GPU.")
        client = configs["orchestrator"]["model"]["client"]
        service._need(isinstance(client, dict) and client.get("base_url") == [row["endpoint"] for row in policies(plan)]
                      and type(client.get("request_drain_replicas")) is int
                      and client["request_drain_replicas"] == len(policies(plan)),
                      "Native orchestrator must explicitly select every prepared policy replica.")
    service._need(all(Path(configs[name]["output_dir"]) == Path(submitted[name]["output_dir"])
                      == expected for name, expected in outputs.items()),
                  "Native component output must remain inside its prepared run.")
    service._need(type(configs["trainer"]["max_steps"]) is type(configs["orchestrator"]["max_steps"]) is int
                  and type(configs["orchestrator"]["num_train_workers"]) is int
                  and configs["trainer"]["max_steps"] == configs["orchestrator"]["max_steps"] == plan["max_steps"]
                  and configs["orchestrator"]["num_train_workers"] == plan["trainer_world_size"]
                  and all(configs[name]["model"]["name"] == plan["parent_directory"]
                          for name in ("trainer", "orchestrator", "inference")),
                  "Native component horizon, workers or selected parent differ from the prepared plan.")
    return configs, plan


def lifecycle(completion, prepared, pinned, receipt, terminal, read_runtime):
    """Require every native worker to match independent scheduler observations."""
    need = service._need
    plan, bundle = _layout(completion["plan"]), completion["prepared"]
    binding = {"prepared_handoff_sha256": bundle["handoff"]["sha256"],
               "source_content_sha256": completion["source"]["content_sha256"],
               "parent_content_sha256": completion["parent"]["content_sha256"],
               "plan_sha256": service._native_digest(plan)}
    managed = "judge_parent" in completion or "policies" in plan or "judge" in plan
    if managed:
        need("judge_parent" in completion, "Managed native completion must retain its judge parent or explicit null.")
        binding["judge_parent_sha256"] = service._native_digest(completion["judge_parent"])
    bootstrap = pinned(completion["bootstrap"])
    launch = pinned(completion["launch"])
    global_lifecycle = pinned(completion["lifecycle"])
    for record in (bootstrap, launch, global_lifecycle):
        need(record["binding"] == binding and record["observation_id"] == completion["observation_id"],
             "Native component lifecycle belongs to different inputs or observation.")
    need(global_lifecycle.get("outcome") == "awaiting_independent_completion_checks"
         and type(global_lifecycle.get("native_exit_code")) is int and global_lifecycle["native_exit_code"] == 0
         and global_lifecycle.get("owned_processes_stopped") is True
         and global_lifecycle.get("cleanup_error") is None and global_lifecycle.get("final_drain_error") is None
         and global_lifecycle["task_receipts"] == completion["task_receipts"]
         and global_lifecycle["launch"] == completion["launch"],
         "Native component lifecycle is incomplete or shutdown failed.")
    need(bootstrap["source"] == completion["source"] and bootstrap["parent"] == completion["parent"]
         and bootstrap["readback_config"] == completion["readback_config"],
         "Native component bootstrap source, parent or readback differs.")
    need(receipt["backend"] == "slurm-allocation" and terminal is not None,
         "Native multi-node completion requires independently retained Slurm evidence.")
    step = receipt["scheduler"]["step"]
    need(receipt["resources"]["nodes"] == plan["nodes"]
         and receipt["resources"]["gpus"] == plan["gpus_per_node"]
         and step["node_count"] == plan["nodes"]
         and sorted(terminal["node_names"]) == sorted(node["node_name"] for node in step["nodes"]),
         "Native component layout differs from its observed step resources.")
    binding_step = bootstrap["step"]
    step_fields = {"nodes", "job_id", "step_id", "restart_count", "rdzv_port"}
    need(set(binding_step) == step_fields and all(type(binding_step[key]) is int for key in step_fields)
         and service._native_digest(binding_step) == service._native_digest(launch["step"])
         and binding_step["nodes"] == plan["nodes"]
         and str(binding_step["job_id"]) == str(step["job_id"])
         and str(binding_step["step_id"]) == str(step["step_id"])
         and binding_step["restart_count"] == step["restart_count"],
         "Native component bootstrap belongs to a different scheduler step.")
    port = binding_step["rdzv_port"]
    endpoint = f"{step['nodes'][0]['node_name']}:{port}"
    need(1024 <= port <= 65535 and launch["rdzv_endpoint"] == endpoint,
         "Native trainer rendezvous differs from its observed task-zero node or port.")
    tasks = completion["task_receipts"]
    need(len(tasks) == len(launch["tasks"]) == plan["nodes"]
         and all(type(row["task"]) is int for row in tasks)
         and [row["task"] for row in tasks] == list(range(plan["nodes"])),
         "Native component completion lacks its exact task population.")
    local_records = {}
    for index, row in enumerate(tasks):
        root = prepared / "component-execution/tasks" / str(index)
        need(Path(row["preflight"]["path"]) == root / "preflight.json"
             and Path(row["lifecycle"]["path"]) == root / "lifecycle.json",
             "Native task control paths differ from their task index.")
        preflight, local = pinned(row["preflight"]), pinned(row["lifecycle"])
        scheduler, placement = preflight["scheduler"], launch["tasks"][index]
        runtime = read_runtime(prepared / "execution/training/tasks" / str(index) / "runtime/runtime.json")
        identity = runtime["task_identity"]
        runtime_port = runtime.get("component_rendezvous_port")
        need(isinstance(runtime_port, str) and runtime_port.isascii() and runtime_port.isdecimal()
             and int(runtime_port) == port,
             "Native trainer rendezvous port differs from its runtime proof.")
        need(all(type(scheduler[key]) is int for key in (*step_fields, "task", "node", "local_task"))
             and type(placement["task"]) is type(local["task"]) is int
             and all(type(rank) is int for rank in placement["trainer_ranks"]),
             "Native task, rank and scheduler identities must be exact integers.")
        need(preflight["runtime"]["python_executable"] in {runtime["interpreter"], runtime["declared_interpreter"]}
             and preflight["inherited_selectors"] == runtime["inherited_selectors"]
             and identity["task"] == index and identity["hostname"] == scheduler["hostname"]
             and identity["node_name"] == scheduler["node_name"]
             and identity["nodes"] == scheduler["nodes"]
             and identity["local_rank"] == scheduler["local_task"]
             and identity["allocation_id"] == str(scheduler["job_id"])
             and identity["step_id"] == str(scheduler["step_id"])
             and identity["restart_count"] == scheduler["restart_count"],
             "Native worker identity, interpreter or device environment differs from its runtime proof.")
        for record in (preflight, local):
            need(record["binding"] == binding and record["observation_id"] == completion["observation_id"],
                 "Native task belongs to different inputs or observation.")
        need(scheduler["task"] == scheduler["node"] == index and scheduler["local_task"] == 0
             and {key: scheduler[key] for key in binding_step} == binding_step
             and scheduler["node_name"] == step["nodes"][index]["node_name"]
             and scheduler["hostname"].split(".")[0] == scheduler["node_name"].split(".")[0]
             and placement["task"] == index and placement["hostname"] == scheduler["hostname"]
             and placement["preflight"] == row["preflight"]
             and placement["role"] == preflight["role"] == plan["tasks"][index]["role"]
             and placement["trainer_ranks"] == plan["tasks"][index]["trainer_ranks"],
             "Native task host/rank placement differs from the observed scheduler step.")
        assigned = preflight["assigned_devices"]
        need(all(type(device) is int and device >= 0 for device in assigned)
             and len(assigned) == len(set(assigned)) == plan["gpus_per_node"]
             and list(map(str, assigned)) == step["nodes"][index]["gpu_ids"],
             "Native task devices differ from its observed step assignment.")
        selected = selected_devices(plan, index, assigned)
        need(service._native_digest(preflight["selected_devices"]) == service._native_digest(selected)
             and preflight["source"] == completion["source"]
             and preflight["parent"] == completion["parent"]
             and local["task"] == index and local["preflight"] == row["preflight"]
             and local["status"] == "stopped" and local["failure"] is None
             and set(local["components"]) == set(placement["commands"]) == set(selected),
             "Native task selection or component lifecycle is incomplete.")
        local_records[index] = (local, preflight)
        for name, child in local["components"].items():
            is_service = name == "judge" or name.startswith("inference")
            need(child["command"] == placement["commands"][name]
                 and child["owned_processes_stopped"] is True and child["cleanup_error"] is None
                 and type(child["exit_code"]) is int
                 and child["intentional_shutdown"] is is_service
                 and child["exit_code"] in ((0, -15, -9) if is_service else (0,)),
                 "Native component command failed or its owned processes survived.")
            if not receipt["simulation"]:
                command = child["command"]
                module = ("prime_rl.trainer.rl.train" if name == "trainer" else
                          "prime_rl.entrypoints.inference" if is_service else "prime_rl.entrypoints.orchestrator")
                arguments = (["-m", "torch.distributed.run", f"--nnodes={plan['trainer_nodes']}",
                              f"--nproc-per-node={plan['gpus_per_node']}", f"--node-rank={index}",
                              "--rdzv-backend=static", f"--rdzv-endpoint={endpoint}",
                              f"--rdzv-id={completion['observation_id']}", "--max-restarts=0"]
                             if name == "trainer" else [])
                arguments += ["-m", module, "@", str(prepared / (name + ".toml"))]
                need(command[0] in {runtime["interpreter"], runtime["declared_interpreter"]}
                     and command[1:] == arguments,
                     "Real component execution must select its native module, interpreter and submitted configuration.")
    if managed:
        service_roster(completion, prepared, pinned, tasks, local_records, binding)
