"""Read the native service roster; native Prime-RL owns launch and observation."""

from pathlib import Path
import ipaddress
import re
from urllib.parse import urlsplit

from . import prime_rl_postrun as service


def single_node(plan):
    if "layout" in plan:
        service._need(plan["layout"] == "single_node", "Unknown native component layout.")
        return True
    service._need("coordinator_task" not in plan, "Native coordinator requires an explicit layout.")
    return False


def loopback(host):
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def policies(plan):
    """Return the explicit policy processes, retaining the original singleton shape."""
    colocated = single_node(plan)
    if "policies" not in plan:
        service._need(not colocated, "Single-node layout requires an explicit policy roster.")
        return [{"name": "inference", "task": plan["trainer_nodes"], "gpu": 0,
                 "endpoint": plan["policy_endpoint"], "port": urlsplit(plan["policy_endpoint"]).port}]
    rows = plan["policies"]
    service._need(isinstance(rows, list) and len(rows) >= (1 if colocated else 2),
                  "Native replica layout needs its explicit policy population.")
    for index, row in enumerate(rows):
        service._need(isinstance(row, dict) and set(row) == {"name", "task", "gpu", "endpoint", "port"}
                      and row["name"] == f"inference-{index}"
                      and type(row["task"]) is type(row["gpu"]) is type(row["port"]) is int
                      and (row["task"] == 0 if colocated else plan["trainer_nodes"] <= row["task"] < plan["nodes"])
                      and 0 <= row["gpu"] < plan["gpus_per_node"] and 1024 <= row["port"] <= 65535
                      and isinstance(row["endpoint"], str),
                      "Native policy name, task, device or endpoint differs from its replica index.")
        endpoint = urlsplit(row["endpoint"])
        service._need(endpoint.scheme == "http" and bool(endpoint.hostname) and endpoint.path == "/v1"
                      and endpoint.port == row["port"] and not endpoint.query and not endpoint.fragment
                      and endpoint.username is None and endpoint.password is None
                      and (not colocated or loopback(endpoint.hostname)),
                      "Native policy endpoint differs from its prepared port.")
    service._need(len({row["endpoint"] for row in rows}) == len(rows)
                  and len({(row["task"], row["gpu"]) for row in rows}) == len(rows)
                  and plan["policy_endpoint"] == rows[0]["endpoint"],
                  "Native policy replicas reuse an endpoint/device or change the first policy endpoint.")
    return rows


def selected_devices(plan, task, assigned):
    if single_node(plan):
        slots = plan["tasks"][task]["component_devices"]
        used = [index for indices in slots.values() for index in indices]
        service._need(all(type(index) is int and 0 <= index < len(assigned) for index in used)
                      and len(used) == len(set(used)), "Native component GPU slots overlap or exceed assignment.")
        return {name: [assigned[index] for index in indices] for name, indices in slots.items()}
    if task < plan["trainer_nodes"]:
        return {"trainer": assigned}
    selected = {row["name"]: [assigned[row["gpu"]]] for row in policies(plan) if row["task"] == task}
    if task == plan["trainer_nodes"]:
        selected["orchestrator"] = []
    if plan.get("judge", {}).get("task") == task:
        selected["judge"] = assigned[:plan["judge"]["gpus"]]
    return selected


def service_roster(completion, prepared, pinned, task_records, local_records, binding):
    """Join startup service identities to completed native closure and owned cleanup."""
    plan = completion["plan"]
    rows = policies(plan)
    need = service._need
    need(type(completion["configured"].get("policy_replicas")) is int
         and completion["configured"]["policy_replicas"] == len(rows),
         "Native configured policy count differs from the prepared services.")
    engines, owners = set(), set()
    for task, row in enumerate(task_records):
        expected = {policy["name"] for policy in rows if policy["task"] == task}
        if plan.get("judge", {}).get("task") == task:
            expected.add("judge")
        if not expected:
            need("services_ready" not in row, "Trainer task must not claim policy service readiness.")
            continue
        path = prepared / "component-execution/tasks" / str(task) / "services-ready.json"
        need(isinstance(row.get("services_ready"), dict), "Native service task lacks pinned readiness.")
        need(Path(row["services_ready"]["path"]) == path, "Native service readiness belongs to another task.")
        ready = pinned(row["services_ready"])
        local, preflight = local_records[task]
        need(isinstance(ready.get("services"), dict), "Native readiness needs a named service mapping.")
        need(ready["binding"] == binding and ready["observation_id"] == completion["observation_id"]
             and ready["launch"] == completion["launch"], "Native services became ready for a different launch.")
        need(set(ready["services"]) == expected, "Native service readiness lacks its exact task population.")
        for name in sorted(expected):
            value = ready["services"][name]
            if name == "judge":
                need(value == {"endpoint": plan["judge"]["endpoint"], "model": plan["judge"]["model"]},
                     "Native judge readiness differs from its prepared endpoint or model.")
                continue
            policy = next(policy for policy in rows if policy["name"] == name)
            need(isinstance(value, dict) and set(value) == {"engine_id", "endpoint", "frontend"}
                 and isinstance(value["frontend"], dict) and set(value["frontend"]) == {"host", "pid"}
                 and isinstance(local["components"][name].get("owned_processes"), dict),
                 "Native policy readiness needs exact frontend and owned-process mappings.")
            frontend, engine = value["frontend"], value["engine_id"]
            need(set(value) == {"engine_id", "endpoint", "frontend"}
                 and value["endpoint"] == policy["endpoint"]
                 and isinstance(engine, str) and bool(engine) and engine not in engines
                 and set(frontend) == {"host", "pid"} and type(frontend["pid"]) is int and frontend["pid"] > 0
                 and frontend["host"] == preflight["scheduler"]["hostname"]
                 and str(frontend["pid"]) in local["components"][name]["owned_processes"]
                 and (frontend["host"], frontend["pid"]) not in owners,
                 "Native policy startup identity differs from its owned process or another replica.")
            engines.add(engine)
            owners.add((frontend["host"], frontend["pid"]))
    consistency = completion["observation"]["request_consistency"]
    closed = (consistency.get("engines") if len(rows) > 1 and set(consistency) == {"engines"}
              else [consistency] if len(rows) == 1 and "engines" not in consistency else None)
    need(isinstance(closed, list) and len(closed) == len(engines)
         and all(isinstance(row, dict) and isinstance(row.get("engine_id"), str) for row in closed)
         and {row.get("engine_id") for row in closed} == engines
         and all(isinstance(row.get(key), str) and re.fullmatch(r"[0-9a-f]{64}", row[key])
                 for row in closed for key in ("terminal_closure_receipt", "terminal_acknowledgement_receipt")),
         "Native closed policy engines differ from the owned startup roster.")
    native_bf16 = completion.get("native_bf16")
    if completion["configured"].get("native_bf16") is not None:
        need(isinstance(native_bf16, dict), "Configured native BF16 needs its completion record.")
        records = native_bf16.get("replicas", {}) if len(rows) > 1 else {next(iter(engines)): native_bf16}
        need(native_bf16.get("qualification") == "unassessed" and isinstance(records, dict) and set(records) == engines
             and all(isinstance(record, dict) and record.get("qualification") == "unassessed" for record in records.values())
             and all(isinstance(record.get(key), list) and bool(record[key])
                     and all(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) for value in record[key])
                     for record in records.values() for key in ("trainer_receipts", "sampler_receipts"))
             and len({service._native_digest(record.get("trainer_receipts")) for record in records.values()}) == 1,
             "Native BF16 completion differs from its policy roster or shared trainer receipts.")
    else:
        need(native_bf16 is None, "Native BF16 completion was not configured.")
