"""Bind and retain native recovery evidence without interpreting checkpoint state."""

import re
from pathlib import Path

from . import prime_rl_postrun as service


def accepted_preparation(prepared, handoff_pin):
    """A Hub-managed preparation must pass its own boundary before ordinary run."""
    from . import prime_rl_postrun_entrypoint as entry
    operation = prepared.with_name(prepared.name + ".recovery")
    if not operation.exists() and not operation.is_symlink():
        return {}  # Independently prepared native bundles remain a supported input.
    entry._need(operation.is_dir() and not operation.is_symlink()
                and not (operation / "failure.json").exists() and not (operation / "failure.json").is_symlink(),
                "Hub rejected this recovery preparation. Preserve its .recovery evidence and choose a fresh output.")
    accepted, result_pin = entry._json(operation / "result.json")
    request, request_pin = entry._json(operation / "request.json")
    entry._need(accepted.get("kind") == "native_prime_recovery_preparation" and accepted.get("status") == "prepared"
                and accepted.get("prepared") == request.get("output") == str(prepared)
                and accepted.get("source") == request.get("prepared") and accepted.get("step") == request.get("step")
                and accepted.get("handoff") == {"path": str(prepared / "handoff.json"), **handoff_pin},
                "Recovery preparation acceptance is missing or differs from this handoff. Preserve it and choose a fresh output.")
    return {str(operation / "result.json"): result_pin, str(operation / "request.json"): request_pin}


def preparation(plan):
    """Validate the small, versioned recovery identity in a native plan."""
    summary = plan.get("recovery")
    if summary is not None:
        service._need(isinstance(summary, dict) and set(summary) == {"sha256", "resume_step"}
                      and isinstance(summary["sha256"], str) and re.fullmatch(r"[0-9a-f]{64}", summary["sha256"])
                      and (summary["resume_step"] is None or type(summary["resume_step"]) is int
                           and 0 < summary["resume_step"] < plan["max_steps"]),
                      "Native recovery plan needs its exact manifest identity and explicit step.")
    return summary


def retain_recovery(completion, handoff, prepared, read):
    """Return the native attempt offset and opaque evidence; native owns validation."""
    need = service._need
    summary = preparation(handoff.get("plan", {}))
    configured = completion["configured"].get("recovery")
    observed = completion.get("recovery")
    updates = completion["updates"]
    if summary is None:
        need(configured is None and observed is None and "recovery.json" not in handoff["files"]
             and "first_step" not in updates and "attempt_updates" not in updates,
             "Unauthored native recovery metadata or update offset.")
        return 1, {}
    need(completion["schema_version"] == 2 and "recovery.json" in handoff["files"],
         "Recovery requires a pinned native component preparation.")
    document = read(prepared / "recovery.json")
    need(isinstance(document, dict) and document == configured
         and service._native_digest(document) == summary["sha256"]
         and isinstance(observed, dict) and observed.get("input_identity") == document["inputs"]
         and isinstance(observed.get("limits"), list) and bool(observed["limits"]),
         "Native recovery document, configuration and completion identity differ.")
    step = summary["resume_step"]
    if step is None:
        need(document["restore"] is None and observed.get("mode") == "capture",
             "Native capture completion unexpectedly restores a checkpoint.")
        need("first_step" not in updates and "attempt_updates" not in updates,
             "Native capture completion must preserve the ordinary update range.")
        return 1, {"recovery": {"plan": summary, "document": document, "completion": observed}}
    else:
        restore = document["restore"]
        need(isinstance(restore, dict) and type(restore.get("step")) is int and restore["step"] == step
             and observed.get("mode") == "restored" and type(observed.get("step")) is int and observed["step"] == step
             and observed.get("manifest_sha256") == summary["sha256"]
             and isinstance(restore["source"].get("directory"), str) and Path(restore["source"]["directory"]).is_absolute()
             and restore["source"]["native_source_sha256"] == completion["source"]["content_sha256"],
             "Native restore selected another step, manifest or source.")
        plan = handoff["plan"]
        if plan.get("layout") == "single_node":
            topology = {key: plan[key] for key in ("layout", "coordinator_task", "nodes", "trainer_nodes",
                                                  "gpus_per_node", "trainer_world_size", "tasks")}
            topology["policies"] = [{key: row[key] for key in ("name", "task", "gpu")} for row in plan["policies"]]
            topology["judge"] = {key: plan["judge"][key] for key in ("task", "gpus")} if "judge" in plan else None
            need(service._native_digest(restore.get("topology")) == service._native_digest(topology),
                 "Native restore topology differs from its prepared component roster.")
        else:
            need("topology" not in restore, "Separated native recovery cannot author single-node topology.")
        receipts = observed.get("restore_receipts")
        need(isinstance(receipts, list) and len(receipts) == len(completion["configured"]["trainer_ranks"]) + 1
             and all(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) for value in receipts)
             and len(set(receipts)) == len(receipts), "Native restore receipt references are incomplete or duplicated.")
        first = step + 1
    need(type(updates.get("first_step")) is type(updates.get("attempt_updates")) is int
         and updates["first_step"] == first
         and updates["attempt_updates"] == completion["configured"]["max_steps"] - first + 1,
         "Native attempt update range differs from its prepared recovery step.")
    return first, {"recovery": {"plan": summary, "document": document, "completion": observed}}
