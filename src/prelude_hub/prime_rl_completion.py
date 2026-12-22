"""Consume native prepared-run completion without constructing diagnostic records."""
import json
from pathlib import Path
import re
import tomllib

from .errors import HubError
from .identity import bytes_digest
from .native_config_io import _pairs
from .pinned_files import _safe_name, file_entry
from .store import _read_regular
from . import prime_rl_postrun as service


def _need(condition, message):
    service._need(condition, message)


def require_successful_completion(completion):
    """Reject non-success headers without claiming that completion proofs are valid."""
    known = (type(completion.get("schema_version")) is int and completion["schema_version"] in (1, 2)
             and completion.get("kind") == "prime_rl_run_completion")
    if not (known and completion.get("status") == "completed" and completion.get("failure") is None):
        failure = completion.get("failure")
        if known and completion.get("status") == "failed" and isinstance(failure, str) and failure.strip():
            raise HubError("PRIME_POSTRUN", f"Prepared native run has no successful completion; native failure: {failure}",
                           hint="Retain the failed attempt. Confirm the owning process and exact scheduler step have stopped, "
                                "then resolve the failure and prepare a new run.")
        raise HubError("PRIME_POSTRUN", "Prepared native run has no successful completion. "
                       "It may still be active or its completion evidence may be incomplete.",
                       hint="Inspect the owning process, native lifecycle and exact scheduler step before deciding recovery.")


def load_completion(prepared, training_receipt_path, terminal_path=None):
    """Validate controls and current artifact bytes before accepting completion."""
    planned = plan_completion(prepared, training_receipt_path, terminal_path)
    for role in ("checkpoint", "export"):
        service._require_files(planned["selected"][role], planned["artifact_files"][role])
    return planned


def plan_completion(prepared, training_receipt_path, terminal_path=None):
    """Read bound controls and declared inventories, without accepting payloads.

    This provisional plan is for assembling jobs only. Execution must still use
    ``load_completion`` to validate current checkpoint and export bytes.
    """
    prepared = Path(prepared).resolve()
    pins = {}

    def read(path, *, toml=False):
        path = Path(path)
        raw = _read_regular(path)
        pins[str(path)] = {"sha256": bytes_digest(raw), "bytes": len(raw)}
        return tomllib.loads(raw.decode()) if toml else json.loads(raw, object_pairs_hook=_pairs)

    def pinned(record, *, toml=False):
        path = Path(record["path"])
        _need(path.is_absolute() and path == path.resolve() and path.is_relative_to(prepared),
              "Native completion control files must remain in the selected preparation.")
        value = read(path, toml=toml)
        _need(pins[str(path)] == {"sha256": "sha256:" + record["sha256"], "bytes": record["bytes"]},
              "Native completion references a changed control file.")
        return value

    def inventory(record):
        files = record["files"]
        _need(isinstance(files, dict) and bool(files)
              and all(_safe_name(name) and isinstance(entry, dict)
                      and set(entry) == {"sha256", "bytes"}
                      and isinstance(entry["sha256"], str) and re.fullmatch(r"[0-9a-f]{64}", entry["sha256"])
                      and type(entry["bytes"]) is int and entry["bytes"] >= 0
                      for name, entry in files.items()), "Native file inventory is incomplete or unsafe.")
        _need(service._native_digest(files) == record["content_sha256"], "Native file inventory identity differs.")
        return files

    completion_path = prepared / "run-completion.json"
    completion = read(completion_path)
    require_successful_completion(completion)
    _need(completion.get("qualification") == "unassessed"
          and all(completion.get(key) is False for key in ("qualified", "release_eligible", "descendant_reuse",
                                                          "optimizer_completion_verified", "export_and_evaluation_verified")),
          "Native process completion must remain separate from qualification and artifact audit.")
    bundle = completion["prepared"]
    _need(Path(bundle["directory"]) == prepared and Path(bundle["run_dir"]) == prepared / "run",
          "Completion belongs to another prepared run.")
    handoff = pinned(bundle["handoff"])
    is_component = completion["schema_version"] == 2
    if is_component:
        from .prime_rl_component_completion import configurations
        config, plan = configurations(prepared, bundle, handoff, pinned)
        _need(completion["plan"] == plan, "Completed native component layout differs from preparation.")
        config_record = bundle["components"]["trainer"]["effective_config"]
        config_records = [record[key] for record in bundle["components"].values()
                          for key in ("submitted_config", "effective_config")]
        rank_count = plan["trainer_world_size"]
    else:
        submitted = pinned(bundle["submitted_config"], toml=True)
        config = pinned(bundle["effective_config"], toml=True)
        for role, name in (("submitted_config", "rl.toml"), ("effective_config", "rl.effective.toml")):
            _need(Path(bundle[role]["path"]) == prepared / name, "Prepared configuration paths differ from the native contract.")
        _need(handoff.get("schema_version") == 1 and handoff.get("scope") == "configuration_only"
          and handoff.get("status") == "native_combined_config_validated"
          and Path(config["output_dir"]) == Path(submitted["output_dir"]) == prepared / "run",
          "Combined completion configuration or output differs from preparation.")
        config_record = bundle["effective_config"]
        config_records = [bundle[key] for key in ("submitted_config", "effective_config")]
        rank_count = config["deployment"]["num_train_gpus"]
    _need(Path(bundle["handoff"]["path"]) == prepared / "handoff.json"
          and handoff.get("run_dir") == bundle["run_dir"] and handoff.get("files") == bundle["files"],
          "Completion does not bind the selected native preparation.")
    for name, expected in bundle["files"].items():
        _need(_safe_name(name), "Unsafe native preparation file name.")
        entry = file_entry(prepared / name)
        _need(entry["sha256"] == "sha256:" + expected, "Native preparation changed after execution.")
        pins[str(prepared / name)] = entry
    parent = completion["parent"]
    inventory(parent)
    _need("parent.json" in bundle["files"], "Native preparation must pin its selected parent before launch.")
    parent_pin = read(prepared / "parent.json")
    _need(parent_pin == parent,
          "Completed training selected a different parent from preparation.")
    for component in ("trainer", "orchestrator", "inference"):
        _need(Path(config[component]["model"]["name"]).resolve() == Path(parent["directory"]),
              "Trainer, orchestrator and sampler must retain the pinned prepared parent.")
    if is_component and "judge" in plan:
        _need(isinstance(completion.get("judge_parent"), dict), "Managed judge completion needs its pinned parent.")
        judge_parent = completion["judge_parent"]
        inventory(judge_parent)
        judge_pin = read(prepared / "judge-parent.json")
        _need(all(judge_pin.get(key) == judge_parent[key] for key in ("directory", "files", "content_sha256"))
              and judge_parent["directory"] == plan["judge"]["model"] == config["judge"]["model"]["name"],
              "Native judge selected a different parent from its preparation.")
    elif is_component:
        _need(completion.get("judge_parent") is None, "Unconfigured native judge parent.")
    source = completion["source"]
    _need(Path(source["checkout"]).is_absolute()
          and service._native_digest({"files": source["files"], "submodules": source["submodules"]}) == source["content_sha256"],
          "Native source snapshot identity differs.")
    for name, expected in source["files"].items():
        _need(_safe_name(name), "Unsafe native source file name.")
        path = Path(source["checkout"]) / name
        entry = file_entry(path)
        _need(entry == {"sha256": "sha256:" + expected["sha256"], "bytes": expected["bytes"]},
              "Native source changed after training; retain and use the executed source snapshot.")
        pins[str(path)] = entry
    configured = completion["configured"]
    if is_component:
        options = config["trainer"].get("native_bf16")
        options = None if options == "None" else options
        policy_options = config["inference"].get("native_bf16")
        policy_options = None if policy_options == "None" else policy_options
        _need(configured.get("native_bf16") == options == policy_options,
              "Native BF16 completion selection differs from the pinned trainer and policy configuration.")
    steps, ranks = configured["max_steps"], configured["trainer_ranks"]
    _need(type(steps) is int and steps > 0 and config["orchestrator"]["max_steps"] == config["trainer"]["max_steps"] == steps
          and type(rank_count) is int
          and ranks == list(range(rank_count)) and bool(ranks)
          and all(type(rank) is int for rank in ranks)
          and Path(configured["parent_directory"]) == Path(parent["directory"]),
          "Completed update horizon, rank population or output differs from native configuration.")
    updates = completion["updates"]
    from .prime_rl_recovery_evidence import retain_recovery
    first_step, recovery_evidence = retain_recovery(completion, handoff, prepared, read)
    receipts = updates["receipts"]
    _need(updates["status"] == "observed_optimizer_steps" and updates["steps"] == steps and updates["ranks"] == ranks
          and {(r["rank"], r["step"]) for r in receipts} == {(rank, step) for rank in ranks for step in range(first_step, steps + 1)}
          and len(receipts) == len(ranks) * (steps - first_step + 1)
          and all(type(r["rank"]) is type(r["step"]) is int for r in receipts)
          and all(isinstance(r["receipt"], str) and re.fullmatch(r"[0-9a-f]{64}", r["receipt"]) for r in receipts),
          "Native completion lacks the full configured optimizer-step population.")
    saves = completion["final_saves"]
    _need(len(saves) == len(ranks) and {r["rank"] for r in saves} == set(ranks)
          and all(type(r["rank"]) is type(r["step"]) is int and r["step"] == steps and all(isinstance(r[key], str) and re.fullmatch(r"[0-9a-f]{64}", r[key])
                  for key in ("checkpoint_receipt", "export_receipt")) for r in saves),
          "Native completion lacks a final checkpoint/export save for every trainer rank.")
    selected = {"checkpoint": prepared / "run/checkpoints" / f"step_{steps}/trainer",
                "export": prepared / "run/weights" / f"step_{steps}", "updates": steps}
    for role in ("checkpoint", "export"):
        artifact = completion["artifacts"][role]
        _need(Path(configured[role + "_path"]) == Path(artifact["directory"]) == selected[role],
              "Completed artifact is not the selected run's final update.")
        inventory(artifact)
    journals = completion["observation_journals"]
    _need(Path(journals["directory"]) == Path(completion["observation_directory"])
          and Path(journals["directory"]).resolve().is_relative_to(prepared), "Training journal directory belongs to another run.")
    service._require_files(Path(journals["directory"]), inventory(journals))
    for name, entry in journals["files"].items():
        pins[str(Path(journals["directory"]) / name)] = {**entry, "sha256": "sha256:" + entry["sha256"]}
    from .prime_rl_transfer_evidence import retain_transfers
    transfer_evidence = retain_transfers(completion, prepared, inventory, pins)
    lifecycle = pinned(completion["lifecycle"])
    observation = completion["observation"]
    if not is_component:
        binding = {"prepared_handoff_sha256": bundle["handoff"]["sha256"],
               "submitted_config_sha256": bundle["submitted_config"]["sha256"],
               "effective_config_sha256": bundle["effective_config"]["sha256"],
               "source_content_sha256": source["content_sha256"], "parent_content_sha256": parent["content_sha256"],
               "observation_id": completion["observation_id"]}
        _need(lifecycle.get("binding") == binding and lifecycle.get("observation") == observation
          and lifecycle.get("outcome") == "awaiting_independent_completion_checks"
          and type(lifecycle.get("native_exit_code")) is int and lifecycle["native_exit_code"] == 0
          and lifecycle.get("owned_processes_stopped") is True
          and lifecycle.get("cleanup_error") is None and lifecycle.get("final_drain_error") is None,
          "Native completion lacks bound successful shutdown and collection.")
        command = lifecycle["native_command"]
        _need(len(command) == 5 and command[1:4] == ["-m", "prime_rl.entrypoints.rl", "@"]
          and Path(command[4]) == prepared / "rl.toml", "Native supervised command selected another configuration.")
    consistency = observation.get("request_consistency", {})
    policy_count = len(plan.get("policies", [None])) if is_component else 1
    closures = (consistency.get("engines") if policy_count > 1 and set(consistency) == {"engines"}
                else [consistency] if policy_count == 1 and "engines" not in consistency else None)
    _need(observation.get("status") in {"observed_sampler_to_trainer_token_flow", "inconclusive_no_observed_trainer_reload"}
          and observation.get("weight_update_consistency") == "request_drain"
          and isinstance(closures, list) and len(closures) == policy_count
          and all(isinstance(row, dict) and isinstance(row.get(key), str) and re.fullmatch(r"[0-9a-f]{64}", row[key])
                  for row in closures for key in ("terminal_closure_receipt", "terminal_acknowledgement_receipt")),
          "Native run lacks request-drain terminal closure and acknowledgement.")
    receipt = read(training_receipt_path)
    terminal = read(terminal_path) if terminal_path is not None else None
    simulation = receipt.get("simulation")
    _need(type(simulation) is bool, "Training execution must preserve its simulation scope.")
    service.require_execution(receipt, simulation=simulation, terminal=terminal)
    if is_component:
        from .prime_rl_component_completion import lifecycle as component_lifecycle
        component_lifecycle(completion, prepared, pinned, receipt, terminal, read)
    marker = "prime_rl.utils.run_prepared"
    argv = receipt["argv"]
    _need(argv.count(marker) == 1 and argv[argv.index(marker) - 1] == "-m"
          and Path(argv[argv.index(marker) + 1]).resolve() == prepared
          and {"sha256:" + record["sha256"] for record in [bundle["handoff"], *config_records]} <= set(receipt["input_ids"]),
          "Execution receipt does not identify the completed prepared run.")
    inference = pinned(completion["readback_config"], toml=True) if completion.get("readback_config") else None
    return {"config": config, "config_path": Path(config_record["path"]),
            "config_pin": "sha256:" + config_record["sha256"], "selected": selected,
            "observation_id": completion["observation_id"], "simulation": simulation, "pins": pins,
            "source_root": Path(source["checkout"]), "inference": Path(completion["readback_config"]["path"]) if inference is not None else None,
            "artifact_files": {role: completion["artifacts"][role]["files"] for role in ("checkpoint", "export")},
            "summary": {"qualification": "unassessed", "training_completion_sha256": pins[str(completion_path)]["sha256"],
                        "training_receipt_sha256": pins[str(Path(training_receipt_path))]["sha256"],
                        "training_observation_status": observation["status"],
                        "parent": parent, "native_source": source["content_sha256"], **transfer_evidence, **recovery_evidence}}
