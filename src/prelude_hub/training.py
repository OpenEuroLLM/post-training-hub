"""Training and reward ports with CPU workers that emit runtime evidence."""
from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path
import sys
from typing import Any, Protocol
from uuid import uuid4

from .errors import HubError
from .adapters import command_descriptor
from .execution import ExecutionBackend, JobSpec, LocalBackend, Site, SlurmShimBackend
from .identity import bytes_digest, canonical_json, digest
from .preparation import validate_token_spans


class TrainingAdapter(Protocol):
    def descriptor(self) -> dict[str, Any]: ...
    def run(self, lock: dict[str, Any], prepared: dict[str, Any], directory: Path, **options: Any) -> dict[str, Any]: ...


def validate_prepared(prepared: dict[str, Any]) -> None:
    if not isinstance(prepared, dict) or not isinstance(prepared.get("receipt"), dict) or not prepared["receipt"]:
        raise HubError("missing_mask_receipt", "Training requires the preparation bundle and its mask receipt.",
                       "prepared.receipt", "Pass the complete result of prepare(), including examples and receipt.")
    if type(prepared["receipt"].get("schema_version")) is not int or prepared["receipt"]["schema_version"] not in (1, 2):
        raise HubError("mask_receipt_schema", "Preparation requires mask receipt schema_version 1 or 2.", "prepared.receipt.schema_version")
    examples = prepared.get("examples")
    if not isinstance(examples, list) or not examples:
        raise HubError("empty_training_data", "No prepared examples were selected.", "prepared.examples",
                       "Inspect selection and preparation before launching training.")
    if prepared["receipt"].get("examples_digest") != digest(examples):
        raise HubError("preparation_digest", "Prepared examples changed after mask verification.",
                       "prepared.receipt.examples_digest", "Run prepare() again; do not edit generated masks or IDs.")
    seen: set[str] = set()
    for index, example in enumerate(examples):
        location = f"prepared.examples[{index}]"
        if not isinstance(example, dict) or not isinstance(example.get("record_id"), str) or not example["record_id"]:
            raise HubError("invalid_prepared", "Prepared examples need a nonempty source record_id.", location)
        source = example.get("source_record_id", example["record_id"])
        if not isinstance(source, str) or not source:
            raise HubError("invalid_prepared", "source_record_id must be a nonempty immutable row identifier.", location)
        variant = example.get("variant_id", example["record_id"])
        if not isinstance(variant, str) or not variant or variant in seen:
            raise HubError("duplicate_variant", "Prepared variants must have distinct nonempty IDs.", location,
                           "Use source record_id for ancestry and a separate variant_id for prefix expansion.")
        seen.add(variant)
        tokens, labels = example.get("input_ids"), example.get("labels")
        if (not isinstance(tokens, list) or not isinstance(labels, list) or not tokens or len(tokens) != len(labels)
                or any(type(token) is not int or token < 0 for token in tokens)
                or any(type(label) is not int or label not in (-100, token) for token, label in zip(tokens, labels))):
            raise HubError("invalid_loss_mask", "Labels must align with tokens and contain only the token ID or -100.", location)
        if all(label == -100 for label in labels):
            raise HubError("empty_supervision", "An example has no supervised answer or tool tokens.", location,
                           "Repair the template or truncation policy; never train an empty wrapper target.")
        mask = example.get("assistant_mask")
        if mask is not None and (not isinstance(mask, list) or len(mask) != len(labels)
                                 or any(bool(mark) != (label != -100) for mark, label in zip(mask, labels))):
            raise HubError("invalid_loss_mask", "Assistant mask and labels disagree.", location)
        if prepared["receipt"]["schema_version"] == 2:
            validate_token_spans(example)


def validate_continuation(parent: dict[str, Any] | None, mode: str,
                          compatibility: str) -> None:
    if mode not in {"fresh", "resume", "fork"}:
        raise HubError("continuation_mode", "Choose fresh, resume or fork.", "continuation")
    if (mode == "fresh") != (parent is None):
        raise HubError("continuation_parent", "Fresh runs have no parent; resumes and forks require one.", "parent")
    if mode == "resume":
        state = parent.get("full_state")
        if not isinstance(state, dict) or set(state) != {"optimizer", "scheduler", "sampler"} or not all(state.values()):
            raise HubError("resume_state_missing", "Full-state resume needs optimizer, scheduler and sampler state.",
                           "parent.full_state", "Use continuation='fork' for weights-only continuation.")
        if (not all(isinstance(state[key], dict) for key in state)
                or type(state["optimizer"].get("steps")) is not int or state["optimizer"]["steps"] < 0
                or type(state["scheduler"].get("steps")) is not int or state["scheduler"]["steps"] != state["optimizer"]["steps"]
                or type(state["sampler"].get("position")) is not int or state["sampler"]["position"] < 0):
            raise HubError("resume_state_invalid", "Checkpoint state has invalid optimizer/scheduler/sampler counters.", "parent.full_state")
        if parent.get("compatibility") != compatibility:
            raise HubError("resume_incompatible", "Training, tokenizer or preparation policy changed.",
                           "parent.compatibility", "Keep the original configuration or create a weights-only fork.")


def _request(lock: dict[str, Any], prepared: dict[str, Any], attempt_id: str,
             granularity: str, parent: dict[str, Any] | None, continuation: str,
             fault: str | None, simulation: bool) -> dict[str, Any]:
    validate_prepared(prepared)
    if not isinstance(lock, dict) or not lock:
        raise HubError("missing_lock", "Training requires a frozen experiment lock.", "lock")
    if "training_config" in lock:
        from .settings import parameters
        limit = parameters(lock["training_config"])["sequence_length"]
        if any(len(row["input_ids"]) > limit for row in prepared["examples"]):
            raise HubError("TRAINING_SEQUENCE_LENGTH", "Prepared examples exceed the frozen recipe sequence_length.")
    if type(lock.get("steps")) is not int or not 0 < lock["steps"] <= 100000:
        raise HubError("training_steps", "The frozen lock must specify steps between 1 and 100000.", "lock.steps",
                       "Set an explicit CPU shim optimizer-step budget before freezing the experiment.")
    if granularity not in {"row", "checkpoint"}:
        raise HubError("consumption_granularity", "Choose row or checkpoint consumption.", "granularity")
    if fault not in {None, "exit", "missing", "corrupt", "ignored", "timeout", "partial", "uncommitted"}:
        raise HubError("unknown_fault", "Unknown shim fault injection.", "fault")
    compatibility = digest({"base_model": lock.get("base_model"), "train_recipe": lock.get("train_recipe"), "seed": lock.get("seed"),
                            "adapters": lock.get("adapters"),
                            "tokenizer": lock.get("tokenizer"), "template": lock.get("template"),
                            "policy": prepared["receipt"].get("policy"),
                            "tokenizer_digest": prepared["receipt"].get("tokenizer_digest"),
                            "template_digest": prepared["receipt"].get("template_digest"),
                            "examples_digest": prepared["receipt"].get("examples_digest")})
    validate_continuation(parent, continuation, compatibility)
    if continuation == "resume" and parent.get("lock_id") != lock.get("lock_id", digest(lock)):
        raise HubError("resume_lock_mismatch", "A full-state resume must use its original frozen lock.",
                       "parent.lock_id", "Restore the original code and lock to resume; use a weights-only fork for a new experiment.")
    if continuation == "resume" and parent["full_state"]["optimizer"]["steps"] >= lock["steps"]:
        raise HubError("resume_complete", "The parent already reached this cumulative optimizer-step target.",
                       "lock.steps", "Resume an incomplete checkpoint or use a weights-only fork with a new target.")
    return {"schema_version": 1, "kind": "training_request", "attempt_id": attempt_id,
            "lock_id": lock.get("lock_id", digest(lock)), "lock": lock, "prepared": prepared,
            "preparation_id": digest(prepared), "granularity": granularity,
            "parent": parent, "continuation": continuation, "compatibility": compatibility,
            "fault": fault, "simulation": simulation}


def training_schedule(request: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int, int]:
    """The reference sampler: one example per optimizer step, cyclic and ordered."""
    examples = request["prepared"]["examples"]
    if request["continuation"] == "resume":
        state = request["parent"]["full_state"]
        offset, prior_steps = state["sampler"]["position"], state["optimizer"]["steps"]
    else:
        offset, prior_steps = 0, 0
    remaining_steps = request["lock"]["steps"] - prior_steps
    drawn = [examples[(offset + index) % len(examples)] for index in range(remaining_steps)]
    occurrences = [{"occurrence_id": f"{request['attempt_id']}:{index}",
                    "record_id": row.get("source_record_id", row["record_id"]),
                    "variant_id": row.get("variant_id", row["record_id"])} for index, row in enumerate(drawn)]
    return drawn, occurrences, offset, prior_steps


def validate_training_result(request: dict[str, Any], result: dict[str, Any]) -> None:
    required = {"schema_version", "kind", "attempt_id", "lock_id", "preparation_id", "simulation",
                "effective", "checkpoint", "consumption", "mask_receipt"}
    version = 2 if "training_config" in request["lock"] else 1
    if version == 2:
        required.add("configuration_receipt")
    if not isinstance(result, dict) or required - set(result) or set(result) - required - {"telemetry"}:
        raise HubError("training_receipt_schema", "Training receipt is missing fields or has unknown fields.", "result")
    if type(result["schema_version"]) is not int or result["schema_version"] != version or result["kind"] != "training_result" or type(result["simulation"]) is not bool:
        raise HubError("training_receipt_schema", "Unsupported training receipt version or kind.", "result")
    if version == 2:
        from .settings import validate_configuration
        validate_configuration(request["lock"]["training_config"], result["configuration_receipt"])
        if request["lock"].get("schema_version", 1) >= 2 and result["configuration_receipt"]["schema_version"] != 2:
            raise HubError("CONFIG_EFFECTIVE_MISMATCH", "New frozen locks require retained native-file read-back.", "configuration_receipt.schema_version")
        if result["configuration_receipt"]["simulation"] is not request["simulation"]:
            raise HubError("CONFIG_EFFECTIVE_MISMATCH", "Native configuration simulation marker differs from the request.", "configuration_receipt.simulation")
    for key in ("attempt_id", "lock_id", "preparation_id", "simulation"):
        if result[key] != request[key]:
            raise HubError("training_receipt_mismatch", f"Runtime {key} does not match the request.", f"result.{key}")
    expected_effective = {"lock": request["lock"], "granularity": request["granularity"],
                          "continuation": request["continuation"], "unknown_overrides": []}
    if result["effective"] != expected_effective:
        raise HubError("effective_config_mismatch", "Trainer ignored or changed a locked setting.", "result.effective",
                       "Inspect the runtime receipt and fix the adapter; do not infer effective settings from the request.")
    if result["mask_receipt"] != request["prepared"]["receipt"]:
        raise HubError("mask_receipt_mismatch", "Trainer did not bind the verified preparation receipt.", "result.mask_receipt")
    consumption = result["consumption"]
    fields = {"granularity", "delivered_occurrences", "committed_occurrences", "committed_record_ids",
              "committed_steps", "input_tokens", "supervised_tokens"}
    if not isinstance(consumption, dict) or set(consumption) != fields:
        raise HubError("consumption_schema", "Incomplete consumption evidence.", "result.consumption")
    if consumption["granularity"] != request["granularity"]:
        raise HubError("consumption_granularity", "Receipt granularity differs from the request.", "result.consumption")
    examples, expected, offset, prior_steps = training_schedule(request)
    if consumption["delivered_occurrences"] != expected:
        raise HubError("consumption_order", "Delivered occurrences do not match the selected membership and order.", "result.consumption")
    if type(consumption["committed_steps"]) is not int or not 0 <= consumption["committed_steps"] <= len(examples):
        raise HubError("consumption_count", "Invalid committed optimizer step count.", "result.consumption.committed_steps")
    committed_count = consumption["committed_steps"]
    committed = expected[:committed_count]
    if request["granularity"] == "row":
        if (consumption["committed_occurrences"] != committed
                or consumption["committed_record_ids"] != sorted({row["record_id"] for row in committed})):
            raise HubError("consumption_rows", "Committed row evidence does not match optimizer-boundary occurrences.", "result.consumption")
    elif consumption["committed_occurrences"] is not None or consumption["committed_record_ids"] is not None:
        raise HubError("consumption_false_precision", "Checkpoint counters cannot claim row-level commitment.", "result.consumption")
    for key, count in (("input_tokens", sum(len(row["input_ids"]) for row in examples[:committed_count])),
                       ("supervised_tokens", sum(sum(label != -100 for label in row["labels"]) for row in examples[:committed_count]))):
        if consumption[key] != count:
            raise HubError("consumption_count", f"Committed {key} count is inconsistent.", f"result.consumption.{key}")
    if "telemetry" in result:
        validate_telemetry(result["telemetry"], request["simulation"], examples[:committed_count], prior_steps)
    checkpoint = result["checkpoint"]
    expected_parents = [] if request["parent"] is None else [request["parent"]["checkpoint_id"]]
    expected_state = {"optimizer": {"steps": prior_steps + committed_count},
                      "scheduler": {"steps": prior_steps + committed_count},
                      "sampler": {"position": offset + committed_count, "preparation_id": request["preparation_id"]}}
    if (not isinstance(checkpoint, dict) or checkpoint.get("parents") != expected_parents
            or checkpoint.get("lock_id") != request["lock_id"] or checkpoint.get("simulation") is not request["simulation"]
            or checkpoint.get("compatibility") != request["compatibility"]
            or checkpoint.get("consumption") != consumption or checkpoint.get("preparation_id") != request["preparation_id"]
            or checkpoint.get("full_state") != expected_state or checkpoint.get("continuation") != request["continuation"]):
        raise HubError("checkpoint_mismatch", "Checkpoint lineage or consumption binding is inconsistent.", "result.checkpoint")
    body = {key: value for key, value in checkpoint.items() if key != "checkpoint_id"}
    if checkpoint.get("checkpoint_id") != digest(body):
        raise HubError("checkpoint_digest", "Checkpoint content digest does not match.", "result.checkpoint.checkpoint_id")


def validate_telemetry(telemetry: dict, simulation: bool, examples: list[dict], prior_steps: int) -> None:
    fields = {"schema_version", "simulation", "optimizer", "loss_definition", "units", "series"}
    version = telemetry.get("schema_version") if isinstance(telemetry, dict) else None
    if version == 2:
        fields |= {"smoothing", "observation_clock"}
    if (not isinstance(telemetry, dict) or set(telemetry) != fields
            or type(version) is not int or version not in (1, 2)
            or telemetry["simulation"] is not simulation
            or any(not isinstance(telemetry[key], str) or not telemetry[key].strip() for key in ("optimizer", "loss_definition"))
            or telemetry["units"] != {"loss": "nats", "learning_rate": "unitless"}
            or not isinstance(telemetry["series"], list) or len(telemetry["series"]) != len(examples)):
        raise HubError("training_telemetry", "Training telemetry needs versioned definitions, units and exactly one row per committed step.", "telemetry")
    if version == 2 and (telemetry["smoothing"] != {"method": "none"}
                         or telemetry["observation_clock"] not in ("wall_clock", "synthetic_optimizer_step")
                         or (telemetry["observation_clock"] == "synthetic_optimizer_step" and not simulation)):
        raise HubError("training_telemetry", "Retain unsmoothed observations with a declared clock; a synthetic clock requires simulation.", "telemetry")
    inputs, supervised = 0, 0
    previous_observation = None
    keys = {"optimizer_step", "attempt_input_tokens", "attempt_supervised_tokens", "loss", "learning_rate"}
    if version == 2:
        keys |= {"loss_numerator", "loss_denominator", "observed_at"}
    for index, (point, example) in enumerate(zip(telemetry["series"], examples), start=1):
        inputs += len(example["input_ids"])
        step_supervised = sum(label != -100 for label in example["labels"])
        supervised += step_supervised
        counters = {"optimizer_step": prior_steps + index, "attempt_input_tokens": inputs,
                    "attempt_supervised_tokens": supervised}
        if (not isinstance(point, dict) or set(point) != keys
                or any(type(point[key]) is not int or point[key] != value for key, value in counters.items())
                or any(type(point[key]) not in (int, float) or not 0 <= point[key] <= sys.float_info.max
                       for key in ("loss", "learning_rate"))):
            raise HubError("training_telemetry", "Step observations must match committed exposure and contain finite nonnegative loss/LR values.", f"telemetry.series[{index - 1}]")
        if version == 2:
            location = f"telemetry.series[{index - 1}]"
            if (type(point["loss_denominator"]) is not int or point["loss_denominator"] != step_supervised
                    or point["loss_denominator"] <= 0
                    or type(point["loss_numerator"]) not in (int, float)
                    or not 0 <= point["loss_numerator"] <= sys.float_info.max
                    or not math.isclose(point["loss"], point["loss_numerator"] / point["loss_denominator"], rel_tol=1e-12, abs_tol=0)):
                raise HubError("training_telemetry", "Raw loss must equal its numerator divided by the committed step's supervised-token count.", location)
            try:
                observed = datetime.fromisoformat(point["observed_at"])
            except (TypeError, ValueError) as exc:
                raise HubError("training_telemetry", "observed_at must be a timezone-aware ISO-8601 timestamp.", location) from exc
            if observed.utcoffset() is None or (previous_observation is not None and observed <= previous_observation):
                raise HubError("training_telemetry", "Observation timestamps must include timezones and increase with optimizer steps.", location)
            previous_observation = observed


def _read_result(path: Path) -> dict[str, Any]:
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise HubError("invalid_worker_output", "Worker evidence must be a regular file, never a symlink or device.", str(path))
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise HubError("invalid_worker_output", "Worker did not produce readable JSON evidence.", str(path),
                       "Inspect the preserved attempt logs and retry with a corrected adapter.") from exc


class CommandTrainer:
    """Bridge a trainer to the request/result-file contract, without a framework dependency.

    The command receives `--request PATH --output PATH`. A real trainer must
    produce the runtime evidence itself; missing hooks are a hard failure.
    """

    def __init__(self, argv: tuple[str, ...], *, simulation: bool = False, adapter_id: str = "command-trainer@1"):
        if type(simulation) is not bool:
            raise HubError("adapter_simulation", "Adapter simulation must be an explicit boolean.", "simulation")
        self.argv = argv
        self.simulation = simulation
        self.adapter_id = adapter_id

    def descriptor(self) -> dict:
        return command_descriptor("training", self.argv, self.simulation, self.adapter_id)

    def run(self, lock: dict[str, Any], prepared: dict[str, Any], directory: Path,
            *, backend: ExecutionBackend | None = None, site: Site | None = None,
            fault: str | None = None, granularity: str = "row", parent: dict[str, Any] | None = None,
            continuation: str = "fresh", timeout_seconds: float = 30) -> dict[str, Any]:
        if backend is not None and site is not None:
            raise HubError("execution_binding", "Choose a configured backend or a site, not both.", "execution",
                           "Configure the site on the explicit backend to avoid an ignored site override.")
        if not self.simulation and fault is not None:
            raise HubError("real_fault_injection", "Fault injection belongs to simulation adapters only.", "fault")
        attempt_id = uuid4().hex
        request = _request(lock, prepared, attempt_id, granularity, parent, continuation, fault, self.simulation)
        attempt = Path(directory).resolve() / f"attempt-{attempt_id}"
        attempt.mkdir(parents=True)
        request_path, result_path = attempt / "request.json", attempt / "result.json"
        request_path.write_bytes(canonical_json(request))
        effective_site = site or Site.local(Path(directory))
        executor = backend or (SlurmShimBackend(effective_site) if effective_site.scheduler == "slurm-shim" else LocalBackend(effective_site))
        job = JobSpec((*self.argv, "--request", str(request_path), "--output", str(result_path)), attempt,
                      env={"PYTHONPATH": str(Path(__file__).resolve().parents[1])}, timeout_seconds=timeout_seconds,
                      input_ids=(request["lock_id"], request["preparation_id"]), expected_outputs=("result.json",),
                      simulation=self.simulation)
        try:
            execution = executor.run(job)
            (attempt / "execution.json").write_bytes(canonical_json(execution))
            if execution["state"] != "completed":
                raise HubError("training_execution_failed", f"Training attempt ended as {execution['state']}.", str(attempt),
                               "Inspect execution.json; retry creates a new attempt and preserves this evidence.")
            result = _read_result(result_path)
            validate_training_result(request, result)
        except HubError as exc:
            (attempt / "failure.json").write_bytes(canonical_json({"error": str(exc), "attempt_id": attempt_id}))
            raise
        return {**result, "execution": execution, "attempt_directory": str(attempt)}


class ShimTrainer(CommandTrainer):
    def __init__(self):
        super().__init__((sys.executable, "-m", "prelude_hub.worker", "train"), simulation=True,
                         adapter_id="prelude-shim-trainer@1")


def verify_rollout_archive(path: Path) -> dict[str, Any]:
    """Verify retained trace bytes independently; never remove scratch data."""
    root = Path(path)
    if (root / "manifest.json").is_symlink():
        raise HubError("archive_path", "Archive manifest cannot be a symlink.", str(root / "manifest.json"))
    manifest = _read_result(root / "manifest.json")
    if not isinstance(manifest, dict) or set(manifest) != {"schema_version", "kind", "simulation", "inclusion", "files", "summary"} or manifest["schema_version"] != 1 or manifest["kind"] != "rollout_archive":
        raise HubError("archive_schema", "Unsupported rollout archive manifest.", str(root / "manifest.json"))
    if manifest["inclusion"] != "all_preflight_cases":
        raise HubError("archive_inclusion", "Trace inclusion is not explicit or supported.", "manifest.inclusion")
    if not isinstance(manifest["files"], dict) or set(manifest["files"]) != {"traces.json"} or {p.name for p in root.iterdir()} != {"manifest.json", "traces.json"}:
        raise HubError("archive_files", "Archive must list exactly traces.json.", "manifest.files")
    trace_path = root / "traces.json"
    if trace_path.is_symlink():
        raise HubError("archive_path", "Archive trace cannot be a symlink.", str(trace_path))
    traces = _read_result(trace_path)
    if bytes_digest(trace_path.read_bytes()) != manifest["files"]["traces.json"]:
        raise HubError("archive_digest", "Archived trace bytes do not match their digest.", str(trace_path))
    validate_rl_result(traces)
    expected_summary = {"raw_rollouts": len(traces["cases"]), "effective_rollouts": sum(c["accepted"] for c in traces["cases"]),
                        "rejections": [c["reason"] for c in traces["cases"] if not c["accepted"]]}
    if manifest["summary"] != expected_summary or manifest["simulation"] != traces["simulation"]:
        raise HubError("archive_summary", "Archive summary or simulation status differs from retained traces.", "manifest.summary")
    return manifest


def validate_rl_result(result: dict[str, Any]) -> None:
    if not isinstance(result, dict) or set(result) != {"schema_version", "kind", "simulation", "cases"} or type(result["schema_version"]) is not int or result["schema_version"] != 1 or result["kind"] != "rl_preflight" or type(result["simulation"]) is not bool:
        raise HubError("rl_receipt_schema", "Invalid RL preflight receipt.", "rl.result")
    cases = result["cases"]
    names = ["positive", "negative", "empty", "truncated", "malformed", "missing_resource", "reasoning_only_empty_final", "wrong_language"]
    if not isinstance(cases, list) or any(not isinstance(case, dict) for case in cases) or [case.get("case") for case in cases] != names:
        raise HubError("rl_coverage", "RL preflight must exercise every required case exactly once.", "rl.cases")
    for case in cases:
        required = {"case", "raw", "reward", "accepted", "status", "reason", "length", "language", "task"}
        expected_reward = {"positive": 1, "negative": 0}.get(case["case"])
        if (set(case) != required or case["reward"] != expected_reward
                or (expected_reward is not None and type(case["reward"]) not in (int, float))):
            raise HubError("rl_unsafe_reward", "Valid controls have numeric rewards; failures must have null reward, not zero.", f"rl.{case['case']}")
        if (type(case["accepted"]) is not bool or not isinstance(case["raw"], str)
                or case["accepted"] != (case["case"] in {"positive", "negative"}) or case["length"] != len(case["raw"])
                or case["status"] != ("scored" if case["accepted"] else case["reason"])):
            raise HubError("rl_accounting", "Reward preflight acceptance or length accounting differs from evidence.", f"rl.{case['case']}")


def rl_preflight(directory: Path, *, backend: ExecutionBackend | None = None,
                 fault: str | None = None) -> dict[str, Any]:
    attempt = Path(directory).resolve() / f"rl-{uuid4().hex}"
    attempt.mkdir(parents=True)
    request = {"schema_version": 1, "kind": "rl_request", "fault": fault, "simulation": True}
    (attempt / "request.json").write_bytes(canonical_json(request))
    job = JobSpec((sys.executable, "-m", "prelude_hub.worker", "rl", "--request", str(attempt / "request.json"),
                   "--output", str(attempt / "result.json")), attempt,
                  env={"PYTHONPATH": str(Path(__file__).resolve().parents[1])}, expected_outputs=("result.json",))
    execution = (backend or LocalBackend()).run(job)
    (attempt / "execution.json").write_bytes(canonical_json(execution))
    if execution["state"] != "completed":
        raise HubError("rl_execution_failed", "RL preflight worker failed.", str(attempt))
    result = _read_result(attempt / "result.json")
    validate_rl_result(result)
    archive = attempt / "archive"
    archive.mkdir()
    (archive / "traces.json").write_bytes(canonical_json(result))
    manifest = {"schema_version": 1, "kind": "rollout_archive", "simulation": True,
                "inclusion": "all_preflight_cases", "files": {"traces.json": digest(result)},
                "summary": {"raw_rollouts": len(result["cases"]), "effective_rollouts": sum(c["accepted"] for c in result["cases"]),
                            "rejections": [c["reason"] for c in result["cases"] if not c["accepted"]]}}
    (archive / "manifest.json").write_bytes(canonical_json(manifest))
    verify_rollout_archive(archive)
    return {"result": result, "execution": execution, "archive": str(archive), "archive_id": digest(manifest)}
