"""Bounded, single-device Transformers bridge over the existing training port.

This module has no torch dependency. The worker owns model execution; these
functions bind its observations and retained checkpoint bytes to hub evidence.
"""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import re

from .errors import HubError
from .identity import bytes_digest, digest
from .pinned_files import file_entry, verify_files
from .settings import parameters, validate_configuration
from .training import _request, training_schedule, validate_training_result


ADAPTER = "transformers-single-gpu@1"
STATE_FILES = {"config.json", "trainer_state.json", "optimizer.pt", "scheduler.pt", "rng_state.pth"}
PACKAGES = {"torch", "transformers", "accelerate"}


def runtime_identity(config: dict) -> dict:
    """Scientific runtime configuration; only the local weight locator is excluded."""
    if (not isinstance(config, dict) or not {"schema_version", "model", "dtype"} <= set(config) <= {"schema_version", "model", "dtype", "packages"}
            or type(config["schema_version"]) is not int or config["schema_version"] != 1
            or config["dtype"] not in ("float32", "bfloat16") or not isinstance(config["model"], dict)):
        raise HubError("GPU_RUNTIME", "Use runtime schema 1 with model and float32/bfloat16 dtype.")
    if "packages" in config and (not isinstance(config["packages"], dict) or set(config["packages"]) != PACKAGES
            or any(not isinstance(value, str) or not value or re.search(r"\s|[<>=!*]", value) for value in config["packages"].values())):
        raise HubError("GPU_PACKAGES", "Pin exact torch, transformers and accelerate versions; ranges and missing versions are unsupported.")
    model = config["model"]
    if model.get("kind") == "synthetic_gpt2":
        if (set(model) != {"kind", "vocab_size", "hidden_size", "layers", "heads"}
                or any(type(model[key]) is not int or model[key] <= 0 for key in ("vocab_size", "hidden_size", "layers", "heads"))
                or model["hidden_size"] % model["heads"]):
            raise HubError("GPU_RUNTIME", "Synthetic GPT2 requires positive dimensions and hidden_size divisible by heads.")
    elif model.get("kind") == "local_pretrained":
        if (set(model) != {"kind", "path", "revision", "files"}
                or not isinstance(model["path"], str) or not model["path"]
                or not isinstance(model["revision"], str) or not re.fullmatch(r"[0-9a-f]{40}", model["revision"])
                or not isinstance(model["files"], dict) or "config.json" not in model["files"]
                or not any(isinstance(name, str) and name.endswith(".safetensors") for name in model["files"])):
            raise HubError("GPU_RUNTIME", "Local pretrained models require a commit, config and safetensors file pins.")
    else:
        raise HubError("GPU_RUNTIME", "Choose synthetic_gpt2 or a pinned local_pretrained model; downloads are disabled.")
    identity = deepcopy(config)
    identity["model"].pop("path", None)
    return identity


def validate_request(request: dict, runtime: dict) -> dict:
    identity = runtime_identity(runtime)
    expected = _request(request["lock"], request["prepared"], request["attempt_id"], request["granularity"],
                        request["parent"], request["continuation"], None, False)
    if request != expected:
        raise HubError("GPU_REQUEST", "The worker requires an unchanged real training request without injected faults.")
    if request["lock"].get("gpu_runtime") != digest(identity):
        raise HubError("GPU_RUNTIME_BINDING", "Freeze the scientific runtime identity into lock.gpu_runtime before training.")
    if type(request["lock"].get("seed")) is not int or not 0 <= request["lock"]["seed"] < 2**32:
        raise HubError("GPU_SEED", "Freeze an explicit integer seed in [0, 2**32).")
    settings = parameters(request["lock"].get("training_config"))
    if settings["micro_batch_size"] != 1 or settings["gradient_accumulation"] != 1 or settings["packing"]:
        raise HubError("GPU_UNSUPPORTED", "This bridge supports micro_batch_size=1, gradient_accumulation=1 and packing=false.")
    for row in request["prepared"]["examples"]:
        if (len(row["input_ids"]) < 2 or row["labels"][0] != -100
                or len(row["input_ids"]) > settings["sequence_length"]
                or row.get("attention_mask", [1] * len(row["input_ids"])) != [1] * len(row["input_ids"])):
            raise HubError("GPU_CAUSAL_MASK", "Use unpadded causal examples within sequence_length with an unsupervised first token.", row["record_id"])
        if runtime["model"]["kind"] == "synthetic_gpt2" and max(row["input_ids"]) >= runtime["model"]["vocab_size"]:
            raise HubError("GPU_VOCABULARY", "Prepared token IDs exceed the synthetic model vocabulary.", row["record_id"])
    return settings


def verify_checkpoint_files(checkpoint: dict, directory: Path) -> None:
    body = {key: value for key, value in checkpoint.items() if key != "checkpoint_id"}
    if checkpoint.get("checkpoint_id") != digest(body) or checkpoint.get("simulation") is not False:
        raise HubError("GPU_CHECKPOINT", "A real checkpoint with a valid content identity is required.")
    evidence = checkpoint.get("runtime")
    if (not isinstance(evidence, dict) or evidence.get("adapter") != ADAPTER
            or not isinstance(checkpoint.get("files"), dict)
            or not STATE_FILES <= set(checkpoint["files"])
            or not any(name.endswith(".safetensors") for name in checkpoint["files"])):
        raise HubError("GPU_CHECKPOINT", "Retain model weights and native optimizer, scheduler, RNG and Trainer state.")
    verify_files(directory, checkpoint["files"])
    state = json.loads((Path(directory) / "trainer_state.json").read_text())
    if state.get("global_step") != checkpoint["full_state"]["optimizer"]["steps"]:
        raise HubError("GPU_CHECKPOINT", "Native Trainer progress disagrees with checkpoint counters.")


def train(request: dict, runtime: dict, directory: Path, *, runner, parent_directory: Path | None = None,
          stop_after_steps: int | None = None) -> dict:
    """Run an observed native trainer, then verify every committed row and state file."""
    settings = validate_request(request, runtime)
    examples, delivered, offset, prior_steps = training_schedule(request)
    if stop_after_steps is not None and (type(stop_after_steps) is not int or not 0 < stop_after_steps <= len(examples)):
        raise HubError("GPU_STOP_LIMIT", "stop_after_steps must be a positive number of remaining optimizer steps.")
    if (request["parent"] is None) != (parent_directory is None):
        raise HubError("GPU_PARENT", "Resume/fork requires the retained parent directory; fresh training has none.")
    if parent_directory is not None:
        verify_checkpoint_files(request["parent"], parent_directory)
        if request["parent"]["runtime"]["runtime_id"] != digest(runtime_identity(runtime)):
            raise HubError("GPU_PARENT", "Parent model and numerical runtime differ; this bridge cannot convert them.")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    observed = runner(request, runtime, directory, parent_directory=parent_directory, stop_after_steps=stop_after_steps)
    if "packages" in runtime and observed["versions"] != runtime["packages"]:
        raise HubError("GPU_PACKAGES", "Observed training packages differ from the frozen runtime pins.")
    points = observed["series"]
    count = len(points)
    target = len(examples) if stop_after_steps is None else stop_after_steps
    if count != target or observed["rows"] != [digest({key: row[key] for key in ("input_ids", "labels")}) for row in examples[:count]]:
        raise HubError("GPU_EXECUTION_EVIDENCE", "Observed optimizer steps or actual model inputs differ from the committed schedule.")
    if (observed["initial_parameter_sample"] == observed["final_parameter_sample"]
            or observed["device"].get("type") != "cuda" or observed["device"].get("count") != 1):
        raise HubError("GPU_EXECUTION_EVIDENCE", "Require an observed single GPU and changed model parameter samples.")
    native_path = directory / "native-training.json"
    raw = native_path.read_bytes()
    native = json.loads(raw)
    bindings = {key: ["effective", key] for key in settings}
    configuration = {"schema_version": 2, "simulation": False, "native_style": ADAPTER,
        "submitted": request["lock"].get("training_config", {}), "resolved": settings,
        "effective": native["effective"], "native": native, "native_bytes": raw.decode(),
        "native_digest": bytes_digest(raw), "bindings": bindings,
        "qualification": "Single GPU Transformers Trainer; exact prepared labels, one row per step, no packing."}
    validate_configuration(request["lock"].get("training_config", {}), configuration)
    committed = delivered[:count]
    consumption = {"granularity": request["granularity"], "delivered_occurrences": delivered,
        "committed_occurrences": committed if request["granularity"] == "row" else None,
        "committed_record_ids": sorted({row["record_id"] for row in committed}) if request["granularity"] == "row" else None,
        "committed_steps": count, "input_tokens": sum(len(row["input_ids"]) for row in examples[:count]),
        "supervised_tokens": sum(sum(label != -100 for label in row["labels"]) for row in examples[:count])}
    checkpoint_directory = Path(observed["checkpoint_directory"])
    if not checkpoint_directory.resolve().is_relative_to(directory.resolve()):
        raise HubError("GPU_CHECKPOINT", "Native checkpoint must remain inside its attempt directory.")
    files = {path.relative_to(checkpoint_directory).as_posix(): file_entry(path)
             for path in sorted(checkpoint_directory.rglob("*")) if path.is_file()}
    evidence = {"schema_version": 1, "adapter": ADAPTER, "runtime_id": digest(runtime_identity(runtime)),
        "model": runtime_identity(runtime)["model"], "dtype": runtime["dtype"],
        "synthetic_model": runtime["model"]["kind"] == "synthetic_gpt2",
        "device": observed["device"], "versions": observed["versions"],
        "initial_parameter_sample": observed["initial_parameter_sample"], "final_parameter_sample": observed["final_parameter_sample"],
        "checkpoint_directory": checkpoint_directory.relative_to(directory).as_posix(),
        "delivery_definition": "planned sequential sampler materialized in memory; commitment follows optimizer callbacks",
        "resume_level": "native weights/optimizer/scheduler/RNG restoration; no bit-identical GPU claim"}
    checkpoint = {"lock_id": request["lock_id"], "simulation": False,
        "parents": [] if request["parent"] is None else [request["parent"]["checkpoint_id"]],
        "compatibility": request["compatibility"], "preparation_id": request["preparation_id"],
        "consumption": consumption, "continuation": request["continuation"], "files": files, "runtime": evidence,
        "full_state": {"optimizer": {"steps": prior_steps + count}, "scheduler": {"steps": prior_steps + count},
                       "sampler": {"position": offset + count, "preparation_id": request["preparation_id"]}}}
    checkpoint["checkpoint_id"] = digest(checkpoint)
    result = {"schema_version": 2 if "training_config" in request["lock"] else 1, "kind": "training_result",
        "attempt_id": request["attempt_id"], "lock_id": request["lock_id"], "preparation_id": request["preparation_id"],
        "simulation": False, "effective": {"lock": request["lock"], "granularity": request["granularity"],
            "continuation": request["continuation"], "unknown_overrides": []}, "checkpoint": checkpoint,
        "consumption": consumption, "mask_receipt": request["prepared"]["receipt"],
        "telemetry": {"schema_version": 2, "simulation": False, "optimizer": "torch.optim.AdamW via Transformers Trainer",
            "smoothing": {"method": "none"}, "observation_clock": "wall_clock",
            "loss_definition": "causal-next-token-cross-entropy-over-exact-prepared-labels@1",
            "units": {"loss": "nats", "learning_rate": "unitless"}, "series": points}}
    if "training_config" in request["lock"]:
        result["configuration_receipt"] = configuration
    validate_training_result(request, result)
    verify_checkpoint_files(checkpoint, checkpoint_directory)
    return result
