"""Operational bindings for real workers; scientific identities exclude locators.

The workers own framework behavior. These adapters only stage requests and bind
retained files to the ordinary training/evaluation subprocess ports.
"""
from copy import deepcopy
import json
from pathlib import Path
import shutil
from uuid import uuid4

from .adapters import command_descriptor
from .errors import HubError
from .evaluation import CommandEvaluationAdapter, validate_bundle
from .gpu_training import ADAPTER, runtime_identity, verify_checkpoint_files, verify_files
from .identity import bytes_digest, canonical_json, digest
from .training import CommandTrainer


class GpuTrainer:
    simulation = False

    def __init__(self, argv: tuple[str, ...], runtime: dict):
        self.argv, self.runtime = tuple(argv), deepcopy(runtime)
        self.identity = runtime_identity(runtime)

    def descriptor(self) -> dict:
        value = command_descriptor("training", self.argv, False, ADAPTER)
        value["configuration"]["gpu_runtime"] = self.identity
        return value

    def run(self, lock, prepared, directory, *, parent_directory=None, stop_after_steps=None, **options):
        if lock.get("gpu_runtime") != digest(self.identity):
            raise HubError("GPU_RUNTIME_BINDING", "The frozen model runtime differs from this training adapter.")
        if options.get("parent") is not None:
            if parent_directory is None:
                raise HubError("GPU_PARENT", "Provide the verified retained native checkpoint directory.")
            verify_checkpoint_files(options["parent"], Path(parent_directory))
        binding = Path(directory).resolve() / ("gpu-inputs-" + uuid4().hex)
        binding.mkdir(parents=True)
        runtime_path = binding / "runtime.json"
        runtime_path.write_bytes(canonical_json(self.runtime))
        argv = [*self.argv, "--runtime", str(runtime_path)]
        if parent_directory is not None:
            argv += ["--parent-directory", str(parent_directory)]
        if stop_after_steps is not None:
            argv += ["--stop-after-steps", str(stop_after_steps)]
        result = CommandTrainer(tuple(argv), simulation=False, adapter_id=ADAPTER).run(
            lock, prepared, directory, **{"timeout_seconds": 3600, **options})
        evidence = result["checkpoint"]["runtime"]
        if (evidence["runtime_id"] != digest(self.identity) or evidence["model"] != self.identity["model"]
                or evidence["dtype"] != self.identity["dtype"]):
            raise HubError("GPU_RUNTIME_BINDING", "Returned checkpoint differs from the frozen model runtime.")
        native = _native_directory(result)
        verify_checkpoint_files(result["checkpoint"], native)
        return result


class GpuEvaluator:
    simulation = False

    def __init__(self, argv: tuple[str, ...], *, tokenizer: Path, files: dict,
                 template: Path | None = None):
        self.argv, self.tokenizer = tuple(argv), Path(tokenizer)
        self.files, self.template = deepcopy(files), template
        verify_files(self.tokenizer, self.files)

    def descriptor(self) -> dict:
        from .gpu_evaluation import ADAPTER as evaluation_adapter
        value = command_descriptor("evaluation", self.argv, False, evaluation_adapter)
        value["configuration"].update(tokenizer_files=self.files,
            template_sha256=bytes_digest(self.template.read_bytes()) if self.template else None)
        return value

    def run(self, lock, checkpoint, directory, *, checkpoint_directory=None, **options):
        from .gpu_evaluation import ADAPTER as evaluation_adapter
        if checkpoint_directory is None:
            raise HubError("GPU_CHECKPOINT", "Evaluation requires verified retained model state files.")
        verify_checkpoint_files(checkpoint, Path(checkpoint_directory))
        verify_files(self.tokenizer, self.files)
        descriptor = self.descriptor()
        binding = Path(directory).resolve() / ("gpu-eval-inputs-" + uuid4().hex)
        binding.mkdir(parents=True)
        checkpoint_path, manifest_path = binding / "checkpoint.json", binding / "tokenizer-files.json"
        checkpoint_path.write_bytes(canonical_json(checkpoint))
        manifest_path.write_bytes(canonical_json(self.files))
        argv = [*self.argv, "--checkpoint", str(checkpoint_path),
                "--checkpoint-directory", str(checkpoint_directory), "--tokenizer", str(self.tokenizer),
                "--tokenizer-manifest", str(manifest_path)]
        if self.template is not None:
            argv += ["--template", str(self.template)]
        result = CommandEvaluationAdapter(tuple(argv), simulation=False, adapter_id=evaluation_adapter).run(
            lock, checkpoint, directory, **{"timeout_seconds": 3600, **options})
        retained = _evaluation_directory(result)
        snapshot = retained / "tokenizer"
        snapshot.mkdir()
        for name in self.files:
            target = snapshot / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(self.tokenizer / name, target)
        template_sha256 = None
        if self.template is not None:
            raw = self.template.read_bytes()
            (retained / "template.jinja").write_bytes(raw)
            template_sha256 = bytes_digest(raw)
        (retained / "trace-binding.json").write_bytes(canonical_json({"schema_version": 1,
            "tokenizer_files": self.files, "template_sha256": template_sha256}))
        _evaluation_capture(retained, result, checkpoint=checkpoint, adapter=descriptor)
        return result


def _capture_need(condition, message):
    if not condition:
        raise HubError("GPU_EVAL_CAPTURE", message, hint="Retain the exact generation trace, tokenizer snapshot and template with the evaluation.")


def _evaluation_directory(bundle: dict) -> Path:
    name = bundle.get("attempt_directory")
    _capture_need(isinstance(name, str) and bool(name), "Evaluation requires its original attempt directory.")
    directory = Path(name)
    _capture_need(directory.is_dir() and not directory.is_symlink(), "Evaluation attempt must be a retained regular directory.")
    return directory


def _capture_bytes(path: Path) -> bytes:
    _capture_need(path.is_file() and not path.is_symlink(), "Captured evaluation files must be regular local files.")
    return path.read_bytes()


def _capture_json(path: Path) -> tuple[bytes, dict]:
    try:
        raw = _capture_bytes(path)
        return raw, json.loads(raw)
    except (OSError, ValueError) as exc:
        raise HubError("GPU_EVAL_CAPTURE", "Captured evaluation evidence is unreadable or invalid JSON.", str(path)) from exc


def _evaluation_capture(directory: Path, bundle: dict, *, checkpoint=None, adapter=None) -> dict[str, bytes]:
    """Reconcile retained token IDs and decoded bytes with the sealed worker facts."""
    validate_bundle(bundle)
    binding_raw, binding = _capture_json(directory / "trace-binding.json")
    _capture_need(isinstance(binding, dict) and set(binding) == {"schema_version", "tokenizer_files", "template_sha256"}
                  and type(binding["schema_version"]) is int and binding["schema_version"] == 1,
                  "Unsupported tokenizer snapshot binding.")
    if adapter is not None:
        from .gpu_evaluation import ADAPTER as evaluator
        _capture_need(adapter.get("implementation") == evaluator and adapter.get("simulation") is False
                      and binding["tokenizer_files"] == adapter.get("configuration", {}).get("tokenizer_files")
                      and binding["template_sha256"] == adapter.get("configuration", {}).get("template_sha256"),
                      "Retained tokenizer/template snapshot differs from the frozen evaluation adapter.")
    snapshot = directory / "tokenizer"
    verify_files(snapshot, binding["tokenizer_files"])
    generation_raw, capture = _capture_json(directory / "generation.json")
    files = {"trace-binding.json": binding_raw, "generation.json": generation_raw}
    for name, entry in binding["tokenizer_files"].items():
        raw = _capture_bytes(snapshot / name)
        _capture_need(bytes_digest(raw) == entry["sha256"] and len(raw) == entry["bytes"], "Tokenizer bytes changed while retaining the snapshot.")
        files["tokenizer/" + name] = raw
    try:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True, trust_remote_code=False)
    except Exception as exc:
        raise HubError("TOKENIZER_RUNTIME", f"The current tokenizer environment cannot decode the retained snapshot ({type(exc).__name__}).", str(snapshot),
                       "Use the locked qualification/gpu environment: uv run --project qualification/gpu --locked python. Preserve tokenizer metadata unchanged.") from exc
    if binding["template_sha256"] is not None:
        raw = _capture_bytes(directory / "template.jinja")
        _capture_need(bytes_digest(raw) == binding["template_sha256"], "Retained evaluation template differs from its pin.")
        tokenizer.chat_template = raw.decode("utf-8")
        files["template.jinja"] = raw
    keys = {"schema_version", "simulation", "checkpoint_id", "bundle_id", "synthetic_model", "runtime_revision", "qualification", "traces"}
    protocol = bundle["effective"]["protocol"]
    worker_id = digest({key: value for key, value in bundle.items() if key not in {"bundle_id", "execution", "attempt_directory"}})
    _capture_need(isinstance(capture, dict) and set(capture) == keys and type(capture["schema_version"]) is int
                  and capture["schema_version"] == 1 and capture["simulation"] is False and bundle["simulation"] is False
                  and capture["checkpoint_id"] == bundle["checkpoint_id"] and capture["bundle_id"] == worker_id
                  and capture["runtime_revision"] == protocol["runtime_revision"] and type(capture["synthetic_model"]) is bool
                  and isinstance(capture["qualification"], str) and bool(capture["qualification"])
                  and isinstance(capture["traces"], list), "Generation capture differs from its worker bundle or runtime pin.")
    if checkpoint is not None:
        _capture_need(checkpoint["checkpoint_id"] == bundle["checkpoint_id"]
                      and capture["synthetic_model"] is checkpoint["runtime"]["synthetic_model"]
                      and capture["synthetic_model"] == (checkpoint["runtime"]["model"]["kind"] == "synthetic_gpt2"),
                      "Generation capture differs from the retained checkpoint/model kind.")
    traces = capture["traces"]
    _capture_need(len(traces) == len(bundle["attempts"]) and all(isinstance(row, dict)
                  and set(row) == {"attempt_id", "input_ids", "output_ids"} for row in traces),
                  "Generation capture must retain exactly one complete token trace per attempt.")
    _capture_need([row["attempt_id"] for row in traces] == bundle["effective"]["expected_attempt_ids"]
                  == [row["attempt_id"] for row in bundle["attempts"]], "Captured attempts are missing, reordered or duplicated.")
    _capture_need(digest(tokenizer.backend_tokenizer.to_str()) == protocol["tokenizer"], "Retained tokenizer differs from the protocol identity.")
    _capture_need(protocol["template"] == "raw-prompt@1" or protocol["template"] == digest(tokenizer.chat_template),
                  "Retained chat template differs from the protocol identity.")
    _capture_need(len(protocol["stops"]) == 1, "Captured greedy generation requires one explicit EOS token.")
    eos = tokenizer.convert_tokens_to_ids(protocol["stops"][0])
    _capture_need(eos is not None and eos != tokenizer.unk_token_id, "Captured EOS must be part of the retained tokenizer vocabulary.")
    for trace, attempt in zip(traces, bundle["attempts"]):
        for field, count in (("input_ids", "input"), ("output_ids", "output")):
            tokens = trace[field]
            _capture_need(isinstance(tokens, list) and bool(tokens) and all(type(token) is int and token >= 0 for token in tokens)
                          and len(tokens) == attempt["token_counts"][count], "Captured token IDs differ from attempt token accounting.")
        _capture_need(tokenizer(attempt["rendered_input"], add_special_tokens=False)["input_ids"] == trace["input_ids"]
                      and tokenizer.decode(trace["input_ids"], skip_special_tokens=False) == attempt["rendered_input"]
                      and tokenizer.decode(trace["output_ids"], skip_special_tokens=False) == attempt["raw_output"],
                      "Captured token IDs do not reproduce the retained prompt and raw model output.")
        output = trace["output_ids"]
        stopped = output[-1] == eos
        _capture_need(eos not in output[:-1] and (stopped or len(output) == protocol["max_output_tokens"])
                      and tokenizer.decode(output[:-1] if stopped else output, skip_special_tokens=False) == attempt["channels"]["final"]
                      and attempt["channels"]["reasoning"] == "" and attempt["channels"]["tools"] == [],
                      "Captured output does not reproduce the declared final channel and stopping behavior.")
    return files


def evaluation_files(bundle: dict) -> dict[str, bytes]:
    """Retain bounded raw generation and its independently verifiable tokenizer."""
    return _evaluation_capture(_evaluation_directory(bundle), bundle)


def validate_evaluation_files(store, evaluation_id: str, checkpoint: dict) -> None:
    """Review from immutable attachments; original attempt paths are unnecessary."""
    item = store.get(evaluation_id)
    payload = item["payload"]
    if payload.get("mode") == "observational":
        adapter = store.get(payload["evaluation_spec"])["payload"]["adapter"]
    else:
        adapter = store.get(payload["bundle"]["lock_id"])["payload"]["adapters"]["evaluation"]
    files = _evaluation_capture(store.path(evaluation_id), payload["bundle"], checkpoint=checkpoint, adapter=adapter)
    _capture_need(set(files) == set(item["files"]), "Retained evaluation attachment membership differs from its capture.")


def checkpoint_paths(training: dict) -> dict[str, Path]:
    """Only independently verified worker files may enter immutable storage."""
    checkpoint = training["checkpoint"]
    native = _native_directory(training)
    verify_checkpoint_files(checkpoint, native)
    return {"native/" + name: native / name for name in checkpoint["files"]}


def _native_directory(training: dict) -> Path:
    root = Path(training["attempt_directory"])
    name = training["checkpoint"]["runtime"]["checkpoint_directory"]
    if (not isinstance(name, str) or not name or name == "." or Path(name).is_absolute()
            or ".." in Path(name).parts or "\\" in name or str(Path(name)) != name):
        raise HubError("GPU_CHECKPOINT_FILES", "Native state must be a relative directory inside its attempt.")
    native = root / name
    if not native.resolve().is_relative_to(root.resolve()) or root.is_symlink():
        raise HubError("GPU_CHECKPOINT_FILES", "Native state must remain inside its original attempt directory.")
    return native


def retained_checkpoint(store, artifact_id: str) -> Path:
    manifest = store.get(artifact_id)
    checkpoint = manifest["payload"].get("checkpoint")
    if (manifest["kind"] != "checkpoint" or not isinstance(checkpoint, dict)
            or checkpoint.get("simulation") is not False):
        raise HubError("GPU_PARENT", "A real worker requires retained native GPU checkpoint state.", artifact_id,
                       "Use a native trained checkpoint; conversion from CPU fixtures or weighted CPU merges is not implemented.")
    if set(manifest["files"]) != {"native/" + name for name in checkpoint.get("files", {})}:
        raise HubError("GPU_CHECKPOINT_FILES", "Stored native checkpoint membership differs from its worker receipt.")
    directory = store.path(artifact_id) / "native"
    verify_checkpoint_files(checkpoint, directory)
    return directory
