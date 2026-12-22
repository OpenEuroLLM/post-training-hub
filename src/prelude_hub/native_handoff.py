"""Prepare native producer runs without constructing a training launcher.

The producer owns config validation, source freezing and launch rendering. The
hub streams conversations, records identities and requires local assets.
"""
from copy import deepcopy
from io import BytesIO
from functools import partial
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
from uuid import uuid4

import yaml

from .config import fields, load_mapping
from .errors import HubError
from .identity import bytes_digest, canonical_json, digest
from .native_guard import WORKER_GUARD
from .pinned_files import file_entry
from .sft_bindings import needs_source_materialization
from .store import _read_regular, _sync, _write

PATCH = Path(__file__).with_name("integration_patches") / "post-training-native-handoff.patch"
PATHS = {"post_training_checkout", "model_path", "tokenizer_path", "train_data", "chat_template", "output_root", "site_config"}
OFFLINE = {"HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "WANDB_MODE": "disabled", "PYTHONDONTWRITEBYTECODE": "1"}


def _need(condition, message, location="native handoff"):
    if not condition:
        raise HubError("NATIVE_PREPARATION", message, str(location))


def _run(argv, cwd):
    try:
        result = subprocess.run(argv, cwd=cwd, env={**os.environ, **OFFLINE, "PYTHONPATH": str(cwd / "src"), "PYTHONNOUSERSITE": "1", "GIT_CEILING_DIRECTORIES": str(cwd.parent)}, capture_output=True, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise HubError("NATIVE_PREPARATION", "Native preparation could not complete; inspect the retained handoff and producer environment.", str(cwd)) from exc
    _need(result.returncode == 0, "Native command failed: " + result.stderr.decode(errors="replace")[-6000:], cwd)
    return result.stdout


def _bindings(path):
    path = Path(path).resolve()
    value = load_mapping(path)
    fields(value, {"schema_version", *PATHS, "native_python", "continuation", "resume_handoff", "simulation"}, {"schema_version", *PATHS}, str(path))
    _need(type(value["schema_version"]) is int and value["schema_version"] == 2, "Use schema_version: 2.")
    _need("simulation" not in value or value["simulation"] is True, "Set simulation: true for fixtures; omit it when source classification is unknown.")
    paths = {}
    for key in PATHS:
        item = value[key]
        _need(isinstance(item, str) and item, "Bind an explicit local path.", key)
        target = (path.parent / item).resolve()
        _need(target.is_file() if key in {"train_data", "chat_template", "site_config"} else target.is_dir(), "Bound local input does not exist.", key)
        paths[key] = target
    _need(paths["train_data"].suffix == ".jsonl" or needs_source_materialization(paths["train_data"]),
          "Supply conversational JSONL, Parquet or an ordered *.sources.json manifest.", "train_data")
    mode = value.get("continuation", "fresh")
    _need(mode in {"fresh", "resume"}, "continuation must be fresh or resume.")
    previous = value.get("resume_handoff")
    _need((mode == "resume") == (isinstance(previous, str) and bool(previous)), "Only resume requires resume_handoff.")
    python = value.get("native_python", sys.executable)
    _need(isinstance(python, str) and Path(python).is_absolute() and Path(python).is_file(), "native_python must name an existing absolute interpreter path.")
    return paths, python, (path.parent / previous).resolve() if previous else None, file_entry(path), value.get("simulation")


def _verify_handoff(path):
    try:
        manifest = json.loads(_read_regular(path / "manifest.json"))
    except (ValueError, UnicodeError) as exc:
        raise HubError("NATIVE_PREPARATION", "Resume manifest must be valid JSON.", str(path)) from exc
    _need(isinstance(manifest, dict) and isinstance(manifest.get("files"), dict), "Resume manifest must contain a file mapping.", path)
    body = {k: v for k, v in manifest.items() if k != "handoff_id"}
    _need(manifest.get("schema_version") == 2 and manifest.get("handoff_id") == digest(body), "Resume requires an intact version 2 handoff.", path)
    _need({p.relative_to(path).as_posix() for p in path.rglob("*") if not p.is_dir()} == {*manifest["files"], "manifest.json"}, "Unlisted files appeared in the immutable handoff.", path)
    for name, pin in manifest["files"].items():
        relative = Path(name)
        _need(not relative.is_absolute() and ".." not in relative.parts and file_entry(path / relative) == pin, "Retained handoff input changed.", name)
    return manifest


def _source(checkout, output, patch):
    from .campaign import REVISION

    raw = _run(["git", "-C", str(checkout), "archive", REVISION, "src", "scripts"], checkout)
    producer = output / "producer"
    producer.mkdir()
    with tarfile.open(fileobj=BytesIO(raw)) as archive:
        archive.extractall(producer, filter="data")
    _run(["git", "apply", "--unsafe-paths", "--directory=" + str(producer), str(patch)], producer)
    return producer


def _freeze_conditioning(checkout, python, patch_bytes, source, identities, output, *,
                         seed, omission_probability, transform):
    """Invoke the exact native policy on original source occurrences, not prefixes."""
    with TemporaryDirectory(prefix=".sft-conditioning-", dir=output.parent) as temporary:
        retained = Path(temporary) / "integration.patch"
        _write(retained, patch_bytes)
        producer = _source(checkout, Path(temporary), retained)
        command = [python, str(producer / "scripts/freeze_sft_conditioning.py"),
            "--source", str(source), "--identities", str(identities), "--output", str(output),
            "--seed", str(seed), "--omission-probability", str(omission_probability)]
        if transform is not None:
            command.extend(["--transform", transform])
        stdout = _run(command, producer)
        try:
            observed = [json.loads(line.removeprefix("FROZEN_CONDITIONING_RESULT "))
                for line in stdout.decode().splitlines() if line.startswith("FROZEN_CONDITIONING_RESULT ")]
            manifest = json.loads(_read_regular(output / "conditioning-reference.json"))
        except (ValueError, UnicodeError) as exc:
            raise HubError("NATIVE_PREPARATION", "Native conditioning freezer returned malformed evidence.") from exc
        _need(observed == [manifest], "Native conditioning result differs from its retained manifest.")
        expected = {name: file_entry(producer / "src/post_training/data" / name)
            for name in ("thinking.py", "transforms.py", "frozen_conditioning.py")}
        _need(manifest.get("source_files") == expected, "Native frozen choices do not identify this pinned producer source.")


def _materialize_source(checkout, python, patch_bytes, source, output):
    """Decode pinned ordered member occurrences through the selected native producer."""
    with TemporaryDirectory(prefix=".sft-source-", dir=output.parent) as temporary:
        retained = Path(temporary) / "integration.patch"
        _write(retained, patch_bytes)
        producer = _source(checkout, Path(temporary), retained)
        stdout = _run([python, str(producer / "scripts/materialize_sft_source.py"),
            "--source", str(source), "--output", str(output)], producer)
        try:
            observed = [json.loads(line.removeprefix("SOURCE_MATERIALIZATION_RESULT "))
                for line in stdout.decode().splitlines() if line.startswith("SOURCE_MATERIALIZATION_RESULT ")]
            manifest = json.loads(_read_regular(output / "source-ingestion.json"))
        except (ValueError, UnicodeError) as exc:
            raise HubError("NATIVE_PREPARATION", "Native source materializer returned malformed evidence.") from exc
        _need(observed == [manifest], "Native source materialization result differs from its retained manifest.")
        expected = {name: file_entry(producer / "src/post_training/data" / name)
            for name in ("source_materialization.py", "frozen_conditioning.py", "preparation_check.py")}
        _need(manifest.get("source_files") == expected, "Native materialized source does not identify this pinned producer source.")


def _shell_values(value, location):
    """Fail early where the pinned native renderer cannot quote shell values safely."""
    if isinstance(value, dict):
        for key, item in value.items():
            _shell_values(item, location + "." + str(key))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _shell_values(item, location + "." + str(index))
    elif isinstance(value, str):
        _need(re.fullmatch(r"[A-Za-z0-9_./:+,=@-]*", value), "The native launcher requires shell-safe paths/settings without spaces or shell metacharacters.", location)


def _frozen_files(root):
    from .native_training import _inventory
    return {directory + "/" + name: pin for directory in ("src", "scripts") for name, pin in _inventory(root / directory).items()}


def _current_attempt(run):
    return run.parent / ("." + run.name + ".current-attempt")


def _resume_parent(parent, run):
    from .native_training import _json
    execution = Path(parent["execution_directory"])
    _need(_current_attempt(run).is_file(), "This older handoff has no attempt guard; retain its evidence and prepare a fresh run.")
    _need(_read_regular(_current_attempt(run)).decode() == execution.name, "Resume the latest prepared attempt; this parent has already been superseded.")
    marker = execution / "collected.json"
    _need(marker.is_file(), "Collect the stopped parent attempt with its execution receipt before resuming.", execution)
    collection = _json(marker)
    _need(set(collection) == {"report", "pin"} and isinstance(collection["report"], str), "Parent collection marker requires a report path and content pin.", marker)
    report_path = Path(collection["report"])
    _need(file_entry(report_path) == collection["pin"], "The parent collection changed; retain the original report.", report_path)
    report = _json(report_path)
    _need(report.get("handoff_id") == parent["handoff_id"] and report.get("execution") is not None, "Parent collection must retain this attempt's process evidence.")
    _need(isinstance(report.get("attempt_workers"), dict) and report["attempt_workers"].get("terminal_step_verified") is True, "Resume requires a terminal scheduler observation from the guarded worker profile; retain older evidence and use a fresh run.")
    _need(report.get("native_frozen_source_matches") is True, "Parent collection did not verify the executed source; retain the failed evidence and use a fresh run.")
    _need(_frozen_files(run) == parent.get("native_frozen_files") and file_entry(run / "config.yaml") == parent["files"]["config.yaml"], "Native frozen code or config changed since the parent attempt.")
    return report


def prepare_native_campaign(path, bindings, output):
    from .campaign import _campaign

    return prepare_native_sft(_campaign(path), bindings, output)


def validate_sft_profile(config):
    """Validate binding ownership and adapter support, not producer science."""
    _need(config.get("method") == "sft" and config.get("backend") == "trl", "This adapter supports native TRL SFT.")
    _need(all(isinstance(config.get(k), dict) for k in ("model", "data", "sft")), "Supply explicit model, data and sft mappings in the native recipe.")
    _need(not ({"name_or_path", "tokenizer_name_or_path"} & config["model"].keys()) and not ({"datasets", "chat_template", "chat_template_path", "chat_template_sha256", "preparation_reference", "preparation_sha256", "frozen_thinking_conditioning"} & config["data"].keys()), "Model/tokenizer paths, dataset inputs and preparation/template references are owned by bindings; remove those fields from the native scientific recipe.")
    conditioning = config.get("thinking_conditioning", {})
    _need(isinstance(conditioning, dict) and type(conditioning.get("enable", False)) is bool,
          "Supply a thinking_conditioning mapping with a boolean enable field.")
    _need(config.get("offline") is True and config.get("prefetch_assets") is False, "Native local preparation requires offline: true and prefetch_assets: false.")
    _need(not any(k in config for k in ("container", "slurm", "paths", "run_name")), "Put container/slurm/path bindings in the site file; run identity is generated.")


def prepare_native_sft(authored_inputs, bindings, output):
    """Prepare one SFT run from pinned authored inputs, regardless of its index."""
    from .native_training import _run_lock
    from .campaign import REVISION, _git, _inventory, _native_config, _visible_checkout, _verify_model_inventory
    from .native_data import prepare_data

    output = Path(output).absolute()
    _need(not output.exists() and not output.is_symlink(), "Choose a new handoff directory.", output)
    output = output.resolve()
    authored, documents, pins = authored_inputs
    config = _native_config(documents)
    validate_sft_profile(config)
    paths, python, previous, binding_pin, simulation = _bindings(bindings)
    checkout = paths["post_training_checkout"]
    _need(_git(checkout, "rev-parse", "HEAD") == REVISION and not _git(checkout, "status", "--porcelain", "--untracked-files=all"), "Use the clean pinned post-training checkout.", checkout)
    _visible_checkout(checkout)
    _need(not paths["output_root"].is_relative_to(checkout) and not output.is_relative_to(checkout), "Keep generated files outside the producer checkout.")
    site = load_mapping(paths["site_config"])
    fields(site, {"container", "slurm"}, {"container", "slurm"}, "site_config")
    _need(isinstance(site["container"], dict) and isinstance(site["slurm"], dict), "Site container/slurm bindings must be mappings.")
    _need(type(site["slurm"].get("num_nodes")) is int and site["slurm"]["num_nodes"] > 0, "Set slurm.num_nodes to a positive integer; the site must run one native launcher per node.")
    _need(type(site["slurm"].get("gpus_per_node")) is int and site["slurm"]["gpus_per_node"] > 0, "Set slurm.gpus_per_node to a positive integer.")
    _shell_values({"output": str(output), "paths": {k: str(v) for k, v in paths.items()}, "site": site, "accelerate": config.get("accelerate"), "fsdp": config.get("fsdp")}, "bindings")
    image_path = Path(site["container"].get("image", ""))
    env_path = Path(site["container"].get("env_file", ""))
    _need(image_path.is_absolute() and image_path.is_file() and env_path.is_absolute() and env_path.is_file(), "Bind existing absolute container.image and container.env_file paths.")
    model_files, tokenizer_files = _inventory(paths["model_path"]), _inventory(paths["tokenizer_path"])
    _verify_model_inventory(documents["model"], model_files, paths["model_path"])
    site_pins = {"configuration": file_entry(paths["site_config"]), "image": file_entry(image_path), "environment": file_entry(env_path)}
    patch_bytes = _read_regular(PATCH)
    patch_pin = {"bytes": len(patch_bytes), "sha256": bytes_digest(patch_bytes)}
    source_options = {"source_policy": documents["source"]} if "source" in documents else {}
    if config.get("thinking_conditioning", {}).get("enable", False):
        source_options["conditioning_freezer"] = partial(_freeze_conditioning, checkout, python, patch_bytes)
    if needs_source_materialization(paths["train_data"]):
        source_options["source_materializer"] = partial(_materialize_source, checkout, python, patch_bytes)
    with prepare_data(paths, config, documents["model"]["chat_template"]["sha256"], **source_options) as data:
        data_files = data.files()
        parent = _verify_handoff(previous) if previous else None
        if parent:
            _need(parent["authored_files"] == pins and parent["local_model_files"] == model_files and parent["local_tokenizer_files"] == tokenizer_files and parent["site_pins"] == site_pins and parent["integration_patch"] == patch_pin and all(parent["local_paths"][key] == str(paths[key]) for key in ("model_path", "tokenizer_path", "output_root")), "Resume inputs, native recipe, asset paths or environment changed; use a fresh run/fork.")
            _need(parent["files"]["source.jsonl"] == data_files["source.jsonl"], "Resume source conversations changed.")
            config = load_mapping(previous / "config.yaml")
            run_directory = Path(parent["run_directory"])
        else:
            run_directory = paths["output_root"] / (authored["name"] + "-" + uuid4().hex[:12])
            config = deepcopy(config)
            config.update(site)
            config.update(run_name=run_directory.name, paths={"output_base": str(paths["output_root"])})
            config["model"].update(name_or_path=str(paths["model_path"]), tokenizer_name_or_path=str(paths["tokenizer_path"]))
            config["data"].update(chat_template_path=str(output / "effective-template.jinja"), chat_template_sha256=data_files["effective-template.jinja"]["sha256"][7:], preparation_reference=str(output / "preparation.json"), preparation_sha256=digest(data.reference)[7:], datasets=[{"name": "campaign-data", "path": str(output / "prepared.jsonl"), "split": "train", "weight": 1.0, "transform": None}])
            if "conditioning" in data.reference["receipt"]:
                config["data"]["frozen_thinking_conditioning"] = True
            _need(not run_directory.exists(), "Generated native run already exists.")
        _need(not output.is_relative_to(run_directory) and not run_directory.is_relative_to(output), "Keep the handoff separate from its native run directory.")
        with _run_lock(run_directory):
            if parent:
                parent_collection = _resume_parent(parent, run_directory)
                simulation = simulation or parent_collection.get("simulation") is True
            output.mkdir(parents=True, exist_ok=False)
            try:
                if parent:
                    _need(all(parent["files"].get(name) == pin for name, pin in data_files.items()), "Resume preparation differs from the executed parent preparation.")
                from .store import _file_metadata
                for name, pin in data_files.items():
                    copied = _file_metadata(data.directory / name, output / name)
                    _need(copied == {"sha256": pin["sha256"], "size": pin["bytes"]}, "Prepared data changed during publication.", name)
                _write(output / "request.yaml", yaml.safe_dump(config, sort_keys=False).encode())
                retained_patch = output / "integration.patch"
                _write(retained_patch, patch_bytes)
                producer = _source(checkout, output, retained_patch)
                _need(file_entry(retained_patch) == patch_pin, "Retained integration patch changed during application.", retained_patch)
                command = [python, str(producer / "scripts/prepare_run.py"), "--config", str(output / "request.yaml"), "--launch-directory", str(output / "native-launch")]
                _run([*command, "--check"], producer)
                stdout = _run(command, producer)
                _write(output / "prepare.stdout", stdout)
                try:
                    results = [json.loads(line.removeprefix("PREPARE_RUN_RESULT ")) for line in stdout.decode().splitlines() if line.startswith("PREPARE_RUN_RESULT ")]
                except (ValueError, UnicodeError) as exc:
                    raise HubError("NATIVE_PREPARATION", "Native preparation returned malformed JSON.", str(output)) from exc
                _need(len(results) == 1 and isinstance(results[0], dict) and results[0].get("run_dir") == str(run_directory) and results[0].get("new_run") is (parent is None), "Producer preparation result does not match the requested run.")
                result = results[0]
                _need(result.get("launch_script") == str(output / "native-launch/launch.sh"), "Producer did not retain this attempt's launch script.")
                _need(type(result.get("num_nodes")) is int and type(result.get("gpus_per_node")) is int and result["num_nodes"] == site["slurm"]["num_nodes"] and result["gpus_per_node"] == site["slurm"]["gpus_per_node"], "Producer resource counts differ from the bound site.")
                frozen_files = _frozen_files(run_directory)
                _need(frozen_files and frozen_files == _frozen_files(producer), "Native frozen code differs from the pinned producer export.")
                if parent:
                    _need(file_entry(run_directory / "config.yaml") == parent["files"]["config.yaml"], "Native frozen config changed during resume preparation.")
                _write(output / "config.yaml", _read_regular(run_directory / "config.yaml"))
                execution_directory = paths["output_root"] / (run_directory.name + ".attempt-" + uuid4().hex[:12] + ".execution")
                execution_directory.mkdir()
                ownership_lock = run_directory.parent / ("." + run_directory.name + ".handoff.lock")
                _write(output / "worker-guard.sh", WORKER_GUARD.encode())
                argv = ["/bin/bash", str(output / "worker-guard.sh"), str(ownership_lock), str(_current_attempt(run_directory)), str(execution_directory), str(result["num_nodes"]), "/bin/bash", result["launch_script"]]
                _write(output / "command.json", canonical_json({"argv": argv, "cwd": str(execution_directory), "execution_owner": "site adapter: one srun task per node; native launcher owns container and distributed processes", "nodes": result["num_nodes"], "gpus_per_node": result["gpus_per_node"], "ownership_lock": str(ownership_lock)}))
                _write(output / "native-prepare.json", canonical_json(result))
                _write(output / "README.md", b"# Native training handoff\n\nInspect config.yaml, preparation.json and command.json. Run the exact command through one owned scheduler step with the declared nodes and GPUs per node, and one task per node. Keep its worker flock wrapper: preparation/collection are exclusive, while multiple native workers share the same current attempt and scheduler-step identity. Native launch owns the container and distributed ranks; do not add another container or Accelerate wrapper. Keep logs in command.json cwd. Collect the stopped whole step with its observed process receipt before resuming.\n")
                body = {"schema_version": 2, "kind": "native_campaign_handoff", "campaign": authored["name"], "status": "prepared_only", "adapter": "post-training-native-prepare@2", "runtime_qualified": False, "release_eligible": False, "authored_files": pins, "bindings": binding_pin, "training_owner": documents["training"]["owner"], "integration_patch": patch_pin, "site_pins": site_pins, "declared_model": documents["model"], "local_model_files": model_files, "local_tokenizer_files": tokenizer_files, "local_paths": {k: str(v) for k, v in paths.items()}, "native_frozen_files": frozen_files, "run_directory": str(run_directory), "execution_directory": str(execution_directory), "continuation": "resume" if parent else "fresh", "parent_handoff_id": parent["handoff_id"] if parent else None, "files": _inventory(output), "claim": "Native producer prepared and froze configuration/code; no scheduler submission, training, full-state-resume qualification or release approval."}
                if simulation is True or parent is not None and parent.get("simulation") is True:
                    body["simulation"] = True
                body["worker_guard"] = "slurm-shared@1"
                _need(body["files"].get("integration.patch") == patch_pin, "Retained integration patch changed before publication.", retained_patch)
                manifest = {**body, "handoff_id": digest(body)}
                _write(output / "manifest.json", canonical_json(manifest))
                _sync(output)
                pending_pointer = execution_directory / "current-attempt.pending"
                _write(pending_pointer, execution_directory.name.encode())
                os.replace(pending_pointer, _current_attempt(run_directory))
                _sync(run_directory.parent)
            except BaseException:
                _write(output / "preparation-failed.json", canonical_json({"status": "failed", "run_directory": str(run_directory), "claim": "Preserve partial producer output; prepare a new handoff after resolving the failure."}))
                raise
        return {"campaign": authored["name"], "status": "prepared_only", "output": str(output), "handoff_id": manifest["handoff_id"], "source_rows": data.source_rows, "prepared_examples": data.examples, "runtime_qualified": False, "release_eligible": False, "argv": argv, "next": "Run command.json through an owned scheduler step, one task per node. The native launch script owns the container and distributed launch."}
