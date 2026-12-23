"""Standalone SFT authoring; scientific configuration belongs to the producer."""

from pathlib import Path
import re

from .campaign import _native_config, _validate_model
from .config import fields, load_pinned_mapping
from .errors import HubError
from .native_handoff import prepare_native_sft, validate_sft_profile
from .native_data import validate_source_policy
from .sft_implementation import require_preparation, resolve_implementation, validate_megatron_recipe


def _need(condition, message, location):
    if not condition:
        raise HubError("SFT_RUN_CONFIG", message, str(location))


def _run(path):
    path = Path(path)
    if path.is_dir():
        path = path / "run.yaml"
    path = path.parent.resolve() / path.name
    authored, authored_pin = load_pinned_mapping(path)
    names = {"schema_version", "kind", "name", "model", "owner", "native_config"}
    if authored.get("schema_version") == 2:
        names.add("source")
    fields(authored, names | {"implementation"}, names, str(path))
    _need(type(authored["schema_version"]) is int and authored["schema_version"] in {1, 2}
          and authored["kind"] == "sft_run", "Use schema_version: 1 or 2 and kind: sft_run.", path)
    _need(isinstance(authored["name"], str) and bool(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", authored["name"])),
          "Use a simple nonempty run name.", path)
    pins, targets, values = {path.name: authored_pin}, {}, {}
    for key in ("model", "native_config", *(("source",) if "source" in authored else ())):
        reference = authored[key]
        _need(isinstance(reference, str) and reference and not Path(reference).is_absolute(),
              "Use a relative file path inside this run directory.", key)
        target = path.parent / reference
        resolved = target.resolve()
        _need(resolved.is_relative_to(path.parent), "Run references must stay inside this run directory.", reference)
        _need(resolved != path and resolved not in targets.values(), "Run references must identify separate files.", reference)
        targets[key] = resolved
        values[key], pins[resolved.relative_to(path.parent).as_posix()] = load_pinned_mapping(target)
    model = values["model"]
    _need(type(model.get("schema_version")) is int and model["schema_version"] in {1, 2} and model.get("kind") == "model",
          "Expected schema_version: 1 or 2 and kind: model.", targets["model"])
    documents = {
        "model": model,
        "training": {"schema_version": 2, "kind": "training_plan", "owner": authored["owner"],
                     "native_config": authored["native_config"], "config": values["native_config"]},
    }
    if "source" in values:
        documents["source"] = validate_source_policy(values["source"])
    return authored, documents, pins


def check_sft_run(path: Path, *, bindings=None, qualification_targets=None) -> dict:
    from .qualification_advice import advice_for_run
    from .native_config_io import load_mapping

    authored, documents, pins = _run(path)
    implementation = resolve_implementation(authored)
    if implementation["framework"] == "trl":
        validate_sft_profile(_native_config(documents))
    else:
        _validate_model(documents["model"])
        validate_megatron_recipe(documents["training"]["config"])
    site = None
    if bindings is not None:
        binding = load_mapping(bindings)
        _need(isinstance(binding.get("site_config"), str) and bool(binding["site_config"]),
              "Bind site_config to compare declared coverage.", bindings)
        site = Path(bindings).resolve().parent / binding["site_config"]
    advice = advice_for_run(path, site=site, targets=qualification_targets)
    return {"kind": "sft_run", "run": authored["name"], "status": "authored_plan",
            "ready_for_training": False, "ready_for_release": False, "files": pins,
            "model": authored["model"], "native_config": authored["native_config"], "owner": authored["owner"],
            "implementation": implementation,
            "qualification_advice": advice,
            "claim": "References, pins and adapter contract checked. The native producer validates its configuration during prepare; input, runtime and release qualification remain separate.",
            "next": "Prepare this run with retained local assets and a private binding file."}


def prepare_sft_run(path: Path, bindings: Path, output: Path) -> dict:
    inputs = _run(path)
    implementation = resolve_implementation(inputs[0])
    require_preparation(implementation)
    if implementation["name"] == "megatron-prelude":
        from .sft_megatron import prepare_megatron

        result = prepare_megatron(inputs, bindings, output)
    else:
        result = prepare_native_sft(inputs, bindings, output)
    # Keep the existing receipt wire format and collector compatibility. Only
    # this command's result uses the standalone-run label; no campaign is read.
    name = result.pop("campaign")
    return {**result, "kind": "sft_run", "run": name}


def collect_sft(handoff, output, *, execution_receipt=None):
    from .native_config_io import load_mapping

    manifest = load_mapping(Path(handoff) / "manifest.json")
    if manifest.get("implementation") == "megatron-prelude":
        from .sft_megatron import collect_megatron

        return collect_megatron(handoff, output, execution_receipt=execution_receipt)
    from .native_training import collect_training

    return collect_training(handoff, output, execution_receipt=execution_receipt)
