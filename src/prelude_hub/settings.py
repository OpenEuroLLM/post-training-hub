"""Framework-neutral settings and retained native read-back validation."""
import json
import math
from .config import fields
from .errors import HubError
from .identity import bytes_digest, canonical_json

DEFAULTS = {"learning_rate": 0.0001, "micro_batch_size": 1,
            "gradient_accumulation": 1, "sequence_length": 8192, "packing": False}


def parameters(value: dict | None = None) -> dict:
    value = {} if value is None else value
    fields(value, set(DEFAULTS), set(), "recipe.parameters")
    result = {**DEFAULTS, **value}
    if (type(result["learning_rate"]) not in (int, float)
            or not math.isfinite(result["learning_rate"]) or result["learning_rate"] <= 0
            or any(type(result[k]) is not int or not 0 < result[k] <= 1000000
                   for k in ("micro_batch_size", "gradient_accumulation", "sequence_length"))
            or type(result["packing"]) is not bool):
        raise HubError("TRAINING_PARAMETERS", "Use a positive finite learning_rate, positive integer sizes and boolean packing.", "parameters")
    return result


def native_config(settings: dict, style: str) -> dict:
    """Compatibility entry point for the original reference translations."""
    from .shim_settings import native_config as translate
    return translate(settings, style)


def configuration_receipt(settings: dict, style: str) -> dict:
    """Reconstruct legacy v1 receipts; new workers must capture native bytes."""
    resolved = parameters(settings)
    return {"schema_version": 1, "simulation": True, "native_style": style,
            "submitted": settings, "resolved": resolved, "effective": resolved,
            "native": native_config(resolved, style),
            "qualification": "CPU translation and receipt only; batching and packing numerics require the real framework"}


def validate_configuration(settings: dict, receipt: dict) -> None:
    if not isinstance(receipt, dict):
        raise HubError("effective_config_mismatch", "Native/resolved/effective training parameters differ from the frozen recipe.", "configuration_receipt")
    if type(receipt.get("schema_version")) is int and receipt["schema_version"] == 1:
        if receipt != configuration_receipt(settings, receipt.get("native_style")):
            raise HubError("effective_config_mismatch", "Legacy training configuration differs from the frozen recipe.", "configuration_receipt")
        return
    required = {"schema_version", "simulation", "native_style", "submitted", "resolved", "effective", "native",
                "native_bytes", "native_digest", "bindings", "qualification"}
    valid = (set(receipt) == required and type(receipt["schema_version"]) is int and receipt["schema_version"] == 2
             and type(receipt["simulation"]) is bool
             and all(isinstance(receipt[key], str) and receipt[key].strip() for key in ("native_style", "qualification"))
             and isinstance(receipt["native_bytes"], str) and isinstance(receipt["native"], dict)
             and isinstance(receipt["bindings"], dict) and set(receipt["bindings"]) == set(DEFAULTS))
    if not valid:
        raise HubError("CONFIG_EFFECTIVE_MISMATCH", "Native configuration receipt is incomplete or unsupported.", "configuration_receipt")
    try:
        raw = receipt["native_bytes"].encode("utf-8")
        native = json.loads(raw)
        if (bytes_digest(raw) != receipt["native_digest"] or native != receipt["native"]
                or canonical_json(native) != raw):
            raise ValueError("Native bytes, digest and parsed configuration disagree.")
        effective = {}
        for key, path in receipt["bindings"].items():
            if not isinstance(path, list) or not path or any(not isinstance(part, str) or not part for part in path):
                raise ValueError("Each neutral setting needs a nonempty native JSON path.")
            value = native
            for part in path:
                value = value[part]
            effective[key] = value
        resolved = parameters(settings)
        if (receipt["submitted"] != settings or receipt["resolved"] != resolved or receipt["effective"] != effective
                or set(effective) != set(DEFAULTS) or parameters(effective) != resolved):
            differences = {key: {"expected": resolved[key], "observed": effective.get(key)}
                           for key in resolved if resolved[key] != effective.get(key)}
            raise ValueError(f"Frozen settings and native read-back differ: {differences}")
    except (ValueError, KeyError, TypeError, HubError) as exc:
        raise HubError("CONFIG_EFFECTIVE_MISMATCH", str(exc), "configuration_receipt",
                       "Inspect the retained native bytes and correct the bridge; retry preserves the failed attempt.") from exc
