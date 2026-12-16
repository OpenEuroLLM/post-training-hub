"""Two fake framework bridges with actual native-file writes and read-back."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .errors import HubError
from .identity import bytes_digest, canonical_json
from .settings import parameters


def native_config(settings: dict, style: str) -> dict:
    settings = parameters(settings)
    if style == "flat":
        return {"lr": settings["learning_rate"], "batch_size": settings["micro_batch_size"],
                "accumulate": settings["gradient_accumulation"], "max_length": settings["sequence_length"],
                "pack": settings["packing"]}
    if style == "nested":
        return {"optimizer": {"learning_rate": settings["learning_rate"]},
                "loader": {"micro_batch": settings["micro_batch_size"], "accumulation": settings["gradient_accumulation"]},
                "tokens": {"limit": settings["sequence_length"], "packing": settings["packing"]}}
    raise HubError("NATIVE_CONFIG", "Choose the flat or nested reference bridge.", style)


def read_back(path: Path, style: str) -> tuple[dict, dict, dict, bytes]:
    """Read the framework's file without consulting the submitted parameters."""
    raw = path.read_bytes()
    native = json.loads(raw)
    if style == "flat":
        effective = {"learning_rate": native["lr"], "micro_batch_size": native["batch_size"],
                     "gradient_accumulation": native["accumulate"], "sequence_length": native["max_length"], "packing": native["pack"]}
        bindings = {"learning_rate": ["lr"], "micro_batch_size": ["batch_size"],
                    "gradient_accumulation": ["accumulate"], "sequence_length": ["max_length"], "packing": ["pack"]}
    elif style == "nested":
        effective = {"learning_rate": native["optimizer"]["learning_rate"], "micro_batch_size": native["loader"]["micro_batch"],
                     "gradient_accumulation": native["loader"]["accumulation"], "sequence_length": native["tokens"]["limit"],
                     "packing": native["tokens"]["packing"]}
        bindings = {"learning_rate": ["optimizer", "learning_rate"], "micro_batch_size": ["loader", "micro_batch"],
                    "gradient_accumulation": ["loader", "accumulation"], "sequence_length": ["tokens", "limit"],
                    "packing": ["tokens", "packing"]}
    else:
        raise HubError("NATIVE_CONFIG", "Choose the flat or nested reference bridge.", style)
    return effective, bindings, native, raw


def capture_configuration(settings: dict, style: str, *, path: Path | None = None, fault: str | None = None) -> dict:
    resolved = parameters(settings)
    native = native_config(resolved, style)
    if fault not in (None, "clamp"):
        raise HubError("NATIVE_CONFIG", "The only native shim fault is clamp.", str(fault))
    if fault == "clamp":
        if style == "flat":
            native["lr"] /= 2
        else:
            native["optimizer"]["learning_rate"] /= 2
    with TemporaryDirectory(prefix="hub-native-") as directory:
        actual = path if path is not None else Path(directory) / "native-training.json"
        actual.write_bytes(canonical_json(native))
        effective, bindings, observed, raw = read_back(actual, style)
    return {"schema_version": 2, "simulation": True, "native_style": style,
            "submitted": settings, "resolved": resolved, "effective": effective, "native": observed,
            "native_bytes": raw.decode("utf-8"), "native_digest": bytes_digest(raw), "bindings": bindings,
            "qualification": "CPU native-file read-back; batching and packing numerics require the real framework"}
