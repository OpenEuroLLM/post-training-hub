"""Concise authored model, recipe and suite definitions with retained provenance."""
from copy import deepcopy
import re

from .config import fields
from .errors import HubError
from .evaluation import make_protocol
from .identity import digest
from .settings import DEFAULTS, parameters


SCHEMAS = {
    "model": {
        "schema_version": 1, "name": "Prelude reference generation 2", "home": "prelude/v2",
        "tokenizer": "reference-byte-bpe@1", "template": "all-assistant-tools@1",
        "checkpoint_fixture": "reference-cpu-weights@1",
    },
    "recipe": {"schema_version": 1, "name": "reference-sft@1", "allow_repetition": True, "parameters": DEFAULTS},
    "suite": {"schema_version": 1, "name": "reference-eu-screen@1",
              "preset": "reference-eu-screen-v1", "overrides": {}},
}


def registered_payload(kind: str, spec: dict) -> dict:
    if not isinstance(kind, str) or kind not in SCHEMAS:
        raise HubError("REGISTER_KIND", "Register a model, recipe or suite.", str(kind))
    required = set(SCHEMAS[kind]) - {"checkpoint_fixture", "overrides", "parameters"}
    fields(spec, set(SCHEMAS[kind]) | ({"gpu_runtime"} if kind == "model" else set()), required, f"register.{kind}")
    if type(spec["schema_version"]) is not int or spec["schema_version"] != 1:
        raise HubError("SCHEMA_VERSION", "Only schema_version: 1 is supported.")
    if not isinstance(spec["name"], str) or not spec["name"].strip():
        raise HubError("REGISTER_VALUE", "A nonempty name is required.", "name")
    payload = deepcopy(spec)
    if kind == "model":
        if not isinstance(spec["home"], str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*", spec["home"]):
            raise HubError("MODEL_HOME", "Use a model line/release such as prelude/v2.", "home")
        payload.setdefault("checkpoint_fixture", "reference-cpu-weights@1")
        for key in ("tokenizer", "template", "checkpoint_fixture"):
            if not isinstance(payload[key], str) or not payload[key].strip():
                raise HubError("REGISTER_VALUE", "A nonempty versioned identity is required.", key)
        if "gpu_runtime" in spec:
            from .gpu_training import runtime_identity
            runtime = deepcopy(spec["gpu_runtime"])
            if isinstance(runtime, dict) and isinstance(runtime.get("model"), dict) and runtime["model"].get("kind") == "local_pretrained":
                runtime["model"].setdefault("path", "/unbound-model-locator")
            payload["gpu_runtime"] = runtime_identity(runtime)
            if payload["checkpoint_fixture"] != "gpu-runtime@1":
                raise HubError("MODEL_ANCESTRY", "A pinned GPU runtime requires checkpoint_fixture: gpu-runtime@1.")
        elif payload["checkpoint_fixture"] != "reference-cpu-weights@1":
            raise HubError("MODEL_ANCESTRY", "Fresh model registration only supports the pinned pretrained CPU fixture.",
                           "checkpoint_fixture", "Continue from trained or merged weights with run --parent CHECKPOINT --continuation fork; do not register them as a new base.")
    elif kind == "recipe":
        if type(spec["allow_repetition"]) is not bool:
            raise HubError("REGISTER_VALUE", "allow_repetition must be true or false.", "allow_repetition")
        if "parameters" in spec:
            payload["parameters"] = parameters(spec["parameters"])
            payload["schema_version"] = 2
    else:
        if spec["preset"] not in ("reference-eu-screen-v1", "reference-report-v2"):
            raise HubError("SUITE_PRESET", "Choose reference-eu-screen-v1 or reference-report-v2.", "preset")
        overrides = spec.get("overrides", {})
        if not isinstance(overrides, dict):
            raise HubError("REGISTER_VALUE", "Suite overrides must be a mapping of explicit protocol controls.", "overrides")
        from .evaluation_provenance import reference_protocol
        producer = reference_protocol if spec["preset"] == "reference-report-v2" else make_protocol
        payload["protocol"] = producer({"suite": spec["preset"],
            "tokenizer": "reference-byte-bpe@1", "template": "all-assistant-tools@1", **overrides})
    authored = deepcopy(spec)
    if kind == "model" and "gpu_runtime" in payload:
        authored["gpu_runtime"] = deepcopy(payload["gpu_runtime"])
    payload.update(simulation=True, authored_config=authored, config_digest=digest(authored))
    return payload
