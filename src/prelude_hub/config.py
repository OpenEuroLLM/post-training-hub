"""Flat declarative configuration: no hidden defaults or inheritance chains."""

from pathlib import Path
from copy import deepcopy
import os
import re
import yaml

from .errors import HubError
from .identity import bytes_digest, digest


def fields(value: dict, allowed: set[str], required: set[str], location: str) -> None:
    if not isinstance(value, dict):
        raise HubError("INVALID_CONFIG", "Expected a mapping.", location)
    unknown, missing = set(value) - allowed, required - set(value)
    if unknown or missing:
        raise HubError(
            "INVALID_FIELDS",
            f"Unknown: {sorted(unknown)}; missing: {sorted(missing)}.",
            location,
            "Use the documented fields; no setting is silently ignored.",
        )


class _UniqueLoader(yaml.SafeLoader):
    pass


_UniqueLoader.yaml_implicit_resolvers = {
    key: [
        (tag, regex)
        for tag, regex in values
        if tag not in {"tag:yaml.org,2002:bool", "tag:yaml.org,2002:timestamp", "tag:yaml.org,2002:int"}
    ]
    for key, values in yaml.SafeLoader.yaml_implicit_resolvers.items()
}
_UniqueLoader.add_implicit_resolver(
    "tag:yaml.org,2002:bool", re.compile(r"^(?:true|false)$"), list("tf")
)
_UniqueLoader.add_implicit_resolver(
    "tag:yaml.org,2002:int",
    re.compile(r"^[-+]?(?:0|[1-9][0-9_]*|0o[0-7_]+|0x[0-9a-fA-F_]+|0b[01_]+)$"),
    list("-+0123456789"),
)


def _mapping(loader, node):
    result = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=True)
        if not isinstance(key, str) or key in result:
            raise HubError("DUPLICATE_KEY", "Config keys must be unique strings.", str(key))
        result[key] = loader.construct_object(value_node, deep=True)
    return result


_UniqueLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _mapping)


def load_mapping(path: str | Path) -> dict:
    """Read a flat YAML/JSON mapping, including policy fragments without a schema."""
    try:
        text = Path(path).read_text()
    except (OSError, UnicodeError) as exc:
        raise HubError(
            "CONFIG_READ", str(exc), str(path), "Check the path and YAML syntax."
        ) from exc
    return parse_mapping(text, path)


def parse_mapping(text: str, location: str | Path) -> dict:
    """Parse already retained text using the same strict mapping rules as files."""
    try:
        for token in yaml.scan(text):
            if isinstance(token, (yaml.tokens.AnchorToken, yaml.tokens.AliasToken)):
                raise HubError(
                    "IMPLICIT_INHERITANCE",
                    "YAML anchors and aliases are not supported.",
                    f"{location}:{token.start_mark.line + 1}",
                    "Use explicit, flat fields.",
                )
        value = yaml.load(text, Loader=_UniqueLoader)
    except yaml.YAMLError as exc:
        raise HubError(
            "CONFIG_READ", str(exc), str(location), "Check the path and YAML syntax."
        ) from exc
    if not isinstance(value, dict):
        raise HubError("INVALID_CONFIG", "Config must be a mapping.", str(location))
    return value


def load_pinned_mapping(path: str | Path) -> tuple[dict, dict]:
    """Parse and hash the same retained bytes; reject links inside authored roots."""
    from .store import _regular_descriptor

    path = Path(path)
    try:
        with _regular_descriptor(path) as descriptor:
            with os.fdopen(descriptor, "rb", closefd=False) as stream:
                raw = stream.read()
        value = parse_mapping(raw.decode("utf-8"), path)
    except (OSError, UnicodeError) as exc:
        raise HubError("CONFIG_READ", "Read an existing regular UTF-8 file without symlinks.", str(path)) from exc
    return value, {"sha256": bytes_digest(raw), "bytes": len(raw)}


def load_config(path: str | Path) -> dict:
    value = load_mapping(path)
    if value.get("schema_version") != 1:
        raise HubError("SCHEMA_VERSION", "Only schema_version: 1 is supported.", str(path))
    return value


REQUIRED_ARM_FIELDS = {"data_build", "base_model", "train_recipe", "eval_suite", "seed", "steps"}
ARM_FIELDS = REQUIRED_ARM_FIELDS | {"framework"}


def resolve_experiment(spec: dict) -> dict:
    required = {
        "schema_version",
        "experiment_id",
        "hypothesis",
        "baseline",
        "treatment",
        "allowed_diffs",
    }
    fields(spec, required | {"budget_control", "purpose", "population_control"}, required, "experiment")
    population_control = spec.get("population_control", "same_canonical")
    if population_control not in ("same_canonical", "same_source", "declared_sources"):
        raise HubError("POPULATION_CONTROL", "Use same_canonical, same_source or declared_sources.", "population_control")
    purpose = spec.get("purpose", "ablation")
    if not isinstance(purpose, str) or purpose not in {"ablation", "final_training"}:
        raise HubError("EXPERIMENT_PURPOSE", "Choose ablation or final_training.", "purpose")
    if spec["schema_version"] != 1:
        raise HubError("SCHEMA_VERSION", "Only schema_version: 1 is supported.")
    for name in ("experiment_id", "hypothesis"):
        if not isinstance(spec[name], str) or not spec[name].strip():
            raise HubError("INVALID_CONFIG", "A nonempty string is required.", name)
    fields(spec["baseline"], ARM_FIELDS, REQUIRED_ARM_FIELDS, "baseline")
    fields(spec["treatment"], ARM_FIELDS, set(), "treatment")
    allowed = spec["allowed_diffs"]
    if (
        not isinstance(allowed, list)
        or any(not isinstance(x, str) for x in allowed)
        or not set(allowed) <= ARM_FIELDS
        or len(allowed) != len(set(allowed))
    ):
        raise HubError("INVALID_DIFFS", "allowed_diffs must list unique supported arm fields.")
    baseline = deepcopy(spec["baseline"])
    treatment = {**baseline, **spec["treatment"]}
    if ("framework" in baseline) != ("framework" in treatment):
        raise HubError("FRAMEWORK_CONTROL", "Declare both framework bindings for a framework ablation.", "baseline.framework")
    changes = [key for key in sorted(ARM_FIELDS) if baseline.get(key) != treatment.get(key)]
    if set(changes) - set(allowed):
        raise HubError(
            "UNCONTROLLED_ABLATION",
            f"Undeclared differences: {sorted(set(changes) - set(allowed))}.",
            "treatment",
            "Declare the intended change or restore the baseline value.",
        )
    for arm in (baseline, treatment):
        for key in ("seed", "steps"):
            if type(arm[key]) is not int or arm[key] < (1 if key == "steps" else 0):
                raise HubError(
                    "INVALID_CONFIG", "Expected a nonnegative seed and positive steps.", key
                )
        for key in set(arm) - {"seed", "steps"}:
            if not isinstance(arm[key], str) or not arm[key]:
                raise HubError("INVALID_CONFIG", "Expected an artifact reference.", key)
    if set(allowed) - set(changes):
        raise HubError(
            "UNUSED_DIFFS",
            "allowed_diffs names a field with no actual change.",
            "allowed_diffs",
            "Remove stale allowances; each declared difference must be intentional.",
        )
    if not changes:
        raise HubError(
            "NO_TREATMENT",
            "The treatment is identical to the baseline.",
            "treatment",
            "Change one scientific choice and name it in allowed_diffs.",
        )
    budget = spec.get("budget_control", {"matched_unit": "optimizer_steps"})
    fields(budget, {"matched_unit"}, {"matched_unit"}, "budget_control")
    if budget["matched_unit"] not in {"optimizer_steps", "selected_rows", "scheduled_rows", "supervised_tokens"}:
        raise HubError(
            "UNSUPPORTED_BUDGET", "Use optimizer_steps, selected_rows (capacity), scheduled_rows, or supervised_tokens."
        )
    return {
        "schema_version": 1,
        "experiment_id": spec["experiment_id"],
        "hypothesis": spec["hypothesis"],
        "purpose": purpose,
        "population_control": population_control,
        "arms": {"baseline": baseline, "treatment": treatment},
        "changes": changes,
        "allowed_diffs": allowed,
        "budget_control": budget,
        "spec_digest": digest(spec),
    }
