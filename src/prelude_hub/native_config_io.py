"""Small controller configuration reader; JSON needs no installed dependencies."""

import json
from pathlib import Path

from .errors import HubError
from .identity import canonical_json
from .store import _read_regular


def _pairs(items):
    value = {}
    for key, item in items:
        if key in value:
            raise HubError("DUPLICATE_KEY", "Config keys must be unique strings.", key)
        value[key] = item
    return value


def load_mapping(path):
    """Use strict JSON first; optional YAML uses the existing hub parser."""
    path = Path(path)
    try:
        raw = _read_regular(path)
        text = raw.decode("utf-8")
    except (OSError, UnicodeError) as exc:
        raise HubError("CONFIG_READ", str(exc), str(path), "Check the configuration path.") from exc
    try:
        value = json.loads(text, object_pairs_hook=_pairs)
    except json.JSONDecodeError as exc:
        try:
            from .config import parse_mapping
        except ModuleNotFoundError as missing:
            if missing.name != "yaml":
                raise
            raise HubError(
                "CONFIG_FORMAT", "This lightweight controller reads JSON; YAML needs PyYAML.", str(path),
                "Use the team's JSON bindings/site files, or run this command in the installed hub environment.",
            ) from exc
        value = parse_mapping(text, path)
    if not isinstance(value, dict):
        raise HubError("INVALID_CONFIG", "Config must be a mapping.", str(path))
    canonical_json(value)
    return value
