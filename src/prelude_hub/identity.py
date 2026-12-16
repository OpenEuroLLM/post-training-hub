"""Content identity independent of paths, clocks, or dictionary insertion order."""

import hashlib
import json

from .errors import HubError


def _check_keys(value: object) -> None:
    if isinstance(value, dict):
        if any(not isinstance(key, str) for key in value):
            raise TypeError(
                "JSON object keys must be strings; numeric keys can collide with strings."
            )
        for nested in value.values():
            _check_keys(nested)
    elif isinstance(value, (list, tuple)):
        for nested in value:
            _check_keys(nested)


def canonical_json(value: object) -> bytes:
    try:
        encoded = json.dumps(
            value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
        _check_keys(value)
        return encoded
    except (ValueError, TypeError) as exc:
        raise HubError(
            "INVALID_JSON", str(exc), hint="Use finite numbers and JSON values."
        ) from exc


def digest(value: object) -> str:
    return bytes_digest(canonical_json(value))


def bytes_digest(value: bytes) -> str:
    return "sha256:" + hashlib.sha256(value).hexdigest()
