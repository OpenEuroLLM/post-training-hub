"""Explicit source dimensions and source identity traversal.

Dimensions describe declared source information; they never infer detected
language or turn arbitrary metadata into a reporting taxonomy.
"""
from __future__ import annotations

from copy import deepcopy

from .config import fields
from .errors import HubError


DIMENSIONS = {"component", "task", "prompt_language", "reasoning_language", "answer_language"}


def validate_dimensions(spec: dict, retained: set[str]) -> dict:
    fields(spec, DIMENSIONS, set(), "mapping.dimensions")
    for name, selector in spec.items():
        fields(selector, {"metadata", "value"}, set(), "mapping.dimensions." + name)
        if len(selector) != 1:
            raise HubError("DATA_DIMENSION", "Choose exactly one metadata field or constant value.", name)
        value = next(iter(selector.values()))
        if not isinstance(value, str) or not value.strip():
            raise HubError("DATA_DIMENSION", "Dimension selectors require nonempty text.", name)
        if "metadata" in selector and value not in retained:
            raise HubError("DATA_DIMENSION", "Dimension references metadata that is not explicitly retained.", name,
                           "Add the source column to mapping.retain, then name its retained key.")
    return deepcopy(spec)


def source_dimensions(spec: dict, metadata: dict, location: str) -> dict:
    result = {"schema_version": 1}
    for name, selector in spec.items():
        field = selector.get("metadata")
        value = metadata.get(field) if field is not None else selector["value"]
        if not isinstance(value, str) or not value.strip():
            raise HubError("DATA_DIMENSION", "Required source dimension is missing or is not nonempty text.", location + "." + name)
        result[name] = {"value": value, "basis": "source_metadata" if field is not None else "declared_constant", "field": field}
    return result


def dimension(record: dict, name: str) -> str | None:
    return record.get("dimensions", {}).get(name, {}).get("value")


def canonical_sources(hub, canonical: dict) -> list[str]:
    """Return verified source pins for a single or composite population."""
    ids = sorted(set(canonical["sources"] if "sources" in canonical else [canonical["source"]]))
    for source in ids:
        if hub.store.get(source)["kind"] != "source":
            raise HubError("SOURCE_EVIDENCE", "Canonical population must reference source artifacts.", source)
    return ids


def record_sources(hub, canonical: dict) -> dict[str, str]:
    if canonical.get("operation") != "mix":
        records = canonical["records"] + [item["record"] for item in canonical["rejected"]]
        return {record["record_id"]: canonical["source"] for record in records}
    result = {}
    for parent in canonical["inputs"]:
        for record, source in record_sources(hub, hub.store.get(parent)["payload"]).items():
            if record in result and result[record] != source:
                raise HubError("SOURCE_EVIDENCE", "Mixed row has ambiguous source provenance.", record)
            result[record] = source
    return result
