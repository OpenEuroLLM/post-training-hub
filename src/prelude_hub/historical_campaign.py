"""Read a pinned historical campaign without implying executable replay support."""

import math
from pathlib import Path
import re

from .config import fields, load_mapping
from .errors import HubError
from .pinned_files import verify_files

ROOT_FIELDS = {"schema_version", "kind", "name", "source", "files", "stages", "merge", "pending"}
STAGE_FIELDS = {"id", "config", "parent", "observed_steps", "stored_tokens", "trainer_tokens_seen"}


def _need(condition, message, location="historical campaign"):
    if not condition:
        raise HubError("HISTORICAL_CAMPAIGN", message, str(location))


def _text(value):
    return (
        isinstance(value, str) and bool(value.strip()) and not re.search(r"[\x00-\x1f\x7f]", value)
    )


def check_historical_campaign(path: Path) -> dict:
    """Validate source pins, local evidence and a chronological historical DAG."""
    path = Path(path).absolute()
    _need(not path.is_symlink(), "Use a regular historical campaign file.", path)
    authored = load_mapping(path)
    fields(authored, ROOT_FIELDS, ROOT_FIELDS, str(path))
    _need(
        type(authored["schema_version"]) is int
        and authored["schema_version"] == 1
        and authored["kind"] == "historical_campaign",
        "Use schema_version: 1 and kind: historical_campaign.",
        path,
    )
    _need(_text(authored["name"]), "Give the historical campaign a nonempty name.", "name")
    source = authored["source"]
    fields(source, {"repository", "revision"}, {"repository", "revision"}, "source")
    _need(
        isinstance(source["repository"], str)
        and re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", source["repository"])
        and isinstance(source["revision"], str)
        and re.fullmatch(r"[0-9a-f]{40}", source["revision"]),
        "Pin the source as owner/repository and a full 40-character commit.",
        "source",
    )
    _need(
        isinstance(authored["files"], dict) and authored["files"],
        "Pin a nonempty local file inventory.",
        "files",
    )
    verify_files(path.parent, authored["files"], exact=False)
    stages = authored["stages"]
    _need(
        isinstance(stages, list) and stages,
        "List the historical stages in parent-before-child order.",
        "stages",
    )
    seen, configurations = set(), set()
    for index, stage in enumerate(stages):
        location = f"stages[{index}]"
        fields(stage, STAGE_FIELDS, STAGE_FIELDS, location)
        name = stage["id"]
        _need(
            isinstance(name, str)
            and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name)
            and name != "base"
            and name not in seen,
            "Use unique stage IDs; base is reserved for the starting model.",
            location,
        )
        _need(
            isinstance(stage["config"], str)
            and stage["config"] in authored["files"]
            and stage["config"] not in configurations,
            "Each stage needs its own manifest-bound config file.",
            location,
        )
        _need(
            isinstance(stage["parent"], str) and stage["parent"] in {"base", *seen},
            "A stage parent must be base or an earlier stage ID.",
            location,
        )
        for counter in ("observed_steps", "stored_tokens", "trainer_tokens_seen"):
            _need(
                type(stage[counter]) is int and stage[counter] > 0,
                "Historical counters must be positive integers.",
                location + "." + counter,
            )
        seen.add(name)
        configurations.add(stage["config"])
    merge = authored["merge"]
    fields(merge, {"inputs", "output"}, {"inputs", "output"}, "merge")
    _need(
        isinstance(merge["inputs"], dict) and merge["inputs"] and set(merge["inputs"]) <= seen,
        "Merge inputs must name recorded stages.",
        "merge.inputs",
    )
    weights = list(merge["inputs"].values())
    _need(
        all(type(weight) in (int, float) and 0 < weight <= 1 for weight in weights)
        and math.isclose(math.fsum(weights), 1.0, rel_tol=0, abs_tol=1e-12),
        "Use finite positive merge weights summing to one.",
        "merge.inputs",
    )
    _need(_text(merge["output"]), "Name the historical merge output.", "merge.output")
    _need(
        isinstance(authored["pending"], list) and all(_text(item) for item in authored["pending"]),
        "Pending work must be a list of nonempty descriptions.",
        "pending",
    )
    return {
        "campaign": authored["name"],
        "status": "historical_record",
        "ready_for_training": False,
        "ready_for_release": False,
        "source": source,
        "files": authored["files"],
        "stages": stages,
        "merge": merge,
        "pending": authored["pending"],
        "claim": "Historical file pins and authored lineage are structurally valid. Counters are authored historical observations, not verified against the pinned reports, executable stopping settings or a newly qualified replay.",
        "next": "Review the pinned historical recipe and pending provenance. Native prepare does not support this historical full-scale profile.",
    }
