"""Flat, portable authored data recipes over the application service."""
from __future__ import annotations

from pathlib import Path, PurePosixPath
import re

from .config import fields, load_config
from .errors import HubError
from .identity import canonical_json, digest
from .judging import judge_descriptor


SCHEMA = {
    "schema_version": 1,
    "source": "samples/example.jsonl",
    "adapter": "openai",
    "namespace": "organization/dataset@" + "a" * 40 + "/default/train",
    "key_policy": "id",
    "max_rows": 100,
    "mapping": {"retain": {"component": "component"}, "dimensions": {"component": {"metadata": "component"}}},
    "cleaning": {"reject_unused_tokens": True, "assistant_max_chars": 16000},
    "judge": "judge-a",
    "threshold": 2,
    "preparation": {"supervision": "all_assistant", "reasoning": "preserve", "max_tokens": 8192, "truncation": "reject"},
    "review": None,
    "suite": None,
}

MIX_SCHEMA = {"schema_version": 1, "members": [{"selection": "sha256:<selection-id>", "weight": 2}, {"selection": "sha256:<other-selection-id>", "weight": 1}]}
SOURCE_FIELDS = {"schema_version", "source", "adapter", "namespace", "key_policy", "max_rows", "mapping", "cleaning"}


def materialize(hub, path: str | Path, *, producer=None) -> dict:
    path = Path(path)
    authored = load_config(path)
    fields(authored, SOURCE_FIELDS | {"judge", "threshold", "preparation", "review", "suite"}, {"schema_version", "source", "adapter", "judge"}, "data")
    source = authored["source"]
    if (not isinstance(source, str) or not source or "\\" in source or "\x00" in source
            or PurePosixPath(source).is_absolute() or "://" in source):
        raise HubError("DATA_RECIPE_SOURCE", "Source must be a relative path to a retained bounded sample.", "data.source",
                       "Resolve paths relative to this recipe; keep machine-specific absolute paths out of authored recipes.")
    judge_descriptor(authored["judge"])
    review = authored.get("review")
    if review is not None and (not isinstance(review, str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", review)):
        raise HubError("DATA_RECIPE_REVIEW", "Recipe review must pin a complete sha256:<64-hex> dataset review ID.", "data.review",
                       "Copy Full ID from hub register dataset-review, or resolve a short prefix with hub inspect dataset-review:<prefix>.")
    suite = authored.get("suite")
    if suite is not None and (not isinstance(suite, str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", suite)):
        raise HubError("DATA_RECIPE_SUITE", "Decontamination suite must pin a complete sha256:<64-hex> evaluation suite ID.", "data.suite",
                       "Resolve a short prefix to its full sha256: ID with hub inspect suite:<prefix>.")
    built = hub.build(path.parent / source, authored["adapter"],
                      **{key: authored[key] for key in ("namespace", "key_policy", "max_rows", "mapping", "cleaning") if key in authored},
                      recipe={key: value for key, value in authored.items() if key in SOURCE_FIELDS})
    selection = hub.select(built["canonical"], authored["judge"], authored.get("threshold", 2),
                           review=review, preparation=authored.get("preparation"), recipe=authored, suite=suite,
                           **({"producer": producer} if producer is not None else {}))
    return {**built, "selection": selection, "recipe_digest": digest(authored)}


def materialize_mix(hub, path: str | Path) -> dict:
    authored = load_config(path)
    fields(authored, {"schema_version", "members"}, {"schema_version", "members"}, "mix")
    if not isinstance(authored["members"], list) or not authored["members"]:
        raise HubError("DATA_MIX_RECIPE", "A mix requires a nonempty list of pinned selections and integer weights.", "mix.members")
    for index, member in enumerate(authored["members"]):
        fields(member, {"selection", "weight"}, {"selection", "weight"}, f"mix.members[{index}]")
        if (not isinstance(member["selection"], str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", member["selection"])
                or type(member["weight"]) is not int or member["weight"] < 1):
            raise HubError("DATA_MIX_RECIPE", "Pin a full sha256:<64-hex> selection ID and a positive integer weight.", f"mix.members[{index}]",
                           "Resolve a short prefix to its full sha256: ID with hub inspect build:<prefix>.")
    return {"selection": hub.mix(authored["members"], recipe=authored), "recipe_digest": digest(authored)}


def _seed_rebuild_store(hub, restored, closure):
    imported = set()

    def copy_artifact(artifact_id):
        if artifact_id in imported:
            return
        manifest = hub.store.get(artifact_id)
        for parent in manifest["payload"].get("inputs", []):
            copy_artifact(parent)
        files = {name: hub.store.read_file(artifact_id, name) for name in manifest["files"]}
        restored.store.put(manifest["kind"], manifest["payload"], files=files)
        imported.add(artifact_id)

    for artifact_id in closure:
        copy_artifact(artifact_id)


def reproduce_materialization(hub, selection_id: str, destination: str | Path) -> dict:
    """Reparse retained source bytes and reproduce exact authored selection pins.

    Outputs are private retained evidence. This authenticates neither the producer
    nor a quality review; it establishes a data rebuild under the current code.
    """
    from .service import Hub

    selection_id = hub.resolve(selection_id, "selection")
    closure = hub.store.verify(selection_id)
    destination = Path(destination).absolute()
    if any(path.is_symlink() for path in (destination, *destination.parents)):
        raise HubError("DATA_REBUILD_PATH", "Reproduction output and its parents cannot be symlinks.", str(destination))
    try:
        destination.mkdir(parents=True, exist_ok=False)
    except FileExistsError as exc:
        raise HubError("DATA_REBUILD_EXISTS", "Reproduction output already exists; choose a new directory.", str(destination)) from exc
    restored = Hub(destination, state=destination / ".state", packager=hub.packager, preparer=hub.preparer)
    _seed_rebuild_store(hub, restored, closure)
    observations = {item["id"] for item in restored.store.list("judge_observation")}
    completed, producer_calls = {}, 0

    def forbid_producer(*args):
        nonlocal producer_calls
        producer_calls += 1
        raise HubError("DATA_REBUILD_REJUDGE", "Reproduction requires a retained judge observation; generation is forbidden.", selection_id,
                       "Restore the exact observation from the private evidence packet; do not regenerate or relabel verification evidence.")

    def rebuild(current: str) -> None:
        if current in completed:
            return
        payload = hub.store.get(current)["payload"]
        authored = payload.get("authored_recipe")
        if not isinstance(authored, dict):
            raise HubError("DATA_REBUILD_RECIPE", "This selection has no retained authored data recipe.", current,
                           "Materialize the source from a committed recipe before preparing a reproducible handoff.")
        root = destination / current[7:]
        root.mkdir()
        if "mix_members" in payload:
            for member in payload["mix_members"]:
                rebuild(member["selection"])
            path = root / "mix.yaml"
            path.write_bytes(canonical_json(authored))
            result = materialize_mix(restored, path)
        else:
            source = authored.get("source")
            if not isinstance(source, str) or not source or "\\" in source or "\x00" in source or PurePosixPath(source).is_absolute() or "://" in source:
                raise HubError("DATA_REBUILD_SOURCE", "Retained recipe source must be a relative bounded-file path.", current)
            # Nested recipe context accommodates legitimate ../sample paths
            # without ever writing above this selection's private subtree.
            context = root.joinpath(*(["context"] * (1 + PurePosixPath(source).parts.count(".."))))
            context.mkdir(parents=True)
            target = (context / source).resolve()
            if not target.is_relative_to(root) or target == context:
                raise HubError("DATA_REBUILD_SOURCE", "Retained source path must name a file within the reproduction tree.", current)
            canonical = hub.store.get(payload["population"])["payload"]
            snapshot = hub.store.get(canonical["source"])
            if set(snapshot["files"]) != {target.name}:
                raise HubError("DATA_REBUILD_SOURCE", "Retained source files do not match the authored source basename.", current)
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as stream:
                stream.write(hub.store.read_file(canonical["source"], target.name))
            index = 1
            path = context / "rebuild-recipe.yaml"
            while path.exists():
                index += 1
                path = context / f"rebuild-recipe-{index}.yaml"
            with path.open("xb") as stream:
                stream.write(canonical_json(authored))
            result = materialize(restored, path, producer=forbid_producer)
        if result["selection"] != current:
            raise HubError("DATA_REBUILD_MISMATCH", "Current code did not reproduce the retained selection ID.", current,
                           "Inspect the retained recipe, dependencies and producer/code revisions; do not relabel the rebuilt selection.")
        completed[current] = str(path.relative_to(destination))

    rebuild(selection_id)
    new_observations = {item["id"] for item in restored.store.list("judge_observation")} - observations
    return {"selection": selection_id, "output": str(destination), "recipes": completed,
            "verification_level": "data_rebuild_from_retained_inputs", "verified": selection_id in completed and producer_calls == 0 and not new_observations,
            "judge_observations_reused": len(observations), "new_judge_observations": len(new_observations),
            "judge_producer_calls": producer_calls, "state": str(restored.store.root),
            "simulation": hub.store.get(selection_id)["payload"]["simulation"]}
