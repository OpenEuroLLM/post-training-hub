"""Checkpoint-scoped consumption queries; datasets are never globally consumed."""

from .errors import HubError
from .data import DEDUP_RECIPE, annotate
from .identity import digest
from .store import ArtifactStore
from typing import Callable


def _families(records: list[dict]) -> dict[str, str]:
    """Use the declared data annotation recipe, never a second equivalence rule."""
    canonical = [{**record, "tools": record.get("tools", [])} for record in records]
    sidecar = annotate(canonical, build_id=digest(canonical), kind="dedup")
    return {row["record_id"]: row["family_id"] for row in sidecar["rows"]}


def remaining(
    store: ArtifactStore,
    checkpoint_id: str,
    records: list[dict],
    *,
    policy: str = "exclude_seen_rows",
    file_scoped: bool = False,
    checkpoint_file_scoped: Callable[[dict], bool] | None = None,
    checkpoint_records: Callable[[dict], list[dict] | None] | None = None,
    checkpoint_namespace_ambiguous: Callable[[dict], bool] | None = None,
) -> dict:
    if policy not in {"report", "exclude_seen_rows", "exclude_seen_families"}:
        raise HubError(
            "REPLAY_POLICY", "Use report, exclude_seen_rows, or exclude_seen_families.", policy
        )
    seen_nodes, active, seen_rows, unknown = set(), set(), set(), []
    file_scoped_checkpoints = []
    incompatible_namespace_checkpoints = []
    families = _families(records)
    seen_families, unknown_family_records = set(), set()

    def visit(current: str) -> None:
        if current in active:
            raise HubError("LINEAGE_CYCLE", "Checkpoint ancestry contains a cycle.", current)
        if current in seen_nodes:
            return
        manifest = store.get(current)
        if manifest["kind"] != "checkpoint":
            raise HubError("ARTIFACT_KIND", "Remainder requires checkpoint ancestry.", current)
        active.add(current)
        value = manifest["payload"]
        if checkpoint_file_scoped is not None and checkpoint_file_scoped(value):
            file_scoped_checkpoints.append(current)
        if checkpoint_namespace_ambiguous is not None and checkpoint_namespace_ambiguous(value):
            incompatible_namespace_checkpoints.append(current)
        for parent in value["parents"]:
            visit(parent)
        consumption = value["consumption"]
        if consumption["granularity"] == "row":
            rows = consumption.get("committed_record_ids")
            if not isinstance(rows, list) or any(not isinstance(x, str) for x in rows):
                raise HubError(
                    "CONSUMPTION_EVIDENCE", "Row commitment is missing or malformed.", current
                )
            seen_rows.update(rows)
            if rows:
                prior = checkpoint_records(value) if checkpoint_records is not None else records
                prior_families = _families(prior) if prior is not None else {}
                unknown_family_records.update(set(rows) - set(prior_families))
                seen_families.update(prior_families[row] for row in rows if row in prior_families)
        else:
            unknown.append(current)
        active.remove(current)
        seen_nodes.add(current)

    visit(checkpoint_id)
    ids = [r["record_id"] for r in records]
    outside = sorted(seen_rows - set(ids))
    accounting = {
        "committed_outside_population": outside,
        "committed_outside_population_count": len(outside),
        "committed_outside_population_complete": not unknown,
        "identity_scope": "source-file" if file_scoped else "dataset",
        "file_scoped_checkpoints": sorted(file_scoped_checkpoints),
        "incompatible_namespace_checkpoints": sorted(incompatible_namespace_checkpoints),
        "family_recipe": DEDUP_RECIPE,
        "family_status": "unknown" if unknown or unknown_family_records else "verified",
        "unknown_family_record_ids": sorted(unknown_family_records),
    }
    if unknown:
        result = {
            **accounting,
            "status": "unknown",
            "remaining": None,
            "unknown_checkpoints": sorted(unknown),
            "reason": "Checkpoint counters do not establish row-level commitment.",
        }
        if policy != "report":
            raise HubError(
                "UNKNOWN_CONSUMPTION",
                result["reason"],
                checkpoint_id,
                "Use --policy report; row exclusion requires committed-row receipts.",
            )
        return result
    if len(ids) != len(set(ids)):
        raise HubError("DUPLICATE_RECORD", "Population contains repeated source record IDs.")
    if (file_scoped or file_scoped_checkpoints or incompatible_namespace_checkpoints) and outside:
        reason = (
            "Committed rows fall outside this population, and the population or its "
            "checkpoint ancestry uses file-scoped identities or incompatible namespace/key "
            "schemes for the same dataset revision. Changed IDs cannot certify unseen source rows."
        )
        hint = (
            "Rebuild both the training input and this population with the same pinned "
            "--namespace dataset@revision/config/split and the same --key-policy id or content. "
            "Existing checkpoint IDs cannot be retroactively remapped; keep their scope visible. "
            "Use --policy report to inspect the uncertainty."
        )
        if policy != "report":
            raise HubError("SOURCE_IDENTITY_SCOPE", reason, checkpoint_id, hint)
        return {
            **accounting,
            "status": "unknown",
            "remaining": None,
            "reason": reason,
            "hint": hint,
            "committed_source_records": sorted(seen_rows),
            "ancestry_checkpoints": len(seen_nodes),
            "policy": policy,
        }
    if unknown_family_records and policy == "exclude_seen_families":
        raise HubError(
            "UNKNOWN_FAMILY_EVIDENCE",
            "Some committed rows lack their retained canonical view for duplicate-family accounting.",
            checkpoint_id,
            "Restore the ancestor lock, selection and canonical records, or use --policy "
            "exclude_seen_rows for source-row exclusion; --policy report preserves the missing family evidence.",
        )
    unseen = sorted(set(ids) - seen_rows)
    overlap = sorted(row for row in unseen if families[row] in seen_families)
    selected = sorted(set(unseen) - set(overlap)) if policy == "exclude_seen_families" else unseen
    return {
        **accounting,
        "status": "verified",
        "remaining": selected,
        "unseen_source_records": unseen,
        "unseen_records_in_seen_families": overlap,
        "committed_source_records": sorted(seen_rows),
        "ancestry_checkpoints": len(seen_nodes),
        "policy": policy,
    }


def merge(store: ArtifactStore, parents: list[str]) -> str:
    if len(set(parents)) < 2 or len(parents) != len(set(parents)):
        raise HubError("MERGE_PARENTS", "A merge needs at least two distinct parent checkpoints.")
    signatures = set()
    for parent in parents:
        manifest = store.get(parent)
        if manifest["kind"] != "checkpoint":
            raise HubError("ARTIFACT_KIND", "Merge parents must be checkpoints.", parent)
        signatures.add(manifest["payload"].get("model_signature"))
    if len(signatures) != 1:
        raise HubError(
            "MERGE_INCOMPATIBLE",
            "Parent model/tokenizer/template identities differ or are missing.",
            hint="Merge compatible checkpoints; use separate lineage branches for different model families.",
        )
    return store.put(
        "checkpoint",
        {
            "parents": sorted(parents),
            "inputs": sorted(parents),
            "simulation": True,
            "operation": "weight_merge_simulation",
            "consumption": {"granularity": "row", "committed_record_ids": []},
            "full_state": None,
            "model_signature": signatures.pop(),
            "note": "Ancestry union only; no real weights merged.",
        },
    )
