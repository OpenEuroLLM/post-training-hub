"""Remaining-data evidence makes source namespace and unknown commitments explicit."""

import pytest

from prelude_hub.errors import HubError
from prelude_hub.data import annotate
from prelude_hub.lineage import remaining
from prelude_hub.store import ArtifactStore


def checkpoint(store, committed, parents=(), granularity="row"):
    return store.put(
        "checkpoint",
        {
            "parents": list(parents),
            "consumption": {
                "granularity": granularity,
                "committed_record_ids": committed,
            },
        },
    )


def population(*ids):
    return [
        {"record_id": identity, "messages": [{"role": "assistant", "content": identity}]}
        for identity in ids
    ]


def test_outside_population_ids_are_counted_once_across_shared_ancestry(tmp_path):
    store = ArtifactStore(tmp_path)
    ancestor = checkpoint(store, ["a", "outside-z", "outside-a"])
    left = checkpoint(store, ["b"], [ancestor])
    right = checkpoint(store, ["a"], [ancestor])
    union = checkpoint(store, [], [left, right])
    result = remaining(store, union, population("a", "b", "c"))
    assert result["status"] == "verified" and result["remaining"] == ["c"]
    assert result["committed_outside_population"] == ["outside-a", "outside-z"]
    assert result["committed_outside_population_count"] == 2
    assert result["committed_outside_population_complete"]
    assert result["ancestry_checkpoints"] == 4


def test_file_scoped_query_with_known_overlap_remains_verified(tmp_path):
    store = ArtifactStore(tmp_path)
    trained = checkpoint(store, ["a"])
    result = remaining(store, trained, population("a", "b"), file_scoped=True)
    assert result["identity_scope"] == "source-file"
    assert result["remaining"] == ["b"]
    assert result["committed_outside_population"] == []
    assert result["committed_outside_population_count"] == 0


@pytest.mark.parametrize("policy", ["exclude_seen_rows", "exclude_seen_families"])
def test_file_scoped_query_blocks_uncertifiable_exclusion(tmp_path, policy):
    store = ArtifactStore(tmp_path)
    trained = checkpoint(store, ["outside"])
    with pytest.raises(HubError, match="SOURCE_IDENTITY_SCOPE") as failure:
        remaining(
            store, trained, population("same-row-redelivered"), policy=policy, file_scoped=True
        )
    assert "--namespace dataset@revision/config/split" in failure.value.hint
    report = remaining(
        store, trained, population("same-row-redelivered"), policy="report", file_scoped=True
    )
    assert report["status"] == "unknown" and report["remaining"] is None
    assert report["committed_outside_population"] == ["outside"]
    assert report["committed_outside_population_count"] == 1
    assert report["committed_outside_population_complete"]
    assert "retroactively" in report["hint"]


def test_unknown_checkpoint_commitment_keeps_precedence_and_reports_known_rows(tmp_path):
    store = ArtifactStore(tmp_path)
    ancestor = checkpoint(store, ["a", "outside"])
    coarse = checkpoint(store, [], [ancestor], "checkpoint")
    report = remaining(store, coarse, population("a", "b"), policy="report", file_scoped=True)
    assert report["unknown_checkpoints"] == [coarse]
    assert report["committed_outside_population"] == ["outside"]
    assert report["committed_outside_population_count"] == 1
    assert not report["committed_outside_population_complete"]
    with pytest.raises(HubError, match="UNKNOWN_CONSUMPTION"):
        remaining(store, coarse, population("a", "b"), file_scoped=True)


def test_family_query_uses_identical_structural_recipe_as_data_selection(tmp_path):
    store = ArtifactStore(tmp_path)
    target = population("a", "b", "c")
    target[1]["messages"] = target[0]["messages"]
    target[2]["messages"] = [{"role": "assistant", "content": " A "}]
    trained = checkpoint(store, ["a"])
    sidecar = annotate([{**row, "tools": []} for row in target], build_id="fixture", kind="dedup")
    assert sidecar["recipe_id"] == "dedup@2"
    assert sidecar["rows"][0]["family_id"] == sidecar["rows"][1]["family_id"]
    assert sidecar["rows"][0]["family_id"] != sidecar["rows"][2]["family_id"]
    result = remaining(store, trained, target, policy="exclude_seen_families")
    assert result["family_recipe"] == "dedup@2"
    assert result["remaining"] == ["c"]


def test_family_exclusion_without_prior_view_is_unknown_but_row_exclusion_is_valid(tmp_path):
    store = ArtifactStore(tmp_path)
    trained = checkpoint(store, ["outside"])
    result = remaining(store, trained, population("b"))
    assert result["status"] == "verified" and result["remaining"] == ["b"]
    assert result["family_status"] == "unknown"
    with pytest.raises(HubError, match="UNKNOWN_FAMILY_EVIDENCE"):
        remaining(store, trained, population("b"), policy="exclude_seen_families")


def test_ancestor_family_views_union_without_replacing_old_variants(tmp_path):
    store = ArtifactStore(tmp_path)
    parent = checkpoint(store, ["same-id"])
    child = checkpoint(store, ["same-id"], [parent])
    target = population("a", "b")
    old = [{**target[0], "record_id": "same-id"}]
    new = [{**target[1], "record_id": "same-id"}]
    result = remaining(
        store,
        child,
        target,
        policy="exclude_seen_families",
        checkpoint_records=lambda payload: new if payload["parents"] else old,
    )
    assert result["remaining"] == [] and result["family_status"] == "verified"
