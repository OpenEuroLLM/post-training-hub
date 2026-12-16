"""Source identity survives re-delivery and checkpoint-scoped subset growth."""

import json

import pytest

from prelude_hub.config import load_config
from prelude_hub.errors import HubError
from prelude_hub.identity import digest
from prelude_hub.service import Hub, initialize


NAMESPACE = "test/corpus@" + "a" * 40 + "/default/train"


def rows(count=8):
    return [
        {"id": str(i), "prompt": f"Question number {i}?", "response": f"Answer number {i}."}
        for i in range(count)
    ]


def write(path, value):
    path.write_text(json.dumps(value))
    return path


def records(hub, built):
    return hub.store.get(built["canonical"])["payload"]["records"]


def envelope(value, **provenance):
    return {
        "rows": value,
        "provenance": {
            "repo": "test/corpus",
            "revision": "a" * 40,
            "file": "data/train.parquet",
            "sample_digest": digest(value),
            **provenance,
        },
    }


def test_reordered_superset_excludes_four_trained_rows_through_shim(tmp_path):
    info = initialize(tmp_path / "campaign")
    hub = Hub(info["workspace"])
    spec = load_config(info["experiment"])
    first = hub.build(
        write(tmp_path / "four.json", rows(4)), "prompt-response", namespace=NAMESPACE
    )
    later = hub.build(
        write(tmp_path / "eight.json", list(reversed(rows()))),
        "prompt-response",
        namespace=NAMESPACE,
    )
    first_records, later_records = records(hub, first), records(hub, later)
    assert {r["record_id"] for r in first_records} <= {r["record_id"] for r in later_records}
    assert first["source"] != later["source"]
    spec["baseline"]["data_build"] = hub.select(first["canonical"], "judge-a", threshold=0)
    spec["treatment"]["data_build"] = hub.select(first["canonical"], "judge-b", threshold=0)
    frozen = hub.freeze(spec)
    run = hub.run(frozen["locks"]["baseline"])
    result = hub.remaining(run["checkpoint"], later["canonical"], "exclude_seen_rows")
    assert result["status"] == "verified"
    assert len(result["remaining"]) == 4
    assert set(result["committed_source_records"]) == {r["record_id"] for r in first_records}
    assert set(result["remaining"]).isdisjoint(result["committed_source_records"])
    assert result["committed_outside_population_count"] == 0
    # A smaller target in this declared namespace can disclose outside rows
    # without confusing them with re-delivery under a file-derived identity.
    smaller = hub.build(
        write(tmp_path / "one.json", rows(1)), "prompt-response", namespace=NAMESPACE
    )
    narrowed = hub.remaining(run["checkpoint"], smaller["canonical"], "exclude_seen_rows")
    assert narrowed["status"] == "verified" and narrowed["remaining"] == []
    assert narrowed["committed_outside_population_count"] == 3
    duplicate = {**rows(1)[0], "id": "new-source-row-same-conversation"}
    duplicate_only = hub.build(
        write(tmp_path / "duplicate-only.json", [duplicate]), "prompt-response", namespace=NAMESPACE
    )
    row_query = hub.remaining(run["checkpoint"], duplicate_only["canonical"], "exclude_seen_rows")
    family_query = hub.remaining(
        run["checkpoint"], duplicate_only["canonical"], "exclude_seen_families"
    )
    assert len(row_query["remaining"]) == 1
    assert family_query["remaining"] == [] and family_query["family_status"] == "verified"
    assert family_query["family_recipe"] == "dedup@2"
    assert family_query["committed_outside_population_count"] == 4
    changed_keys = hub.build(
        tmp_path / "four.json", "prompt-response", namespace=NAMESPACE, key_policy="content"
    )
    mismatched = hub.remaining(run["checkpoint"], changed_keys["canonical"])
    assert mismatched["status"] == "unknown"
    assert mismatched["incompatible_namespace_checkpoints"] == [run["checkpoint"]]
    with pytest.raises(HubError, match="SOURCE_IDENTITY_SCOPE"):
        hub.remaining(run["checkpoint"], changed_keys["canonical"], "exclude_seen_rows")
    # A revision is an explicitly distinct source identity, not a content-freshness
    # assertion. The structural family policy still detects reused conversations.
    next_revision = hub.build(
        tmp_path / "four.json", "prompt-response", namespace=NAMESPACE.replace("a" * 40, "b" * 40)
    )
    next_rows = hub.remaining(run["checkpoint"], next_revision["canonical"], "exclude_seen_rows")
    assert next_rows["status"] == "verified" and len(next_rows["remaining"]) == 4
    assert (
        hub.remaining(run["checkpoint"], next_revision["canonical"], "exclude_seen_families")[
            "remaining"
        ]
        == []
    )


@pytest.mark.parametrize("sample_first", [True, False])
def test_sample_and_declared_namespace_forms_never_invent_unseen_rows(tmp_path, sample_first):
    info = initialize(tmp_path / "campaign")
    hub = Hub(info["workspace"])
    spec = load_config(info["experiment"])
    path = write(tmp_path / "source.json", envelope(rows(4)))
    sampled = hub.build(path, "prompt-response")
    declared = hub.build(path, "prompt-response", namespace=NAMESPACE)
    first, later = (sampled, declared) if sample_first else (declared, sampled)
    spec["baseline"]["data_build"] = hub.select(first["canonical"], "judge-a", threshold=0)
    spec["treatment"]["data_build"] = hub.select(first["canonical"], "judge-b", threshold=0)
    run = hub.run(hub.freeze(spec)["locks"]["baseline"])
    report = hub.remaining(run["checkpoint"], later["canonical"])
    assert report["status"] == "unknown"
    assert report["incompatible_namespace_checkpoints"] == [run["checkpoint"]]
    assert report["committed_outside_population_count"] == 4
    with pytest.raises(HubError, match="SOURCE_IDENTITY_SCOPE"):
        hub.remaining(run["checkpoint"], later["canonical"], "exclude_seen_families")


def test_manual_checkpoint_without_canonical_evidence_blocks_family_exclusion_only(tmp_path):
    hub = Hub(tmp_path)
    target = hub.build(
        write(tmp_path / "target.json", rows(1)), "prompt-response", namespace=NAMESPACE
    )
    trained = hub.store.put(
        "checkpoint",
        {
            "parents": [],
            "consumption": {"granularity": "row", "committed_record_ids": ["unknown-old-source"]},
        },
    )
    result = hub.remaining(trained, target["canonical"], "exclude_seen_rows")
    assert result["status"] == "verified" and len(result["remaining"]) == 1
    assert result["family_status"] == "unknown"
    assert result["unknown_family_record_ids"] == ["unknown-old-source"]
    with pytest.raises(HubError, match="UNKNOWN_FAMILY_EVIDENCE"):
        hub.remaining(trained, target["canonical"], "exclude_seen_families")


def test_redelivered_file_scoped_superset_is_unknown_after_shim_training(tmp_path):
    info = initialize(tmp_path / "campaign")
    hub = Hub(info["workspace"])
    spec = load_config(info["experiment"])
    source_path = hub.workspace / "fixtures/conversations.jsonl"
    local_source = hub.build(source_path, "openai")
    for arm, judge in (("baseline", "judge-a"), ("treatment", "judge-b")):
        spec[arm]["data_build"] = hub.select(local_source["canonical"], judge, suite=spec["baseline"]["eval_suite"])
    lock = hub.freeze(spec)["locks"]["baseline"]
    run = hub.run(lock)
    delivered = tmp_path / "redelivered.jsonl"
    # Whitespace alone changes the immutable-file namespace, while source rows
    # remain exactly the same. This must never certify them as unseen.
    delivered.write_text(source_path.read_text() + "\n")
    later = hub.build(delivered, "openai")
    report = hub.remaining(run["checkpoint"], later["canonical"])
    assert report["status"] == "unknown" and report["remaining"] is None
    assert report["committed_outside_population_count"] == 4
    assert report["identity_scope"] == "source-file"
    with pytest.raises(HubError, match="SOURCE_IDENTITY_SCOPE"):
        hub.remaining(run["checkpoint"], later["canonical"], "exclude_seen_rows")
    # Old local sources without namespace metadata receive the same conservative
    # classification; missing metadata cannot establish a dataset-wide scope.
    source_payload = hub.store.get(later["source"])["payload"]
    source_payload.pop("namespace")
    legacy_source = hub.store.put("source", source_payload)
    canonical_payload = hub.store.get(later["canonical"])["payload"]
    canonical_payload["source"] = legacy_source
    canonical_payload["inputs"] = [legacy_source]
    legacy_canonical = hub.store.put("canonical", canonical_payload)
    assert hub.remaining(run["checkpoint"], legacy_canonical)["status"] == "unknown"
    explicit_later = hub.build(source_path, "openai", namespace=NAMESPACE)
    mixed = hub.remaining(run["checkpoint"], explicit_later["canonical"])
    assert mixed["status"] == "unknown" and mixed["identity_scope"] == "dataset"
    assert mixed["file_scoped_checkpoints"] == [run["checkpoint"]]
    with pytest.raises(HubError, match="SOURCE_IDENTITY_SCOPE"):
        hub.remaining(run["checkpoint"], explicit_later["canonical"], "exclude_seen_rows")


def test_stable_mapped_id_and_source_revision_domains(tmp_path):
    hub = Hub(tmp_path)
    value = [{"uuid": item.pop("id"), **item} for item in rows(2)]
    path = write(tmp_path / "mapped.json", value)
    mapped = hub.build(
        path, "prompt-response", namespace=NAMESPACE, mapping={"rename": {"uuid": "id"}}
    )
    original = hub.build(
        write(tmp_path / "original.json", rows(2)), "prompt-response", namespace=NAMESPACE
    )
    assert [r["record_id"] for r in records(hub, mapped)] == [
        r["record_id"] for r in records(hub, original)
    ]
    revised = hub.build(
        path,
        "prompt-response",
        namespace=NAMESPACE.replace("a" * 40, "sha256:" + "b" * 64),
        mapping={"rename": {"uuid": "id"}},
    )
    assert records(hub, revised)[0]["record_id"] != records(hub, original)[0]["record_id"]


def test_content_keys_survive_reordering_and_cleaning_changes(tmp_path):
    hub = Hub(tmp_path)
    value = [{key: item for key, item in row.items() if key != "id"} for row in rows()]
    small = hub.build(
        write(tmp_path / "small.json", value[:4]),
        "prompt-response",
        namespace=NAMESPACE,
        key_policy="content",
    )
    large = hub.build(
        write(tmp_path / "large.json", list(reversed(value))),
        "prompt-response",
        namespace=NAMESPACE,
        key_policy="content",
        cleaning={"reject_unused_tokens": True},
    )
    assert {r["record_id"] for r in records(hub, small)} <= {
        r["record_id"] for r in records(hub, large)
    }
    assert records(hub, small)[0]["source_locator"]["key"] == digest(value[0])
    with pytest.raises(HubError, match="DUPLICATE_SOURCE_KEY"):
        hub.build(
            write(tmp_path / "duplicate.json", [value[0], value[0]]),
            "prompt-response",
            namespace=NAMESPACE,
            key_policy="content",
        )


@pytest.mark.parametrize(
    "mapping,metadata",
    [
        (None, {"identity_source_id": "0"}),
        ({"retain": {"id": "upstream"}}, {"upstream": "0"}),
        ({"omit": {"id": "Unreliable upstream key; content is the declared identity."}}, {}),
        ({"rename": {"id": "id"}}, {"identity_source_id": "0"}),
    ],
)
def test_content_policy_preserves_explicit_id_disposition(tmp_path, mapping, metadata):
    hub = Hub(tmp_path)
    result = hub.build(
        write(tmp_path / "row.json", rows(1)),
        "prompt-response",
        namespace=NAMESPACE,
        key_policy="content",
        mapping=mapping,
    )
    assert records(hub, result)[0]["metadata"] == metadata


def test_content_policy_allows_id_column_used_as_another_canonical_field(tmp_path):
    hub = Hub(tmp_path)
    result = hub.build(
        write(tmp_path / "row.json", [{"id": "The question", "response": "The answer"}]),
        "prompt-response",
        namespace=NAMESPACE,
        key_policy="content",
        mapping={"rename": {"id": "prompt"}},
    )
    assert records(hub, result)[0]["messages"][0]["content"] == "The question"


def test_automatic_sample_namespace_and_explicit_override(tmp_path):
    hub = Hub(tmp_path)
    small = hub.build(
        write(tmp_path / "small.json", envelope(rows(4))), "prompt-response", max_rows=2
    )
    large = hub.build(write(tmp_path / "large.json", envelope(rows())), "prompt-response")
    assert [r["record_id"] for r in records(hub, small)] == [
        r["record_id"] for r in records(hub, large)[:2]
    ]
    override = hub.build(tmp_path / "small.json", "prompt-response", namespace=NAMESPACE)
    assert records(hub, override)[0]["record_id"] != records(hub, small)[0]["record_id"]
    assert (
        hub.store.get(small["source"])["payload"]["provenance"]["upstream_sample"]["revision"]
        == "a" * 40
    )


@pytest.mark.parametrize(
    "value,mapping",
    [
        ([{"prompt": "Q", "response": "A"}], None),
        ([{"id": "", "prompt": "Q", "response": "A"}], None),
        (rows(1), {"retain": {"id": "original"}}),
        (rows(1), {"omit": {"id": "deliberately omitted"}}),
        ([{"id": "Q", "response": "A"}], {"rename": {"id": "prompt"}}),
    ],
)
def test_explicit_namespace_never_uses_ordinal_fallback(tmp_path, value, mapping):
    hub = Hub(tmp_path)
    with pytest.raises(HubError, match="STABLE_SOURCE_KEY"):
        hub.build(
            write(tmp_path / "source.json", value),
            "prompt-response",
            namespace=NAMESPACE,
            mapping=mapping,
        )
    assert hub.store.list("source") == []


@pytest.mark.parametrize(
    "value,mapping",
    [
        ([None], None),
        (rows(1), {"retain": None}),
        (rows(1), [1]),
        ([{"id": None, "prompt": "Q", "response": "A"}], None),
    ],
)
def test_bad_shapes_are_structured_canonicalizer_errors(tmp_path, value, mapping):
    with pytest.raises(HubError, match="data."):
        Hub(tmp_path).build(
            write(tmp_path / "bad.json", value),
            "prompt-response",
            namespace=NAMESPACE,
            mapping=mapping,
        )


@pytest.mark.parametrize(
    "namespace",
    [
        1,
        "test/corpus@main/default/train",
        "test/corpus@" + "a" * 40,
        "test corpus@" + "a" * 40 + "/default/train",
    ],
)
def test_mutable_or_malformed_namespace_is_rejected(tmp_path, namespace):
    with pytest.raises(HubError, match="SOURCE_NAMESPACE"):
        Hub(tmp_path).build(
            write(tmp_path / "source.json", rows(1)), "prompt-response", namespace=namespace
        )


@pytest.mark.parametrize(
    "provenance",
    [
        {"repo": None},
        {"repo": "invalid"},
        {"revision": None},
        {"revision": "main"},
        {"file": None},
        {"file": "../source"},
        {"file": "a//source"},
        {"file": "/source"},
        {"file": "a\\source"},
        {"file": "a\x00source"},
        {"sample_digest": "sha256:bad"},
    ],
)
def test_bad_sample_provenance_is_rejected_before_publication(tmp_path, provenance):
    hub = Hub(tmp_path)
    with pytest.raises(HubError, match="SOURCE_PROVENANCE"):
        hub.build(
            write(tmp_path / "source.json", envelope(rows(1), **provenance)), "prompt-response"
        )
    assert hub.store.list("source") == []


@pytest.mark.parametrize(
    "value", [{"rows": [], "provenance": None}, {"rows": {}, "provenance": {}}]
)
def test_bad_sample_envelope_types_are_rejected(tmp_path, value):
    with pytest.raises(HubError, match="SOURCE_PROVENANCE"):
        Hub(tmp_path).build(write(tmp_path / "source.json", value), "prompt-response")


@pytest.mark.parametrize(
    "kwargs", [{"max_rows": 0}, {"max_rows": True}, {"key_policy": "ordinal"}, {"key_policy": {}}]
)
def test_invalid_key_policy_and_limit_are_actionable(tmp_path, kwargs):
    with pytest.raises(HubError, match="SOURCE_POLICY"):
        Hub(tmp_path).build(write(tmp_path / "source.json", rows(1)), "prompt-response", **kwargs)


def test_regular_source_required_and_default_namespace_scope_disclosed(tmp_path):
    hub = Hub(tmp_path)
    path = write(tmp_path / "source.json", rows(1))
    link = tmp_path / "link.json"
    link.symlink_to(path)
    for invalid in [tmp_path / "missing.json", tmp_path, link]:
        with pytest.raises(HubError, match="SOURCE_FILE"):
            hub.build(invalid, "prompt-response")
    first = hub.build(path, "prompt-response")
    later = hub.build(write(tmp_path / "later.json", rows(2)), "prompt-response")
    assert records(hub, first)[0]["record_id"] != records(hub, later)[0]["record_id"]
    assert "local_file_sha256" in hub.store.get(first["source"])["payload"]["namespace"]
