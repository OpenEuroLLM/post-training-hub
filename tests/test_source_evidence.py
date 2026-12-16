import pytest

from prelude_hub.data import canonicalize, clean
from prelude_hub.errors import HubError
from prelude_hub.service import Hub
from prelude_hub.source_evidence import canonical_sources, dimension, record_sources, validate_dimensions


def rows():
    return [{"id": "1", "component_name": "long-context", "task_name": "retrieval", "messages": [
        {"role": "user", "content": "Question"},
        {"role": "assistant", "content": "Answer", "reasoning_content": "Reason"},
    ]}]


def mapping():
    return {"retain": {"component_name": "component", "task_name": "task"}, "dimensions": {
        "component": {"metadata": "component"}, "task": {"metadata": "task"},
        "answer_language": {"value": "en"},
    }}


def test_explicit_dimensions_preserve_basis_and_cleaning_counts():
    records = canonicalize(rows(), mapping=mapping())
    assert dimension(records[0], "task") == "retrieval"
    assert records[0]["dimensions"]["answer_language"] == {"basis": "declared_constant", "field": None, "value": "en"}
    assert records[0]["dimensions"]["component"]["basis"] == "source_metadata"
    assert clean(records, {"reject_components": ["else"], "reject_tasks": []})["records"] == records
    rejected = clean(records, {"reject_components": ["long-context"], "reject_tasks": ["retrieval"], "assistant_max_chars": 3})
    assert rejected["rejected"][0]["reasons"] == ["assistant_length", "component_excluded", "task_excluded"]
    assert clean(records, {"assistant_max_chars": 100})["records"] == records


@pytest.mark.parametrize("spec", [[], {"unknown": {"value": "x"}}, {"task": {}}, {"task": {"value": "x", "metadata": "x"}}, {"task": {"value": ""}}, {"task": {"metadata": "absent"}}, {"task": {"value": 1}}])
def test_bad_dimension_declarations(spec):
    with pytest.raises(HubError):
        validate_dimensions(spec, set())


@pytest.mark.parametrize("value", [None, 7, ""])
def test_missing_or_untyped_dimension_does_not_pass(value):
    source = rows()
    source[0]["task_name"] = value
    with pytest.raises(HubError, match="DATA_DIMENSION"):
        canonicalize(source, mapping=mapping())


@pytest.mark.parametrize("policy", [{"reject_components": ["x"]}, {"reject_tasks": ["x"]}])
def test_filter_requires_typed_dimension(policy):
    source = {"messages": rows()[0]["messages"]}
    with pytest.raises(HubError, match="cleaning.dimension"):
        clean(canonicalize([source]), policy)


@pytest.mark.parametrize("policy", [{"assistant_max_chars": 0}, {"reject_tasks": "x"}, {"reject_languages": [1]}, {"reject_components": [""]}])
def test_bad_cleaning_filters(policy):
    with pytest.raises(HubError, match="cleaning.policy"):
        clean([], policy)


def test_source_and_record_identity_traversal(tmp_path):
    hub = Hub(tmp_path)
    one = hub.store.put("source", {})
    two = hub.store.put("source", {"distinct": True})
    a = {"source": one, "records": [{"record_id": "a"}], "rejected": [{"record": {"record_id": "r"}}]}
    b = {"source": two, "records": [{"record_id": "b"}], "rejected": []}
    ids = [hub.store.put("canonical", payload) for payload in (a, b)]
    mixed = {"operation": "mix", "sources": [one, two], "inputs": ids}
    assert canonical_sources(hub, a) == [one]
    assert canonical_sources(hub, mixed) == sorted([one, two])
    assert record_sources(hub, mixed) == {"a": one, "r": one, "b": two}
    with pytest.raises(HubError, match="SOURCE_EVIDENCE"):
        canonical_sources(hub, {"source": ids[0]})
    b["records"][0]["record_id"] = "a"
    mixed["inputs"][1] = hub.store.put("canonical", b)
    with pytest.raises(HubError, match="SOURCE_EVIDENCE"):
        record_sources(hub, mixed)
