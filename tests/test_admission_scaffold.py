import json

import pytest
import yaml

from prelude_hub.admission import assess_admission
from prelude_hub.admission_scaffold import scaffold_review, write_review_scaffold
from prelude_hub.errors import HubError
from prelude_hub.service import Hub


def source(tmp_path, *, namespace=True):
    hub = Hub(tmp_path)
    rows = [{"id": str(index), "language": language, "source_component": component, "task": task,
             "messages": [{"role": "user", "content": "Question"}, {"role": "assistant", "content": "Answer" + (" <unused9>" if index == 0 else "")} ]}
             for index, (language, component, task) in enumerate((('fi', 'first', 'translation'), ('en', 'first', 'translation'), ('fi', 'second', 'instruction')))]
    path = tmp_path / "rows.json"
    path.write_text(json.dumps(rows))
    mapping = {"retain": {"source_component": "component", "task": "task"}, "dimensions": {"component": {"metadata": "component"}, "task": {"metadata": "task"}}}
    built = hub.build(path, "openai", mapping=mapping, cleaning={"reject_unused_tokens": True},
                      **({"namespace": "fixture/example@" + "a" * 40 + "/default/train"} if namespace else {}))
    return hub, built


def test_scaffold_derives_observed_strata_without_review_or_license_claims(tmp_path):
    hub, built = source(tmp_path)
    before = hub.store.get(built["canonical"])
    review = scaffold_review(hub, built["canonical"])
    assert review["source"] == built["source"] and review["canonical"] == built["canonical"]
    assert review["dataset"].startswith("fixture/example@")
    assert review["expected_components"] == ["first", "second"]
    assert review["components"][0]["strata"] == [{"group": "translation", "language": "en"}, {"group": "translation", "language": "fi"}]
    assert all(entry["licenses"] == [{"id": "UNKNOWN", "evidence": None}] and entry["llama_derived"] is None for entry in review["components"])
    assert review["decomposition"] == {"status": "unknown", "evidence": None}
    assert review["human_signoff"] is review["experiment_override"] is None
    for component in review["components"]:
        for pending in component["reviews"]:
            assert pending["sample_rows"] == 0 and pending["sample"] is pending["evidence"] is None
            assert pending["disposition"] == "unknown" and pending["reviewer"] == pending["model"] == "UNASSIGNED"
            assert {check["status"] for check in pending["checks"].values()} == {"unknown"}
    assessment = assess_admission(review)
    assert not assessment["eligible_experiment"] and not assessment["final_candidate"]
    assert hub.store.get(built["canonical"]) == before


def test_missing_dimensions_languages_and_local_source_remain_explicit(tmp_path):
    hub, built = source(tmp_path, namespace=False)
    canonical = hub.store.get(built["canonical"])["payload"]
    canonical["rejected"] = []
    for record in canonical["records"]:
        record.pop("dimensions")
        record["declared_language"] = None
    canonical["records"][0]["messages"][1]["tool_calls"] = [{"id": "retained-structural-observation"}]
    canonical["records"][1]["dimensions"] = {"answer_language": {"value": "de"}}
    review = scaffold_review(hub, hub.store.put("canonical", canonical))
    assert review["dataset"].startswith("local/retained-file@sha256:")
    assert review["expected_components"] == ["unresolved-component"]
    assert review["components"][0]["strata"] == [{"group": "conversation", "language": "de"}, {"group": "tool_conversation", "language": "unknown"}]


def test_pinned_sample_namespace_and_empty_population(tmp_path):
    hub, built = source(tmp_path)
    original = hub.store.get(built["source"])["payload"]
    original["namespace"] = {"repo": "example/corpus", "revision": "b" * 40}
    original["provenance"]["upstream_sample"] = {"config": "translated", "split": "train"}
    canonical = hub.store.get(built["canonical"])["payload"]
    canonical["source"] = hub.store.put("source", original)
    result = scaffold_review(hub, hub.store.put("canonical", canonical))
    assert result["dataset"] == "example/corpus@" + "b" * 40 + "/translated/train"
    original["provenance"] = {}
    canonical.update(source=hub.store.put("source", original), records=[], rejected=[])
    result = scaffold_review(hub, hub.store.put("canonical", canonical))
    assert result["dataset"].endswith("/unknown/unknown") and not result["components"]
    assert not assess_admission(result)["eligible_experiment"]


def test_scaffold_does_not_collapse_mix_admission(tmp_path):
    hub, built = source(tmp_path)
    population = {"operation": "mix", "sources": [built["source"]]}
    with pytest.raises(HubError, match="ADMISSION_SCAFFOLD_MIX"):
        scaffold_review(hub, hub.store.put("canonical", population))


def test_safe_editable_output_never_overwrites_existing_review(tmp_path):
    hub, built = source(tmp_path)
    output = tmp_path / "reviews" / "draft.yaml"
    result = write_review_scaffold(hub, built["canonical"], output)
    assert result["status"] == "review_pending"
    expected = scaffold_review(hub, built["canonical"])
    assert yaml.safe_load(output.read_text()) == expected
    before = output.read_bytes()
    with pytest.raises(HubError, match="ADMISSION_SCAFFOLD_EXISTS"):
        write_review_scaffold(hub, built["canonical"], output)
    assert output.read_bytes() == before
    link = tmp_path / "linked"
    link.symlink_to(output.parent, target_is_directory=True)
    with pytest.raises(HubError, match="ADMISSION_SCAFFOLD_PATH"):
        write_review_scaffold(hub, built["canonical"], link / "new.yaml")
