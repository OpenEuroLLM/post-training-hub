from copy import deepcopy
import json
import shutil

import pytest
import yaml

from prelude_hub.errors import HubError
from prelude_hub.materialization import materialize, materialize_mix, reproduce_materialization
from prelude_hub.service import Hub


def write(path, value):
    path.write_text(yaml.safe_dump(value, sort_keys=False))
    return path


def fixture(tmp_path):
    (tmp_path / "rows.json").write_text(json.dumps([{"id": "1", "messages": [
        {"role": "user", "content": "Question"}, {"role": "assistant", "content": "Answer"}]}]))
    return {"schema_version": 1, "source": "rows.json", "adapter": "openai", "judge": "judge-a", "threshold": 1}


def test_recipe_rebuild_relocation_and_one_line_revisions(tmp_path):
    spec = fixture(tmp_path)
    path = write(tmp_path / "data.yaml", spec)
    hub = Hub(tmp_path)
    first = materialize(hub, path)
    assert materialize(hub, path) == first
    # A fresh independent workspace produces exactly the same pins.
    relocated = tmp_path / "relocated"
    relocated.mkdir()
    fixture(relocated)
    assert materialize(Hub(relocated), write(relocated / "data.yaml", spec)) == first
    assert hub.store.get(first["selection"])["payload"]["authored_recipe"] == spec
    spec["threshold"] = 2
    changed = materialize(hub, write(path, spec))
    assert changed["canonical"] == first["canonical"]
    assert changed["selection"] != first["selection"]
    assert len(hub.store.list("judge_observation")) == 1
    spec["threshold"] = 1
    spec["cleaning"] = {"assistant_max_chars": 50}
    cleaned = materialize(hub, write(path, spec))
    assert cleaned["canonical"] != first["canonical"]
    assert len(hub.store.list("judge_observation")) == 1


@pytest.mark.parametrize("source", [None, "", "/private/rows.json", "http://example.test/file", "a\\b", "a\x00b"])
def test_invalid_source_paths(tmp_path, source):
    spec = fixture(tmp_path)
    spec["source"] = source
    with pytest.raises(HubError, match="DATA_RECIPE_SOURCE"):
        materialize(Hub(tmp_path), write(tmp_path / "data.yaml", spec))


@pytest.mark.parametrize("review", [3, "review:abc123"])
def test_recipe_review_requires_exact_pin(tmp_path, review):
    spec = fixture(tmp_path)
    spec["review"] = review
    with pytest.raises(HubError, match="DATA_RECIPE_REVIEW"):
        materialize(Hub(tmp_path), write(tmp_path / "data.yaml", spec))


@pytest.mark.parametrize("suite", [3, "suite:abc123"])
def test_recipe_suite_requires_exact_pin(tmp_path, suite):
    spec = fixture(tmp_path)
    spec["suite"] = suite
    with pytest.raises(HubError, match="DATA_RECIPE_SUITE"):
        materialize(Hub(tmp_path), write(tmp_path / "data.yaml", spec))


def test_optional_fields_and_mix_delegation(tmp_path):
    calls = []

    class FakeHub:
        def build(self, path, adapter, **kwargs):
            calls.append((path, adapter, kwargs))
            return {"canonical": "canonical", "source": "source", "rows": 1}

        def select(self, canonical, judge, threshold, **kwargs):
            calls.append((canonical, judge, threshold, kwargs))
            return "selection"

        def mix(self, members, **kwargs):
            calls.append((members, kwargs))
            return "mix-selection"

    spec = fixture(tmp_path) | {"review": "sha256:" + "a" * 64, "suite": "sha256:" + "b" * 64, "namespace": "fixture@test/default/train", "key_policy": "content", "max_rows": 2, "mapping": {}, "cleaning": {}, "preparation": {"reasoning": "strip"}}
    materialize(FakeHub(), write(tmp_path / "data.yaml", spec))
    assert calls[0][2]["max_rows"] == 2 and "judge" not in calls[0][2]["recipe"]
    assert calls[1][3]["preparation"] == {"reasoning": "strip"}
    authored = {"schema_version": 1, "members": [{"selection": "sha256:" + "b" * 64, "weight": 2}]}
    result = materialize_mix(FakeHub(), write(tmp_path / "mix.yaml", authored))
    assert result["selection"] == "mix-selection" and calls[-1] == (authored["members"], {"recipe": authored})


@pytest.mark.parametrize("members", [None, [], [{"selection": "short", "weight": 1}], [{"selection": 2, "weight": 1}], [{"selection": "sha256:" + "a" * 64, "weight": True}], [{"selection": "sha256:" + "a" * 64, "weight": 0}]])
def test_bad_mix_recipes(tmp_path, members):
    with pytest.raises(HubError, match="DATA_MIX_RECIPE"):
        materialize_mix(None, write(tmp_path / "mix.yaml", {"schema_version": 1, "members": deepcopy(members)}))


def test_reviewer_rebuilds_retained_source_after_original_is_removed(tmp_path, monkeypatch):
    spec = fixture(tmp_path)
    hub = Hub(tmp_path)
    built = materialize(hub, write(tmp_path / "recipe.yaml", spec))
    (tmp_path / "rows.json").unlink()

    def forbidden(*args):
        raise AssertionError("Reproduction must reuse the retained raw judge observations.")

    monkeypatch.setattr("prelude_hub.judging.shim_producer", forbidden)
    output = tmp_path / "reviewer"
    result = reproduce_materialization(hub, built["selection"], output)
    assert result["verified"] and result["verification_level"] == "data_rebuild_from_retained_inputs"
    assert result["judge_observations_reused"] == 1 and result["new_judge_observations"] == 0
    assert result["judge_producer_calls"] == 0 and result["state"] != str(hub.store.root)
    assert materialize(Hub(output, state=result["state"]), output / result["recipes"][built["selection"]])["selection"] == built["selection"]
    with pytest.raises(HubError, match="DATA_REBUILD_EXISTS"):
        reproduce_materialization(hub, built["selection"], output)
    link = tmp_path / "linked-output"
    link.symlink_to(output, target_is_directory=True)
    with pytest.raises(HubError, match="DATA_REBUILD_PATH"):
        reproduce_materialization(hub, built["selection"], link / "child")


def test_reproduction_handles_relative_parent_sources_and_recipe_name_collision(tmp_path):
    fixture(tmp_path)
    recipe_dir = tmp_path / "recipes"
    recipe_dir.mkdir()
    spec = {"schema_version": 1, "source": "../rows.json", "adapter": "openai", "judge": "judge-a", "threshold": 1}
    hub = Hub(tmp_path)
    built = materialize(hub, write(recipe_dir / "authored.yaml", spec))
    result = reproduce_materialization(hub, built["selection"], tmp_path / "parent-rebuild")
    assert result["verified"]
    # A legal source can itself occupy the preferred recipe filename as a directory.
    directory = tmp_path / "rebuild-recipe.yaml"
    directory.mkdir()
    (directory / "rows.json").write_bytes((tmp_path / "rows.json").read_bytes())
    spec["source"] = "rebuild-recipe.yaml/rows.json"
    built = materialize(hub, write(tmp_path / "authored.yaml", spec))
    result = reproduce_materialization(hub, built["selection"], tmp_path / "collision-rebuild")
    assert result["recipes"][built["selection"]].endswith("rebuild-recipe-2.yaml")


def test_reproduction_requires_authored_recipe_and_exact_source_files(tmp_path):
    spec = fixture(tmp_path)
    hub = Hub(tmp_path)
    built = materialize(hub, write(tmp_path / "authored.yaml", spec))
    payload = hub.store.get(built["selection"])["payload"]
    no_recipe = deepcopy(payload)
    del no_recipe["authored_recipe"]
    with pytest.raises(HubError, match="DATA_REBUILD_RECIPE"):
        reproduce_materialization(hub, hub.store.put("selection", no_recipe), tmp_path / "no-recipe")
    for index, source in enumerate((None, "", "/outside.json", "https://example.test/data", "a\\b", "a\x00b", ".", "other.json")):
        changed = deepcopy(payload)
        changed["authored_recipe"]["source"] = source
        with pytest.raises(HubError, match="DATA_REBUILD_SOURCE"):
            reproduce_materialization(hub, hub.store.put("selection", changed), tmp_path / f"wrong-source-{index}")


def test_reproduction_never_relabels_a_changed_result(tmp_path, monkeypatch):
    spec = fixture(tmp_path)
    hub = Hub(tmp_path)
    built = materialize(hub, write(tmp_path / "authored.yaml", spec))
    original_objects = {item["id"] for item in hub.store.list()}
    monkeypatch.setattr("prelude_hub.materialization.materialize", lambda *_, **kwargs: {"selection": "changed"})
    with pytest.raises(HubError, match="DATA_REBUILD_MISMATCH"):
        reproduce_materialization(hub, built["selection"], tmp_path / "mismatched")
    assert {item["id"] for item in hub.store.list()} == original_objects


def test_reproduction_cache_miss_is_explicit_and_original_store_remains_unchanged(tmp_path, monkeypatch):
    import prelude_hub.materialization as module

    spec = fixture(tmp_path)
    hub = Hub(tmp_path)
    built = materialize(hub, write(tmp_path / "authored.yaml", spec))
    original_objects = {item["id"]: hub.store.get(item["id"]) for item in hub.store.list()}
    seed = module._seed_rebuild_store

    def incomplete_copy(source, restored, closure):
        seed(source, restored, closure)
        observation = restored.store.list("judge_observation")[0]["id"]
        shutil.rmtree(restored.store.path(observation))

    monkeypatch.setattr(module, "_seed_rebuild_store", incomplete_copy)
    with pytest.raises(HubError, match="DATA_REBUILD_REJUDGE"):
        reproduce_materialization(hub, built["selection"], tmp_path / "missing-raw")
    assert {item["id"]: hub.store.get(item["id"]) for item in hub.store.list()} == original_objects


def test_recursive_weighted_reproduction_reuses_shared_members(tmp_path, monkeypatch):
    hub = Hub(tmp_path)
    members = []
    for index in range(3):
        directory = tmp_path / str(index)
        directory.mkdir()
        spec = fixture(directory)
        rows = json.loads((directory / "rows.json").read_text())
        rows[0]["id"] = str(index)
        rows[0]["messages"][1]["content"] += str(index)
        (directory / "rows.json").write_text(json.dumps(rows))
        spec["threshold"] = 6 if index == 0 else 1
        members.append(materialize(hub, write(directory / "data.yaml", spec))["selection"])
    intermediates = []
    for index in (1, 2):
        authored = {"schema_version": 1, "members": [{"selection": members[0], "weight": 1}, {"selection": members[index], "weight": index}]}
        intermediates.append(materialize_mix(hub, write(tmp_path / f"mix-{index}.yaml", authored))["selection"])
    combined = materialize_mix(hub, write(tmp_path / "mix-all.yaml", {"schema_version": 1, "members": [{"selection": member, "weight": weight} for member, weight in zip(intermediates, (3, 2))]}))["selection"]
    mixed = hub.store.get(combined)["payload"]
    assert mixed["unique_capacity"]["example_count"] == 2
    assert mixed["preparation"]["receipt"]["example_count"] == 7
    for member, expected in zip(members[1:], (3, 4)):
        original = hub.store.get(member)["payload"]["preparation"]["examples"][0]
        weighted = [example for example in mixed["preparation"]["examples"] if example["source_record_id"] == original["source_record_id"]]
        assert len(weighted) == expected
        assert {example["unweighted_variant_id"] for example in weighted} == {original["variant_id"]}
        assert len({example["variant_id"] for example in weighted}) == expected
        assert all(example["input_ids"] == original["input_ids"] and example["labels"] == original["labels"] for example in weighted)

    def forbidden(*args):
        raise AssertionError("Mixed recipe reconstruction must not regenerate judgments.")

    monkeypatch.setattr("prelude_hub.judging.shim_producer", forbidden)
    result = reproduce_materialization(hub, combined, tmp_path / "reproduced-mix")
    assert result["verified"] and len(result["recipes"]) == 6
    assert result["judge_observations_reused"] == 3
