"""History is checkable without rewriting its science into the bounded adapter."""

from copy import deepcopy

import pytest
import yaml

from prelude_hub.errors import HubError
from prelude_hub.historical_campaign import check_historical_campaign
from prelude_hub.pinned_files import file_entry


@pytest.fixture
def authored(tmp_path):
    configs = tmp_path / "configs"
    configs.mkdir()
    for name in ("s1", "safe", "short", "lc"):
        (configs / f"{name}.yaml").write_text(
            "training:\n  max_steps: null\n  num_train_epochs: 1\n  effective_batch_size: 64\nsft:\n  packing: true\n"
        )

    def stage(name, parent, steps):
        return {
            "id": name,
            "config": f"configs/{name}.yaml",
            "parent": parent,
            "observed_steps": steps,
            "stored_tokens": 1000,
            "trainer_tokens_seen": 1100,
        }

    value = {
        "schema_version": 1,
        "kind": "historical_campaign",
        "name": "Prelude v0.1",
        "source": {
            "repository": "OpenEuroLLM/post-training-hub",
            "revision": "34f57176b7bb82cb1e7292ae066870ab6a6e8a4e",
        },
        "files": {
            f"configs/{name}.yaml": file_entry(configs / f"{name}.yaml")
            for name in ("s1", "safe", "short", "lc")
        },
        "stages": [
            stage("s1", "base", 5572),
            stage("safe", "s1", 545),
            stage("short", "s1", 532),
            stage("lc", "s1", 242),
        ],
        "merge": {
            "inputs": {"safe": 0.55, "short": 0.25, "lc": 0.2},
            "output": "OpenEuroLLM/prelude-v0.1",
        },
        "pending": ["Historical container digests are unavailable."],
    }
    path = tmp_path / "campaign.yaml"
    path.write_text(yaml.safe_dump(value))
    return path, value


def test_check_preserves_historical_counters_config_and_fork_lineage(authored):
    path, value = authored
    before = (path.parent / "configs/s1.yaml").read_bytes()
    result = check_historical_campaign(path)
    assert result["status"] == "historical_record"
    assert result["ready_for_training"] is result["ready_for_release"] is False
    assert result["stages"] == value["stages"] and result["merge"] == value["merge"]
    assert result["pending"] == value["pending"] and "does not support" in result["next"]
    assert not (path.parent / ".hub").exists()
    assert (path.parent / "configs/s1.yaml").read_bytes() == before
    assert yaml.safe_load(before)["training"]["max_steps"] is None


@pytest.mark.parametrize(
    "route,value",
    [
        (("schema_version",), True),
        (("kind",), "campaign"),
        (("name",), ""),
        (("source", "repository"), "https://github.com/OpenEuroLLM/post-training-hub"),
        (("source", "revision"), "main"),
        (("source", "extra"), "unknown"),
        (("files",), {}),
        (("stages",), []),
        (("stages", 0, "id"), "base"),
        (("stages", 0, "id"), "not a stage"),
        (("stages", 1, "id"), "s1"),
        (("stages", 1, "config"), "configs/s1.yaml"),
        (("stages", 1, "config"), "absent.yaml"),
        (("stages", 0, "parent"), "safe"),
        (("stages", 1, "parent"), []),
        (("stages", 0, "observed_steps"), True),
        (("stages", 1, "stored_tokens"), 0),
        (("stages", 2, "trainer_tokens_seen"), -1),
        (("merge", "inputs"), {}),
        (("merge", "inputs"), {"foreign": 1}),
        (("merge", "inputs"), {"safe": True}),
        (("merge", "inputs"), {"safe": float("nan")}),
        (("merge", "inputs"), {"safe": float("inf")}),
        (("merge", "inputs"), {"safe": 0.2}),
        (("merge", "output"), ""),
        (("pending",), "not a list"),
        (("pending",), [""]),
        (("pending",), ["bad\ncontrol"]),
        (("extra",), True),
    ],
)
def test_invalid_history_is_rejected(authored, route, value):
    path, original = authored
    changed = deepcopy(original)
    target = changed
    for key in route[:-1]:
        target = target[key]
    target[route[-1]] = value
    path.write_text(yaml.safe_dump(changed))
    with pytest.raises(HubError):
        check_historical_campaign(path)


@pytest.mark.parametrize("change", ["changed", "missing", "escape", "link", "manifest_link"])
def test_evidence_files_cannot_escape_or_change(authored, change):
    path, value = authored
    source = path.parent / "configs/s1.yaml"
    if change == "changed":
        source.write_text("changed")
    elif change == "missing":
        source.unlink()
    elif change == "escape":
        value["files"]["../outside.yaml"] = value["files"].pop("configs/s1.yaml")
        path.write_text(yaml.safe_dump(value))
    elif change == "link":
        real = source.with_suffix(".real")
        source.rename(real)
        source.symlink_to(real)
    else:
        real = path.with_suffix(".real")
        path.rename(real)
        path.symlink_to(real)
    with pytest.raises(HubError):
        check_historical_campaign(path)
