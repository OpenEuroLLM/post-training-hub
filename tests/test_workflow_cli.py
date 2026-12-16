"""The new small authoring surface works without importing application internals."""
from copy import deepcopy
import json
from pathlib import Path
import re

import pytest
import yaml

from prelude_hub.cli import main
from prelude_hub.composition import SCHEMA as ADAPTERS
from prelude_hub.config import load_config
from prelude_hub.errors import HubError
from prelude_hub.service import Hub, initialize
from prelude_hub.settings import DEFAULTS, configuration_receipt, parameters, native_config, validate_configuration


def call(capsys, workspace, *args, ok=True):
    code = main([*map(str, args), "--workspace", str(workspace), "--json"])
    result = json.loads(capsys.readouterr().out)
    assert code == (0 if ok else 2), result
    return result["result"] if ok else result["error"]


def test_recipe_schema_materialization_rebuild_and_review_scaffold(tmp_path, capsys):
    info = call(capsys, tmp_path, "init", tmp_path / "campaign")
    workspace = tmp_path / "campaign"
    for schema in ("data", "mix", "judge", "cleaning", "preparation", "framework", "replay-changes", "review-location"):
        assert call(capsys, workspace, "inspect", "--schema", schema)
    source = workspace / "rows.jsonl"
    source.write_text('{"id":"x","language":"en","messages":[{"role":"user","content":"Hi"},{"role":"assistant","content":"Hello"}]}\n')
    spec = {"schema_version": 1, "source": "rows.jsonl", "adapter": "openai", "threshold": 0,
            "namespace": "fixture/conversations@" + "a" * 40 + "/default/train", "key_policy": "id", "judge": "judge-a"}
    recipe = workspace / "data.yaml"
    recipe.write_text(yaml.safe_dump(spec))
    result = call(capsys, workspace, "materialize", recipe)
    recreated = call(capsys, workspace, "materialize", "--reproduce", result["selection"], "--output", tmp_path / "rebuild")
    assert recreated["verification_level"] == "data_rebuild_from_retained_inputs"
    draft = workspace / "review.yaml"
    pending = call(capsys, workspace, "register", "dataset-review", "--scaffold", result["canonical"], "--output", draft)
    assert pending["status"] == "review_pending"
    assert yaml.safe_load(draft.read_text())["human_signoff"] is None
    registered = call(capsys, workspace, "register", "dataset-review", draft)
    assert registered["admission"]["eligible_experiment"] is False
    assert call(capsys, workspace, "select", result["canonical"], "--review", registered["dataset-review"], ok=False)["code"] == "DATASET_NOT_ADMITTED"
    assert call(capsys, workspace, "register", "dataset-review", "--scaffold", result["canonical"], "--output", draft, ok=False)["code"] == "ADMISSION_SCAFFOLD_EXISTS"
    unchanged = call(capsys, workspace, "diff", result["canonical"], result["canonical"])
    assert unchanged["added"] == unchanged["removed"] == unchanged["changed"] == []
    assert call(capsys, workspace, "diff", result["canonical"], load_config(info["experiment"])["baseline"]["base_model"], ok=False)["code"] == "DATA_DIFF"
    for command in (("materialize",), ("materialize", recipe, "--output", tmp_path), ("register", "recipe"),
                    ("register", "recipe", recipe, "--scaffold", result["canonical"])):
        assert call(capsys, workspace, *command, ok=False)["code"] == "USAGE"


def test_doctor_probes_actual_configured_subprocess_and_retains_failure(tmp_path, capsys):
    adapters = tmp_path / "adapters.yaml"
    adapters.write_text(yaml.safe_dump(ADAPTERS))
    result = call(capsys, tmp_path / "campaign", "doctor", "--adapters", adapters)
    assert result["adapter_probe"]["state"] == "succeeded"
    spec = deepcopy(ADAPTERS)
    spec["training"]["command"] = ["python", "-c", "raise SystemExit(7)"]
    adapters.write_text(yaml.safe_dump(spec))
    failed = call(capsys, tmp_path / "campaign", "doctor", "--adapters", adapters, ok=False)
    assert failed["code"] == "training_execution_failed"
    location = re.search(r"Probe evidence retained at (.*?);", failed["hint"])
    assert location is not None
    probe = Path(location.group(1))
    assert probe.is_dir()
    retained = call(capsys, probe, "status")
    assert retained["summary"]["failed"] == 1
    assert f"hub --workspace {probe} status" in failed["hint"]
    probes = list((tmp_path / "campaign/.hub/probes").iterdir())
    assert any(Hub(path).status()["summary"]["failed"] == 1 for path in probes)


@pytest.mark.parametrize("value", [{"learning_rate": 0}, {"learning_rate": float("nan")}, {"learning_rate": True},
                                  {"micro_batch_size": 0}, {"gradient_accumulation": 1.5}, {"sequence_length": 1000001},
                                  {"packing": "true"}])
def test_training_parameters_reject_ambiguous_or_invalid_effective_settings(value):
    with pytest.raises(HubError, match="TRAINING_PARAMETERS"):
        parameters(value)


def test_native_contract_errors_and_sequence_budget_are_actionable(tmp_path):
    with pytest.raises(HubError, match="INVALID_FIELDS"):
        parameters({"typo": 1})
    with pytest.raises(HubError, match="NATIVE_CONFIG"):
        native_config(DEFAULTS, "unknown")
    with pytest.raises(HubError, match="effective_config_mismatch"):
        validate_configuration(DEFAULTS, None)
    receipt = configuration_receipt(DEFAULTS, "nested")
    receipt["native"]["tokens"]["limit"] = 8
    with pytest.raises(HubError, match="effective_config_mismatch"):
        validate_configuration(DEFAULTS, receipt)
    info = initialize(tmp_path / "campaign")
    hub = Hub(info["workspace"])
    spec = load_config(info["experiment"])
    recipe = hub.register("recipe", {"schema_version": 1, "name": "tiny@1", "allow_repetition": True,
                                     "parameters": {"sequence_length": 1}})
    spec["baseline"]["train_recipe"] = recipe
    with pytest.raises(HubError, match="TRAINING_SEQUENCE_LENGTH"):
        hub.freeze(spec)


def test_restore_hint_names_only_clean_commits():
    source = {"commit": "a" * 40, "tracked_dirty": False, "untracked_code": False}
    hint = Hub._restoration_hint({"source_checkout": source})
    assert source["commit"] in hint and "git worktree add" in hint and "uv sync --locked" in hint
    for dirty in ("tracked_dirty", "untracked_code"):
        assert "uncommitted" in Hub._restoration_hint({"source_checkout": {**source, dirty: True}})
