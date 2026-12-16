"""Independent control failures from authored aliases and retained producer evidence."""
from copy import deepcopy

import pytest
import yaml

from prelude_hub.composition import SCHEMA, load_adapters
from prelude_hub.cli import main
from prelude_hub.config import load_config
from prelude_hub.decisions import _verify_evidence, export_decision, recommendation
from prelude_hub.errors import HubError
from prelude_hub.identity import digest
from prelude_hub.registration import SCHEMAS
from prelude_hub.review import _validate_run
from prelude_hub.service import Hub, initialize
from test_lock_populations import PriorPopulationValidationHub

SCOPE = "simulation/prelude/reference/sft"


def framework(hub, name, *, style="flat", executable="python"):
    config = deepcopy(SCHEMA)
    config["training"]["command"] = [executable, "-m", "prelude_hub.worker", "train", "--native-style", style]
    path = hub.workspace / f"{name}.yaml"
    path.write_text(yaml.safe_dump(config))
    reference = hub.register_framework(path)
    return reference, Hub(hub.workspace, **load_adapters(path))


@pytest.fixture
def experiment(tmp_path):
    info = initialize(tmp_path / "campaign")
    hub = Hub(info["workspace"])
    spec = load_config(info["experiment"])
    baseline, flat = framework(hub, "flat")
    treatment, nested = framework(hub, "nested", style="nested")
    spec["baseline"]["framework"] = baseline
    spec["treatment"] = {"framework": treatment}
    spec["allowed_diffs"] = ["framework"]
    return hub, spec, flat, nested


def test_authoring_aliases_do_not_turn_same_adapter_into_framework_treatment(experiment):
    hub, spec, _, _ = experiment
    alias, _ = framework(hub, "python-alias", executable="python3")
    original = spec["baseline"]["framework"]
    assert alias != original
    assert hub.store.get(alias)["payload"]["adapters"] == hub.store.get(original)["payload"]["adapters"]
    spec["treatment"] = {"framework": alias}
    with pytest.raises(HubError, match="NO_FRAMEWORK_TREATMENT"):
        hub.plan(spec)
    assert not hub.store.list("lock")


def test_comparison_rechecks_framework_descriptors_from_retained_runs(experiment):
    hub, spec, flat, _ = experiment
    locks = hub.freeze(spec)["locks"]
    baseline = flat.run(locks["baseline"])
    # An imported lock can be hash-valid while naming a different framework than
    # its actual command. The honest worker here executes the same flat bridge.
    treatment_lock = deepcopy(hub.store.get(locks["treatment"])["payload"])
    treatment_lock["adapters"] = hub.store.get(locks["baseline"])["payload"]["adapters"]
    imported_lock = hub.store.put("lock", treatment_lock)
    requests_before = len(hub.store.list("run_request"))
    with pytest.raises(HubError, match="ADAPTER_DRIFT"):
        flat.run(imported_lock)
    assert len(hub.store.list("run_request")) == requests_before
    prior_controller = PriorPopulationValidationHub(hub.workspace, trainer=flat.trainer, evaluator=flat.evaluator)
    treatment = prior_controller.run(imported_lock)
    retained = hub.store.get(treatment["run"])
    with pytest.raises(HubError, match="ADAPTER_DRIFT"):
        _validate_run(hub, treatment["run"])
    with pytest.raises(HubError, match="NO_FRAMEWORK_TREATMENT"):
        hub.compare(baseline["evaluation"], treatment["evaluation"])
    assert hub.store.get(treatment["run"]) == retained
    assert not hub.store.list("comparison")


def test_imported_lock_cannot_relabel_native_parameters_as_an_unchanged_recipe(experiment):
    hub, spec, flat, nested = experiment
    locks = hub.freeze(spec)["locks"]
    baseline = flat.run(locks["baseline"])
    treatment_lock = deepcopy(hub.store.get(locks["treatment"])["payload"])
    treatment_lock["training_config"]["learning_rate"] *= 2
    imported_lock = hub.store.put("lock", treatment_lock)
    with pytest.raises(HubError, match="CONFIG_RECIPE_MISMATCH"):
        nested.run(imported_lock)
    assert not hub.store.list("comparison")
    assert len(hub.store.list("run")) == 1
    # Hash-valid imported run/request metadata also cannot turn a forged locked
    # parameter into evidence for a different retained recipe.
    run = deepcopy(hub.store.get(baseline["run"])["payload"])
    request = deepcopy(hub.store.get(run["request"])["payload"])
    request.update(lock=imported_lock, inputs=[imported_lock],
                   run_identity=digest({"lock": imported_lock, **request["start"]}))
    request_id = hub.store.put("run_request", request)
    run.update(lock=imported_lock, request=request_id,
               inputs=[request_id, imported_lock, run["checkpoint"], run["evaluation"]])
    imported_run = hub.store.put("run", run)
    with pytest.raises(HubError, match="CONFIG_RECIPE_MISMATCH"):
        _validate_run(hub, imported_run)


def test_declared_recipe_change_retains_both_actual_readbacks(experiment):
    hub, spec, flat, _ = experiment
    recipe = {**SCHEMAS["recipe"], "name": "revised-rate@1", "parameters": {"learning_rate": 0.0002}}
    spec["treatment"] = {"train_recipe": hub.register("recipe", recipe)}
    spec["allowed_diffs"] = ["train_recipe"]
    locks = hub.freeze(spec)["locks"]
    runs = [flat.run(locks[arm]) for arm in ("baseline", "treatment")]
    comparison = hub.comparison_payload(*(run["evaluation"] for run in runs))
    assert comparison["effective_training_parameters_equal"] is False
    assert comparison["effective_training_configuration"]["baseline"]["learning_rate"] == 0.0001
    assert comparison["effective_training_configuration"]["treatment"]["learning_rate"] == 0.0002


def test_shared_data_cannot_stand_in_for_winning_framework_arm(experiment):
    hub, spec, flat, nested = experiment
    locks = hub.freeze(spec)["locks"]
    runs = [adapter.run(locks[arm]) for arm, adapter in (("baseline", flat), ("treatment", nested))]
    comparison = hub.compare(*(run["evaluation"] for run in runs))["comparison"]
    compared = hub.store.get(comparison)["payload"]
    assert compared["effective_training_parameters_equal"] is True
    assert compared["effective_training_configuration"]["baseline"] == compared["effective_training_configuration"]["treatment"]
    candidate = spec["baseline"]["data_build"]
    assert len(set(hub.store.get(comparison)["payload"]["data_builds"])) == 1
    with pytest.raises(HubError, match="AMBIGUOUS_DECISION_TARGET"):
        hub.recommend(SCOPE, candidate, [comparison], "Choose the faster framework")
    assert hub.store.recommendation(SCOPE) is None
    assert not hub.store.list("decision")
    valid = hub.recommend(SCOPE, runs[1]["checkpoint"], [comparison], "Choose the nested framework")
    assert hub.store.get(valid)["payload"]["candidate_arm"]["arm"] == "treatment"


def test_export_verifies_imported_decision_against_recomputed_controls(experiment):
    hub, spec, flat, nested = experiment
    locks = hub.freeze(spec)["locks"]
    runs = [adapter.run(locks[arm]) for arm, adapter in (("baseline", flat), ("treatment", nested))]
    comparison = hub.compare(*(run["evaluation"] for run in runs))["comparison"]
    good = hub.recommend(SCOPE, runs[1]["checkpoint"], [comparison], "Choose the nested framework")
    payload = deepcopy(hub.store.get(good)["payload"])
    payload["candidate"] = payload["target"] = spec["baseline"]["data_build"]
    payload["inputs"] = [payload["candidate"], comparison]
    imported = hub.store.put("decision", payload)
    with pytest.raises(HubError, match="AMBIGUOUS_DECISION_TARGET"):
        _verify_evidence(hub, [{"id": imported, **payload}], SCOPE)
    assert hub.store.recommendation(SCOPE)["decision_id"] == good


@pytest.mark.parametrize("action", ["retain", "defer"])
@pytest.mark.parametrize("target_kind", ["checkpoint", "lock"])
def test_data_candidate_can_retain_prior_typed_arm_through_git_and_human_cli(tmp_path, capsys, action, target_kind):
    info = initialize(tmp_path / "campaign")
    hub = Hub(info["workspace"])
    spec = load_config(info["experiment"])
    locks = hub.freeze(spec)["locks"]
    runs = [hub.run(locks[arm]) for arm in ("baseline", "treatment")]
    comparison = hub.compare(*(run["evaluation"] for run in runs))["comparison"]
    selected = runs[0]["checkpoint"] if target_kind == "checkpoint" else locks["baseline"]
    original = hub.recommend(SCOPE, selected, [comparison], "Accept baseline arm")
    original_arm = hub.store.get(original)["payload"]["selected_arm"]
    export_decision(hub, SCOPE)
    candidate = spec["treatment"]["data_build"]
    newest = hub.recommend(SCOPE, candidate, [comparison], "Review data before replacing the accepted arm", expected=original, action=action)
    stored = hub.store.get(newest)["payload"]
    assert stored["schema_version"] == 2 and stored["candidate_arm"] is None
    assert stored["target"] == selected and stored["candidate"] == candidate
    assert stored["selected_arm"] == original_arm
    export_decision(hub, SCOPE, expected=original)
    independent = Hub(hub.workspace, tmp_path / "independent-state")
    current = recommendation(independent, SCOPE)["current"]
    assert current["selected_arm"] == original_arm and current["target"] == selected
    assert main(["recommendation", SCOPE, "--workspace", str(hub.workspace)]) == 0
    output = capsys.readouterr().out
    prefix = "ckpt" if target_kind == "checkpoint" else "lock"
    assert f"{SCOPE}: {prefix}:{selected[7:19]}" in output
    # Existing all-build histories keep their original public shape.
    data_scope = "simulation/prelude/reference/data"
    first_build = hub.recommend(data_scope, spec["baseline"]["data_build"], [comparison], "Accept data build")
    retained_build = hub.recommend(data_scope, candidate, [comparison], "Keep the earlier data build", expected=first_build, action=action)
    legacy = hub.store.get(retained_build)["payload"]
    assert not {"schema_version", "candidate_arm", "selected_arm"} & set(legacy)
