"""User-facing guardrails for imported inputs, composition and recommendations."""
import json
from pathlib import Path

import pytest

from prelude_hub.adapters import describe_adapters
from prelude_hub.config import load_config
from prelude_hub.errors import HubError
from prelude_hub.service import Hub, initialize
from prelude_hub.training import CommandTrainer
from test_admission import valid_review
from test_framework_controls import framework
from test_lock_populations import PriorPopulationValidationHub


@pytest.fixture
def campaign(tmp_path):
    info = initialize(tmp_path / "campaign")
    return Hub(info["workspace"]), info, load_config(info["experiment"])


def other_source(hub, suite, *, preparation=None):
    path = hub.workspace / "second-source.jsonl"
    path.write_text(json.dumps({"id": "independent-row", "messages": [
        {"role": "user", "content": "A separate invented question."},
        {"role": "assistant", "content": "A separate invented answer."}]}) + "\n")
    built = hub.build(path, "openai")
    selected = hub.select(built["canonical"], "judge-a", 1, suite=suite, preparation=preparation)
    return built, selected


@pytest.mark.parametrize("field", ["source", "canonical"])
def test_malformed_review_reference_has_a_field_error_and_publishes_no_review(campaign, field):
    hub, info, _ = campaign
    review = valid_review()
    review.update(source=info["source"], canonical=info["canonical"])
    review[field] = None
    with pytest.raises(HubError, match="ADMISSION_VALUE") as error:
        hub.register("dataset-review", review)
    assert error.value.location == "dataset_review." + field
    assert not hub.store.list("dataset_review")


@pytest.mark.parametrize("threshold", [True, "2"])
def test_selection_threshold_is_numeric_without_coercing_booleans_or_strings(campaign, threshold):
    hub, info, _ = campaign
    original = {item["id"] for item in hub.store.list("selection")}
    with pytest.raises(HubError, match="selection.policy"):
        hub.select(info["canonical"], "judge-a", threshold)
    assert {item["id"] for item in hub.store.list("selection")} == original


@pytest.mark.parametrize("members", [None, [], [{"selection": "unused", "weight": 1}],
    [{"selection": "unused", "weight": 1, "extra": True}, {"selection": "other", "weight": 1}],
    *[[{"selection": "unused", "weight": value}, {"selection": "other", "weight": 1}]
      for value in (0, True, 101, 1.5)]])
def test_invalid_mix_members_fail_before_resolving_inputs(campaign, members):
    hub, _, _ = campaign
    before = {item["id"] for item in hub.store.list()}
    with pytest.raises(HubError, match="MIX_MEMBERS"):
        hub.mix(members)
    assert {item["id"] for item in hub.store.list()} == before


def test_mix_rejects_duplicate_aliases_and_overlapping_selected_rows(campaign):
    hub, _, spec = campaign
    left, right = spec["baseline"]["data_build"], spec["treatment"]["data_build"]
    with pytest.raises(HubError, match="MIX_MEMBERS"):
        hub.mix([{"selection": left, "weight": 1}, {"selection": "build:" + left[7:20], "weight": 2}])
    records = [{row["record_id"] for row in hub.store.get(ref)["payload"]["records"]} for ref in (left, right)]
    assert records[0] & records[1]
    with pytest.raises(HubError, match="MIX_OVERLAP"):
        hub.mix([{"selection": left, "weight": 1}, {"selection": right, "weight": 1}])


def test_mix_of_empty_selections_cannot_publish_a_trainable_population(campaign):
    hub, info, spec = campaign
    built, _ = other_source(hub, spec["baseline"]["eval_suite"])
    selections = [hub.select(canonical, "judge-a", 100) for canonical in (info["canonical"], built["canonical"])]
    assert all(not hub.store.get(ref)["payload"]["records"] for ref in selections)
    before = len(hub.store.list("selection"))
    with pytest.raises(HubError, match="MIX_OVERLAP"):
        hub.mix([{"selection": ref, "weight": 1} for ref in selections])
    assert len(hub.store.list("selection")) == before


def test_disjoint_mix_still_requires_a_shared_supervision_policy(campaign):
    hub, _, spec = campaign
    _, different = other_source(hub, spec["baseline"]["eval_suite"], preparation={"supervision": "final_assistant"})
    with pytest.raises(HubError, match="MIX_PREPARATION"):
        hub.mix([{"selection": spec["baseline"]["data_build"], "weight": 1}, {"selection": different, "weight": 1}])


def test_imported_rejected_member_cannot_become_eligible_through_a_mix(campaign):
    hub, _, spec = campaign
    built, other = other_source(hub, spec["baseline"]["eval_suite"])
    review = valid_review()
    review.update(source=built["source"], canonical=built["canonical"])
    review["components"][0]["licenses"][0]["id"] = "LicenseRef-Disallowed"
    reviewed = hub.register("dataset-review", review)
    assert not hub.store.get(reviewed)["payload"]["assessment"]["eligible_experiment"]
    selection = hub.store.get(other)["payload"]
    selection.update(dataset_review=reviewed, inputs=[*selection["inputs"], reviewed],
                     admission={"eligible_experiment": True, "final_candidate": True})
    imported = hub.store.put("selection", selection)
    before = len(hub.store.list("selection"))
    with pytest.raises(HubError, match="DATASET_NOT_ADMITTED"):
        hub.mix([{"selection": spec["baseline"]["data_build"], "weight": 1}, {"selection": imported, "weight": 1}])
    assert len(hub.store.list("selection")) == before
    assert hub.store.get(imported)["payload"]["admission"]["final_candidate"] is True


@pytest.mark.parametrize("field", ["tokenizer", "template"])
def test_registering_a_model_does_not_relabel_existing_prepared_tokens(campaign, field):
    hub, info, spec = campaign
    authored = load_config(Path(info["experiment"]).parents[1] / "model.yaml")
    authored[field] += "-different"
    spec["baseline"]["base_model"] = hub.register("model", authored)
    with pytest.raises(HubError, match="PREPARATION_BINDING"):
        hub.freeze(spec)
    assert not hub.store.list("lock")


def test_weight_merge_state_is_not_an_optimizer_resume(campaign):
    hub, _, spec = campaign
    locks = hub.freeze(spec)["locks"]
    runs = [hub.run(locks[arm]) for arm in ("baseline", "treatment")]
    merged = hub.merge([run["checkpoint"] for run in runs])
    before = len(hub.store.list("run_request"))
    with pytest.raises(HubError, match="resume_state_missing") as error:
        hub.run(locks["baseline"], parent=merged["checkpoint"], continuation="resume")
    assert "fork" in error.value.hint
    assert len(hub.store.list("run_request")) == before


def test_two_honest_but_different_adapters_are_not_an_undeclared_data_ablation(campaign):
    hub, _, spec = campaign
    locks = hub.freeze(spec)["locks"]
    first = hub.run(locks["baseline"])
    trainer = CommandTrainer(hub.trainer.argv, simulation=True, adapter_id="another-training-engine@1")
    other = Hub(hub.workspace, trainer=trainer)
    retained = hub.store.get(locks["treatment"])["payload"]
    retained["adapters"] = describe_adapters(other.trainer, other.evaluator)
    changed = hub.store.put("lock", retained)
    second = other.run(changed)
    with pytest.raises(HubError, match="INCOMPARABLE_ARMS"):
        hub.compare(first["evaluation"], second["evaluation"])
    assert not hub.store.list("comparison")


def test_comparison_rejects_an_imported_command_that_disagrees_with_its_registered_framework(campaign):
    hub, _, spec = campaign
    baseline, flat = framework(hub, "baseline", style="flat")
    treatment, _ = framework(hub, "treatment", style="nested")
    spec["baseline"]["framework"] = baseline
    spec["treatment"] = {"framework": treatment}
    spec["allowed_diffs"] = ["framework"]
    locks = hub.freeze(spec)["locks"]
    first = flat.run(locks["baseline"])
    trainer = CommandTrainer(flat.trainer.argv, simulation=True, adapter_id="unregistered-third-engine@1")
    prior = PriorPopulationValidationHub(hub.workspace, trainer=trainer, evaluator=flat.evaluator)
    retained = hub.store.get(locks["treatment"])["payload"]
    retained["adapters"] = describe_adapters(prior.trainer, prior.evaluator)
    second = prior.run(hub.store.put("lock", retained))
    with pytest.raises(HubError, match="ADAPTER_DRIFT"):
        hub.compare(first["evaluation"], second["evaluation"])
    assert not hub.store.list("comparison")


def test_recommendation_targets_a_candidate_rather_than_its_review_or_source(campaign):
    hub, info, _ = campaign
    with pytest.raises(HubError, match="DECISION_TARGET"):
        hub.recommend("simulation/prelude/reference/sft", info["canonical"], [], "Choose this population")
    assert not hub.store.list("decision")
