"""Independent review regressions for controller trust boundaries and recovery."""
from copy import deepcopy

import pytest

from prelude_hub.config import load_config
from prelude_hub.errors import HubError
from prelude_hub.evaluation import ShimEvaluationAdapter
from prelude_hub.registration import SCHEMAS
from prelude_hub.service import Hub, initialize
from prelude_hub.training import ShimTrainer


@pytest.fixture
def campaign(tmp_path):
    info = initialize(tmp_path / "campaign")
    return Hub(info["workspace"]), info, load_config(info["experiment"])


class IncompleteEvidenceEvaluator(ShimEvaluationAdapter):
    def descriptor(self):
        return {**super().descriptor(), "implementation": "incomplete-evidence-test@1"}

    def run(self, *args, **kwargs):
        return {}


class FalseCompletionTrainer(ShimTrainer):
    def descriptor(self):
        return {**super().descriptor(), "implementation": "incorrect-commitment-test@1"}

    def run(self, lock, prepared, directory, **options):
        options["fault"] = "uncommitted"
        result = super().run(lock, prepared, directory, **options)
        result["consumption"]["committed_steps"] = lock["steps"]
        return result


def test_injected_evaluator_cannot_turn_missing_evidence_into_success(campaign):
    original, _, spec = campaign
    hub = Hub(original.workspace, evaluator=IncompleteEvidenceEvaluator())
    lock = hub.freeze(spec)["locks"]["baseline"]
    with pytest.raises(HubError):
        hub.run(lock)
    assert hub.status()["runs"][0]["state"] == "failed"
    assert hub.store.list("evaluation") == []


def test_injected_trainer_cannot_relabel_partial_commitment_as_complete(campaign):
    original, _, spec = campaign
    hub = Hub(original.workspace, trainer=FalseCompletionTrainer())
    lock = hub.freeze(spec)["locks"]["baseline"]
    with pytest.raises(HubError):
        hub.run(lock)
    assert hub.status()["runs"][0]["state"] == "failed"
    assert hub.store.list("evaluation") == []


def test_resuming_incomplete_arm_finishes_exact_total_and_remains_comparable(campaign):
    hub, _, spec = campaign
    frozen = hub.freeze(spec)
    first = hub.run(frozen["locks"]["baseline"], fault="uncommitted")
    assert first["state"] == "incomplete"
    partial = hub.store.get(first["checkpoint"])["payload"]
    assert partial["total_consumption"]["committed_steps"] == 3
    resumed = hub.run(frozen["locks"]["baseline"], parent=first["checkpoint"], continuation="resume")
    receipt = hub.store.get(resumed["run"])["payload"]
    assert receipt["training"]["consumption"]["committed_steps"] == 1
    checkpoint = hub.store.get(resumed["checkpoint"])["payload"]
    assert checkpoint["total_consumption"]["committed_steps"] == 4
    assert checkpoint["checkpoint"]["full_state"]["sampler"]["position"] == 4
    other = hub.run(frozen["locks"]["treatment"])
    compared = hub.compare(resumed["evaluation"], other["evaluation"])
    assert compared["eligible"]
    assert compared["starting_state"] == {"parent": None, "continuation": "fresh", "granularity": "row"}
    assert [budget["optimizer_steps"] for budget in compared["realized_training_budgets"]] == [4, 4]
    with pytest.raises(HubError, match="resume_complete"):
        hub.run(frozen["locks"]["baseline"], parent=resumed["checkpoint"], continuation="resume")


def test_registered_release_scope_rechecks_derived_evidence_before_promotion(campaign):
    hub, _, spec = campaign
    model = deepcopy(SCHEMAS["model"])
    model["home"] = "prelude/second"
    spec["baseline"]["base_model"] = hub.register("model", model)
    frozen = hub.freeze(spec)
    runs = [hub.run(frozen["locks"][name]) for name in ("baseline", "treatment")]
    comparison = hub.compare(*(run["evaluation"] for run in runs))
    target = frozen["plan"]["arms"]["treatment"]["data_build"]
    with pytest.raises(HubError, match="EVIDENCE_OUT_OF_SCOPE"):
        hub.recommend("simulation/prelude/reference/sft", target, [comparison["comparison"]], "Wrong release")
    forged = deepcopy(hub.store.get(comparison["comparison"])["payload"])
    forged["metrics"]["nlp"]["right_mean"] = 12345
    tampered = hub.store.put("comparison", forged)
    with pytest.raises(HubError, match="INELIGIBLE_EVIDENCE"):
        hub.recommend("simulation/prelude/second/sft", target, [tampered], "Changed aggregate")
    decision = hub.recommend("simulation/prelude/second/sft", target, [comparison["comparison"]], "Complete reference evidence")
    assert hub.store.recommendation("simulation/prelude/second/sft")["decision_id"] == decision


def test_registered_model_cannot_relabel_reference_preparation_as_another_tokenizer(campaign):
    hub, _, spec = campaign
    model = deepcopy(SCHEMAS["model"])
    model["tokenizer"] = "different-tokenizer@1"
    model["template"] = "different-template@1"
    suite = deepcopy(SCHEMAS["suite"])
    suite["overrides"] = {"tokenizer": model["tokenizer"], "template": model["template"]}
    spec["baseline"]["base_model"] = hub.register("model", model)
    spec["baseline"]["eval_suite"] = hub.register("suite", suite)
    with pytest.raises(HubError):
        hub.freeze(spec)
    assert hub.store.list("lock") == []


class MissingAttemptTrainer(ShimTrainer):
    def run(self, *args, **kwargs):
        return None


@pytest.mark.parametrize("change", [None, {"site_id": "ignored-site"}, {"input_ids": ["wrong-input"]}, {"exit_code": False}, {"exit_code": 1}, {"missing_outputs": ["result.json"]}, {"simulation": False}])
def test_injected_adapter_must_report_successful_bound_execution(campaign, change):
    original, _, spec = campaign
    class WrongExecutionTrainer(ShimTrainer):
        def run(self, *args, **kwargs):
            result = super().run(*args, **kwargs)
            if change is None:
                result["execution"] = None
            else:
                result["execution"].update(change)
            return result
    hub = Hub(original.workspace, trainer=WrongExecutionTrainer())
    lock = hub.freeze(spec)["locks"]["baseline"]
    with pytest.raises(HubError, match="ADAPTER_EXECUTION"):
        hub.run(lock)
    assert hub.status()["runs"][0]["state"] == "failed"


def test_missing_adapter_attempt_is_a_retained_failure(campaign):
    original, _, spec = campaign
    hub = Hub(original.workspace, trainer=MissingAttemptTrainer())
    lock = hub.freeze(spec)["locks"]["baseline"]
    with pytest.raises(HubError, match="ADAPTER_TRAINING_EVIDENCE"):
        hub.run(lock)
    assert hub.status()["runs"][0]["state"] == "failed"


def test_valid_but_stale_evaluation_cannot_be_returned_for_another_checkpoint(campaign):
    from prelude_hub.identity import digest
    original, _, spec = campaign
    class StaleEvaluator(ShimEvaluationAdapter):
        def run(self, *args, **kwargs):
            result = super().run(*args, **kwargs)
            result["checkpoint_id"] = "stale-checkpoint"
            for layer in ("submitted", "resolved", "effective"):
                result[layer]["checkpoint_id"] = "stale-checkpoint"
            from prelude_hub.producer_evidence import reference_capture
            result["metric_evidence"] = reference_capture(result)
            result.pop("bundle_id")
            result["bundle_id"] = digest(result)
            return result
    hub = Hub(original.workspace, evaluator=StaleEvaluator())
    lock = hub.freeze(spec)["locks"]["baseline"]
    with pytest.raises(HubError, match="ADAPTER_EVALUATION_BINDING"):
        hub.run(lock)
    assert hub.store.list("evaluation") == []
    assert hub.store.get(hub.status()["runs"][0]["checkpoint"])["payload"]["complete"]


def test_adapter_cannot_mutate_the_controllers_frozen_expectations(campaign):
    original, _, spec = campaign
    class MutatingTrainer(ShimTrainer):
        def run(self, lock, prepared, directory, **options):
            lock["steps"] = 1
            return super().run(lock, prepared, directory, **options)
    hub = Hub(original.workspace, trainer=MutatingTrainer())
    lock = hub.freeze(spec)["locks"]["baseline"]
    with pytest.raises(HubError, match="effective_config_mismatch"):
        hub.run(lock)
    assert hub.store.get(lock)["payload"]["steps"] == 4
    assert hub.store.list("checkpoint") == []


def test_adapter_cannot_mutate_the_requested_site_and_validate_its_own_change(campaign):
    from prelude_hub.execution import Site
    original, _, spec = campaign
    class MutatingSiteTrainer(ShimTrainer):
        def run(self, lock, prepared, directory, **options):
            options["site"].environment["UNREQUESTED_SETTING"] = "changed"
            return super().run(lock, prepared, directory, **options)
    hub = Hub(original.workspace, trainer=MutatingSiteTrainer())
    lock = hub.freeze(spec)["locks"]["baseline"]
    site = Site("test-site", hub.store.root / "work", hub.store.root)
    with pytest.raises(HubError, match="ADAPTER_EXECUTION"):
        hub.run(lock, site=site)
    assert site.environment == {}
