"""Final-data eligibility follows every training ancestor, including forks."""
from copy import deepcopy

import pytest

from prelude_hub.admission import DEFAULT_POLICY
from prelude_hub.config import load_config
from prelude_hub.errors import HubError
from prelude_hub.lineage import merge
from prelude_hub.review import prepare_review, verify_review
from prelude_hub.service import Hub, initialize
from test_admission_workflow import complete_fixture_review


@pytest.fixture
def campaign(tmp_path):
    created = initialize(tmp_path / "author")
    hub = Hub(created["workspace"])
    spec = load_config(created["experiment"])
    unreviewed = hub.freeze(spec)
    review = hub.register("dataset-review", complete_fixture_review(created))
    for arm, judge in (("baseline", "judge-a"), ("treatment", "judge-b")):
        spec[arm]["data_build"] = hub.select(created["canonical"], judge, review=review, suite=spec["baseline"]["eval_suite"])
    return hub, spec, unreviewed


def test_final_run_blocks_tainted_parent_before_request_and_ablation_reports_inheritance(campaign, tmp_path):
    hub, spec, unreviewed = campaign
    tainted = hub.run(unreviewed["locks"]["baseline"])["checkpoint"]
    final = hub.freeze({**spec, "purpose": "final_training"})
    requests = len(hub.store.list("run_request"))
    with pytest.raises(HubError, match="FINAL_ANCESTRY_INELIGIBLE"):
        hub.run(final["locks"]["baseline"], parent=tainted, continuation="fork")
    assert len(hub.store.list("run_request")) == requests
    allowed = hub.freeze(spec)
    runs = [hub.run(allowed["locks"][arm], parent=tainted, continuation="fork") for arm in ("baseline", "treatment")]
    comparison = hub.compare(*(run["evaluation"] for run in runs))
    assert all(item["final_candidate"] for item in comparison["data_admission"])
    assert comparison["final_data_candidate"] == [False, False]
    assert all(len(entries) == 2 for entries in comparison["ancestry_data_admission"])
    packet = tmp_path / "private"
    result = prepare_review(hub, comparison["comparison"], packet)
    assert result["report"]["final_data_candidate"] == [False, False]
    assert verify_review(packet)["verified"]


def test_clean_fork_and_shared_merge_ancestry_are_eligible_without_double_counting(campaign):
    hub, spec, _ = campaign
    frozen = hub.freeze({**spec, "purpose": "final_training"})
    parent = hub.run(frozen["locks"]["baseline"])["checkpoint"]
    runs = [hub.run(frozen["locks"][arm], parent=parent, continuation="fork") for arm in ("baseline", "treatment")]
    comparison = hub.compare(*(run["evaluation"] for run in runs))
    assert comparison["final_data_candidate"] == [True, True]
    union = merge(hub.store, [run["checkpoint"] for run in runs])
    ancestry = hub._checkpoint_admission(union)
    assert len(ancestry) == 3 and len({entry["checkpoint"] for entry in ancestry}) == 3
    assert all(entry["assessment"]["final_candidate"] for entry in ancestry)


def test_compact_review_identifies_custom_ancestor_policy_and_current_default(campaign, tmp_path):
    hub, spec, _ = campaign
    build = hub.store.get(spec["baseline"]["data_build"])["payload"]
    report = hub.store.get(build["dataset_review"])["payload"]["authored_config"]
    report["policy"] = {**deepcopy(DEFAULT_POLICY), "id": "research-policy@2"}
    custom = hub.register("dataset-review", report)
    prior_spec = deepcopy(spec)
    for arm, judge in (("baseline", "judge-a"), ("treatment", "judge-b")):
        prior_spec[arm]["data_build"] = hub.select(report["canonical"], judge, review=custom, suite=spec["baseline"]["eval_suite"])
    prior = hub.freeze(prior_spec)
    parent = hub.run(prior["locks"]["baseline"])["checkpoint"]
    frozen = hub.freeze({**spec, "purpose": "final_training"})
    runs = [hub.run(frozen["locks"][arm], parent=parent, continuation="fork") for arm in ("baseline", "treatment")]
    comparison = hub.compare(*(run["evaluation"] for run in runs))
    compact = prepare_review(hub, comparison["comparison"], tmp_path / "private")["report"]
    assert compact["final_data_candidate"] == [True, True]
    assert {item["id"] for item in compact["admission_policies"]} == {DEFAULT_POLICY["id"]}
    for entries in compact["ancestry_admission_policies"]:
        assert {item["id"] for item in entries} == {DEFAULT_POLICY["id"], "research-policy@2"}
        assert all(item["policy_digest"].startswith("sha256:") and item["final_candidate"] for item in entries)


def test_imported_final_checkpoint_cannot_hide_tainted_ancestor(campaign, monkeypatch):
    hub, spec, unreviewed = campaign
    parent = hub.run(unreviewed["locks"]["baseline"])["checkpoint"]
    final = hub.freeze({**spec, "purpose": "final_training"})
    with monkeypatch.context() as legacy:
        legacy.setattr(hub, "_continuation_admission", lambda *args: None)
        runs = [hub.run(final["locks"][arm], parent=parent, continuation="fork") for arm in ("baseline", "treatment")]
    with pytest.raises(HubError, match="FINAL_ANCESTRY_INELIGIBLE"):
        hub.compare(*(run["evaluation"] for run in runs))
    with pytest.raises(HubError, match="FINAL_ANCESTRY_INELIGIBLE"):
        hub._checkpoint_admission(runs[0]["checkpoint"])


def test_missing_or_cross_family_ancestry_is_rejected(campaign, monkeypatch):
    hub, _, unreviewed = campaign
    run = hub.run(unreviewed["locks"]["baseline"])
    original = hub.store.get(run["checkpoint"])["payload"]
    for changes, code in [({"model_signature": "wrong"}, "FORK_MODEL_MISMATCH"),
                           ({"parents": [run["checkpoint"]]}, "ADMISSION_ANCESTRY"),
                           ({"checkpoint": None}, "ADMISSION_ANCESTRY")]:
        forged = hub.store.put("checkpoint", {**original, **changes})
        with pytest.raises(HubError, match=code):
            hub._checkpoint_admission(forged)
    merged = merge(hub.store, [run["checkpoint"], hub.run(unreviewed["locks"]["treatment"])["checkpoint"]])
    value = hub.store.get(merged)["payload"]
    forged = hub.store.put("checkpoint", {**value, "model_signature": "another-family"})
    with pytest.raises(HubError, match="FORK_MODEL_MISMATCH"):
        hub._checkpoint_admission(forged)
    # Cycles cannot be encoded as ordinary content hashes; emulate a corrupt repository port.
    real_get = hub.store.get
    def cyclic(reference, **kwargs):
        result = deepcopy(real_get(reference, **kwargs))
        if reference == run["checkpoint"]:
            result["payload"]["parents"] = [reference]
        return result
    monkeypatch.setattr(hub.store, "get", cyclic)
    with pytest.raises(HubError, match="LINEAGE_CYCLE"):
        hub._checkpoint_admission(run["checkpoint"])
