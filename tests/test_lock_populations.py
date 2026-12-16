"""Imported locks must enforce the retained-input rules that planning enforces.

The deficient controller below reproduces the earlier recipe-only validation.
It still uses actual worker subprocesses and ordinary immutable publication; no
training/evaluation receipt is edited to construct the rejected evidence.
"""
from copy import deepcopy
from pathlib import Path

import pytest

from prelude_hub.config import load_config
from prelude_hub.errors import HubError
from prelude_hub.identity import digest
from prelude_hub.review import _closure, _validate_run, import_review, prepare_review, verify_review
from prelude_hub.service import Hub, initialize
from prelude_hub.settings import parameters
from test_admission import valid_review


class PriorPopulationValidationHub(Hub):
    """Only emulate the missing controller guard, preserving all worker checks."""

    def _validate_lock_configuration(self, lock):
        expected = parameters(self.store.get(lock["train_recipe"])["payload"].get("parameters"))
        assert lock["training_config"] == expected


def rejected_locks(tmp_path, case):
    info = initialize(tmp_path / "producer")
    hub = Hub(info["workspace"])
    spec = load_config(info["experiment"])
    if case == "wrong_leaf_suite":
        # Synthetic policy attestations exercise final-candidate plumbing; they
        # are not a real quality or legal approval for any external dataset.
        review = valid_review()
        review.update(source=info["source"], canonical=info["canonical"])
        reviewed = hub.register("dataset-review", review)
        spec["purpose"] = "final_training"
        for arm, judge in (("baseline", "judge-a"), ("treatment", "judge-b")):
            spec[arm]["data_build"] = hub.select(info["canonical"], judge, review=reviewed, suite=spec["baseline"]["eval_suite"])
    frozen = hub.freeze(spec)
    if case == "wrong_leaf_suite":
        suite = deepcopy(hub.store.get(spec["baseline"]["eval_suite"])["payload"])
        records = hub.store.get(spec["baseline"]["data_build"])["payload"]["records"]
        suite["protocol"]["items"][0]["prompt"] = records[0]["messages"][0]["content"]
        spec["baseline"]["eval_suite"] = hub.store.put("suite", suite)
        code = "DECONTAMINATION_SCOPE"
    elif case in {"same_source", "declared_sources"}:
        spec["population_control"] = case
        code = "PLAN_POPULATION_UNDECLARED"
    else:
        code = "LOCK_INPUTS"
    if code == "LOCK_INPUTS":
        assert hub.plan(spec)["arms"]  # Retained authoring is valid; its copied lock facts are changed below.
    else:
        with pytest.raises(HubError, match=code):
            hub.plan(spec)
    arms = {"baseline": deepcopy(spec["baseline"]), "treatment": {**spec["baseline"], **spec["treatment"]}}
    locks = {}
    for arm, reference in frozen["locks"].items():
        payload = deepcopy(hub.store.get(reference)["payload"])
        payload.update(**arms[arm], experiment_arms=arms, spec_digest=digest(spec),
                       population_control=spec.get("population_control", "same_canonical"),
                       eval_protocol=hub.store.get(arms[arm]["eval_suite"])["payload"]["protocol"])
        payload["inputs"] = sorted({values[key] for values in arms.values()
                                    for key in ("data_build", "base_model", "train_recipe", "eval_suite")})
        if case == "eval_mode":
            payload["eval_protocol"]["mode"] = "think"
        elif case == "eval_scorer":
            payload["eval_protocol"]["scorer"] += "-other"
        elif case in {"tokenizer", "template"}:
            payload[case] += "-other"
        elif case == "budget_report":
            payload["budget_report"]["selected_rows"] += 1
        locks[arm] = hub.store.put("lock", payload)
    return hub, locks, code


@pytest.mark.parametrize("case", ["same_source", "declared_sources", "wrong_leaf_suite",
                                 "eval_mode", "eval_scorer", "tokenizer", "template", "budget_report"])
def test_new_locks_and_previously_produced_packets_reject_the_same_retained_input_violation(tmp_path, case):
    hub, locks, code = rejected_locks(tmp_path, case)
    for reference in locks.values():
        with pytest.raises(HubError, match=code):
            hub.run(reference)
    assert not hub.store.list("run_request")
    assert not hub.store.list("run")
    assert not (hub.store.root / "work").exists()

    old = PriorPopulationValidationHub(hub.workspace)
    runs = {arm: old.run(reference) for arm, reference in locks.items()}
    assert all(run["state"] == "succeeded" for run in runs.values())
    compared = old.compare(runs["baseline"]["evaluation"], runs["treatment"]["evaluation"])
    assert compared["eligible"]
    if case == "wrong_leaf_suite":
        assert compared["final_data_candidate"] == [True, True]
    packet = tmp_path / "previously-accepted-packet"
    prepare_review(old, compared["comparison"], packet)
    original_runs = {run["run"]: hub.store.get(run["run"]) for run in runs.values()}
    for run_id in original_runs:
        with pytest.raises(HubError, match=code):
            _validate_run(hub, run_id)
    with pytest.raises(HubError, match=code):
        hub.compare(runs["baseline"]["evaluation"], runs["treatment"]["evaluation"])
    with pytest.raises(HubError, match=code):
        verify_review(packet)
    reader = Hub(tmp_path / "reader")
    with pytest.raises(HubError, match=code):
        import_review(reader, packet)
    assert reader.store.list() == []
    assert {run_id: hub.store.get(run_id) for run_id in original_runs} == original_runs


@pytest.mark.parametrize("change", ["arm", "changes", "seed", "missing_peer"])
def test_lock_fields_cannot_disagree_with_their_retained_experiment_arms(tmp_path, change):
    info = initialize(tmp_path / "producer")
    hub = Hub(info["workspace"])
    frozen = hub.freeze(load_config(info["experiment"]))
    payload = deepcopy(hub.store.get(frozen["locks"]["baseline"])["payload"])
    if change == "missing_peer":
        payload["inputs"].remove(payload["experiment_arms"]["treatment"]["data_build"])
    else:
        payload[change] = {"arm": "undeclared", "changes": ["seed"], "seed": payload["seed"] + 1}[change]
    changed = hub.store.put("lock", payload)
    with pytest.raises(HubError, match="LOCK_INPUTS"):
        hub.run(changed)
    assert not hub.store.list("run_request")


def test_one_lock_declares_peer_inputs_needed_to_recheck_controls_in_another_store(tmp_path):
    info = initialize(tmp_path / "producer")
    hub = Hub(info["workspace"])
    frozen = hub.freeze(load_config(info["experiment"]))
    reference = frozen["locks"]["baseline"]
    payload = hub.store.get(reference)["payload"]
    expected = {values[key] for values in payload["experiment_arms"].values()
                for key in ("data_build", "eval_suite")}
    assert expected <= set(payload["inputs"])
    reader = Hub(tmp_path / "single-lock-reader")
    for artifact in _closure(hub.store, [reference]):
        item = hub.store.get(artifact)
        assert reader.store.put(item["kind"], item["payload"],
                                {name: hub.store.read_file(artifact, name) for name in item["files"]}) == artifact
    assert len(reader.store.list("lock")) == 1
    reader._validate_lock_configuration(payload)
    assert reader.run(reference)["state"] == "succeeded"


def test_schema_one_packet_remains_readable_under_its_original_contract():
    corpus = Path(__file__).parent / "fixtures/compatibility/v1-7fc6822"
    assert verify_review(corpus / "packet")["verified"]


def test_individually_valid_population_controls_cannot_be_combined_as_one_comparison(tmp_path):
    info = initialize(tmp_path / "producer")
    hub = Hub(info["workspace"])
    spec = load_config(info["experiment"])
    # A seed study with identical data is individually valid under either rule.
    # An importer can therefore carry two honest runs with different declarations;
    # only the paired comparison can identify their incompatible shared control.
    spec["treatment"] = {"seed": spec["baseline"]["seed"] + 1}
    spec["allowed_diffs"] = ["seed"]
    locks = hub.freeze(spec)["locks"]
    treatment = deepcopy(hub.store.get(locks["treatment"])["payload"])
    treatment["population_control"] = "same_source"
    locks["treatment"] = hub.store.put("lock", treatment)
    for reference in locks.values():
        hub._validate_lock_configuration(hub.store.get(reference)["payload"])
    runs = [hub.run(locks[arm]) for arm in ("baseline", "treatment")]
    retained = {run["run"]: hub.store.get(run["run"]) for run in runs}
    for run in runs:
        _validate_run(hub, run["run"])
    with pytest.raises(HubError, match="INCOMPARABLE_ARMS"):
        hub.compare(*(run["evaluation"] for run in runs))
    assert not hub.store.list("comparison")
    assert {reference: hub.store.get(reference) for reference in retained} == retained
