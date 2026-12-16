"""Admission flows through authoring, selection and final-training plans."""
from copy import deepcopy
import json

import pytest

from prelude_hub.admission import REVIEW_SCHEMA
from prelude_hub.cli import main
from prelude_hub.config import load_config
from prelude_hub.errors import HubError
from prelude_hub.service import Hub, initialize


def complete_fixture_review(created):
    """Synthetic attestations test policy; no actual dataset rights are claimed."""
    report = deepcopy(REVIEW_SCHEMA)
    pin = {"uri": "urn:prelude:synthetic-policy-test", "sha256": "sha256:" + "a" * 64}
    report.update(source=created["source"], canonical=created["canonical"],
                  decomposition={"status": "complete", "evidence": pin},
                  human_signoff={"reviewer": "synthetic test actor", "evidence": pin})
    component = report["components"][0]
    component.update(licenses=[{"id": "CC0-1.0", "evidence": pin}], llama_derived=False)
    quality = component["reviews"][0]
    quality.update(sample_rows=3, sample=pin, evidence=pin, simulation=False,
                   disposition="accept", findings="Synthetic policy fixture; not a real admission review.")
    for check in quality["checks"].values():
        check.update(status="pass", reason="Synthetic contract check")
    return report


@pytest.fixture
def workspace(tmp_path):
    created = initialize(tmp_path / "campaign")
    return Hub(created["workspace"]), created, complete_fixture_review(created)


def test_allowed_data_review_binds_both_arms_and_final_intent(workspace, tmp_path, capsys):
    hub, created, report = workspace
    path = tmp_path / "dataset-review.yaml"
    path.write_text(json.dumps(report))
    assert main(["register", "dataset-review", str(path), "--workspace", str(hub.workspace), "--json"]) == 0
    registered = json.loads(capsys.readouterr().out)["result"]
    review = registered["dataset-review"]
    assert registered["admission"]["final_candidate"]
    spec = load_config(created["experiment"])
    for name, judge in (("baseline", "judge-a"), ("treatment", "judge-b")):
        assert main(["select", created["canonical"], "--judge", judge, "--review", "dataset-review:" + review[7:19],
                     "--suite", spec["baseline"]["eval_suite"],
                     "--workspace", str(hub.workspace), "--json"]) == 0
        spec[name]["data_build"] = json.loads(capsys.readouterr().out)["result"]["build"]
    spec["purpose"] = "final_training"
    frozen = hub.freeze(spec)
    runs = [hub.run(frozen["locks"][name]) for name in ("baseline", "treatment")]
    compared = hub.compare(*(run["evaluation"] for run in runs))
    assert compared["purpose"] == "final_training" and compared["simulation"]
    assert all(item["final_candidate"] for item in compared["data_admission"])
    assert review in hub.store.verify(compared["comparison"])
    final_spec = tmp_path / "reviewed-experiment.yaml"
    final_spec.write_text(json.dumps(spec))
    assert main(["plan", str(final_spec), "--workspace", str(hub.workspace)]) == 0
    plan_output = capsys.readouterr().out
    assert "Admission policies: baseline=dataset-admission@1 (sha256:" in plan_output
    assert "treatment=dataset-admission@1 (sha256:" in plan_output
    assert main(["register", "dataset-review", str(path), "--workspace", str(hub.workspace)]) == 0
    human_review = capsys.readouterr().out
    assert "final-training candidate: True" in human_review
    copied_pin = next(line.removeprefix("Full ID: ") for line in human_review.splitlines() if line.startswith("Full ID: "))
    assert copied_pin == review
    # Discovery uses the public spelling printed by register and --review.
    assert main(["inspect", "--kind", "dataset-review", "--workspace", str(hub.workspace), "--json"]) == 0
    discovered = json.loads(capsys.readouterr().out)["result"]
    assert discovered["artifacts"] == [{"id": copied_pin, "kind": "dataset_review"}]
    assert main(["inspect", "dataset-review:" + copied_pin[7:19], "--workspace", str(hub.workspace), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["result"]["id"] == copied_pin
    assert main(["inspect", "--schema", "dataset-review", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["result"]["human_signoff"] is None


def test_llama_override_is_preserved_for_ablation_but_never_final(workspace):
    hub, created, report = workspace
    component = report["components"][0]
    component["licenses"][0]["id"] = "LicenseRef-Llama-3.3"
    component["llama_derived"] = True
    blocked = hub.register("dataset-review", report)
    with pytest.raises(HubError, match="DATASET_NOT_ADMITTED"):
        hub.select(created["canonical"], "judge-a", review=blocked)
    report["experiment_override"] = {"owner": "synthetic experiment lead", "reason": "Compare excluded data in a diagnostic ablation",
                                     "evidence": report["human_signoff"]["evidence"]}
    override = hub.register("dataset-review", report)
    spec = load_config(created["experiment"])
    for name, judge in (("baseline", "judge-a"), ("treatment", "judge-b")):
        spec[name]["data_build"] = hub.select(created["canonical"], judge, review=override, suite=spec["baseline"]["eval_suite"])
    plan = hub.plan(spec)
    assert all(item["eligible_experiment"] and not item["final_candidate"] for item in plan["data_admission"].values())
    assert override in hub.store.verify(hub.freeze(spec)["locks"]["baseline"])
    with pytest.raises(HubError, match="FINAL_DATA_INELIGIBLE"):
        hub.freeze({**spec, "purpose": "final_training"})


def test_review_cannot_switch_sources_or_populations_or_forge_verdict(workspace, tmp_path):
    hub, created, report = workspace
    other = hub.build(hub.workspace / "fixtures/conversations.jsonl", "openai", max_rows=2)
    unrelated = hub.store.put("source", {"provenance": "different"})
    with pytest.raises(HubError, match="ADMISSION_SOURCE"):
        hub.register("dataset-review", {**report, "source": unrelated})
    review = hub.register("dataset-review", report)
    with pytest.raises(HubError, match="ADMISSION_BINDING"):
        hub.select(other["canonical"], "judge-a", review=review)
    payload = hub.store.get(review)["payload"]
    payload["assessment"]["final_candidate"] = False
    forged = hub.store.put("dataset_review", payload)
    with pytest.raises(HubError, match="ADMISSION_BINDING"):
        hub.select(created["canonical"], "judge-a", review=forged)


def test_imported_review_cannot_relabel_its_source_consistently(workspace):
    from prelude_hub.admission import assess_admission
    hub, created, report = workspace
    other = hub.store.put("source", {"provenance": "unrelated"})
    report["source"] = other
    artifact = hub.store.put("dataset_review", {"inputs": [other, created["canonical"]],
        "authored_config": report, "assessment": assess_admission(report)})
    with pytest.raises(HubError, match="ADMISSION_BINDING"):
        hub.select(created["canonical"], "judge-a", review=artifact)
    report["source"] = created["source"]
    missing = hub.store.put("dataset_review", {"authored_config": report, "assessment": assess_admission(report)})
    with pytest.raises(HubError, match="ADMISSION_BINDING"):
        hub.select(created["canonical"], "judge-a", review=missing)
