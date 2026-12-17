"""Review native diagnostic runs without granting fixture scores scientific scope."""
import json
from pathlib import Path
import shutil

import pytest

from prelude_hub.config import load_config
from prelude_hub.errors import HubError
from prelude_hub.execution import Site
from prelude_hub.evaluation import _seal, compare_bundles, validate_bundle
from prelude_hub.identity import bytes_digest, canonical_json
from prelude_hub.materialization import materialize, reproduce_materialization
from prelude_hub.preparation_adapters import ReferenceGpuPreparer
from prelude_hub.review import _validate_run, prepare_review, validate_evaluation_evidence, verify_review
from prelude_hub.service import Hub, initialize
from prelude_hub.wp3 import Wp3PackerAdapter
from test_evaluation import bundle as fixture_bundle
from test_gpu_service import campaign as campaign
from test_materialization import fixture as data_recipe_fixture
from test_wp3 import producer


def test_bounded_native_retry_retains_the_original_stop_limit_and_start(campaign):
    hub, spec, calls, _ = campaign
    lock = hub.freeze(spec)["locks"]["baseline"]
    first = hub.run(lock, stop_after_steps=1)
    before = hub.store.get(first["run"])
    retried = hub.retry(first["run"])
    assert first["state"] == retried["state"] == "incomplete"
    assert first["run"] != retried["run"] and first["checkpoint"] != retried["checkpoint"]
    requests = [hub.store.get(hub.store.get(item["run"])["payload"]["request"])["payload"] for item in (first, retried)]
    assert requests[0]["operational"] == requests[1]["operational"] == {"stop_after_steps": 1}
    assert requests[0]["start"] == requests[1]["start"] == {"parent": None, "continuation": "fresh", "granularity": "row"}
    assert Site.from_dict(requests[0]["site_config"]) == Site.from_dict(requests[1]["site_config"])
    assert [call["result"]["consumption"]["committed_steps"] for call in calls["training"]] == [1, 1]
    assert not calls["evaluation"]
    assert hub.store.get(first["run"]) == before
    for item in (first, retried):
        _validate_run(hub, item["run"])


@pytest.mark.parametrize("operational", [None, {}, {"stop_after_steps": True}, {"stop_after_steps": 0},
    {"stop_after_steps": -1}, {"stop_after_steps": 1.5}, {"stop_after_steps": "1"},
    {"stop_after_steps": 1, "ignored": True}, {"stop_after_steps": 2}])
def test_review_rejects_malformed_or_unobserved_operational_stop_claims(campaign, operational):
    hub, spec, _, _ = campaign
    result = hub.run(hub.freeze(spec)["locks"]["baseline"], stop_after_steps=1)
    run = hub.store.get(result["run"])["payload"]
    request = hub.store.get(run["request"])["payload"]
    request["operational"] = operational
    run["request"] = hub.store.put("run_request", request)
    forged = hub.store.put("run", run)
    with pytest.raises(HubError, match="REVIEW_REQUEST"):
        _validate_run(hub, forged)


def test_cpu_run_cannot_acquire_a_native_operational_stop_claim(tmp_path):
    info = initialize(tmp_path / "cpu-campaign")
    hub = Hub(info["workspace"])
    spec = load_config(info["experiment"])
    result = hub.run(hub.freeze(spec)["locks"]["baseline"])
    run = hub.store.get(result["run"])["payload"]
    request = hub.store.get(run["request"])["payload"]
    request["operational"] = {"stop_after_steps": run["training"]["consumption"]["committed_steps"]}
    run["request"] = hub.store.put("run_request", request)
    with pytest.raises(HubError, match="REVIEW_REQUEST"):
        _validate_run(hub, hub.store.put("run", run))


def paired_runs(hub, spec):
    locks = hub.freeze(spec)["locks"]
    return [hub.run(locks[arm]) for arm in ("baseline", "treatment")]


def test_native_comparison_and_portable_review_verify_retained_generation_snapshots(campaign, tmp_path):
    hub, spec, _, _ = campaign
    runs = paired_runs(hub, spec)
    comparisons = hub.compare(*(run["evaluation"] for run in runs))
    evaluation_ids = [run["evaluation"] for run in runs]
    ordered, training_runs, _ = validate_evaluation_evidence(hub, evaluation_ids)
    assert set(evaluation_ids) <= set(ordered)
    assert set(training_runs) == {run["run"] for run in runs}
    for evaluation in evaluation_ids:
        item = hub.store.get(evaluation)
        assert {"generation.json", "trace-binding.json", "tokenizer/tokenizer.json"} <= set(item["files"])
        shutil.rmtree(item["payload"]["bundle"]["attempt_directory"])
    shutil.rmtree(hub.evaluator.tokenizer)
    packet = tmp_path / "independent-review"
    prepared = prepare_review(Hub(hub.workspace), comparisons["comparison"], packet)
    verified = verify_review(packet)
    assert verified["verified"] is True
    assert prepared["report"]["simulation"] is True
    assert all(not item["scientific_evidence"] for item in hub.store.get(comparisons["comparison"])["payload"]["qualification"])


@pytest.mark.parametrize("method", ["compare", "review"])
def test_corrupt_retained_tokenizer_snapshot_blocks_evidence_acceptance(campaign, method):
    hub, spec, _, _ = campaign
    runs = paired_runs(hub, spec)
    evaluation_ids = [run["evaluation"] for run in runs]
    snapshot = hub.store.path(evaluation_ids[0]) / "tokenizer" / "tokenizer.json"
    snapshot.write_bytes(snapshot.read_bytes() + b"changed after publication")
    with pytest.raises(HubError):
        if method == "compare":
            hub.compare(*evaluation_ids)
        else:
            validate_evaluation_evidence(hub, evaluation_ids)


def test_self_consistent_new_artifact_cannot_replace_the_frozen_tokenizer_snapshot(campaign):
    hub, spec, _, _ = campaign
    result = hub.run(hub.freeze(spec)["locks"]["baseline"])
    item = hub.store.get(result["evaluation"])
    files = {name: hub.store.read_file(result["evaluation"], name) for name in item["files"]}
    files["tokenizer/tokenizer.json"] += b"\n"
    binding = json.loads(files["trace-binding.json"])
    binding["tokenizer_files"]["tokenizer.json"] = {"sha256": bytes_digest(files["tokenizer/tokenizer.json"]),
                                                    "bytes": len(files["tokenizer/tokenizer.json"])}
    files["trace-binding.json"] = canonical_json(binding)
    forged_evaluation = hub.store.put("evaluation", item["payload"], files)
    run = hub.store.get(result["run"])["payload"]
    run["evaluation"] = forged_evaluation
    run["inputs"] = [forged_evaluation if value == result["evaluation"] else value for value in run["inputs"]]
    forged_run = hub.store.put("run", run)
    assert hub.store.verify(forged_evaluation)
    with pytest.raises(HubError, match="GPU_EVAL_CAPTURE"):
        _validate_run(hub, forged_run)


@pytest.mark.parametrize("simulation", [False, True])
def test_workflow_scope_never_turns_bounded_scores_into_model_quality_evidence(simulation):
    bundle = fixture_bundle()
    bundle["qualification_scope"] = "workflow"
    bundle["simulation"] = bundle["effective"]["simulation"] = simulation
    bundle = _seal(bundle)
    result = validate_bundle(bundle)
    assert result["eligible"] is True and result["simulation"] is simulation
    assert result["scientific_evidence"] is False and "no model-quality claim" in result["claim"]
    compared = compare_bundles(bundle, bundle)
    assert all(not item["scientific_evidence"] for item in compared["qualification"])
    assert "no model-quality claim" in compared["claim"]


@pytest.mark.parametrize("scope", [None, "benchmark", "scientific", False, {}])
def test_unknown_qualification_scope_is_never_ignored(scope):
    bundle = fixture_bundle()
    bundle["qualification_scope"] = scope
    with pytest.raises(HubError, match="eval_scope"):
        validate_bundle(_seal(bundle))


def test_reproduction_retains_explicit_packaging_and_preparation_ports(tmp_path, monkeypatch):
    spec = data_recipe_fixture(tmp_path)
    path = tmp_path / "recipe.yaml"
    path.write_bytes(canonical_json(spec))
    producer(monkeypatch)
    packager = Wp3PackerAdapter(("explicit-fake-packer",), runtime_identity="fixture-runtime@1", simulation=True)
    hub = Hub(tmp_path, packager=packager, preparer=ReferenceGpuPreparer())
    selected = materialize(hub, path)["selection"]
    payload = hub.store.get(selected)["payload"]
    assert payload["packaging_adapter"] == packager.descriptor()
    assert payload["preparation_adapter"] == hub.preparer.descriptor()
    (tmp_path / spec["source"]).unlink()
    result = reproduce_materialization(hub, selected, tmp_path / "reviewer-rebuild")
    assert result["verified"] is True and result["selection"] == selected
    assert result["judge_producer_calls"] == result["new_judge_observations"] == 0
    reader = Hub(Path(result["output"]), state=Path(result["state"]))
    assert reader.store.get(selected)["payload"] == payload
