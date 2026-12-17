"""Independent native observations and retained token traces using CPU test doubles."""
from copy import deepcopy
import json
from pathlib import Path
import shutil

import pytest

from prelude_hub.errors import HubError
from prelude_hub.evaluation import _seal
from prelude_hub.execution import Site
from prelude_hub.gpu_adapters import GpuEvaluator, evaluation_files, retained_checkpoint, validate_evaluation_files
from prelude_hub.identity import canonical_json
from prelude_hub.observation import _subject, validate_observation
from prelude_hub.preparation import build_tokenizer
from prelude_hub.service import Hub
from prelude_hub.store import ArtifactStore
from test_gpu_adapters import captured_bundle, gpu_protocol
from test_gpu_adapters import native as native
from test_gpu_adapters import tokenizer as tokenizer
from test_gpu_service import campaign as campaign


def partial(campaign):
    hub, spec, _, _ = campaign
    result = hub.run(hub.freeze(spec)["locks"]["baseline"], stop_after_steps=1)
    return hub, result["checkpoint"], spec["baseline"]["eval_suite"]


def test_native_observation_retains_diagnostic_ancestry_and_reviews_without_original_paths(campaign):
    hub, checkpoint, suite = partial(campaign)
    result = hub.evaluate(checkpoint, suite)
    payload = hub.store.get(result["evaluation"])["payload"]
    assert result["subject_complete"] is False
    assert payload["simulation"] is True and payload["bundle"]["simulation"] is False
    assert payload["bundle"]["execution"]["simulation"] is False
    assert {"generation.json", "trace-binding.json", "tokenizer/tokenizer.json"} <= set(hub.store.get(result["evaluation"])["files"])
    assert validate_observation(hub, result["evaluation"]) == [result["evaluation_run"]]
    shutil.rmtree(payload["bundle"]["attempt_directory"])
    shutil.rmtree(hub.evaluator.tokenizer)
    reader = Hub(hub.workspace)
    assert validate_observation(reader, result["evaluation"]) == [result["evaluation_run"]]
    with pytest.raises(HubError, match="OBSERVATIONAL_COMPARISON"):
        hub.compare(result["evaluation"], result["evaluation"])


def test_native_observation_requires_an_explicit_owned_slurm_allocation(campaign, monkeypatch):
    hub, checkpoint, suite = partial(campaign)
    site = Site("fabricated-owned-slurm", hub.state / "slurm-work", hub.state, "slurm")
    with pytest.raises(HubError, match="SLURM_ALLOCATION"):
        hub.evaluate(checkpoint, suite, site=site)
    hub.allocation_id = "12345"
    with pytest.raises(HubError, match="SLURM_ALLOCATION"):
        hub.evaluate(checkpoint, suite)
    calls = []
    class FakeOwnedAllocation:
        def __init__(self, site, allocation):
            self.site = site
            calls.append(allocation)
    monkeypatch.setattr("prelude_hub.execution.SlurmAllocationBackend", FakeOwnedAllocation)
    result = hub.evaluate(checkpoint, suite, site=site)
    assert calls == ["12345"]
    assert validate_observation(hub, result["evaluation"]) == [result["evaluation_run"]]


def test_completed_native_subject_remains_complete_in_independent_evaluation(campaign):
    hub, spec, _, _ = campaign
    trained = hub.run(hub.freeze(spec)["locks"]["baseline"])
    result = hub.evaluate(trained["checkpoint"], spec["baseline"]["eval_suite"])
    assert result["subject_complete"] is True
    assert validate_observation(hub, result["evaluation"]) == [result["evaluation_run"]]


def test_real_root_model_evaluation_is_explicitly_unsupported(campaign):
    hub, spec, calls, _ = campaign
    with pytest.raises(HubError, match="EVALUATION_STATE_UNAVAILABLE"):
        hub.evaluate(spec["baseline"]["base_model"], spec["baseline"]["eval_suite"])
    assert not calls["evaluation"] and not hub.store.list("evaluation_request")


@pytest.mark.parametrize("change", ["binding", "simulation"])
def test_native_observation_retains_failed_attempt_on_wrong_worker_evidence(campaign, monkeypatch, change):
    hub, checkpoint, suite = partial(campaign)
    original = hub.evaluator.run
    def damaged(*args, **kwargs):
        bundle = original(*args, **kwargs)
        if change == "binding":
            bundle["data_build"] = "unrequested-data"
        else:
            bundle["simulation"] = True
            bundle["effective"]["simulation"] = True
            bundle["execution"]["simulation"] = True
        return _seal(bundle)
    monkeypatch.setattr(hub.evaluator, "run", damaged)
    with pytest.raises(HubError, match="OBSERVATION_EVIDENCE"):
        hub.evaluate(checkpoint, suite)
    runs = hub.store.list("evaluation_run")
    assert len(runs) == 1 and runs[0]["payload"]["state"] == "failed"
    assert not hub.store.list("evaluation")


@pytest.mark.parametrize("field,value", [("complete", True), ("planned_steps", 99),
    ("total_consumption", {"committed_steps": 99}), ("consumption", {})])
def test_native_subject_rederives_progress_from_retained_native_state(campaign, field, value):
    hub, checkpoint, _ = partial(campaign)
    item = hub.store.get(checkpoint)
    payload = item["payload"]
    payload[field] = value
    paths = {name: hub.store.path(checkpoint) / name for name in item["files"]}
    altered = hub.store.put_paths("checkpoint", payload, paths)
    with pytest.raises(HubError, match="OBSERVATION_EVIDENCE"):
        _subject(hub, altered)


def test_native_observation_review_rejects_corrupted_checkpoint_bytes(campaign):
    hub, checkpoint, suite = partial(campaign)
    result = hub.evaluate(checkpoint, suite)
    retained = retained_checkpoint(hub.store, checkpoint)
    (retained / "model.safetensors").write_bytes(b"modified native state")
    with pytest.raises(HubError):
        validate_observation(hub, result["evaluation"])


@pytest.fixture
def captured(native, tokenizer, tmp_path, monkeypatch, request):
    root, files = tokenizer
    actual = build_tokenizer()
    adapter = GpuEvaluator(("explicit-fake-generation",), tokenizer=root, files=files)
    store = ArtifactStore(tmp_path / "store")
    lock_id = store.put("lock", {"adapters": {"evaluation": adapter.descriptor()}, "simulation": True})
    lock = {"lock_id": lock_id, "data_build": "fixture-build", "eval_protocol": gpu_protocol(actual)}
    checkpoint = native["checkpoint"]
    directory = Path(native["attempt_directory"]) / checkpoint["runtime"]["checkpoint_directory"]
    def command_run(command, lock, checkpoint, output, **options):
        generate = None
        if getattr(request, "param", None) == "length":
            def generate(*args, **kwargs):
                return actual("a", add_special_tokens=False)["input_ids"] * kwargs["max_new_tokens"]
        return captured_bundle(checkpoint, directory, output, actual, lock, generate=generate)
    monkeypatch.setattr("prelude_hub.gpu_adapters.CommandEvaluationAdapter.run", command_run)
    bundle = adapter.run(lock, checkpoint, tmp_path / "evaluation", checkpoint_directory=directory)
    retained = evaluation_files(bundle)
    evaluation = store.put("evaluation", {"bundle": bundle, "simulation": True}, retained)
    return store, evaluation, checkpoint, retained


def test_capture_files_independently_redecode_from_immutable_snapshot(captured):
    store, evaluation, checkpoint, files = captured
    assert "generation.json" in files and "trace-binding.json" in files
    assert all(isinstance(value, bytes) for value in files.values())
    validate_evaluation_files(store, evaluation, checkpoint)


@pytest.mark.parametrize("failure", [AttributeError("incompatible metadata"), ImportError("missing optional tokenizer package")])
def test_snapshot_loader_reports_an_actionable_locked_environment_failure(captured, monkeypatch, failure):
    from transformers import AutoTokenizer
    store, evaluation, checkpoint, _ = captured
    def broken(*args, **kwargs):
        raise failure
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", broken)
    with pytest.raises(HubError, match="TOKENIZER_RUNTIME") as caught:
        validate_evaluation_files(store, evaluation, checkpoint)
    assert "qualification/gpu" in caught.value.hint
    assert "metadata unchanged" in caught.value.hint


@pytest.mark.parametrize("captured", ["length"], indirect=True)
def test_capture_retains_exact_output_budget_without_inventing_terminal_eos(captured):
    store, evaluation, checkpoint, _ = captured
    attempts = store.get(evaluation)["payload"]["bundle"]["attempts"]
    assert all(row["finish_reason"] == "length" and row["score"] == 0 for row in attempts)
    validate_evaluation_files(store, evaluation, checkpoint)


@pytest.mark.parametrize("change", ["runtime", "worker_bundle", "checkpoint", "simulation", "synthetic", "missing", "reorder", "duplicate",
    "trace_fields", "boolean_token", "negative_token", "length", "input_token", "output_token", "schema", "malformed"])
def test_retained_capture_tampering_cannot_change_generation_facts(captured, change):
    store, evaluation, checkpoint, files = captured
    trace = json.loads(files["generation.json"])
    if change == "runtime":
        trace["runtime_revision"] = "unbound-runtime"
    elif change == "worker_bundle":
        trace["bundle_id"] = store.get(evaluation)["payload"]["bundle"]["bundle_id"]
    elif change == "checkpoint":
        trace["checkpoint_id"] = "other-checkpoint"
    elif change == "simulation":
        trace["simulation"] = True
    elif change == "synthetic":
        trace["synthetic_model"] = False
    elif change == "missing":
        trace["traces"].pop()
    elif change == "reorder":
        trace["traces"].reverse()
    elif change == "duplicate":
        trace["traces"][1] = trace["traces"][0]
    elif change == "trace_fields":
        trace["traces"][0]["extra"] = "ignored"
    elif change == "boolean_token":
        trace["traces"][0]["output_ids"][0] = True
    elif change == "negative_token":
        trace["traces"][0]["output_ids"][0] = -1
    elif change == "length":
        trace["traces"][0]["output_ids"].pop()
    elif change == "input_token":
        trace["traces"][0]["input_ids"][0] += 1
    elif change == "output_token":
        trace["traces"][0]["output_ids"][0] += 1
    elif change == "schema":
        trace["schema_version"] = True
    files["generation.json"] = b"invalid json" if change == "malformed" else canonical_json(trace)
    forged = store.put("evaluation", store.get(evaluation)["payload"], files)
    with pytest.raises(HubError, match="GPU_EVAL_CAPTURE"):
        validate_evaluation_files(store, forged, checkpoint)


@pytest.mark.parametrize("change", ["binding_schema", "binding_files", "extra_file", "missing_file", "tokenizer_bytes"])
def test_capture_snapshot_membership_and_frozen_pins_are_enforced(captured, change):
    store, evaluation, checkpoint, files = captured
    binding = json.loads(files["trace-binding.json"])
    if change == "binding_schema":
        binding["schema_version"] = 2
    elif change == "binding_files":
        binding["tokenizer_files"] = {}
    elif change == "extra_file":
        files["undeclared.json"] = b"an unbound attachment"
    elif change == "missing_file":
        del files["generation.json"]
    else:
        files["tokenizer/tokenizer.json"] = b"changed tokenizer"
    files["trace-binding.json"] = canonical_json(binding)
    forged = store.put("evaluation", store.get(evaluation)["payload"], files)
    with pytest.raises(HubError, match="GPU_"):
        validate_evaluation_files(store, forged, checkpoint)


def test_capture_requires_real_attempt_directory_and_regular_files(captured, tmp_path):
    store, evaluation, _, _ = captured
    bundle = deepcopy(store.get(evaluation)["payload"]["bundle"])
    original = Path(bundle["attempt_directory"])
    for name in (None, "", str(tmp_path / "missing")):
        bundle["attempt_directory"] = name
        with pytest.raises(HubError, match="GPU_EVAL_CAPTURE"):
            evaluation_files(bundle)
    alias = tmp_path / "linked-attempt"
    alias.symlink_to(original, target_is_directory=True)
    bundle["attempt_directory"] = str(alias)
    with pytest.raises(HubError, match="GPU_EVAL_CAPTURE"):
        evaluation_files(bundle)
    bundle["attempt_directory"] = str(original)
    trace = original / "generation.json"
    retained = tmp_path / "external-generation.json"
    trace.rename(retained)
    trace.symlink_to(retained)
    with pytest.raises(HubError, match="GPU_EVAL_CAPTURE"):
        evaluation_files(bundle)
