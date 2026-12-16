"""Independent evidence acceptance, failure, process and repair contracts E01–E08."""
from copy import deepcopy
import json

import pytest

from prelude_hub.errors import HubError
from prelude_hub.evaluation import (
    CommandEvaluationAdapter, ShimEvaluationAdapter, _seal, _trace_hashes,
    compare_bundles, fixture_extractor, make_protocol, replay, shim_bundle, validate_bundle,
    validate_protocol, worker_main,
)
from prelude_hub.execution import Site
from prelude_hub.identity import canonical_json


def bundle(protocol=None):
    return shim_bundle({"lock_id": "lock-1", "checkpoint_id": "checkpoint-1", "data_build": "data-1",
                        "protocol": protocol or make_protocol(), "fault": None}, capture=False)


def reseal(value):
    return _seal(value)


def set_path(value, path, new):
    parts = path.split(".")
    for part in parts[:-1]:
        value = value[int(part)] if isinstance(value, list) else value[part]
    value[int(parts[-1]) if isinstance(value, list) else parts[-1]] = new


def test_protocol_explicit_counts_and_categories():
    p = make_protocol({"samples_per_item": 2, "retries_per_sample": 1, "serving_replicas": 8, "sampling": {"temperature": 1, "top_p": 1}})
    b = bundle(p)
    assert len(b["attempts"]) == 16  # four items × two samples × two retained attempts, never × replicas
    assert {a["task"] for a in b["attempts"]} == {"nlp", "fluency", "translation", "drift"}
    q = validate_bundle(b)
    assert q == {"eligible": True, "simulation": True, "scientific_evidence": False,
                 "attempts": 16, "failed": 0, "truncated": 0, "claim": "CPU plumbing only"}
    assert make_protocol({}) == make_protocol()


@pytest.mark.parametrize("path,value,code", [
    ("schema_version", 2, "eval_version"), ("suite", "", "eval_identity"),
    ("mode", "sometimes", "eval_control"), ("mode", [], "eval_control"),
    ("suite_role", "demo", "eval_control"), ("context_tokens", True, "eval_count"),
    ("seed", -1, "eval_count"), ("max_output_tokens", 100, "eval_budget"),
    ("max_reasoning_tokens", 65, "eval_budget"), ("prompt_prefilled_reasoning", "yes", "eval_control"),
    ("scored_channel", "reasoning", "eval_channel"), ("sampling.temperature", float("inf"), "eval_sampling"),
    ("sampling.top_p", 0, "eval_sampling"), ("stops", [""], "eval_stops"),
    ("metrics", {}, "eval_metrics"), ("metrics.nlp.name", "", "eval_metrics"),
    ("items", [], "eval_population"), ("items.0.id", "fluency-fi", "eval_population"),
    ("items.0.task", "unknown", "eval_population"), ("items.0.language", None, "eval_population"),
])
def test_bad_protocol(path, value, code):
    p = make_protocol()
    set_path(p, path, value)
    with pytest.raises(HubError) as error:
        validate_protocol(p)
    assert error.value.code == code
    assert error.value.location


@pytest.mark.parametrize("bad", [None, [], {}, {"schema_version": 1, "unknown": 3}])
def test_schema_is_closed(bad):
    with pytest.raises(HubError, match="eval_fields"):
        validate_protocol(bad)


def test_missing_and_extra_nested_fields():
    p = make_protocol()
    p["sampling"]["ignored_seed"] = 2
    with pytest.raises(HubError, match="eval_fields"):
        validate_protocol(p)
    p = make_protocol()
    del p["items"][0]["language"]
    with pytest.raises(HubError, match="eval_fields"):
        validate_protocol(p)


@pytest.mark.parametrize("path,value,code", [
    ("kind", "aggregate_score", "eval_schema"), ("simulation", None, "eval_schema"),
    ("checkpoint_id", "", "eval_binding"), ("effective.unknown_overrides", ["max_output_tokens"], "eval_overrides"),
    ("effective.emitted_by", "config_inference", "eval_runtime"), ("effective.simulation", False, "eval_runtime"),
    ("submitted.protocol.seed", 99, "eval_drift"), ("resolved.checkpoint_id", "other", "eval_binding"),
    ("effective.expected_attempt_ids", [], "eval_coverage"),
    ("effective.expected_attempt_ids", [[], [], [], []], "eval_coverage"),
    ("attempts", [], "eval_coverage"), ("attempts.0.attempt_id", "extra", "eval_coverage"),
    ("attempts.0.seed", 3, "eval_population"), ("attempts.0.channels.reasoning", None, "eval_trace"),
    ("attempts.0.output_hash", "bad", "eval_trace_digest"),
    ("attempts.0.token_counts.input", 100, "eval_token_count"),
    ("attempts.0.token_counts.reasoning", 1, "eval_token_count"),
    ("attempts.0.finish_reason", "unknown", "eval_status"),
    ("attempts.0.score", "one", "eval_score"), ("attempts.0.verdict.value", "one", "eval_score"),
    ("attempts.0.finish_reason", "length", "eval_truncation"),
    ("attempts.0.status", "failed", "eval_failure"),
])
def test_malformed_import(path, value, code):
    b = bundle()
    set_path(b, path, value)
    with pytest.raises(HubError) as error:
        validate_bundle(reseal(b))
    assert error.value.code == code


def test_tampered_or_missing_receipts():
    b = bundle()
    b["attempts"][0]["raw_output"] = "tampered"
    with pytest.raises(HubError, match="eval_digest"):
        validate_bundle(b)
    b = bundle()
    del b["effective"]["protocol"]
    with pytest.raises(HubError, match="eval_fields"):
        validate_bundle(reseal(b))
    b = bundle()
    b["attempts"][1] = deepcopy(b["attempts"][0])
    with pytest.raises(HubError, match="eval_coverage"):
        validate_bundle(reseal(b))


def test_failures_rejections_truncation_are_retained_and_in_denominator():
    b = bundle()
    for a, status in zip(b["attempts"][:2], ["failed", "rejected"]):
        a.update(status=status, finish_reason="error" if status == "failed" else "rejected",
                 error={"reason": "injected"}, score=None, verdict=None)
    b["attempts"][2].update(finish_reason="length", score=0)
    b = reseal(b)
    assert validate_bundle(b)["failed"] == 2
    assert validate_bundle(b)["truncated"] == 1
    assert not validate_bundle(b)["eligible"]
    with pytest.raises(HubError, match="eval_ineligible"):
        compare_bundles(b, bundle())
    # A tolerance must be explicit in all three protocol layers before comparing.
    for layer in ("submitted", "resolved", "effective"):
        b[layer]["protocol"]["tolerated_errors"] = 2
    comparison = compare_bundles(reseal(b), bundle(make_protocol({"tolerated_errors": 2})))
    assert comparison["metrics"]["nlp"]["left_mean"] == 0
    assert comparison["paired_attempts"][0]["left_status"] == "failed"


def test_comparison_replicas_do_not_affect_eligibility_or_metrics():
    left, right = bundle(), bundle(make_protocol({"serving_replicas": 8}))
    right["checkpoint_id"] = "checkpoint-2"
    for layer in ("submitted", "resolved", "effective"):
        right[layer]["checkpoint_id"] = "checkpoint-2"
    right["data_build"] = "data-2"
    comparison = compare_bundles(left, reseal(right))
    assert comparison["data_builds"] == ["data-1", "data-2"]
    assert comparison["simulation"] and "plumbing" in comparison["claim"]
    assert len(comparison["metrics"]) == 4  # no aggregate conflating unrelated tasks
    bad = bundle(make_protocol({"seed": 6}))
    with pytest.raises(HubError, match="eval_incomparable"):
        compare_bundles(left, bad)


def test_unpopulated_metric_disclosed_and_real_import_not_simulation():
    p = make_protocol()
    p["metrics"]["unused"] = {"name": "accuracy", "units": "fraction"}
    b = bundle(p)
    b["simulation"] = b["effective"]["simulation"] = False
    b = reseal(b)
    assert validate_bundle(b)["scientific_evidence"]
    result = compare_bundles(b, b)
    assert result["metrics"]["unused"]["left_mean"] is None
    with pytest.raises(HubError, match="eval_incomparable"):
        compare_bundles(b, bundle(p))


def test_cpu_process_and_slurm_site(tmp_path):
    protocol = make_protocol()
    lock = {"lock_id": "lock-1", "data_build": "data-1", "eval_protocol": protocol}
    checkpoint = {"checkpoint_id": "checkpoint-1", "simulation": True}
    local = ShimEvaluationAdapter().run(lock, checkpoint, tmp_path)
    assert local["execution"]["exit_code"] == 0
    assert local["effective"]["protocol"] == protocol
    slurm_site = Site("site-b", tmp_path, tmp_path, scheduler="slurm-shim")
    second = ShimEvaluationAdapter().run(lock, checkpoint, tmp_path, site=slurm_site)
    assert second["execution"]["backend"] == "slurm-shim"
    assert compare_bundles(local, second)["eligible"]
    assert local["attempt_directory"] != second["attempt_directory"]


@pytest.mark.parametrize("fault,code", [("exit", "eval_execution"), ("missing", "eval_execution"),
                                         ("corrupt", "eval_output"), ("ignored", "eval_drift"),
                                         ("timeout", "eval_execution")])
def test_process_faults_preserve_attempts(tmp_path, fault, code):
    with pytest.raises(HubError) as error:
        ShimEvaluationAdapter().run({"data_build": "data-1"}, {"checkpoint_id": "checkpoint-1"}, tmp_path,
                                    protocol=make_protocol(), fault=fault,
                                    timeout_seconds=0.1 if fault == "timeout" else 30)
    assert error.value.code == code
    assert len(list(tmp_path.glob("eval-*/execution.json"))) == 1


def test_adapter_missing_bindings_and_real_boundary(tmp_path):
    adapter = CommandEvaluationAdapter(("not-run",))
    with pytest.raises(HubError, match="eval_missing_protocol"):
        adapter.run({}, {}, tmp_path)
    with pytest.raises(HubError, match="eval_binding"):
        adapter.run({}, {}, tmp_path, protocol=make_protocol())
    with pytest.raises(HubError, match="eval_simulation"):
        adapter.run({}, {"checkpoint_id": "c", "simulation": True}, tmp_path, protocol=make_protocol())
    with pytest.raises(HubError, match="eval_fault"):
        adapter.run({}, {"checkpoint_id": "c"}, tmp_path, protocol=make_protocol(), fault="exit")
    with pytest.raises(HubError, match="eval_binding"):
        adapter.run({}, {"checkpoint_id": "c"}, tmp_path, protocol=make_protocol())


class StaticBackend:
    def __init__(self, output=None, mutation=None):
        self.output, self.mutation = output, mutation

    def run(self, job):
        request = json.loads((job.cwd / "request.json").read_text())
        result = shim_bundle(request)
        if self.mutation:
            self.mutation(result)
        if self.output != "missing":
            (job.cwd / "result.json").write_bytes(canonical_json(reseal(result)))
        return {"state": "completed", "simulation": True}


def test_backend_missing_file_and_mismatched_request(tmp_path):
    args = ({"arm": {"data_build": "data"}}, {"checkpoint_id": "c"}, tmp_path)
    with pytest.raises(HubError, match="eval_output"):
        ShimEvaluationAdapter().run(*args, protocol=make_protocol(), backend=StaticBackend("missing"))
    with pytest.raises(HubError, match="eval_request_binding"):
        ShimEvaluationAdapter().run(*args, protocol=make_protocol(), backend=StaticBackend(mutation=lambda b: b.update(data_build="other")))
    b = ShimEvaluationAdapter().run(*args, protocol=make_protocol(), backend=StaticBackend())
    b["execution"]["state"] = "failed"
    with pytest.raises(HubError, match="eval_execution"):
        validate_bundle(reseal(b))


def test_worker_paths_in_process(tmp_path, monkeypatch):
    request = {"lock_id": "lock", "checkpoint_id": "c", "data_build": "d", "protocol": make_protocol()}
    req, out = tmp_path / "req.json", tmp_path / "out.json"
    argv = ["--request", str(req), "--output", str(out)]
    for fault, code in [("exit", 7), ("missing", 0), ("corrupt", 0), ("timeout", 0), (None, 0)]:
        req.write_text(json.dumps(request | {"fault": fault}))
        monkeypatch.setattr("prelude_hub.evaluation.time.sleep", lambda seconds: None)
        assert worker_main(argv) == code
    assert validate_bundle(json.loads(out.read_text()))["eligible"]


def test_numeric_replay_immutable_and_rejects_unsound_repairs():
    original = bundle()
    saved = deepcopy(original)
    result = replay(original, "numeric", changes={"scorer": "rescored-v2"}, scorer=lambda verdict: verdict["value"] * 0.5)
    assert original == saved
    assert result["parent_bundle_id"] == original["bundle_id"]
    assert result["bundle_id"] != original["bundle_id"]
    assert result["attempts"][0]["score"] == 0.5
    assert result["attempts"][0]["raw_output"] == original["attempts"][0]["raw_output"]
    assert not result["repair"]["rejudged"]
    for repair, changes, code in [("other", {}, "eval_repair"), ("generation", {}, "eval_regeneration_required"),
                                 ("numeric", {"mode": "think"}, "eval_regeneration_required"),
                                 ("numeric", {"judge": "j2"}, "eval_repair_scope")]:
        with pytest.raises(HubError, match=code):
            replay(original, repair, changes=changes)


def test_extraction_rejudges_changed_views_and_requires_real_adapters():
    original = bundle()
    with pytest.raises(HubError, match="eval_repair_adapter"):
        replay(original, "extraction")
    changed = replay(original, "extraction", changes={"extractor": "new-extractor"},
                     extractor=lambda attempt: {**attempt["channels"], "final": "different"})
    assert changed["repair"]["rejudged"]
    assert changed["attempts"][0]["score"] == 0
    assert all(a["raw_output"] == b["raw_output"] for a, b in zip(original["attempts"], changed["attempts"]))
    unchanged = replay(original, "extraction", extractor=lambda a: a["channels"])
    assert not unchanged["repair"]["rejudged"]
    real = deepcopy(original)
    real["simulation"] = real["effective"]["simulation"] = False
    real = reseal(real)
    with pytest.raises(HubError, match="eval_repair_adapter"):
        replay(real, "numeric")
    with pytest.raises(HubError, match="eval_rejudge_required"):
        replay(real, "extraction", scorer=lambda v: v["value"],
               extractor=lambda a: {**a["channels"], "final": "different"})
    result = replay(real, "judge", changes={"judge": "j2"}, judge=lambda view, item: {"status": "ok", "value": 0.25},
                    scorer=lambda verdict: verdict["value"])
    assert result["attempts"][0]["score"] == 0.25
    assert not result["simulation"]


def test_judge_replay_and_failure_preservation():
    b = bundle()
    b["attempts"][0].update(status="failed", finish_reason="error", error={"reason": "timeout"}, score=None, verdict=None)
    b["attempts"][1].update(finish_reason="length", score=0)
    b = reseal(b)
    result = replay(b, "judge", changes={"rubric": "new rubric"})
    assert result["repair"]["rejudged"]
    assert result["attempts"][0]["status"] == "failed"
    assert result["attempts"][1]["score"] == 0


def test_repetitions_prompt_budget_and_prefilled_reasoning_regressions():
    with pytest.raises(HubError, match="eval_repetitions"):
        make_protocol({"samples_per_item": 2})
    b = bundle()
    b["attempts"][0]["token_counts"]["input_untruncated"] = 100
    with pytest.raises(HubError, match="eval_input_truncation"):
        validate_bundle(reseal(b))
    b = bundle(make_protocol({"prompt_prefilled_reasoning": True}))
    with pytest.raises(HubError, match="eval_prefilled_reasoning"):
        validate_bundle(b)
    for attempt in b["attempts"]:
        attempt["raw_output"] = "private unfinished reasoning"
        attempt["channels"] = {"reasoning": "private unfinished reasoning", "final": "", "tools": []}
        attempt["score"] = 0
        _trace_hashes(attempt, b["effective"]["protocol"])
    assert validate_bundle(reseal(b))["eligible"]
    for attempt in b["attempts"]:
        attempt["raw_output"] = "reasoning</think>answer"
    for attempt in b["attempts"]:
        _trace_hashes(attempt, b["effective"]["protocol"])
    assert validate_bundle(reseal(b))["eligible"]


def test_runtime_ignored_setting_is_not_canonical_evidence():
    malformed = shim_bundle({"lock_id": "l", "checkpoint_id": "c", "data_build": "d",
                             "protocol": make_protocol(), "fault": "ignored"})
    with pytest.raises(HubError, match="eval_drift"):
        validate_bundle(malformed)


def test_repair_adapter_errors_are_actionable_and_preserve_parent():
    original = bundle()
    before = deepcopy(original)
    def broken(value):
        raise RuntimeError("upstream judge unavailable")
    with pytest.raises(HubError, match="eval_repair_adapter"):
        replay(original, "numeric", scorer=broken)
    with pytest.raises(HubError, match="eval_fields"):
        replay(original, "extraction", extractor=lambda attempt: {})
    assert original == before


def test_unhashable_status_is_reported_as_domain_error():
    original = bundle()
    original["attempts"][0]["status"] = []
    with pytest.raises(HubError, match="eval_status"):
        validate_bundle(reseal(original))


def test_flat_lock_arm_name_does_not_shadow_selected_data(tmp_path):
    lock = {"arm": "baseline", "data_build": "data", "eval_protocol": make_protocol()}
    result = ShimEvaluationAdapter().run(lock, {"checkpoint_id": "c"}, tmp_path)
    assert result["data_build"] == "data"


@pytest.mark.parametrize("raw,prefilled,reasoning,final", [
    ("answer", False, "", "answer"),
    ("<think>reason</think>answer", False, "reason", "answer"),
    ("reason</think>answer", True, "reason", "answer"),
    ("unclosed private reasoning", True, "unclosed private reasoning", ""),
    ("<think>unclosed", False, "unclosed", ""),
    ("<|channel>thoughtprivate</think>visible", False, "private", "visible"),
])
def test_fixture_parser_retains_reasoning_and_tools(raw, prefilled, reasoning, final):
    attempt = {"raw_output": raw, "channels": {"tools": [{"id": "tool-1"}]}}
    assert fixture_extractor(attempt, prompt_prefilled_reasoning=prefilled) == {
        "reasoning": reasoning, "final": final, "tools": [{"id": "tool-1"}]}
