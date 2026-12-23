"""Application workflows exercised through public use cases, without GPUs."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path

import pytest

from prelude_hub.config import load_config
from prelude_hub.errors import HubError
from prelude_hub.execution import Site
from prelude_hub.identity import digest
from prelude_hub.service import Hub, demo, initialize


@pytest.fixture
def campaign(tmp_path):
    info = initialize(tmp_path / "campaign")
    hub = Hub(info["workspace"])
    return hub, info, load_config(info["experiment"])


def test_fresh_demo_exercises_both_sites_evidence_lineage_and_rl(tmp_path):
    result = demo(tmp_path / "fresh")
    assert result["simulation"] and result["comparison"]["eligible"]
    assert result["remaining"]["status"] == result["merged_remaining"]["status"] == "verified"
    hub = Hub(result["workspace"])
    for arm, backend in [("baseline", "local"), ("treatment", "slurm-shim")]:
        run = hub.store.get(result["runs"][arm]["run"])["payload"]
        assert run["training"]["execution"]["backend"] == backend
        assert hub.store.verify(result["runs"][arm]["evaluation"])
    for entry in hub.store.list("run_request"):
        request = hub.store.get(entry["id"])["payload"]
        assert request["site_config"]["container_overlays"] == []
        assert Site.from_dict(request["site_config"]).identity() == request["site"]
    assert result["rl"]["result"]["simulation"]
    assert {"positive", "negative", "empty", "truncated", "malformed", "missing_resource"} <= {c["case"] for c in result["rl"]["result"]["cases"]}
    assert hub.store.recommendation("simulation/prelude/reference/sft")["decision_id"] == result["decision"]


def test_initialize_does_not_overwrite_existing_campaign(campaign):
    hub, info, spec = campaign
    before = Path(info["experiment"]).read_bytes()
    with pytest.raises(HubError, match="WORKSPACE_EXISTS"):
        initialize(hub.workspace)
    assert Path(info["experiment"]).read_bytes() == before


def test_plan_freeze_and_references_are_stable(campaign):
    hub, info, spec = campaign
    original = deepcopy(spec)
    plan = hub.plan(spec)
    assert plan["changes"] == ["data_build"]
    assert plan["population"] == info["canonical"]
    assert plan["statistics"]["baseline"]["optimizer_steps"] == 4
    assert spec == original
    frozen = hub.freeze(spec)
    again = hub.freeze(spec)
    assert frozen["locks"] == again["locks"]
    lock = frozen["locks"]["baseline"]
    assert hub.resolve("lock:" + lock[7:19], "lock") == lock
    assert hub.resolve(lock, "lock") == lock
    for bad in ["short", "lock:123", "notkind:123456"]:
        with pytest.raises(HubError, match="INVALID_REFERENCE"):
            hub.resolve(bad)
    with pytest.raises(HubError, match="AMBIGUOUS_REFERENCE"):
        hub.resolve("lock:000000")
    with pytest.raises(HubError, match="ARTIFACT_KIND"):
        hub.resolve(info["source"], "checkpoint")


def test_reference_collision_requires_longer_prefix(campaign, monkeypatch):
    hub, _, _ = campaign
    monkeypatch.setattr(hub.store, "list", lambda kind: [{"id": "sha256:abcdef1"}, {"id": "sha256:abcdef2"}])
    with pytest.raises(HubError, match="AMBIGUOUS_REFERENCE"):
        hub.resolve("build:abcdef")


def replace_build(hub, spec, arm, **updates):
    key = spec["baseline"]["data_build"] if arm == "baseline" else spec["treatment"]["data_build"]
    payload = deepcopy(hub.store.get(key)["payload"])
    payload.update(updates)
    spec["baseline" if arm == "baseline" else "treatment"]["data_build"] = hub.store.put("selection", payload)


def test_plan_blocks_unusable_population_and_budget(campaign):
    hub, info, spec = campaign
    empty = deepcopy(spec)
    replace_build(hub, empty, "baseline", records=[])
    with pytest.raises(HubError, match="EMPTY_SELECTION"):
        hub.plan(empty)
    wrong_population = deepcopy(spec)
    replace_build(hub, wrong_population, "treatment", population="unrelated")
    with pytest.raises(HubError, match="DIFFERENT_POPULATIONS"):
        hub.plan(wrong_population)
    budget = deepcopy(spec)
    budget["treatment"]["steps"] = 3
    budget["allowed_diffs"].append("steps")
    with pytest.raises(HubError, match="UNMATCHED_BUDGET"):
        hub.plan(budget)
    capacity = deepcopy(spec)
    capacity["baseline"]["train_recipe"] = hub.store.put("recipe", {"allow_repetition": False, "simulation": True})
    capacity["baseline"]["steps"] = 100
    with pytest.raises(HubError, match="INSUFFICIENT_CAPACITY"):
        hub.plan(capacity)


def test_missing_dependency_lock_blocks_freeze(campaign, monkeypatch):
    hub, _, spec = campaign
    exists = Path.exists
    monkeypatch.setattr(Path, "exists", lambda path: False if path.name == "uv.lock" else exists(path))
    with pytest.raises(HubError, match="DEPENDENCY_LOCK"):
        hub.freeze(spec)


def test_run_failure_is_retained_and_fresh_retry_succeeds(campaign):
    hub, info, spec = campaign
    lock = hub.freeze(spec)["locks"]["baseline"]
    with pytest.raises(HubError):
        hub.run(lock, fault="exit")
    failed = hub.status()["runs"]
    assert len(failed) == 1 and failed[0]["state"] == "failed"
    assert "error" in failed[0]
    first = hub.run(lock)
    assert first["state"] == "succeeded"
    assert len(hub.status()["runs"]) == 2
    assert hub.status()["unresolved_requests"] == []
    child = hub.run(lock, parent=first["checkpoint"], continuation="fork")
    assert hub.store.get(child["checkpoint"])["payload"]["parents"] == [first["checkpoint"]]
    assert hub.remaining(child["checkpoint"], info["canonical"])["ancestry_checkpoints"] == 2
    extracted = hub.replay(first["evaluation"], "extraction")
    assert hub.store.get(extracted["evaluation"])["payload"]["bundle"]["repair"]["level"] == "extraction"
    replayed = hub.replay(first["evaluation"], "numeric", {"scorer": "fixture-score-v2"})
    assert replayed["parent"] == first["evaluation"]
    assert hub.store.get(replayed["evaluation"])["payload"]["bundle"]["parent_bundle_id"]
    with pytest.raises(HubError, match="eval_regeneration_required"):
        hub.replay(first["evaluation"], "generation")


def test_unknown_commitment_never_becomes_remaining_rows(campaign):
    hub, info, spec = campaign
    lock = hub.freeze(spec)["locks"]["baseline"]
    run = hub.run(lock, granularity="checkpoint")
    assert hub.remaining(run["checkpoint"], info["canonical"])["status"] == "unknown"
    with pytest.raises(HubError, match="UNKNOWN_CONSUMPTION"):
        hub.remaining(run["checkpoint"], info["canonical"], "exclude_seen_rows")


def test_unresolved_request_is_reported_as_unknown(campaign):
    hub, _, _ = campaign
    request = hub.store.put("run_request", {"request_id": "interrupted", "simulation": True})
    assert hub.status()["unresolved_requests"] == [request]
    assert "unknown" in hub.status()["unresolved_state"]


def test_two_users_two_model_generations_share_repo_without_clobbering(campaign):
    hub, _, spec = campaign
    next_spec = deepcopy(spec)
    next_spec["experiment_id"] = "prelude-generation-2"
    first = hub.freeze(spec)["locks"]["baseline"]
    second = hub.freeze(next_spec)["locks"]["baseline"]
    user1, user2 = Hub(hub.workspace), Hub(hub.workspace)
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(user.run, lock) for user, lock in [(user1, first), (user2, second)]]
        results = [job.result() for job in jobs]
    assert results[0]["run"] != results[1]["run"]
    assert results[0]["lock"] != results[1]["lock"]
    assert len(hub.status()["runs"]) == 2
    with pytest.raises(HubError, match="INCOMPARABLE_ARMS"):
        hub.compare(*(r["evaluation"] for r in results))


def test_explicit_site_and_external_state_directory(campaign, tmp_path):
    hub, _, spec = campaign
    frozen = hub.freeze(spec)
    root = tmp_path / "external-workers"
    site = Site("external-cpu", root, hub.store.root)
    result = hub.run(frozen["locks"]["baseline"], site=site)
    run = hub.store.get(result["run"])["payload"]
    assert Path(run["training"]["attempt_directory"]).is_relative_to(root)
    independent = Hub(hub.workspace, tmp_path / "other-state")
    assert independent.status()["runs"] == []


def test_plan_does_not_mutate_authored_prefix_references(campaign):
    hub, _, spec = campaign
    original_id = spec["baseline"]["data_build"]
    spec["baseline"]["data_build"] = "build:" + original_id[7:20]
    before = deepcopy(spec)
    assert hub.plan(spec)["arms"]["baseline"]["data_build"] == original_id
    assert spec == before


def test_unexpected_adapter_exception_is_retained_as_failed_attempt(campaign, monkeypatch):
    hub, _, spec = campaign
    lock = hub.freeze(spec)["locks"]["baseline"]
    def crash(*args, **kwargs):
        raise RuntimeError("injected unexpected adapter error")
    monkeypatch.setattr("prelude_hub.service.ShimTrainer.run", crash)
    with pytest.raises(HubError):
        hub.run(lock)
    assert hub.status()["runs"][0]["state"] == "failed"


def test_code_or_dependency_drift_blocks_before_new_attempt(campaign, monkeypatch):
    hub, _, spec = campaign
    lock = hub.freeze(spec)["locks"]["baseline"]
    monkeypatch.setattr("prelude_hub.service.implementation_identity", lambda: {"code_digest": "changed"})
    with pytest.raises(HubError, match="IMPLEMENTATION_DRIFT"):
        hub.run(lock)
    assert hub.store.list("run_request") == []


def test_plan_reports_scheduled_exposure_separately_from_capacity(campaign):
    hub, _, spec = campaign
    source = hub.store.get(spec["baseline"]["data_build"])["payload"]
    examples = source["preparation"]["examples"]
    spec["baseline"]["steps"] = len(examples) + 2
    plan = hub.plan(spec)
    stats = plan["statistics"]["baseline"]
    drawn = examples + examples[:2]
    assert stats["selected_rows"] == len(source["records"])
    assert stats["scheduled_rows"] == len(drawn)
    assert stats["input_tokens"] == sum(len(row["input_ids"]) for row in drawn)
    assert stats["supervised_tokens"] == sum(label != -100 for row in drawn for label in row["labels"])
    assert stats["capacity"]["supervised_tokens"] == source["preparation"]["receipt"]["supervised_tokens"]


def test_equal_capacity_does_not_imply_equal_scheduled_token_budget(campaign):
    hub, _, spec = campaign
    base = deepcopy(hub.store.get(spec["baseline"]["data_build"])["payload"])
    prepared = base["preparation"]
    examples = sorted(prepared["examples"], key=lambda row: sum(label != -100 for label in row["labels"]))
    assert len(examples[0]["input_ids"]) != len(examples[-1]["input_ids"])
    prepared["examples"] = examples
    prepared["receipt"]["examples_digest"] = digest(examples)
    spec["baseline"]["data_build"] = hub.store.put("selection", base)
    treatment = deepcopy(base)
    treatment["preparation"]["examples"] = list(reversed(examples))
    treatment["preparation"]["receipt"]["examples_digest"] = digest(treatment["preparation"]["examples"])
    spec["treatment"]["data_build"] = hub.store.put("selection", treatment)
    spec["baseline"]["steps"] = 1
    plan = hub.plan(spec)
    a, b = (plan["statistics"][name] for name in ("baseline", "treatment"))
    assert a["capacity"] == b["capacity"]
    assert a["supervised_tokens"] != b["supervised_tokens"]
    spec["budget_control"] = {"matched_unit": "supervised_tokens"}
    with pytest.raises(HubError, match="UNMATCHED_BUDGET"):
        hub.plan(spec)


def test_an_alias_is_not_a_scientific_treatment(campaign):
    hub, _, spec = campaign
    same = spec["baseline"]["data_build"]
    spec["treatment"]["data_build"] = "build:" + same[7:20]
    with pytest.raises(HubError, match="UNUSED_DIFFS"):
        hub.plan(spec)


@pytest.mark.parametrize("field", ["tokenizer", "template"])
def test_freeze_requires_model_and_evaluation_template_agreement(campaign, field):
    hub, created, spec = campaign
    suite = deepcopy(hub.store.get(spec["baseline"]["eval_suite"])["payload"])
    suite["protocol"][field] = "wrong-version"
    spec["baseline"]["eval_suite"] = hub.store.put("suite", suite)
    for arm, judge in (("baseline", "judge-a"), ("treatment", "judge-b")):
        spec[arm]["data_build"] = hub.select(created["canonical"], judge, suite=spec["baseline"]["eval_suite"])
    with pytest.raises(HubError, match="EVAL_TEMPLATE_MISMATCH"):
        hub.freeze(spec)
    assert hub.store.list("lock") == []


@pytest.fixture
def comparison_pair(campaign):
    hub, info, spec = campaign
    locks = hub.freeze(spec)["locks"]
    runs = [hub.run(locks[name]) for name in ("baseline", "treatment")]
    return hub, runs


def rewrite_evaluation(hub, reference, *, lock_changes=None, payload_changes=None, bundle_changes=None):
    payload = deepcopy(hub.store.get(reference)["payload"])
    if lock_changes is not None:
        lock = deepcopy(hub.store.get(payload["bundle"]["lock_id"])["payload"])
        lock.update(lock_changes)
        lock_id = hub.store.put("lock", lock)
        payload["bundle"]["lock_id"] = lock_id
        for layer in ("submitted", "resolved", "effective"):
            payload["bundle"][layer]["lock_id"] = lock_id
    payload.update(payload_changes or {})
    payload["bundle"].update(bundle_changes or {})
    payload["bundle"].pop("bundle_id")
    payload["bundle"]["bundle_id"] = digest(payload["bundle"])
    return hub.store.put("evaluation", payload)


def test_comparison_records_actual_changes_and_preserves_replayed_binding(comparison_pair):
    hub, runs = comparison_pair
    results = [hub.replay(run["evaluation"], "numeric", {"scorer": "fixture-score-v2"}) for run in runs]
    compared = hub.compare(*(result["evaluation"] for result in results))
    assert compared["eligible"] and compared["simulation"]
    assert compared["experiment_id"] == "prelude-reference-judge-ab"
    assert set(compared["realized_changes"]) == {"data_build"}
    assert set(compared["realized_changes"]["data_build"]) == {"baseline", "treatment"}
    assert compared["starting_state"] == {"parent": None, "continuation": "fresh", "granularity": "row"}
    assert hub.store.verify(compared["comparison"])
    with pytest.raises(HubError, match="INCOMPARABLE_ARMS"):
        hub.compare(runs[0]["evaluation"], runs[0]["evaluation"])


@pytest.mark.parametrize("change,code", [
    ({"experiment_id": "another-experiment"}, "INCOMPARABLE_ARMS"),
    ({"spec_digest": "changed-spec"}, "INCOMPARABLE_ARMS"),
    ({"arm": "baseline"}, "INCOMPARABLE_ARMS"),
    ({"seed": 7}, "UNCONTROLLED_ABLATION"),
    ({"data_build": "unexpected-build"}, "UNCONTROLLED_ABLATION"),
])
def test_comparison_rejects_uncontrolled_scientific_changes(comparison_pair, change, code):
    hub, runs = comparison_pair
    edited = rewrite_evaluation(hub, runs[1]["evaluation"], lock_changes=change)
    with pytest.raises(HubError, match=code):
        hub.compare(runs[0]["evaluation"], edited)


@pytest.mark.parametrize("change", [
    {"planned_steps": None}, {"planned_steps": 5}, {"committed_steps": 3},
    {"start": None}, {"origin": {"parent": None, "continuation": "fresh", "granularity": "checkpoint"}},
])
def test_comparison_requires_complete_matched_starting_evidence(comparison_pair, change):
    hub, runs = comparison_pair
    edited = rewrite_evaluation(hub, runs[1]["evaluation"], payload_changes=change)
    with pytest.raises(HubError, match="INCOMPARABLE_EXECUTION"):
        hub.compare(runs[0]["evaluation"], edited)


def test_source_ids_survive_subset_limit_changes_and_raw_bytes_are_retained(campaign):
    hub, info, _ = campaign
    source = hub.workspace / "fixtures/conversations.jsonl"
    smaller = hub.build(source, "openai", max_rows=2, namespace=hub.store.get(info["source"])["payload"]["namespace"]["declared"])
    small_rows = hub.store.get(smaller["canonical"])["payload"]["records"]
    full_rows = hub.store.get(info["canonical"])["payload"]["records"]
    assert [row["record_id"] for row in small_rows] == [row["record_id"] for row in full_rows[:2]]
    assert hub.store.read_file(smaller["source"], source.name) == source.read_bytes()
    assert smaller["source"] != info["source"]


def test_build_rejects_oversized_local_inputs_before_publishing(tmp_path):
    hub = Hub(tmp_path)
    source = tmp_path / "oversized.jsonl"
    source.write_bytes(b" " * 2_000_001)
    with pytest.raises(HubError, match="SAMPLE_TOO_LARGE"):
        hub.build(source, "openai")
    assert hub.store.list("source") == []


def test_init_preserves_unrelated_files_and_accepts_an_empty_directory(tmp_path):
    occupied = tmp_path / "occupied"
    occupied.mkdir()
    marker = occupied / "my-notes.md"
    marker.write_text("preserve this")
    with pytest.raises(HubError, match="WORKSPACE_NOT_EMPTY"):
        initialize(occupied)
    assert marker.read_text() == "preserve this"
    assert list(occupied.iterdir()) == [marker]
    empty = tmp_path / "empty"
    empty.mkdir()
    assert Path(initialize(empty)["experiment"]).exists()


def test_incomplete_training_is_retained_without_evaluation(campaign):
    hub, info, spec = campaign
    lock = hub.freeze(spec)["locks"]["baseline"]
    run = hub.run(lock, fault="uncommitted")
    assert run["state"] == "incomplete" and "evaluation" not in run
    assert hub.store.list("evaluation") == []
    checkpoint = hub.store.get(run["checkpoint"])["payload"]
    assert checkpoint["complete"] is False
    assert checkpoint["consumption"]["committed_steps"] < checkpoint["planned_steps"]
    assert hub.status()["runs"][0]["state"] == "incomplete"
    assert hub.remaining(run["checkpoint"], info["canonical"])["status"] == "verified"


def test_ancestry_only_merge_cannot_be_used_as_training_weights(campaign):
    hub, _, spec = campaign
    lock = hub.freeze(spec)["locks"]["baseline"]
    ancestry = hub.store.put("checkpoint", {"parents": [], "simulation": True})
    with pytest.raises(HubError, match="MERGE_RUNTIME_UNAVAILABLE"):
        hub.run(lock, parent=ancestry, continuation="fork")
    assert hub.store.list("run_request") == []


def test_evaluation_failure_retains_the_completed_training_checkpoint(campaign, monkeypatch):
    hub, _, spec = campaign
    lock = hub.freeze(spec)["locks"]["baseline"]
    def fail(*args, **kwargs):
        raise HubError("injected_eval_failure", "Evaluation worker unavailable")
    monkeypatch.setattr("prelude_hub.service.ShimEvaluationAdapter.run", fail)
    with pytest.raises(HubError, match="injected_eval_failure"):
        hub.run(lock)
    failed = hub.status()["runs"][0]
    assert failed["state"] == "failed"
    assert hub.store.get(failed["checkpoint"])["payload"]["complete"]
    assert hub.store.list("evaluation") == []


@pytest.mark.parametrize("consumption", [None, {}, {"committed_steps": 4, "input_tokens": -1, "supervised_tokens": 20}, {"committed_steps": 3, "input_tokens": 10, "supervised_tokens": 5}])
def test_comparison_requires_actual_training_budget_evidence(comparison_pair, consumption):
    hub, runs = comparison_pair
    edited = rewrite_evaluation(hub, runs[1]["evaluation"], payload_changes={"training_consumption": consumption})
    with pytest.raises(HubError, match="INCOMPARABLE_EXECUTION"):
        hub.compare(runs[0]["evaluation"], edited)


def test_comparison_checks_actual_matched_exposure_after_a_sampler_change(campaign):
    hub, _, spec = campaign
    spec["treatment"] = {"seed": 43}
    spec["allowed_diffs"] = ["seed"]
    spec["budget_control"] = {"matched_unit": "supervised_tokens"}
    frozen = hub.freeze(spec)
    runs = [hub.run(frozen["locks"][name]) for name in ("baseline", "treatment")]
    comparison = hub.compare(*(run["evaluation"] for run in runs))
    assert comparison["unmatched_quantities"] == []
    assert comparison["realized_training_budgets"][0] == comparison["realized_training_budgets"][1]
    payload = hub.store.get(runs[1]["evaluation"])["payload"]
    consumption = deepcopy(payload["training_consumption"])
    consumption["supervised_tokens"] += 1
    checkpoint = deepcopy(hub.store.get(payload["checkpoint"])["payload"])
    checkpoint["total_consumption"] = consumption
    checkpoint["checkpoint"].pop("checkpoint_id")
    internal_id = checkpoint["checkpoint"]["checkpoint_id"] = digest(checkpoint["checkpoint"])
    checkpoint_id = hub.store.put("checkpoint", checkpoint)
    payload["checkpoint"] = checkpoint_id
    payload["training_consumption"] = consumption
    payload["inputs"].append(checkpoint_id)
    payload["bundle"]["checkpoint_id"] = internal_id
    for layer in ("submitted", "resolved", "effective"):
        payload["bundle"][layer]["checkpoint_id"] = internal_id
    payload["bundle"].pop("bundle_id")
    payload["bundle"]["bundle_id"] = digest(payload["bundle"])
    edited = hub.store.put("evaluation", payload)
    with pytest.raises(HubError, match="UNMATCHED_REALIZED_BUDGET"):
        hub.compare(runs[0]["evaluation"], edited)


@pytest.mark.parametrize("change", [
    {"complete": False}, {"checkpoint": None}, {"checkpoint": {"checkpoint_id": "wrong"}},
    {"planned_steps": 5}, {"start": {}}, {"run_identity": "wrong"}, {"total_consumption": {}}, {"origin": {}},
])
def test_comparison_verifies_the_retained_checkpoint_binding(comparison_pair, change):
    hub, runs = comparison_pair
    payload = hub.store.get(runs[1]["evaluation"])["payload"]
    checkpoint = deepcopy(hub.store.get(payload["checkpoint"])["payload"])
    checkpoint.update(change)
    edited = rewrite_evaluation(hub, runs[1]["evaluation"], payload_changes={"checkpoint": hub.store.put("checkpoint", checkpoint)})
    with pytest.raises(HubError, match="CHECKPOINT_EVIDENCE_MISMATCH"):
        hub.compare(runs[0]["evaluation"], edited)


def test_payload_cannot_redirect_recommendation_to_an_unevaluated_build(comparison_pair):
    hub, runs = comparison_pair
    edited = rewrite_evaluation(hub, runs[1]["evaluation"], payload_changes={"data_build": "unrelated-build"})
    with pytest.raises(HubError, match="UNCONTROLLED_ABLATION"):
        hub.compare(runs[0]["evaluation"], edited)


def test_retry_preserves_failed_resume_parent_granularity_and_site(campaign, tmp_path):
    hub, _, spec = campaign
    lock = hub.freeze(spec)["locks"]["baseline"]
    first = hub.run(lock, fault="uncommitted")
    site = Site("resume-site", tmp_path / "resume-workers", hub.store.root, "slurm-shim")
    with pytest.raises(HubError):
        hub.run(lock, parent=first["checkpoint"], continuation="resume", granularity="checkpoint", site=site, fault="exit")
    failed = next(run for run in hub.status()["runs"] if run["state"] == "failed")
    retried = hub.retry(failed["id"])
    receipt = hub.store.get(retried["run"])["payload"]
    request = hub.store.get(receipt["request"])["payload"]
    assert request["start"] == {"parent": first["checkpoint"], "continuation": "resume", "granularity": "checkpoint"}
    assert request["site"] == site.identity()
    assert receipt["training"]["checkpoint"]["full_state"]["optimizer"]["steps"] == 4
    assert receipt["training"]["checkpoint"]["full_state"]["sampler"]["position"] == 4
    moved = hub.retry(failed["id"], scheduler="local")
    moved_receipt = hub.store.get(moved["run"])["payload"]
    moved_request = hub.store.get(moved_receipt["request"])["payload"]
    assert moved_request["start"] == request["start"]
    assert moved_request["site"] != request["site"]


def test_notes_retain_uncertainty_without_changing_recommendations(campaign):
    hub, _, _ = campaign
    result = hub.note("simulation/prelude/reference", "blocked", "Need compatible extraction before comparing.")
    assert hub.store.get(result["note"])["kind"] == "note"
    assert hub.store.recommendation(result["scope"]) is None
    with pytest.raises(HubError, match="INVALID_NOTE"):
        hub.note("", "promote", "")


def test_replay_requires_retained_execution_bindings(comparison_pair):
    hub, runs = comparison_pair
    payload = deepcopy(hub.store.get(runs[0]["evaluation"])["payload"])
    del payload["checkpoint"]
    incomplete = hub.store.put("evaluation", payload)
    with pytest.raises(HubError, match="EVAL_BINDING_MISSING"):
        hub.replay(incomplete, "numeric")
