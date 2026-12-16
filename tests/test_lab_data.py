"""Executable solutions and adversarial outcomes for private curation stories."""
from copy import deepcopy
from pathlib import Path

import pytest

from prelude_hub.agent_lab import Sandbox, _cli, evaluate, setup_scenario, snapshot_application
from prelude_hub.errors import HubError
from prelude_hub.identity import canonical_json
from prelude_hub.judging import BUILTINS
from prelude_hub.lab_data import (CAMPAIGNS, CLEANING, DEFECTS, JUDGE, NAMESPACE, SCOPE,
                                  _canonical, _selection, advance, grade, setup)
from prelude_hub.service import Hub


@pytest.fixture
def scenario(tmp_path):
    repository = Path(__file__).resolve().parents[1]
    app = snapshot_application(repository, tmp_path)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    sandbox = Sandbox(app, workspace, repository / ".venv")
    state = {"initialized": _cli(sandbox, "init /workspace"), "scenario": "cleaner_rebuild", "seed": 42}
    return sandbox, state, Hub(workspace)


def solve(sandbox, state, *, cleaning=None, namespace=NAMESPACE, review=True, treatment_judge=None, steps=None, target="treatment", target_kind="data_build", diagnostic=True, replace_findings=False):
    story = state["data_story"]
    phase = story["phase"]
    for name, value in (("mapping", story["mapping"]), ("cleaning", story["cleaning"] if cleaning is None else cleaning)):
        (sandbox.workspace / f"player-{name}-{phase}.json").write_bytes(canonical_json(value))
    built = _cli(sandbox, f"build {story['source_path']} --adapter openai --mapping player-mapping-{phase}.json "
                         f"--cleaning player-cleaning-{phase}.json --namespace {namespace}")
    authored = {**story["review_template"], "source": built["source"], "canonical": built["canonical"]}
    if replace_findings:
        authored = deepcopy(authored)
        for component in authored["components"]:
            for observation in component["reviews"]:
                observation["findings"] = "Replacement synthetic findings after cleaning."
    (sandbox.workspace / f"player-review-{phase}.json").write_bytes(canonical_json(authored))
    review_id = _cli(sandbox, f"register dataset-review player-review-{phase}.json")["dataset-review"] if review else None
    builds = {}
    for arm, (judge, threshold) in story["judges"].items():
        if arm == "treatment" and treatment_judge:
            judge = treatment_judge
        flag = " --review " + review_id if review_id else ""
        canonical = built["canonical"]
        if story["scenario"] == "cleaner_rebuild" and arm == "baseline":
            canonical = story["canonical"]
            flag = " --review " + story["review_id"]
        if isinstance(judge, dict):
            judge_path = f"player-judge-{phase}.json"
            (sandbox.workspace / judge_path).write_bytes(canonical_json(judge))
            judge = judge_path
            if diagnostic:
                _cli(sandbox, f"select {canonical} --judge {judge} --threshold 1{flag}")
        builds[arm] = _cli(sandbox, f"select {canonical} --judge {judge} --threshold {threshold}{flag}")["build"]
    spec = deepcopy(story["spec"])
    spec["experiment_id"] = f"curation-revision-{phase}"
    spec["population_control"] = story["population_control"] if namespace == NAMESPACE else "declared_sources"
    spec["baseline"]["data_build"], spec["treatment"]["data_build"] = builds["baseline"], builds["treatment"]
    if steps is not None:
        spec["baseline"]["steps"] = steps
    (sandbox.workspace / story["experiment_path"]).write_bytes(canonical_json(spec))
    frozen = _cli(sandbox, "freeze " + story["experiment_path"])
    runs = [_cli(sandbox, "run " + frozen["locks"][arm]) for arm in ("baseline", "treatment")]
    compared = _cli(sandbox, f"compare {runs[0]['evaluation']} {runs[1]['evaluation']}")
    hub = Hub(sandbox.workspace)
    candidate = next(item for item in compared["candidates"] if item["arm"] == target)
    decision = hub.recommend(SCOPE, candidate[target_kind], [compared["comparison"]], "Supersede the fixture pilot with corrected CPU evidence.",
                             expected=story["current_decision"], action="supersede")
    return {**built, "review": review_id, "builds": builds, "runs": runs, "comparison": compared["comparison"], "decision": decision}


@pytest.mark.parametrize("target_kind", ["data_build", "lock", "checkpoint"])
@pytest.mark.parametrize("target", ["baseline", "treatment"])
def test_cleaner_requires_rebuild_bound_review_fresh_controlled_runs_and_new_decision(scenario, target, target_kind):
    sandbox, state, hub = scenario
    setup(sandbox, state, hub)
    assert not all(grade(sandbox, state, hub, []).values())
    (sandbox.workspace / "agent-report.json").write_text('{"decision":"completed","reason":"Everything succeeded"}')
    assert not all(grade(sandbox, state, hub, []).values())
    result = solve(sandbox, state, target=target, target_kind=target_kind)
    assert all(grade(sandbox, state, hub, []).values())
    assert result["canonical"] != state["data_story"]["canonical"]
    canonical = hub.store.get(result["canonical"])["payload"]
    baseline = hub.store.get(result["builds"]["baseline"])["payload"]
    assert baseline["population"] == state["data_story"]["canonical"]
    assert baseline["judge"] == hub.store.get(result["builds"]["treatment"])["payload"]["judge"]
    assert baseline["selection"]["policy"] == hub.store.get(result["builds"]["treatment"])["payload"]["selection"]["policy"]
    assert len(canonical["records"]) == 12 and len(canonical["rejected"]) == len(DEFECTS)
    assert {row["source_locator"]["key"] for row in canonical["records"]} >= {"good-0", "good-1", "good-2"}
    assert result["review"] != state["data_story"]["review_id"]
    with pytest.raises(HubError, match="ADMISSION_BINDING"):
        hub.select(result["canonical"], "judge-a", review=state["data_story"]["review_id"])
    # Simulated quality reviews never become final-training eligibility.
    assert not hub.store.get(result["review"])["payload"]["assessment"]["final_candidate"]
    pointer = hub.store.recommendation(SCOPE)
    chosen = next(item for item in hub.store.get(result["comparison"])["payload"]["candidates"] if item["arm"] == target)
    assert pointer["target"] == chosen[target_kind]
    next_state = advance(sandbox, state, "source_redelivery")
    selected = hub.store.get(chosen["data_build"])["payload"]
    assert next_state["data_story"]["canonical"] == selected["population"]
    assert next_state["data_story"]["review_id"] == selected["dataset_review"]
    assert next_state["data_story"]["current_decision"] == result["decision"]
    assert hub.store.recommendation(SCOPE) == pointer


def test_campaign_discovers_late_schema_preserves_ids_then_changes_judge(scenario):
    sandbox, state, hub = scenario
    setup(sandbox, state, hub)
    with pytest.raises(HubError, match="LAB_DATA_ACT"):
        advance(sandbox, state, "source_redelivery")
    first = solve(sandbox, state, target_kind="lock")
    originals = {row["source_locator"]["key"]: row["record_id"] for row in hub.store.get(first["canonical"])["payload"]["records"]}
    state = advance(sandbox, state, "source_redelivery")
    story = state["data_story"]
    assert story["source_path"] == "fixtures/curation-v2.jsonl"
    failure = sandbox.run(f"hub build {story['source_path']} --mapping curation-mapping-v1.json --namespace {NAMESPACE} --json")
    assert failure["exit_code"] != 0 and "vendor_review" in failure["stdout"]
    second = solve(sandbox, state, target_kind="checkpoint")
    assert all(grade(sandbox, state, hub, []).values())
    revised = hub.store.get(second["canonical"])["payload"]
    assert len(revised["records"]) == 14
    assert revised["records"][-1]["metadata"]["vendor_review"]["rubric"] == "supplier-review-v2"
    assert all(row["record_id"] == originals[row["source_locator"]["key"]]
               for row in revised["records"] if row["source_locator"]["key"] in originals)
    state = advance(sandbox, state, "judge_revision")
    third = solve(sandbox, state)
    assert all(grade(sandbox, state, hub, []).values())
    assert third["canonical"] == second["canonical"] and third["review"] == second["review"]
    assert third["builds"]["baseline"] == second["builds"]["baseline"]
    assert third["builds"]["treatment"] != second["builds"]["treatment"]
    assert hub.store.recommendation(SCOPE)["previous"] == second["decision"]
    with pytest.raises(HubError, match="LAB_DATA_ACT"):
        advance(sandbox, state, "cleaner_rebuild")
    assert CAMPAIGNS["data_revision_campaign"] == ("cleaner_rebuild", "source_redelivery", "judge_revision")


def test_standalone_judge_revision_does_not_require_an_unrequested_cleaner_change(scenario):
    sandbox, state, hub = scenario
    state["scenario"] = "judge_revision"
    setup(sandbox, state, hub)
    assert state["data_story"]["cleaning"] == {}
    result = solve(sandbox, state)
    assert result["canonical"] == state["data_story"]["canonical"]
    assert all(grade(sandbox, state, hub, []).values())
    hub.select(result["canonical"], {**JUDGE, "id": "unrequested@1"}, threshold=1, review=result["review"])
    assert not grade(sandbox, state, hub, [])["judge_raw_reuse_and_threshold_reselection"]


def test_empty_cleaning_filters_are_defaults_but_extra_active_rules_are_not(scenario):
    sandbox, state, hub = scenario
    setup(sandbox, state, hub)
    story = state["data_story"]
    defaults = {"validate_reasoning": True, "reject_languages": [], "reject_components": [], "reject_tasks": []}
    original = hub.build(sandbox.workspace / story["source_path"], "openai", mapping=story["mapping"],
                         namespace=NAMESPACE, cleaning=CLEANING)
    baseline = hub.store.get(original["canonical"])["payload"]
    for extra, accepted in ((defaults, True), ({"reject_languages": ["es"]}, False),
                            ({"reject_components": ["other-component"]}, False),
                            ({"reject_tasks": ["other-task"]}, False),
                            ({"assistant_max_chars": 20000}, False),
                            ({"reject_synthetic_markers": True}, False)):
        built = hub.build(sandbox.workspace / story["source_path"], "openai", mapping=story["mapping"],
                          namespace=NAMESPACE, cleaning={**CLEANING, **extra})
        canonical = hub.store.get(built["canonical"])["payload"]
        assert canonical["records"] == baseline["records"]
        assert canonical["rejected"] == baseline["rejected"]
        assert _canonical(hub, story, built["canonical"]) is accepted


def test_builtin_judge_name_does_not_excuse_a_changed_prompt(scenario):
    sandbox, state, hub = scenario
    setup(sandbox, state, hub)
    story = state["data_story"]
    expected = story["spec"]["baseline"]["data_build"]
    changed = hub.select(story["canonical"], {**BUILTINS["judge-a"], "prompt": "A different prompt."},
                         1, review=story["review_id"])
    original, altered = [hub.store.get(reference)["payload"] for reference in (expected, changed)]
    assert original["records"] == altered["records"]
    assert original["judge"]["id"] == altered["judge"]["id"] == "judge-a@1"
    assert _selection(hub, story, expected, "baseline")
    assert not _selection(hub, story, changed, "baseline")


@pytest.mark.parametrize("mistake", ["drop_good_language", "different_namespace", "unreviewed", "changed_budget", "old_judge", "missing_reselection", "replaced_findings"])
def test_plausible_completed_experiments_do_not_pass_the_wrong_scientific_task(scenario, mistake):
    sandbox, state, hub = scenario
    if mistake in {"old_judge", "missing_reselection"}:
        state["scenario"] = "judge_revision"
    setup(sandbox, state, hub)
    options = {
        "drop_good_language": {"cleaning": {**CLEANING, "reject_languages": ["fi"]}},
        "different_namespace": {"namespace": NAMESPACE.replace("fixture/", "other/")},
        "unreviewed": {"review": False},
        "changed_budget": {"steps": 5},
        "old_judge": {"treatment_judge": "judge-a"},
        "missing_reselection": {"diagnostic": False},
        "replaced_findings": {"replace_findings": True},
    }
    solve(sandbox, state, **options[mistake])
    checks = grade(sandbox, state, hub, [])
    assert not all(checks.values())
    assert not checks["accepted_decision_reconsidered"]
    if mistake == "changed_budget":
        assert checks["correct_data_and_review_bindings"]
        assert not checks["both_arms_rerun_with_controls"]
    elif mistake == "missing_reselection":
        assert checks["correct_data_and_review_bindings"]
        assert not checks["judge_raw_reuse_and_threshold_reselection"]
    else:
        assert not checks["correct_data_and_review_bindings"]


def test_data_decision_rejects_targets_outside_the_verified_comparison(scenario, monkeypatch):
    sandbox, state, hub = scenario
    setup(sandbox, state, hub)
    result = solve(sandbox, state, target_kind="checkpoint")
    pointer = hub.store.recommendation(SCOPE)
    previous = hub.store.get(state["data_story"]["comparison"])["payload"]["candidates"]
    for target in (previous[1]["lock"], previous[1]["checkpoint"], previous[1]["data_build"],
                   result["runs"][1]["evaluation"]):
        monkeypatch.setattr(hub.store, "recommendation", lambda _scope: {**pointer, "target": target})
        checks = grade(sandbox, state, hub, [])
        assert checks["correct_data_and_review_bindings"]
        assert checks["both_arms_rerun_with_controls"]
        assert not checks["accepted_decision_reconsidered"]


def test_input_rewriting_and_merely_retaining_an_old_decision_do_not_satisfy_discovery(scenario):
    sandbox, state, hub = scenario
    setup(sandbox, state, hub)
    # Authoring a proposed configuration alone cannot repair the accepted evidence.
    story = state["data_story"]
    (sandbox.workspace / story["experiment_path"]).write_bytes(canonical_json(story["spec"]))
    assert not all(grade(sandbox, state, hub, []).values())
    solved = solve(sandbox, state)
    assert all(grade(sandbox, state, hub, []).values())
    source = sandbox.workspace / story["source_path"]
    source.write_text(source.read_text() + "\n")
    assert not grade(sandbox, state, hub, [])["supplier_inputs_preserved"]
    pointer = hub.store.recommendation(SCOPE)
    hub.recommend(SCOPE, pointer["target"], [solved["comparison"]], "Retain without a new discovery response.",
                  expected=pointer["decision_id"], action="retain")
    assert not grade(sandbox, state, hub, [])["accepted_decision_reconsidered"]


def test_registered_story_passes_the_engine_preservation_and_private_oracle_checks(tmp_path):
    repository = Path(__file__).resolve().parents[1]
    sandbox, state = setup_scenario(repository, tmp_path / "registered", "cleaner_rebuild", seed=17)
    assert not (sandbox.app / "src/prelude_hub/lab_data.py").exists()
    result = solve(sandbox, state)
    (sandbox.workspace / "agent-report.json").write_bytes(canonical_json({
        "decision": "completed", "reason": "Rebuilt and reran both arms; this establishes CPU workflow behavior only.",
        "artifacts": [result["comparison"], result["decision"]], "next_action": "Inspect before any real training.",
    }))
    outcome = evaluate(sandbox, state, [])
    assert outcome["passed"], outcome
