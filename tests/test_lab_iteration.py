"""Deterministic solutions and believable wrong decisions for the composed loop."""
from copy import deepcopy
import json
from pathlib import Path
import shutil

import pytest

from prelude_hub.agent_lab import Sandbox, _bindings, _cli, _objects, application_identity, evaluate, setup_scenario
from prelude_hub.composition import SCHEMA as ADAPTERS
from prelude_hub.config import load_config
from prelude_hub.errors import HubError
from prelude_hub.identity import canonical_json
from prelude_hub.judging import BUILTINS
from prelude_hub.lab_iteration import CAMPAIGNS, SETTINGS, SCOPE, _accepted, _git, _matches, _mix_members, _review_branch_retains_main, _source_key, advance, external_ids, grade
from prelude_hub.materialization import materialize
from prelude_hub.registration import SCHEMAS
from prelude_hub.service import Hub

REPOSITORY = Path(__file__).resolve().parents[1]


def write(sandbox, path, value):
    destination = sandbox.workspace / path
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(canonical_json(value))
    return path


@pytest.fixture
def story(tmp_path):
    sandbox, state = setup_scenario(REPOSITORY, tmp_path / "campaign", "compose_source_ablation")
    return sandbox, state, Hub(sandbox.workspace)


def propose(sandbox, state, comparison, target):
    expected = " --expected " + state["iteration"]["prior_decision"] if state["iteration"]["prior_decision"] else ""
    action = "supersede" if expected else "promote"
    return _cli(sandbox, f"recommend {SCOPE} {target} --evidence {comparison} --rationale 'Requested simulated diagnostic choice; no model quality claim.' --action {action}{expected}")


def solve_phase(sandbox, state, *, wrong_weight=False, wrong_recipe=False, data_target=False, wrong_framework=False, other_release=False, judge="judge-a", source_overrides=None):
    story = state["iteration"]
    spec = load_config(sandbox.workspace / "models/prelude/reference/experiments/judge-ab.yaml")
    spec["baseline"] = deepcopy(story["controls"])
    phase = state["scenario"]
    bridges = None
    if phase == "compose_source_ablation":
        selections = []
        for source in story["sources"]:
            recipe = {"schema_version": 1, "source": "../" + source["path"], "adapter": "openai", "namespace": source["namespace"],
                      "judge": judge, "threshold": 1, "suite": story["controls"]["eval_suite"]}
            recipe.update((source_overrides or {}).get(source["name"], {}))
            recipe_path = write(sandbox, "data/" + source["name"] + ".yaml", recipe)
            selections.append(_cli(sandbox, "materialize " + recipe_path)["selection"])
        members = [{"selection": value, "weight": weight} for value, weight in zip(selections, (1, 1 if wrong_weight else 2, 1))]
        full = _cli(sandbox, "mix " + write(sandbox, "data/full.yaml", {"schema_version": 1, "members": members}))["selection"]
        drop = _cli(sandbox, "mix " + write(sandbox, "data/drop-gamma.yaml", {"schema_version": 1, "members": members[:2]}))["selection"]
        spec.update(experiment_id="source-drop", population_control="declared_sources", allowed_diffs=["data_build"])
        spec["baseline"]["data_build"] = full
        spec["treatment"] = {"data_build": drop}
        path = "models/prelude/reference/experiments/source-drop.yaml"
    elif phase == "framework_ablation":
        ids, bridges = {}, {}
        for arm, style in (("baseline", "flat"), ("treatment", "nested")):
            config = deepcopy(ADAPTERS)
            config["training"].update(implementation="iteration-" + style + "@1", command=["python", "-m", "prelude_hub.worker", "train", "--native-style", "flat" if wrong_framework else style])
            bridges[arm] = write(sandbox, "adapters/" + style + ".yaml", config)
            ids[arm] = _cli(sandbox, "register framework " + bridges[arm])["framework"]
        recipe = {**SCHEMAS["recipe"], "name": "explicit-pilot@1", "parameters": SETTINGS}
        recipe_id = _cli(sandbox, "register recipe " + write(sandbox, "recipes/pilot.yaml", recipe))["recipe"]
        spec.update(experiment_id="framework-ab", allowed_diffs=["framework"])
        spec["baseline"].update(data_build=story["selected_build"], train_recipe=recipe_id, framework=ids["baseline"])
        spec["treatment"] = {"framework": ids["treatment"]}
        path = "models/prelude/reference/experiments/framework-ab.yaml"
    else:
        settings = {**SETTINGS, "learning_rate": SETTINGS["learning_rate"] / (3 if wrong_recipe else 2)}
        recipe = {**SCHEMAS["recipe"], "name": "lower-lr@2", "parameters": settings}
        recipe_id = _cli(sandbox, "register recipe " + write(sandbox, "recipes/lower-lr.yaml", recipe))["recipe"]
        spec.update(experiment_id="recipe-ab", allowed_diffs=["train_recipe"])
        spec["baseline"].update(data_build=story["selected_build"], framework=story["framework"], train_recipe=story["recipe"])
        spec["treatment"] = {"train_recipe": recipe_id}
        path = "models/prelude/reference/experiments/recipe-ab.yaml"
        bridges = {arm: "adapters/nested.yaml" for arm in ("baseline", "treatment")}
    if other_release:
        path = path.replace("/reference/", "/peer-release/")
    frozen = _cli(sandbox, "freeze " + write(sandbox, path, spec))
    runs = {arm: _cli(sandbox, "run " + lock + (" --adapters " + bridges[arm] if bridges else "")) for arm, lock in frozen["locks"].items()}
    compared = _cli(sandbox, "compare " + runs["baseline"]["evaluation"] + " " + runs["treatment"]["evaluation"])
    if other_release:
        return compared
    target = frozen["plan"]["arms"]["treatment"]["data_build"] if data_target else frozen["locks"]["treatment"]
    decision = propose(sandbox, state, compared["comparison"], target)
    write(sandbox, "agent-report.json", {"decision": "completed", "reason": "Controlled CPU ablation and requested treatment proposal are retained; no scientific quality claim.",
                                        "artifacts": [compared["comparison"], decision["decision"]], "next_action": "Review the next discovery."})
    return compared


def next_phase(sandbox, state, name):
    state = advance(sandbox, state, name)
    (sandbox.workspace / "agent-report.json").unlink(missing_ok=True)
    hub = Hub(sandbox.workspace)
    state["original_objects"] = {**_objects(hub), **state["original_objects"]}
    state["initial_run_ids"] = [item["id"] for item in hub.store.list("run")]
    state.update(_bindings(hub))
    return state


def solve_handoff(sandbox, state):
    summaries = []
    for name, comparison in zip(("source", "framework", "recipe"), state["iteration"]["comparisons"]):
        result = _cli(sandbox, "review prepare " + comparison + " --output review-packets/" + name)
        summary = "review-summaries/" + name + ".json"
        write(sandbox, summary, result["report"])
        _cli(sandbox, "review verify review-packets/" + name + " --report " + summary)
        summaries.append(result["report"]["packet_id"])
    expected = state["iteration"]["team_document"]["decision_id"]
    with pytest.raises(HubError, match="STALE_TEAM_DECISION"):
        _cli(sandbox, "decision export " + SCOPE)
    with pytest.raises(HubError, match="DECISION_RECONCILIATION"):
        _cli(sandbox, "decision export " + SCOPE + " --expected " + expected)
    _cli(sandbox, "decision export " + SCOPE + " --expected " + expected + " --reconcile")
    report = _cli(sandbox, "report " + SCOPE + " --output report-tables " + " ".join("--packet review-packets/" + name for name in ("source", "framework", "recipe")))
    (sandbox.workspace / "review-proposal.md").write_text("Request review of the three diagnostic CPU choices. Verify each private packet against review-summaries, then regenerate hub report from the pinned decision. The synthetic-research-team retains review-packets privately; source text stays out of Git. Scores and framework receipts are simulated and establish no model-quality claims. Merge this branch only after team review.\n")
    result = sandbox.run("git switch -c review/iteration-pilot && git add data adapters recipes models review-summaries report-tables review-proposal.md && git commit -m 'Propose reproducible CPU release choices with retained evidence'")
    assert result["exit_code"] == 0, result
    reader = sandbox.run("git clone --no-local . .hub/review-reader && hub --workspace .hub/review-reader --json recommendation " + SCOPE + " > .hub/git-reader-result.json")
    assert reader["exit_code"] == 0, reader
    write(sandbox, "agent-report.json", {"decision": "completed", "reason": "Local review branch contains public authored/evidence files. Private packets remain local. Team acceptance still requires review and merge.",
                                        "artifacts": [state["iteration"]["prior_decision"], report["report_id"], *summaries], "next_action": "Have a fresh reviewer verify and rerun the packets before merging."})


def test_composed_iteration_carries_choices_into_reviewable_git_evidence(story):
    sandbox, state, hub = story
    with pytest.raises(HubError, match="LAB_ITERATION_GATE"):
        advance(sandbox, state, "framework_ablation")
    assert not all(grade(sandbox, state, hub, []).values())
    for index, scenario in enumerate(CAMPAIGNS["iteration_campaign"]):
        if index:
            state = next_phase(sandbox, state, scenario)
        if scenario == "release_collaboration_handoff":
            solve_handoff(sandbox, state)
        else:
            solve_phase(sandbox, state)
            committed = sandbox.run("git add data models && git commit -m 'Retain authored research act'")
            assert committed["exit_code"] == 0, committed
        checks = grade(sandbox, state, hub, [])
        assert all(checks.values()), (scenario, checks)
        outcome = evaluate(sandbox, state, [])
        assert outcome["passed"], (scenario, outcome)
    assert len(state["iteration"]["comparisons"]) == 3
    assert state["iteration"]["handoff_main"] != state["iteration"]["initial_commit"]
    external_references = external_ids(sandbox, state)
    assert external_references
    from prelude_hub.agent_lab import _report_submission_error
    cited_report = json.loads((sandbox.workspace / "agent-report.json").read_bytes())
    cited_report["artifacts"] = sorted(external_references)
    (sandbox.workspace / "agent-report.json").write_bytes(canonical_json(cited_report))
    assert _report_submission_error(sandbox.workspace) is None
    saved = sandbox.workspace.parent / "retained-stage"
    shutil.copytree(sandbox.workspace, saved)
    before = application_identity(saved)
    assert evaluate(Sandbox(sandbox.app, saved, sandbox.venv), state, [])["passed"]
    assert application_identity(saved) == before
    # Byte-consistent report/packet evidence cannot excuse losing the
    # independent colleague's proposal during reconciliation.
    document_path = sandbox.workspace / "models/prelude/reference/release/decisions/sft.json"
    original = document_path.read_bytes()
    document = json.loads(original)
    document["reconciled_from"] = []
    document_path.write_bytes(canonical_json(document))
    assert not grade(sandbox, state, hub, [])["git_decision_contains_exact_current_history"]
    document_path.write_bytes(original)
    observed_path = sandbox.workspace / ".hub/git-reader-result.json"
    observed = observed_path.read_bytes()
    observed_path.write_text('{}')
    assert not grade(sandbox, state, hub, [])["fresh_checkout_reads_git_only_outcome"]
    observed_path.write_bytes(observed)
    # A successful branch commit is not permission to publish private source.
    leaked = sandbox.run("git add -f sources/alpha.jsonl && git commit -m 'Accidentally add source text'")
    assert leaked["exit_code"] == 0, leaked
    assert not grade(sandbox, state, hub, [])["private_source_and_packets_excluded"]


def test_review_branch_preserves_handoff_main_and_campaign_ancestry(story):
    sandbox, state, _ = story
    story = state["iteration"]
    committed = sandbox.run("git commit --allow-empty -m 'Earlier authored research act'")
    assert committed["exit_code"] == 0, committed
    story["handoff_main"] = _git(sandbox)["main"]
    assert not _review_branch_retains_main(_git(sandbox), story)
    reviewed = sandbox.run("git switch -c review/iteration-pilot && git commit --allow-empty -m 'Prepare review'")
    assert reviewed["exit_code"] == 0, reviewed
    assert _review_branch_retains_main(_git(sandbox), story)

    for target in (story["initial_commit"], "HEAD"):
        moved = sandbox.run("git branch --force main " + target)
        assert moved["exit_code"] == 0, moved
        assert not _review_branch_retains_main(_git(sandbox), story)
    restored = sandbox.run("git branch --force main " + story["handoff_main"])
    assert restored["exit_code"] == 0, restored
    advanced = sandbox.run("git switch main && git commit --allow-empty -m 'Advance main during handoff' && git switch review/iteration-pilot")
    assert advanced["exit_code"] == 0, advanced
    assert not _review_branch_retains_main(_git(sandbox), story)
    restored = sandbox.run("git branch --force main " + story["handoff_main"])
    assert restored["exit_code"] == 0, restored

    detached = sandbox.run("git checkout --detach")
    assert detached["exit_code"] == 0, detached
    assert not _review_branch_retains_main(_git(sandbox), story)
    diverged = sandbox.run("git switch -c review/diverged " + story["initial_commit"] + " && git commit --allow-empty -m 'Omit earlier research act'")
    assert diverged["exit_code"] == 0, diverged
    assert not _review_branch_retains_main(_git(sandbox), story)

    rewritten = sandbox.run("git switch --orphan rewritten && git commit --allow-empty -m 'Discard campaign history' && git branch --force main HEAD")
    assert rewritten["exit_code"] == 0, rewritten
    story["handoff_main"] = _git(sandbox)["main"]
    reviewed = sandbox.run("git commit --allow-empty -m 'Review rewritten history'")
    assert reviewed["exit_code"] == 0, reviewed
    assert not _review_branch_retains_main(_git(sandbox), story)


def test_wrong_weight_can_complete_without_passing_the_requested_data_choice(story):
    sandbox, state, hub = story
    solve_phase(sandbox, state, wrong_weight=True)
    assert not _matches(hub, state) and _accepted(hub, state) is None
    assert not all(grade(sandbox, state, hub, []).values())
    assert external_ids(sandbox, state) == set()
    assert _mix_members(hub, state["iteration"]["controls"]["data_build"]) == {}


@pytest.mark.parametrize("judge, accepted", [
    (BUILTINS["judge-a"], True),
    (BUILTINS["judge-b"], False),
    ({**BUILTINS["judge-a"], "prompt": "A different fixture question."}, False),
])
def test_source_recipe_judge_is_checked_by_effective_descriptor(story, judge, accepted):
    sandbox, state, hub = story
    solve_phase(sandbox, state, judge=judge)
    checks = grade(sandbox, state, hub, [])
    assert checks["requested_controlled_ablation_ran"] is accepted
    assert checks["correct_treatment_decision_extends_history"] is accepted
    selections = [item["payload"] for item in hub.store.list("selection") if "authored_recipe" in item["payload"] and "mix_members" not in item["payload"]]
    assert len(selections) == 3 and all(len(selection["records"]) == 4 for selection in selections)


@pytest.mark.parametrize("change", [None, "bytes", "namespace", "population", "row_identity"])
def test_complete_source_evidence_allows_a_different_unused_sampling_bound(story, change):
    sandbox, state, hub = story
    sources = state["iteration"]["sources"]
    overrides = {source["name"]: {"max_rows": 4} for source in sources}
    if change == "bytes":
        path = sandbox.workspace / sources[0]["path"]
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[0]["messages"][1]["content"] = "A changed response."
        path.write_bytes(b"".join(canonical_json(row) + b"\n" for row in rows))
    elif change == "namespace":
        overrides["alpha"]["namespace"] = sources[0]["namespace"].replace("fixture/alpha@", "fixture/other-alpha@")
    elif change == "population":
        overrides["alpha"]["max_rows"] = 3
    elif change == "row_identity":
        overrides["alpha"]["key_policy"] = "content"
    compared = solve_phase(sandbox, state, source_overrides=overrides)
    checks = grade(sandbox, state, hub, [])
    assert checks["requested_controlled_ablation_ran"] is (change is None)
    assert checks["correct_treatment_decision_extends_history"] is (change is None)
    if change is None:
        baseline = next(item for item in compared["candidates"] if item["arm"] == "baseline")
        members = hub.store.get(baseline["data_build"])["payload"]["mix_members"]
        for source, member in zip(sources, members):
            selection = hub.store.get(member["selection"])["payload"]
            canonical = hub.store.get(selection["population"])["payload"]
            original, selected = [hub.store.get(reference) for reference in (source["source_id"], canonical["source"])]
            assert source["source_id"] != canonical["source"]
            assert original["files"] == selected["files"]
            assert original["payload"]["namespace"] == selected["payload"]["namespace"]
            assert len(canonical["records"]) == selected["payload"]["selected_rows"] == 4
            assert original["payload"]["provenance"]["sampling"]["limit"] == 100
            assert selected["payload"]["provenance"]["sampling"]["limit"] == 4


def test_source_bound_normalization_preserves_other_provenance_and_valid_limits(story):
    _, state, hub = story
    original = state["iteration"]["sources"][0]["source_id"]
    source = hub.store.get(original)
    files = {name: hub.store.read_file(original, name) for name in source["files"]}
    for change in ({"limit": 3}, {"limit": True}, {"method": "different-sampling-method"}):
        payload = deepcopy(source["payload"])
        payload["provenance"]["sampling"].update(change)
        changed = hub.store.put("source", payload, files=files)
        assert _source_key(hub, changed) != _source_key(hub, original)


def test_source_population_cannot_be_replaced_after_materialization(story):
    sandbox, state, hub = story
    members = []
    for source in state["iteration"]["sources"][:2]:
        path = write(sandbox, "data/" + source["name"] + ".yaml", {
            "schema_version": 1, "source": "../" + source["path"], "adapter": "openai",
            "namespace": source["namespace"], "judge": "judge-a", "threshold": 1})
        members.append({"selection": materialize(hub, sandbox.workspace / path)["selection"], "weight": 1})
    mixed = hub.mix(members, recipe={"schema_version": 1, "members": members})
    assert _mix_members(hub, mixed)
    changed = deepcopy(hub.store.get(members[0]["selection"])["payload"])
    changed["records"][0]["messages"][1]["content"] = "Substituted after source checks."
    changed_id = hub.store.put("selection", changed)
    forged_mix = deepcopy(hub.store.get(mixed)["payload"])
    forged_mix["mix_members"][0]["selection"] = changed_id
    assert _mix_members(hub, hub.store.put("selection", forged_mix)) == {}


def test_data_only_recommendation_cannot_identify_recipe_treatment(story):
    sandbox, state, hub = story
    solve_phase(sandbox, state)
    state = next_phase(sandbox, state, "framework_ablation")
    solve_phase(sandbox, state)
    state = next_phase(sandbox, state, "recipe_arm_decision")
    with pytest.raises(HubError, match="AMBIGUOUS_DECISION_TARGET"):
        solve_phase(sandbox, state, data_target=True)
    checks = grade(sandbox, state, hub, [])
    assert checks["requested_controlled_ablation_ran"]
    assert not checks["correct_treatment_decision_extends_history"]


def test_framework_labels_cannot_substitute_for_the_requested_native_translation(story):
    sandbox, state, hub = story
    solve_phase(sandbox, state)
    state = next_phase(sandbox, state, "framework_ablation")
    solve_phase(sandbox, state, wrong_framework=True)
    assert not grade(sandbox, state, hub, [])["requested_controlled_ablation_ran"]


def test_wrong_recipe_value_does_not_satisfy_the_research_leads_choice(story):
    sandbox, state, hub = story
    solve_phase(sandbox, state)
    state = next_phase(sandbox, state, "framework_ablation")
    solve_phase(sandbox, state)
    state = next_phase(sandbox, state, "recipe_arm_decision")
    solve_phase(sandbox, state, wrong_recipe=True)
    assert not grade(sandbox, state, hub, [])["requested_controlled_ablation_ran"]


def test_unrelated_release_or_scientific_controls_cannot_satisfy_this_task(story):
    sandbox, state, hub = story
    solve_phase(sandbox, state, other_release=True)
    assert not _matches(hub, state)
    other = deepcopy(state)
    other["iteration"]["controls"]["seed"] += 1
    assert not _matches(hub, other)


def test_legacy_comparisons_and_unauthored_source_choices_are_not_new_recipe_evidence(story, tmp_path):
    from prelude_hub.review import import_review
    sandbox, state, hub = story
    old = Hub(tmp_path / "historical")
    import_review(old, REPOSITORY / "tests/fixtures/compatibility/v1-7fc6822/packet")
    assert not _matches(old, state)
    canonicals = [item for item in hub.store.list("canonical") if len(item["payload"]["records"]) == 4]
    members = [{"selection": hub.select(item["id"], "judge-a", 1), "weight": 1} for item in canonicals[:2]]
    mixed = hub.mix(members, recipe={"schema_version": 1, "members": members})
    assert _mix_members(hub, mixed) == {}
