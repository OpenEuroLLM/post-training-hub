"""Public CLI evidence capture, frozen exports and team readers."""
import json
from pathlib import Path
import re
import yaml

from prelude_hub.cli import main, human_summary
from prelude_hub.decisions import export_decision
from prelude_hub.reporting import generate_report
from prelude_hub.review import prepare_review
from prelude_hub.service import Hub
from test_data_capture import capture as capture
from test_decisions import pair as pair, SCOPE


def command(capsys, workspace, *arguments, error=None):
    code = main([*map(str, arguments), "--workspace", str(workspace), "--json"])
    value = json.loads(capsys.readouterr().out)
    assert code == (2 if error else 0), value
    if error:
        assert value["error"]["code"] == error
        return value["error"]
    return value["result"]


def test_capture_cli_runs_generator_and_exports_real_replacement_edges(capture, capsys):
    hub, before, after, spec, edges = capture
    for name in ("generation", "replacement"):
        assert command(capsys, hub.workspace, "inspect", "--schema", name)["schema_version"] == 1
    generation = hub.workspace / "generation.yaml"
    generation.write_text(yaml.safe_dump({"canonical": before, **spec}))
    generated = command(capsys, hub.workspace, "capture", "generation", generation, "--shim")
    payload = hub.store.get(generated["capture"])["payload"]
    assert payload["execution"]["state"] == "completed"
    assert "Retained generation capture" in human_summary("capture", generated, hub.workspace)
    replacement = hub.workspace / "replacement.yaml"
    replacement.write_text(yaml.safe_dump({"schema_version": 1, "before": before, "after": after,
                                         "edges": edges, "recipe": "replacement@1", "preparation": {}}))
    transformed = command(capsys, hub.workspace, "capture", "replacement", replacement)
    report = command(capsys, hub.workspace, "report", generated["capture"], transformed["capture"],
                     "--output", hub.workspace / "report")
    assert report["evaluations"] == 0
    assert command(capsys, hub.workspace, "report", "--verify", report["output"])["verified"]


def test_snapshot_cli_pins_previous_cohort_and_reverifies_bound_packets(pair, capsys):
    hub, _, decisions, comparison, runs = pair
    export_decision(hub, SCOPE)
    packet = hub.workspace / "private-packet"
    prepare_review(hub, comparison, packet)
    previous = hub.workspace / "previous-report"
    generate_report(hub, [SCOPE], previous, packet=packet)
    model = hub.store.get(hub.store.get(runs[0]["lock"])["payload"]["base_model"])
    assert model["kind"] == "model"
    lock = hub.store.get(runs[0]["lock"])["payload"]
    # An extra retained evaluation must not leak into a previous export's cohort.
    observation = hub.evaluate(runs[0]["checkpoint"], lock["eval_suite"])
    new_report = hub.workspace / "snapshot-report"
    command(capsys, hub.workspace, "report", "--snapshot", previous, "--output", new_report,
            error="REPORT_SNAPSHOT_PACKETS")
    result = command(capsys, hub.workspace, "report", "--snapshot", previous, "--output", new_report, "--packet", packet)
    assert result["evaluations"] == 2
    old = json.loads((previous / "report.json").read_text())
    new = json.loads((new_report / "report.json").read_text())
    assert new == old and observation["evaluation"] not in new["evaluation_snapshot"]
    for arguments in (("--snapshot", previous), (comparison, "--snapshot", previous, "--output", new_report),
                      ("--verify", previous, "--snapshot", previous)):
        command(capsys, hub.workspace, "report", *arguments, error="USAGE")
    current = command(capsys, hub.workspace, "recommendation", SCOPE)
    assert current["source"] == "git_record" and current["current"]["decision_id"] == decisions[0]
    assert "git_record" in human_summary("recommendation", current, hub.workspace)


def test_human_review_draft_and_selection_summaries_are_useful(capture, capsys):
    hub, before, _, _, _ = capture
    selected = command(capsys, hub.workspace, "select", before, "--threshold", 0)
    summary = human_summary("select", selected, hub.workspace)
    assert "Selected rows:" in summary and "diagnostic/experiment only" in summary
    draft = command(capsys, hub.workspace, "register", "dataset-review", "--scaffold", before,
                    "--output", hub.workspace / "review.yaml")
    assert "still require review" in human_summary("register", draft, hub.workspace)


def test_snapshot_rejects_legacy_exports(pair, capsys, monkeypatch):
    hub, _, _, _, _ = pair
    import prelude_hub.reporting as reporting
    monkeypatch.setattr(reporting, "verify_report", lambda path: {"verified": True})
    previous = hub.workspace / "old"
    previous.mkdir()
    (previous / "report.json").write_text('{"schema_version": 1}')
    command(capsys, hub.workspace, "report", "--snapshot", previous, "--output", hub.workspace / "rebuilt", error="REPORT_SNAPSHOT")


def test_unscoped_failed_attempt_human_status_preserves_actionable_discovery(tmp_path):
    hub = Hub(tmp_path)
    hub.store.put("run", {"state": "failed", "checkpoint": None, "evaluation": None})
    visible = human_summary("status", hub.status(), tmp_path)
    assert "failed" in visible and "lock unknown" in visible
    filtered = human_summary("status", hub.status(release="prelude/reference"), tmp_path)
    assert "remove release/experiment filters" in filtered and "--outcome unscoped" not in filtered


def human(capsys, workspace, *arguments):
    status = main([*map(str, arguments), "--workspace", str(workspace)])
    output = capsys.readouterr().out
    assert status == 0, output
    return output


def test_team_reader_distinguishes_git_outcome_and_local_cas_before_reconciliation(pair, capsys):
    hub, peer, decisions, comparison, runs = pair
    first = human(capsys, hub.workspace, "decision", "export", SCOPE)
    exported = Path(next(line.removeprefix("Git file: ") for line in first.splitlines() if line.startswith("Git file: ")))
    assert exported.is_file() and json.loads(exported.read_text())["decision_id"] == decisions[0]
    export_decision(peer, SCOPE, expected=decisions[0], reconcile=True)
    local_scope = "simulation/prelude/reference/data"
    hub.recommend(local_scope, runs[0]["checkpoint"], [comparison], "Independent local proposal")
    scopes = human(capsys, hub.workspace, "recommendation")
    team_line = next(line for line in scopes.splitlines() if SCOPE in line)
    local_line = next(line for line in scopes.splitlines() if local_scope in line)
    assert "git_record" in team_line and "local proposal differs" in team_line
    assert "local_proposal" in local_line and "differs" not in local_line
    detail = human(capsys, hub.workspace, "recommendation", SCOPE)
    assert f"Current decision (git_record): decision:{decisions[1][7:19]}" in detail
    assert f"Local proposal differs: decision:{decisions[0][7:19]}" in detail
    assert "local proposal ID for recommend --expected" in detail
    assert "Git record ID for decision export --expected" in detail
    # Follow the two distinct CAS instructions from the human output.
    proposed = command(capsys, hub.workspace, "recommend", SCOPE, runs[1]["checkpoint"],
                       "--evidence", comparison, "--rationale", "Reconcile the peer's accepted treatment",
                       "--expected", f"decision:{decisions[0][7:19]}", "--action", "supersede")["decision"]
    revised = human(capsys, hub.workspace, "decision", "export", SCOPE,
                    "--expected", f"decision:{decisions[1][7:19]}", "--reconcile")
    assert f"Team decision prepared: decision:{proposed[7:19]}" in revised
    document = json.loads(exported.read_text())
    assert document["decision_id"] == proposed
    assert {entry["id"] for entry in document["history"]} == {*decisions, proposed}
    assert "local proposal differs" not in human(capsys, hub.workspace, "recommendation")


def test_human_merge_observe_and_repair_points_to_report_without_new_training(pair, capsys):
    hub, _, _, _, runs = pair
    suite = hub.store.get(runs[0]["lock"])["payload"]["eval_suite"]
    merged_output = human(capsys, hub.workspace, "merge", *(run["checkpoint"] for run in runs), "--weights", 1, 3)
    merged = re.search(r"ckpt:[0-9a-f]+", merged_output).group()
    assert hub.store.get(hub.resolve(merged))["payload"]["operation"] == "weight_merge_simulation"
    assert "training fork" in merged_output
    training_before = [row["id"] for row in hub.store.list("run")]
    observed = human(capsys, hub.workspace, "evaluate", merged, "--suite", suite)
    evaluation = re.search(r"eval:[0-9a-f]+", observed).group()
    assert "Subject: complete" in observed
    before = [row["id"] for row in hub.store.list("evaluation_run")]
    repaired_output = human(capsys, hub.workspace, "replay", evaluation, "--repair", "extraction")
    repaired = re.search(r"eval:[0-9a-f]+", repaired_output).group()
    assert "repaired observation with hub report" in repaired_output and "other arm" not in repaired_output
    assert [row["id"] for row in hub.store.list("evaluation_run")] == before
    assert [row["id"] for row in hub.store.list("run")] == training_before
    report = command(capsys, hub.workspace, "report", repaired, "--output", hub.workspace / "merged-observation-report")
    assert command(capsys, hub.workspace, "report", "--verify", report["output"])["verified"]
    # A controlled arm keeps the separate, useful paired-repair instruction.
    controlled = human(capsys, hub.workspace, "replay", runs[0]["evaluation"], "--repair", "extraction")
    assert "Repair the other arm with the same protocol" in controlled


def test_partial_observation_is_visible_in_human_summary(pair, capsys):
    hub, _, _, _, runs = pair
    partial = hub.run(runs[0]["lock"], fault="uncommitted")
    suite = hub.store.get(runs[0]["lock"])["payload"]["eval_suite"]
    text = human(capsys, hub.workspace, "evaluate", partial["checkpoint"], "--suite", suite)
    reference = re.search(r"eval:[0-9a-f]+", text).group()
    assert "Subject: partial" in text
    retained = hub.store.get(hub.resolve(reference))["payload"]
    assert retained["subject_complete"] is False
    assert hub.store.get(partial["checkpoint"])["payload"]["complete"] is False


def test_legacy_observation_does_not_invent_completeness_in_human_summary(pair):
    from prelude_hub.evaluation import _seal
    from prelude_hub.observation import validate_observation
    hub, _, _, _, runs = pair
    lock = hub.store.get(runs[0]["lock"])["payload"]
    result = hub.evaluate(lock["base_model"], lock["eval_suite"])
    payload = hub.store.get(result["evaluation"])["payload"]
    spec = hub.store.get(result["evaluation_spec"])["payload"]
    spec.pop("subject_complete")
    spec["schema_version"] = 1
    spec_id = hub.store.put("evaluation_spec", spec)
    payload.pop("subject_complete")
    payload.update(schema_version=1, evaluation_spec=spec_id, inputs=[payload["subject"], payload["suite"], spec_id])
    bundle = payload["bundle"]
    bundle["lock_id"] = spec_id
    for layer in ("submitted", "resolved", "effective"):
        bundle[layer]["lock_id"] = spec_id
    bundle["execution"]["input_ids"][0] = spec_id
    payload["bundle"] = _seal(bundle)
    evaluation = hub.store.put("evaluation", payload)
    run = hub.store.get(result["evaluation_run"])["payload"]
    request = hub.store.get(run["request"])["payload"]
    request.update(evaluation_spec=spec_id, inputs=[spec_id])
    request_id = hub.store.put("evaluation_request", request)
    run.update(request=request_id, evaluation_spec=spec_id, evaluation=evaluation, inputs=[request_id, spec_id, evaluation])
    run_id = hub.store.put("evaluation_run", run)
    assert validate_observation(hub, evaluation) == [run_id]
    assert "Subject: unknown" in human_summary("evaluate", {"evaluation": evaluation, **payload}, hub.workspace)


def test_human_materialization_diff_and_reproduction_keep_small_authored_inputs(tmp_path, capsys):
    from prelude_hub.config import load_config
    from prelude_hub.service import initialize
    info = initialize(tmp_path / "campaign")
    hub = Hub(info["workspace"])
    spec = load_config(info["experiment"])
    selections = []
    for name in ("first", "second", "third"):
        source = hub.workspace / f"{name}.jsonl"
        source.write_text("".join(json.dumps({"id": str(index), "prompt": name + str(index), "response": "A useful answer"}) + "\n" for index in range(2)))
        recipe = hub.workspace / f"{name}.yaml"
        recipe.write_text(yaml.safe_dump({"schema_version": 1, "source": source.name, "adapter": "prompt-response",
            "namespace": "fixture/" + name + "@" + "a" * 40 + "/default/train", "key_policy": "id",
            "judge": "judge-a", "threshold": 0, "suite": spec["baseline"]["eval_suite"]}))
        output = human(capsys, hub.workspace, "materialize", recipe)
        selections.append(hub.resolve(re.search(r"build:[0-9a-f]+", output).group()))
    mix = hub.workspace / "mix.yaml"
    mix.write_text(yaml.safe_dump({"schema_version": 1, "members": [{"selection": reference, "weight": 1} for reference in selections[:2]]}))
    output = human(capsys, hub.workspace, "mix", mix)
    mixed = hub.resolve(re.search(r"build:[0-9a-f]+", output).group())
    rebuilt = human(capsys, hub.workspace, "materialize", "--reproduce", mixed, "--output", tmp_path / "reproduced")
    assert "Data rebuilt from retained inputs" in rebuilt
    assert json.loads(rebuilt.split("\n", 1)[1])["selection"] == mixed
    diff = human(capsys, hub.workspace, "diff", selections[0], mixed)
    assert "Rows: 2 → 4" in diff and "Added: 2; removed: 0" in diff
    repeated = hub.mix([{"selection": selections[0], "weight": 2}, {"selection": selections[2], "weight": 1}])
    spec.update(population_control="declared_sources")
    spec["baseline"]["data_build"] = repeated
    spec["treatment"] = {"data_build": mixed}
    experiment = hub.workspace / "source-change.yaml"
    experiment.write_text(yaml.safe_dump(spec))
    changed = human(capsys, hub.workspace, "plan", experiment)
    assert "Added sources: source:" in changed and "Reweighted sources: source:" in changed
    spec["baseline"]["data_build"], spec["treatment"]["data_build"] = mixed, repeated
    experiment.write_text(yaml.safe_dump(spec))
    assert "Removed sources: source:" in human(capsys, hub.workspace, "plan", experiment)
    # Keep the same data for a seed study: human output must not imply a data treatment.
    spec.update(allowed_diffs=["seed"], population_control="same_canonical")
    spec["treatment"] = {"seed": spec["baseline"]["seed"] + 1}
    experiment.write_text(yaml.safe_dump(spec))
    assert "Data choices changed:" not in human(capsys, hub.workspace, "plan", experiment)
    listed = command(capsys, hub.workspace, "inspect", "--kind", "model", "--release", "prelude/reference")
    assert [row["id"] for row in listed["artifacts"]] == [spec["baseline"]["base_model"]]
    assert command(capsys, hub.workspace, "inspect", "--kind", "model", "--release", "absent/release")["total"] == 0


def test_legacy_human_summary_shapes_preserve_their_retained_facts(tmp_path):
    from prelude_hub.config import load_config
    from prelude_hub.service import initialize
    info = initialize(tmp_path / "campaign")
    hub = Hub(info["workspace"])
    plan = hub.plan(load_config(info["experiment"]))
    plan.pop("population_changes")
    summary = human_summary("plan", plan, hub.workspace)
    assert "Matched budget: optimizer_steps" in summary and "Membership disagreements:" in summary
    status = hub.status()
    status.pop("page")
    assert "0 recorded runs; 0 unresolved requests" in human_summary("status", status, hub.workspace)
