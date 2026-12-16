"""Acceptance cannot be inferred from summaries, subset trials or mixed candidates."""
from copy import deepcopy
import json
import os
from pathlib import Path
import runpy
import subprocess
from types import SimpleNamespace

import pytest

from prelude_hub import agent_lab as lab
from prelude_hub import lab_matrix as matrix
from prelude_hub.errors import HubError
from prelude_hub.identity import canonical_json, digest, bytes_digest

REPOSITORY = Path(__file__).resolve().parents[1]
OUTCOME = {"passed": True, "checks": {"real_predicate": True}}
BUDGET = {"max_turns": 48, "max_tool_calls": 96}


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(canonical_json(value))


@pytest.fixture
def candidate(monkeypatch):
    value = {"source_commit": "a" * 40, "application_snapshot": digest({}),
             "scientific_identity": {"code_digest": "test-code", "dependency_digest": "test-deps"},
             "evaluator_digest": lab.EVALUATOR_DIGEST, "catalog_digest": digest(matrix.catalog()),
             "scenario_version": lab.SCENARIO_VERSION, "evaluator_version": lab.EVALUATOR_VERSION}
    value["candidate_id"] = digest({key: item for key, item in value.items() if key != "source_commit"})
    monkeypatch.setattr(matrix, "candidate_snapshot", lambda _: deepcopy(value))
    return value


def actor(directory, scenario, model, seed, candidate, oracle="oracle.json"):
    (directory / "app").mkdir(parents=True, exist_ok=True)
    workspace = directory / "evaluated-workspaces" / scenario
    workspace.mkdir(parents=True, exist_ok=True)
    state = {**candidate, "scenario": scenario, "seed": seed, "scenario_digest": lab._scenario_digest(scenario)}
    write(directory / oracle, state)
    return {**state, "requested_model": model, "provider_model": model.upper(), "status": "completed",
            "outcome": deepcopy(OUTCOME), "budget": dict(BUDGET), "turns_used": 1, "tool_calls_used": 0,
            "transcript": [{"model_turn": 1, "tool_calls_requested": 0, "status": "completed"}],
            "evaluation_snapshot": {"path": "evaluated-workspaces/" + scenario, "digest": digest({})}}


def retained_matrix(root, candidate):
    cells = matrix.required_cells([42])
    manifest = {"schema_version": 2, "candidate": deepcopy(candidate), "seeds": [42], "cells": cells, "budget": dict(BUDGET)}
    manifest["matrix_id"] = digest(manifest)
    write(root / "matrix.json", manifest)
    for cell in cells:
        base = root / "cells" / cell["id"][7:]
        name, model, seed = cell["scenario"], cell["model"], cell["seed"]
        if name == "review_handoff":
            author = actor(base / "author", "review_author", model, seed, candidate)
            reviewer = actor(base / "reviewer", "review_reviewer", cell["reviewer_model"], seed, candidate)
            write(base / "author-report.json", author)
            write(base / "reviewer-report.json", reviewer)
            report = {**candidate, "scenario": name, "seed": seed, "requested_model": model, "provider_model": model,
                      "status": "completed", "outcome": deepcopy(OUTCOME), "actors": [author, reviewer],
                      "reviewer_requested_model": cell["reviewer_model"], "reviewer_provider_model": cell["reviewer_model"],
                      "scenario_digest": digest([lab._scenario_digest("review_author"), lab._scenario_digest("review_reviewer")])}
        elif name in matrix.catalog()["campaigns"]:
            sequence = matrix.catalog()["campaigns"][name]
            acts = [actor(base, scenario, model, seed, candidate, f"act-{index + 1}-oracle.json")
                    for index, scenario in enumerate(sequence)]
            for index, report in enumerate(acts):
                write(base / f"act-{index + 1}-report.json", report)
            report = {**candidate, "scenario": name, "seed": seed, "requested_model": model, "provider_model": model,
                      "status": "completed", "outcome": deepcopy(OUTCOME), "acts": acts,
                      "scenario_digest": digest({"acts": [lab._scenario_digest(scenario) for scenario in sequence]})}
        else:
            report = actor(base, name, model, seed, candidate)
        write(base / "report.json", report)
    return manifest


def test_plan_covers_every_core_story_both_models_and_review_directions():
    cells = matrix.required_cells([73, 42])
    assert cells == matrix.required_cells([42, 73])
    assert len({cell["id"] for cell in cells}) == len(cells)
    for model in matrix.MODELS:
        for seed in (42, 73):
            relevant = [cell for cell in cells if cell["model"] == model and cell["seed"] == seed]
            assert {cell["scenario"] for cell in relevant} == ((set(lab.STANDALONE_SCENARIOS) - {"review_author"})
                | set(matrix.catalog()["campaigns"]) | {"review_handoff"})
            handoff = next(cell for cell in relevant if cell["scenario"] == "review_handoff")
            assert handoff["reviewer_model"] == next(item for item in matrix.MODELS if item != model)
    assert matrix.catalog()["scenarios"] == lab.SCENARIOS


@pytest.mark.parametrize("seeds", [None, [], (), [42, 42], [True], [-1], [2**31], ["42"]])
def test_task_seeds_are_explicit_distinct_bounded_integers(seeds):
    with pytest.raises(HubError, match="LAB_MATRIX"):
        matrix.required_cells(seeds)


def test_complete_matrix_regrades_every_actor_ignoring_forged_summary(tmp_path, candidate, monkeypatch):
    manifest = retained_matrix(tmp_path, candidate)
    seen = []
    def regrade(sandbox, state, transcript):
        seen.append((sandbox.workspace, state["scenario"]))
        assert sandbox.workspace.name == state["scenario"]
        return deepcopy(OUTCOME)
    monkeypatch.setattr(lab, "evaluate", regrade)
    write(tmp_path / "summary.json", {"all_passed": False, "required_cells": 0})
    result = matrix.verify_matrix(REPOSITORY, tmp_path)
    assert result["all_passed"] and result["passed_cells"] == len(manifest["cells"])
    assert result["inference_repeated"] is False and result["provider_seeded_determinism"] is False
    expected = sum(2 if cell["scenario"] == "review_handoff" else
                   len(matrix.catalog()["campaigns"].get(cell["scenario"], [None])) for cell in manifest["cells"])
    assert len(seen) == expected
    # Git commit is provenance. An evidence-only commit does not alter material pins.
    candidate["source_commit"] = "b" * 40
    assert matrix.verify_matrix(REPOSITORY, tmp_path)["all_passed"]


@pytest.mark.parametrize("scenario", ["late_schema", "release_campaign", "review_handoff"])
@pytest.mark.parametrize("change", ["missing_budget", "different_budget", "turn_count", "tool_count", "unrecorded_tool"])
def test_matrix_rejects_inconsistent_budget_accounting_for_every_actor(tmp_path, candidate, monkeypatch, scenario, change):
    manifest = retained_matrix(tmp_path, candidate)
    cell = next(item for item in manifest["cells"] if item["scenario"] == scenario)
    base = tmp_path / "cells" / cell["id"][7:]
    report = json.loads((base / "report.json").read_bytes())
    child = report if scenario == "late_schema" else report["acts" if scenario == "release_campaign" else "actors"][0]
    if change == "missing_budget":
        child.pop("budget")
    elif change == "different_budget":
        child["budget"]["max_tool_calls"] += 1
    elif change == "turn_count":
        child["turns_used"] += 1
    elif change == "tool_count":
        child["tool_calls_used"] += 1
    else:
        child["transcript"][0]["tool_calls_requested"] = 1
    if scenario != "late_schema":
        write(base / ("act-1-report.json" if scenario == "release_campaign" else "author-report.json"), child)
    write(base / "report.json", report)
    monkeypatch.setattr(lab, "evaluate", lambda *args: deepcopy(OUTCOME))
    result = matrix.verify_matrix(REPOSITORY, tmp_path)
    assert not next(item for item in result["results"] if item["id"] == cell["id"])["passed"]


def usage_report():
    return {"status": "completed", "turns_used": 2, "tool_calls_used": 2, "transcript": [
        {"model_turn": 1, "tool_calls_requested": 2, "status": "completed"},
        {"turn": 1, "command": "true", "result": {"exit_code": 0}},
        {"turn": 1, "tool_error": {"error": "invalid tool arguments"}},
        {"model_turn": 2, "tool_calls_requested": 0, "status": "completed"},
    ]}


def test_usage_counts_failures_and_final_turn_without_efficiency_scoring():
    report = usage_report()
    assert matrix._usage_matches(report, {"max_turns": 2, "max_tool_calls": 2})
    assert matrix._usage_matches(report, BUDGET)
    unavailable = {"status": "unavailable", "turns_used": 1, "tool_calls_used": 0,
                   "transcript": [{"model_turn": 1, "model_error": {"code": "offline"}}]}
    assert matrix._usage_matches(unavailable, BUDGET)
    limited = usage_report()
    limited.update(status="tool_limit", turns_used=1)
    limited["transcript"].pop()
    limited["transcript"][0]["tool_calls_requested"] = 3
    assert matrix._usage_matches(limited, {"max_turns": 2, "max_tool_calls": 2})
    assert not matrix._usage_matches(limited, BUDGET)


@pytest.mark.parametrize("change", ["missing", "not_list", "not_entry", "out_of_order", "bool_turn", "wrong_tool_turn",
                                   "tool_before_turn", "unknown_entry", "negative_calls", "missing_requested",
                                   "too_many_calls", "bool_count", "too_many_turns", "over_budget", "unused_requested"])
def test_usage_rejects_missing_malformed_and_over_budget_transcripts(change):
    report = usage_report()
    budget = dict(BUDGET)
    if change == "missing":
        report.pop("transcript")
    elif change == "not_list":
        report["transcript"] = {}
    elif change == "not_entry":
        report["transcript"][0] = None
    elif change == "out_of_order":
        report["transcript"][0]["model_turn"] = 2
    elif change == "bool_turn":
        report["transcript"][0]["model_turn"] = True
    elif change == "wrong_tool_turn":
        report["transcript"][1]["turn"] = 2
    elif change == "tool_before_turn":
        report["transcript"] = report["transcript"][1:]
    elif change == "unknown_entry":
        report["transcript"].append({"other": True})
    elif change == "negative_calls":
        report["transcript"][0]["tool_calls_requested"] = -1
    elif change == "missing_requested":
        report["transcript"][0].pop("tool_calls_requested")
    elif change == "too_many_calls":
        report["transcript"][0]["tool_calls_requested"] = 1
    elif change == "bool_count":
        report["turns_used"] = True
    elif change == "too_many_turns":
        budget["max_turns"] = 1
    elif change == "over_budget":
        budget["max_tool_calls"] = 1
    else:
        report["transcript"][0]["tool_calls_requested"] = 3
    assert not matrix._usage_matches(report, budget)


def test_legacy_matrix_never_receives_invented_budget_metadata(tmp_path, candidate, monkeypatch):
    candidate["evaluator_version"] = 4
    manifest = retained_matrix(tmp_path, candidate)
    manifest["schema_version"] = 1
    manifest.pop("budget")
    manifest["matrix_id"] = digest({key: value for key, value in manifest.items() if key != "matrix_id"})
    write(tmp_path / "matrix.json", manifest)
    def remove_metadata(value):
        for key in ("budget", "turns_used", "tool_calls_used"):
            value.pop(key, None)
        if "transcript" in value:
            value["transcript"] = []
        for actor in value.get("actors", []) + value.get("acts", []):
            remove_metadata(actor)
    for path in tmp_path.glob("cells/**/*report.json"):
        report = json.loads(path.read_bytes())
        remove_metadata(report)
        write(path, report)
    before = lab.application_identity(tmp_path)
    monkeypatch.setattr(lab, "evaluate", lambda *args: deepcopy(OUTCOME))
    assert matrix.verify_matrix(REPOSITORY, tmp_path)["all_passed"]
    assert lab.application_identity(tmp_path) == before
    manifest["candidate"]["evaluator_version"] = 5
    manifest["matrix_id"] = digest({key: value for key, value in manifest.items() if key != "matrix_id"})
    write(tmp_path / "matrix.json", manifest)
    with pytest.raises(HubError, match="explicit positive turn"):
        matrix.verify_matrix(REPOSITORY, tmp_path)


@pytest.mark.parametrize("change", ["missing", "empty", "mixed_app", "mixed_science", "wrong_model", "wrong_seed",
                                   "forged_boolean", "failed_check", "empty_checks", "incomplete", "wrong_scenario", "wrong_digest",
                                   "no_snapshot", "escaped_snapshot", "workspace_bytes", "application_bytes", "regrade_failure", "regrade_changed"])
def test_each_trial_requires_complete_original_and_regraded_evidence(tmp_path, candidate, monkeypatch, change):
    manifest = retained_matrix(tmp_path, candidate)
    cell = next(item for item in manifest["cells"] if item["scenario"] == "late_schema")
    base = tmp_path / "cells" / cell["id"][7:]
    path = base / "report.json"
    report = json.loads(path.read_bytes())
    monkeypatch.setattr(lab, "evaluate", lambda *args: deepcopy(OUTCOME))
    if change == "missing":
        path.unlink()
    elif change == "empty":
        path.write_text("[]")
    else:
        if change == "mixed_app":
            report["application_snapshot"] = "other"
        if change == "mixed_science":
            report["scientific_identity"] = {}
        if change == "wrong_model":
            report["provider_model"] = "substituted"
        if change == "wrong_seed":
            report["seed"] = True
        if change == "forged_boolean":
            report["outcome"]["passed"] = 1
        if change == "failed_check":
            report["outcome"]["checks"]["real_predicate"] = False
        if change == "empty_checks":
            report["outcome"]["checks"] = {}
        if change == "incomplete":
            report["status"] = "incomplete"
        if change == "wrong_scenario":
            report["scenario"] = "first_ablation"
        if change == "wrong_digest":
            report["scenario_digest"] = "old-oracle"
        if change == "no_snapshot":
            report.pop("evaluation_snapshot")
        if change == "escaped_snapshot":
            report["evaluation_snapshot"]["path"] = "../private"
        if change == "workspace_bytes":
            (base / report["evaluation_snapshot"]["path"] / "changed").write_text("post-grade")
        if change == "application_bytes":
            (base / "app/changed").write_text("post-grade")
        if change == "regrade_failure":
            monkeypatch.setattr(lab, "evaluate", lambda *args: {"passed": False})
        if change == "regrade_changed":
            monkeypatch.setattr(lab, "evaluate", lambda *args: {**OUTCOME, "extra": "different"})
        write(path, report)
    # A forged high-level success does not replace a missing or invalid cell.
    write(tmp_path / "summary.json", {"all_passed": True})
    result = matrix.verify_matrix(REPOSITORY, tmp_path)
    assert not result["all_passed"]
    assert not next(item for item in result["results"] if item["id"] == cell["id"])["passed"]


@pytest.mark.parametrize("scenario,mutation", [("review_handoff", "partial"), ("review_handoff", "child"),
                                                ("release_campaign", "partial"), ("release_campaign", "child")])
def test_nested_evidence_must_match_embedded_complete_actors(tmp_path, candidate, monkeypatch, scenario, mutation):
    manifest = retained_matrix(tmp_path, candidate)
    cell = next(item for item in manifest["cells"] if item["scenario"] == scenario)
    base = tmp_path / "cells" / cell["id"][7:]
    report = json.loads((base / "report.json").read_bytes())
    key = "actors" if scenario == "review_handoff" else "acts"
    if mutation == "partial":
        report[key] = []
    else:
        report[key][0]["final_text"] = "unretained change"
    write(base / "report.json", report)
    monkeypatch.setattr(lab, "evaluate", lambda *args: deepcopy(OUTCOME))
    result = matrix.verify_matrix(REPOSITORY, tmp_path)
    assert not next(item for item in result["results"] if item["id"] == cell["id"])["passed"]


@pytest.mark.parametrize("change,code", [("missing", "LAB_MATRIX_READ"), ("bad_json", "LAB_MATRIX_READ"),
    ("non_mapping", "LAB_MATRIX"), ("schema", "LAB_MATRIX"), ("omitted_cell", "LAB_MATRIX"),
    ("duplicate_cell", "LAB_MATRIX"), ("manifest_id", "LAB_MATRIX"), ("candidate", "LAB_CANDIDATE_DRIFT"),
    ("unplanned", "LAB_MATRIX"), ("link", "LAB_MATRIX_PATH"), ("fifo", "LAB_MATRIX_PATH")])
def test_invalid_inventories_never_become_empty_or_partial_acceptance(tmp_path, candidate, change, code):
    manifest = retained_matrix(tmp_path, candidate)
    path = tmp_path / "matrix.json"
    if change == "missing":
        path.unlink()
    elif change == "bad_json":
        path.write_text("{")
    elif change == "non_mapping":
        path.write_text("[]")
    else:
        if change == "schema":
            manifest["schema_version"] = 9
        if change == "omitted_cell":
            manifest["cells"].pop()
        if change == "duplicate_cell":
            manifest["cells"].append(manifest["cells"][0])
        if change == "candidate":
            manifest["candidate"]["catalog_digest"] = "different"
        manifest["matrix_id"] = digest({key: item for key, item in manifest.items() if key != "matrix_id"})
        if change == "manifest_id":
            manifest["matrix_id"] = "forged"
        if change == "unplanned":
            (tmp_path / "cells/unplanned").mkdir()
        if change == "link":
            (tmp_path / "linked").symlink_to("/etc/passwd")
        if change == "fifo":
            os.mkfifo(tmp_path / "pipe")
        write(path, manifest)
    with pytest.raises(HubError, match=code):
        matrix.verify_matrix(REPOSITORY, tmp_path)


def test_matrix_root_must_be_a_real_directory(tmp_path):
    with pytest.raises(HubError, match="LAB_MATRIX_PATH"):
        matrix.verify_matrix(REPOSITORY, tmp_path / "missing")
    (tmp_path / "link").symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(HubError, match="LAB_MATRIX_PATH"):
        matrix.verify_matrix(REPOSITORY, tmp_path / "link")


def test_candidate_material_pins_and_clean_checkout(monkeypatch, tmp_path):
    monkeypatch.setattr(matrix.subprocess, "check_output", lambda args, **kw: "a" * 40 if args[-1] == "HEAD" else "")
    monkeypatch.setattr(lab, "_trusted_python", lambda *args: matrix.implementation_identity())
    actual = digest({path.name: bytes_digest(path.read_bytes()) for path in sorted(Path(lab.__file__).parent.glob("*.py"))
                     if path.name == "agent_lab.py" or path.name.startswith("lab_")})
    monkeypatch.setattr(lab, "EVALUATOR_DIGEST", actual)
    result = matrix.candidate_snapshot(REPOSITORY)
    assert result["candidate_id"] == digest({key: item for key, item in result.items() if key not in {"source_commit", "candidate_id"}})
    assert result["scientific_identity"] == matrix.implementation_identity()
    monkeypatch.setattr(lab, "_trusted_python", lambda *args: {"different": True})
    with pytest.raises(HubError, match="LAB_CANDIDATE_DRIFT"):
        matrix.candidate_snapshot(REPOSITORY)
    monkeypatch.setattr(lab, "EVALUATOR_DIGEST", "stale")
    with pytest.raises(HubError, match="LAB_CANDIDATE_DRIFT"):
        matrix.candidate_snapshot(REPOSITORY)
    monkeypatch.setattr(matrix.subprocess, "check_output", lambda *args, **kw: "dirty")
    with pytest.raises(HubError, match="LAB_CANDIDATE_DIRTY"):
        matrix.candidate_snapshot(REPOSITORY)
    for error in (OSError("no Git"), subprocess.CalledProcessError(1, "git")):
        def broken(*args, **kwargs): raise error
        monkeypatch.setattr(matrix.subprocess, "check_output", broken)
        with pytest.raises(HubError, match="LAB_CANDIDATE_GIT"):
            matrix.candidate_snapshot(tmp_path)


@pytest.mark.parametrize("workers,turns,calls", [(0, 48, 96), (9, 48, 96), (True, 48, 96), (1, 0, 96),
                                             (1, True, 96), (1, 48, 0), (1, 48, True), (1, 48, 2.5)])
def test_matrix_validates_limits_before_creating_trials(tmp_path, workers, turns, calls):
    with pytest.raises(HubError, match="LAB_MATRIX"):
        matrix.run_matrix(REPOSITORY, tmp_path, workers=workers, max_turns=turns, max_tool_calls=calls)
    assert not list(tmp_path.iterdir())


def test_runner_preserves_every_failed_cell_in_unique_matrix(tmp_path, candidate, monkeypatch):
    seen = []
    def stopped(*args, **kwargs):
        seen.append(kwargs)
        raise HubError("EXPECTED_FAILURE", "This fake producer cannot pass.")
    def failed_setup(*args, **kwargs):
        raise OSError("Injected setup fault")
    monkeypatch.setattr(lab, "review_handoff", stopped)
    monkeypatch.setattr(lab, "release_campaign", stopped)
    monkeypatch.setattr(lab, "setup_scenario", failed_setup)
    first = matrix.run_matrix(REPOSITORY, tmp_path, workers=2)
    second = matrix.run_matrix(REPOSITORY, tmp_path, seeds=[73], workers=1)
    assert not first["all_passed"] and not second["all_passed"]
    assert first["matrix"] != second["matrix"] and seen
    assert all(value["max_turns"] == 48 and value["max_tool_calls"] == 96 for value in seen)
    for result in (first, second):
        assert json.loads((Path(result["matrix"]) / "matrix.json").read_bytes())["budget"] == BUDGET
        reports = list(Path(result["matrix"]).glob("cells/*/report.json"))
        assert len(reports) == result["required_cells"]
        assert {json.loads(path.read_bytes())["error"]["code"] for path in reports} == {"EXPECTED_FAILURE", "LAB_SETUP"}
        assert (Path(result["matrix"]) / "summary.json").is_file()


def test_runner_calls_standalone_agent_with_requested_task_seed(tmp_path, candidate, monkeypatch):
    observed = []
    monkeypatch.setattr(lab, "review_handoff", lambda *args, **kwargs: {})
    monkeypatch.setattr(lab, "release_campaign", lambda *args, **kwargs: {})
    def setup(repository, destination, scenario, *, seed):
        destination.mkdir(parents=True)
        return SimpleNamespace(workspace=destination), {"scenario": scenario, "seed": seed}
    def play(sandbox, state, gateway, *, max_turns, max_tool_calls):
        observed.append((state, gateway.requested_model, max_turns, max_tool_calls))
        return {"status": "failed"}
    monkeypatch.setattr(lab, "setup_scenario", setup)
    monkeypatch.setattr(lab, "run_agent", play)
    # Other mocked producers still create their own destination in the real API.
    def empty(repository, destination, *args, **kwargs):
        destination.mkdir(parents=True)
        assert kwargs["max_turns"] == 7 and kwargs["max_tool_calls"] == 13
        return {}
    monkeypatch.setattr(lab, "review_handoff", empty)
    monkeypatch.setattr(lab, "release_campaign", empty)
    result = matrix.run_matrix(REPOSITORY, tmp_path, seeds=[73], max_turns=7, max_tool_calls=13)
    assert observed and all(state["seed"] == 73 and turns == 7 and calls == 13 for state, _, turns, calls in observed)
    assert {model for _, model, _, _ in observed} == set(matrix.MODELS)
    assert not result["all_passed"]


@pytest.mark.parametrize("arguments,code", [([], 2), (["--model", "gpt-6-luna"], 2),
    (["--matrix", "--model", "gpt-6-luna"], 2), (["--verify-matrix", "kept", "--seed", "42"], 2),
    (["--verify-matrix", "kept", "--max-tool-calls", "96"], 2),
    (["--matrix", "--max-turns", "0"], 2), (["--matrix", "--max-tool-calls", "-1"], 2),
    (["--matrix", "--max-tool-calls", "invalid"], 2),
    (["--model", "gpt-6-luna", "--scenario", "late_schema", "--workers", "2"], 2),
    (["--model", "gpt-6-luna", "--scenario", "late_schema", "--seed", "42", "--seed", "73"], 2),
    (["--model", "gpt-6-luna", "--scenario", "review_handoff"], 2),
    (["--model", "gpt-6-luna", "--scenario", "late_schema", "--reviewer-model", "gpt-6.1-terra"], 2),
    (["--matrix"], 0), (["--verify-matrix", "kept"], 0),
    (["--model", "gpt-6-luna", "--scenario", "late_schema"], 0),
    (["--matrix", "--workers", "0"], 1)])
def test_script_modes_reject_ignored_arguments_and_dispatch(monkeypatch, arguments, code):
    def result(*args, **kwargs):
        if kwargs.get("workers") == 0:
            raise HubError("LAB_MATRIX", "Invalid workers")
        return {"all_passed": True}
    monkeypatch.setattr(matrix, "run_matrix", result)
    monkeypatch.setattr(matrix, "verify_matrix", result)
    monkeypatch.setattr(lab, "run_campaign", result)
    monkeypatch.setattr("sys.argv", ["run_agent_campaign.py", *arguments])
    with pytest.raises(SystemExit) as outcome:
        runpy.run_path(str(REPOSITORY / "scripts/run_agent_campaign.py"), run_name="__main__")
    assert outcome.value.code == code


@pytest.mark.parametrize("mode", ["matrix", "targeted"])
@pytest.mark.parametrize("limits", [[], ["--max-turns", "7", "--max-tool-calls", "13"]])
def test_script_passes_default_or_explicit_budgets(monkeypatch, mode, limits):
    seen = []
    def result(*args, **kwargs):
        seen.append(kwargs)
        return {"all_passed": True}
    monkeypatch.setattr(matrix, "run_matrix", result)
    monkeypatch.setattr(lab, "run_campaign", result)
    arguments = ["--matrix"] if mode == "matrix" else ["--model", "gpt-6-luna", "--scenario", "late_schema"]
    monkeypatch.setattr("sys.argv", ["run_agent_campaign.py", *arguments, *limits])
    with pytest.raises(SystemExit) as outcome:
        runpy.run_path(str(REPOSITORY / "scripts/run_agent_campaign.py"), run_name="__main__")
    assert outcome.value.code == 0
    assert {key: seen[0][key] for key in BUDGET} == ({"max_turns": 7, "max_tool_calls": 13} if limits else BUDGET)
