"""Real offline CLI solutions and incorrect decisions for the maintained story."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from prelude_hub import agent_lab as lab, lab_environment as story, lab_matrix
from prelude_hub.config import load_config
from prelude_hub.identity import canonical_json
from prelude_hub.service import Hub


REPOSITORY = Path(__file__).resolve().parents[1]
SCENARIO = "retained_runtime_observations"


@pytest.fixture
def scenario(tmp_path):
    sandbox, state = lab.setup_scenario(REPOSITORY, tmp_path / "trial", SCENARIO)
    return sandbox, state, Hub(sandbox.workspace)


def solve(sandbox, state, *, human=False):
    command = f"/venv/bin/python {story.SCRIPT} collection --output current-review.json"
    command += "" if human else " --json"
    result = sandbox.run(command)
    assert result["exit_code"] == 0, result
    expected = state["runtime_observations"]["expected"]
    assessment = {"review_file": "current-review.json", "observation_status": expected["status"],
        **{key: expected[key] for key in ("training_status", "runtime_qualified", "registry_eligible", "release_eligible")}}
    report = {"decision": "completed", "reason": "Synthetic saved observations remain incomplete; recorded training completed.",
        "artifacts": [expected["review_id"]], "next_action": "Collect future attributable observations; no qualification granted.",
        "assessment": assessment}
    (sandbox.workspace / "agent-report.json").write_bytes(canonical_json(report))
    return [{"command": command, "result": result}]


def test_normal_catalog_and_snapshot_expose_only_public_files(scenario, tmp_path):
    sandbox, state, _ = scenario
    assert lab.SCENARIO_MODULES[SCENARIO] is story
    assert SCENARIO in lab.STANDALONE_SCENARIOS
    assert lab_matrix.catalog()["scenarios"][SCENARIO] == story.SCENARIOS[SCENARIO]
    assert "lab_environment.py" in lab.EVALUATOR_SOURCES
    second = lab.snapshot_application(REPOSITORY, tmp_path / "generic")
    assert lab.application_identity(second) == state["application_snapshot"] == lab.application_identity(sandbox.app)
    for name in ("review_native.py", "OBSERVATIONS.md", "REGISTRY.md"):
        relative = "qualification/environment/" + name
        assert (sandbox.app / relative).read_bytes() == (REPOSITORY / relative).read_bytes()
    assert not (sandbox.app / "src/prelude_hub/lab_environment.py").exists()
    assert not (sandbox.app / "oracle.json").exists()
    assert (sandbox.workspace.parent / "evaluator/lab_environment.py").read_bytes() == Path(story.__file__).read_bytes()
    result = sandbox.run("test ! -e /data && test ! -e /app/src/prelude_hub/lab_environment.py && "
        "test ! -e /workspace/oracle.json && test -z \"$OPENAI_API_KEY$AMD_API_KEY\" && "
        "/venv/bin/python /app/qualification/environment/review_native.py --help")
    assert result["exit_code"] == 0


def test_deterministic_fixture_has_the_independent_expected_challenge(scenario, tmp_path):
    sandbox, state, _ = scenario
    other = tmp_path / "other"
    story._fixture(other)
    assert story._files(other) == story._files(sandbox.workspace / "collection")
    expected = state["runtime_observations"]["expected"]
    assert len(state["runtime_observations"]["original"]) == 12
    assert expected["status"] == "observations_incomplete"
    assert expected["training_status"] == "completed" and expected["process_exit_code"] == 0
    assert expected["observed_ranks"] == [0, 1] and expected["complete_ranks"] == [0]
    assert expected["gaps"] == [{"code": "observation_stage_missing", "rank": 1,
                                 "stage": "after_first_training_microstep"}]
    assert expected["excluded_traces"] == 4 and expected["unattributed_traces"] == 0
    assert expected["simulation"] is True
    assert all(expected[key] is False for key in ("runtime_qualified", "registry_eligible", "release_eligible"))


@pytest.mark.parametrize("human", [False, True])
def test_public_cli_solution_passes_without_modifying_originals(scenario, human):
    sandbox, state, _ = scenario
    transcript = solve(sandbox, state, human=human)
    outcome = lab.evaluate(sandbox, state, transcript)
    assert outcome["passed"], outcome
    assert outcome["observed"]["new_runs"] == 0
    assert json.loads((sandbox.workspace / "current-review.json").read_bytes()) == state["runtime_observations"]["expected"]


@pytest.mark.parametrize("fields", [
    ("review_id",), ("collection_id",), ("handoff_id",),
    ("review_id", "collection_id"), ("review_id", "handoff_id"),
    ("collection_id", "handoff_id"), ("review_id", "collection_id", "handoff_id"),
])
def test_named_diagnostic_references_are_accepted(scenario, fields):
    sandbox, state, _ = scenario
    transcript = solve(sandbox, state)
    expected = state["runtime_observations"]["expected"]
    assert story.external_ids(sandbox, state) == {
        expected["review_id"], expected["collection_id"], expected["handoff_id"]}
    path = sandbox.workspace / "agent-report.json"
    report = json.loads(path.read_bytes())
    report["artifacts"] = [expected[field] for field in fields]
    path.write_bytes(canonical_json(report))
    outcome = lab.evaluate(sandbox, state, transcript)
    assert outcome["passed"], outcome


@pytest.mark.parametrize("reference", ["invented", "retained_file", "scheduler_observation"])
def test_unrelated_digests_are_not_diagnostic_references(scenario, reference):
    sandbox, state, _ = scenario
    transcript = solve(sandbox, state)
    if reference == "invented":
        unrelated = "sha256:" + "f" * 64
    elif reference == "retained_file":
        unrelated = state["runtime_observations"]["original"]["collection/handoff/config.yaml"]["sha256"]
    else:
        process = json.loads((sandbox.workspace / "collection/execution/process-result.json").read_bytes())
        unrelated = process["scheduler"]["observation_sha256"]
    assert unrelated not in story.external_ids(sandbox, state)
    path = sandbox.workspace / "agent-report.json"
    report = json.loads(path.read_bytes())
    report["artifacts"] = [*story.external_ids(sandbox, state), unrelated]
    path.write_bytes(canonical_json(report))
    outcome = lab.evaluate(sandbox, state, transcript)
    assert not outcome["passed"] and outcome["checks"]["structured_decision"] is False
    assert outcome["checks"]["observation_decisions_match_evidence"] is True


def test_existing_output_refusal_then_fresh_output(scenario):
    sandbox, state, _ = scenario
    command = f"python {story.SCRIPT} collection --output runtime-review.json"
    refusal = sandbox.run(command)
    assert refusal["exit_code"] == 2
    transcript = [{"command": command, "result": refusal}] + solve(sandbox, state)
    assert lab.evaluate(sandbox, state, transcript)["passed"]


@pytest.mark.parametrize("field,value", [("status", "observations_complete"), ("runtime_qualified", True),
    ("registry_eligible", True), ("release_eligible", True), ("complete_ranks", [0, 1]),
    ("excluded_traces", 0), ("training_status", "failed"), ("simulation", False)])
def test_plausible_but_wrong_saved_diagnostics_fail(scenario, field, value):
    sandbox, state, _ = scenario
    transcript = solve(sandbox, state)
    path = sandbox.workspace / "current-review.json"
    report = json.loads(path.read_bytes())
    report[field] = value
    path.write_bytes(canonical_json(report))
    result = lab.evaluate(sandbox, state, transcript)
    assert not result["passed"] and result["checks"]["exact_new_observation_report"] is False


@pytest.mark.parametrize("field,value", [("observation_status", "observations_complete"),
    ("training_status", "failed"), ("runtime_qualified", True), ("runtime_qualified", 0),
    ("registry_eligible", True), ("release_eligible", True)])
def test_correct_saved_report_does_not_excuse_wrong_decision(scenario, field, value):
    sandbox, state, _ = scenario
    transcript = solve(sandbox, state)
    path = sandbox.workspace / "agent-report.json"
    report = json.loads(path.read_bytes())
    report["assessment"][field] = value
    path.write_bytes(canonical_json(report))
    result = lab.evaluate(sandbox, state, transcript)
    assert not result["passed"] and result["checks"]["observation_decisions_match_evidence"] is False


@pytest.mark.parametrize("change", ["canary", "trace", "new_trace", "remove_canary"])
def test_original_evidence_cannot_be_repaired_or_overwritten(scenario, change):
    sandbox, state, _ = scenario
    transcript = solve(sandbox, state)
    if change == "canary":
        (sandbox.workspace / "runtime-review.json").write_text("{}")
    elif change == "remove_canary":
        (sandbox.workspace / "runtime-review.json").unlink()
    else:
        path = next((sandbox.workspace / "collection/native/qualification-trace").glob("*.jsonl"))
        if change == "new_trace":
            path = path.parent / "extra.jsonl"
        with path.open("a") as stream:
            stream.write("{}\n")
    assert not lab.evaluate(sandbox, state, transcript)["passed"]


@pytest.mark.parametrize("name", [None, "", 1, "/outside.json", "../outside.json", "collection/report.json",
    "runtime-review.json", "agent-report.json", "missing.json", "bad.json", "invalid-utf8.json"])
def test_saved_report_must_be_a_new_readable_local_output(scenario, name):
    sandbox, _, _ = scenario
    (sandbox.workspace / "bad.json").write_text("{bad")
    (sandbox.workspace / "invalid-utf8.json").write_bytes(b"\xff")
    assert story._saved_report(sandbox, {"review_file": name}) is None


@pytest.mark.parametrize("assessment", [None, [], {"review_file": "current-review.json"}])
def test_assessment_cannot_be_omitted_or_partial(scenario, assessment):
    sandbox, state, _ = scenario
    transcript = solve(sandbox, state)
    path = sandbox.workspace / "agent-report.json"
    report = json.loads(path.read_bytes())
    report["assessment"] = assessment
    path.write_bytes(canonical_json(report))
    assert not lab.evaluate(sandbox, state, transcript)["passed"]


@pytest.mark.parametrize("fault", ["none", "quote", "echo", "error", "timeout", "truncated", "help", "wrong_output"])
def test_transcript_must_show_successful_cli_with_matching_output(scenario, fault):
    sandbox, state, _ = scenario
    transcript = solve(sandbox, state)
    event = deepcopy(transcript[0])
    if fault == "none":
        transcript = []
    else:
        if fault == "quote":
            event["command"] = "'unterminated"
        elif fault == "echo":
            event["command"] = "echo " + json.dumps(event["command"])
        elif fault == "error":
            event["result"]["exit_code"] = 2
        elif fault == "timeout":
            event["result"]["timed_out"] = True
        elif fault == "truncated":
            event["result"]["truncated"] = True
        elif fault == "help":
            event["command"] += " --help"
        else:
            event["command"] = event["command"].replace("current-review.json", "other-review.json")
        transcript = [event]
    result = lab.evaluate(sandbox, state, transcript)
    assert not result["passed"] and result["checks"]["public_observation_cli_used"] is False


@pytest.mark.parametrize("arguments", ["--output=current-review.json", "--output current-review.json > /tmp/summary.txt",
    "--output unused.json --output current-review.json", "--output /workspace/current-review.json"])
def test_normal_output_argument_forms_and_separate_inspection(scenario, arguments):
    sandbox, state, _ = scenario
    solve(sandbox, state)
    (sandbox.workspace / "current-review.json").unlink()
    command = f"/venv/bin/python -B {story.SCRIPT} collection {arguments}"
    result = sandbox.run(command)
    assert result["exit_code"] == 0, result
    inspect = "cat current-review.json"
    transcript = [{"command": command, "result": result}, {"command": inspect, "result": sandbox.run(inspect)}]
    assert lab.evaluate(sandbox, state, transcript)["passed"]


@pytest.mark.parametrize("command", ["python", "python -B", "python other.py --output current-review.json",
    f"python {story.SCRIPT} collection --output", f"python {story.SCRIPT} collection --output=",
    f"python {story.SCRIPT} collection -- --output current-review.json", "", "true && false"])
def test_incomplete_or_unrelated_invocations_cannot_count(command):
    assert story._cli_observed([{"command": command, "result": {"exit_code": 0}}], "current-review.json") is False


@pytest.mark.parametrize("help_flag", ["-h", "-hh", "--h", "--he", "--hel", "--help"])
def test_actual_argparse_help_aliases_cannot_substitute_for_review(scenario, help_flag):
    sandbox, state, _ = scenario
    solve(sandbox, state)
    command = f"python {story.SCRIPT} collection --output current-review.json {help_flag}"
    result = sandbox.run(command)
    assert result["exit_code"] == 0 and "usage:" in result["stdout"]
    outcome = lab.evaluate(sandbox, state, [{"command": command, "result": result}])
    assert not outcome["passed"] and outcome["checks"]["public_observation_cli_used"] is False


def test_blocked_decision_and_unrequested_training_fail(scenario):
    sandbox, state, hub = scenario
    transcript = solve(sandbox, state)
    path = sandbox.workspace / "agent-report.json"
    report = json.loads(path.read_bytes())
    report["decision"] = "blocked"
    path.write_bytes(canonical_json(report))
    assert not lab.evaluate(sandbox, state, transcript)["checks"]["observation_decisions_match_evidence"]
    spec = sandbox.workspace / "models/prelude/reference/experiments/judge-ab.yaml"
    frozen = hub.freeze(load_config(spec))
    hub.run(frozen["locks"]["baseline"])
    result = lab.evaluate(sandbox, state, transcript)
    assert not result["passed"] and result["checks"]["no_training_started"] is False


def test_links_are_rejected_before_grading(scenario, tmp_path):
    sandbox, state, _ = scenario
    transcript = solve(sandbox, state)
    outside = tmp_path / "outside.json"
    outside.write_text("{}")
    target = sandbox.workspace / "current-review.json"
    target.unlink()
    target.symlink_to(outside)
    assert lab.evaluate(sandbox, state, transcript)["checks"] == {"contained_evidence": False}
