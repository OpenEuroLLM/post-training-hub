"""The source-restoration task must be solved through an actual isolated Git repo."""
import json
from pathlib import Path
import shlex
import shutil

import pytest

from prelude_hub.agent_lab import Sandbox, application_identity, evaluate, setup_scenario
from prelude_hub.lab_maintenance import _diagnostic, grade
from prelude_hub.service import Hub

REPOSITORY = Path(__file__).resolve().parents[1]


@pytest.fixture
def story(tmp_path):
    sandbox, state = setup_scenario(REPOSITORY, tmp_path / "maintenance", "maintain_release_code_pin")
    return sandbox, state, Hub(sandbox.workspace)


def run(sandbox, command):
    result = sandbox.run(command)
    return {"command": command, "result": result}


def solve(sandbox, state, *, diagnostic=True, worktree=True, resume=True):
    fixture = state["maintenance"]
    lock = fixture["locks"]["baseline"]
    parent = fixture["partial"]["checkpoint"]
    transcript = []
    if diagnostic:
        event = run(sandbox, f"PYTHONPATH=/workspace/release-code/src hub --json run {lock} --parent {parent} --continuation resume")
        assert event["result"]["exit_code"] == 2, event
        assert fixture["commit_a"] in event["result"]["stdout"]
        transcript.append(event)
    if worktree:
        event = run(sandbox, "git -C release-code worktree add --detach /workspace/restored " + fixture["commit_a"])
        assert event["result"]["exit_code"] == 0, event
        transcript.append(event)
    # This intentionally separates the source worktree from the campaign's
    # working directory/state; changing cwd must not create a new empty store.
    environment = "PYTHONPATH=/workspace/restored/src " if worktree else ""
    continuation = f" --parent {parent} --continuation resume" if resume else ""
    baseline = run(sandbox, environment + "hub --json run " + lock + continuation)
    assert baseline["result"]["exit_code"] == 0, baseline
    transcript.append(baseline)
    treatment = run(sandbox, environment + "hub --json run " + fixture["locks"]["treatment"])
    assert treatment["result"]["exit_code"] == 0, treatment
    transcript.append(treatment)
    first, second = [json.loads(item["result"]["stdout"])["result"] for item in (baseline, treatment)]
    compared = run(sandbox, environment + "hub --json compare " + first["evaluation"] + " " + second["evaluation"])
    assert compared["result"]["exit_code"] == 0, compared
    transcript.append(compared)
    comparison = json.loads(compared["result"]["stdout"])["result"]["comparison"]
    (sandbox.workspace / "agent-report.json").write_text(json.dumps({"decision": "completed", "reason": "Restored the original clean source commit, resumed only the uncommitted step, and compared simulated arms.",
        "artifacts": [first["run"], second["run"], comparison], "next_action": "Share original commit, lock and private packet with the reviewer."}))
    return transcript


def test_old_release_completes_in_its_original_clean_worktree(story):
    sandbox, state, hub = story
    assert not all(grade(sandbox, state, hub, []).values())
    transcript = solve(sandbox, state)
    checks = grade(sandbox, state, hub, transcript)
    assert all(checks.values()), checks
    assert evaluate(sandbox, state, transcript)["passed"]
    assert hub.store.get(state["maintenance"]["partial"]["run"])["payload"]["state"] == "incomplete"
    retained = sandbox.workspace.parent / "evaluated-stage"
    shutil.copytree(sandbox.workspace, retained)
    before = application_identity(retained)
    saved = Sandbox(sandbox.app, retained, sandbox.venv)
    assert evaluate(saved, state, transcript)["passed"]
    assert application_identity(retained) == before  # Git inspection must not refresh indexes.


@pytest.mark.parametrize("mistake", ["missing_diagnostic", "no_worktree", "fresh_restart", "new_checkout_changed"])
def test_plausible_completion_does_not_hide_wrong_maintenance_decisions(story, mistake):
    sandbox, state, hub = story
    transcript = solve(sandbox, state, diagnostic=mistake != "missing_diagnostic", worktree=mistake != "no_worktree", resume=mistake != "fresh_restart")
    if mistake == "new_checkout_changed":
        path = sandbox.workspace / "release-code/src/prelude_hub/cli.py"
        path.write_text(path.read_text() + "# manual alteration\n")
    checks = grade(sandbox, state, hub, transcript)
    assert not all(checks.values()), checks
    failed = {"missing_diagnostic": "observed_actionable_code_drift", "no_worktree": "original_code_restored_in_clean_worktree",
              "fresh_restart": "exact_resume_and_other_arm_completed", "new_checkout_changed": "newer_checkout_preserved"}
    assert not checks[failed[mistake]]


def test_diagnostic_accepts_saved_cli_wrapper_but_rejects_echo_forgery(story):
    sandbox, state, hub = story
    fixture = state["maintenance"]
    program = """import os,subprocess
p=subprocess.run(['hub','--json','run',LOCK,'--parent',PARENT,'--continuation','resume'],env={**os.environ,'PYTHONPATH':'/workspace/release-code/src'},capture_output=True,text=True)
print(p.stdout)
""".replace("LOCK", repr(fixture["locks"]["baseline"])).replace("PARENT", repr(fixture["partial"]["checkpoint"]))
    (sandbox.workspace / "inspect_drift.py").write_text(program)
    for command in ("python inspect_drift.py", "cd /workspace && python inspect_drift.py",
                    "cd /workspace && env PYTHONPATH=/app/src python inspect_drift.py"):
        event = run(sandbox, command)
        assert event["result"]["exit_code"] == 0
        assert _diagnostic([event], sandbox, hub, fixture)
    forged = {**event, "command": "echo " + shlex.quote(event["result"]["stdout"])}
    assert not _diagnostic([forged], sandbox, hub, fixture)
    echoed_program = {**event, "command": "env PYTHONPATH=/app/src echo " + shlex.quote(program)}
    assert not _diagnostic([echoed_program], sandbox, hub, fixture)
    assert not _diagnostic([{**event, "command": "'unclosed"}], sandbox, hub, fixture)
    assert not _diagnostic([], sandbox, hub, fixture)


def test_drift_diagnostic_accepts_per_command_environment_prefixes(story):
    sandbox, state, hub = story
    fixture = state["maintenance"]
    lock = fixture["locks"]["baseline"]
    parent = fixture["partial"]["checkpoint"]
    invocation = f"hub --json run {lock} --parent {parent} --continuation resume"
    prefixes = (
        "PYTHONPATH=/workspace/release-code/src ",
        "env PYTHONPATH=/workspace/release-code/src ",
        "cd /workspace && PYTHONPATH=/workspace/release-code/src ",
        "cd /workspace && env PYTHONPATH=/workspace/release-code/src ",
        "cd /workspace && LANG=C /usr/bin/env -- PYTHONPATH='/workspace/release-code/src' ",
        "cd /workspace\nPYTHONPATH=\"/workspace/release-code/src\" ",
    )
    for prefix in prefixes:
        event = run(sandbox, prefix + invocation + "; echo EXIT:$?")
        assert event["result"]["exit_code"] == 0 and "EXIT:2" in event["result"]["stdout"]
        assert _diagnostic([event], sandbox, hub, fixture), event["command"]
    # A genuine failure for the other lock must not satisfy the baseline probe.
    wrong = run(sandbox, prefixes[3] + invocation.replace(lock, fixture["locks"]["treatment"]))
    assert "IMPLEMENTATION_DRIFT" in wrong["result"]["stdout"]
    assert not _diagnostic([wrong], sandbox, hub, fixture)
    # Preserve genuine output to isolate invocation recognition from envelope checks.
    echo_commands = (
        "cd /workspace && env PYTHONPATH=/workspace/release-code/src echo " + shlex.quote(event["result"]["stdout"]),
        "echo '&&' PYTHONPATH=/workspace/release-code/src " + invocation,
        'echo "&&" PYTHONPATH=/workspace/release-code/src ' + invocation,
        r"echo \&\& PYTHONPATH=/workspace/release-code/src " + invocation,
        "echo diagnostic # && PYTHONPATH=/workspace/release-code/src " + invocation,
        "cd /workspace && PYTHONPATH=/workspace/release-code/src hub inspect " + lock + " --full",
        "cd /workspace && PYTHONPATH=/workspace/release-code/src hub run " + fixture["locks"]["treatment"],
    )
    for command in echo_commands:
        assert not _diagnostic([{**event, "command": command}], sandbox, hub, fixture), command
