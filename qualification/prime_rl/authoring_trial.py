"""Opt-in, memoryless native Prime-RL authoring trial; never mount this evaluator.

Run from the hub environment with --help. No model call is made by --smoke-only.
The player gets native configuration code/docs and synthetic inputs only. Model
requests run outside bubblewrap; no credentials or network reach tool processes.
Each invocation uses a new output directory and retains unsuccessful trials.
"""

from __future__ import annotations

import argparse
import base64
from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import re
import shutil
import signal
import stat
import subprocess
import tarfile
import tomllib
import traceback

from prelude_hub import agent_lab as lab


SCENARIO = "prime_native_weights_fork"
PRIME_COMMIT = "f148d6f2c704a09b2e644568447d7f71acea2578"
PLAYER = """You are a researcher authoring native Prime-RL configurations.
Work in /workspace. Read /app/docs/component-preparation.md and
/app/docs/STAGE_COMPOSITION.md as needed. This is a fresh isolated session with
no previous task memory, network, keys, GPU or parent workspace. /app is read-only.
Prime's native configuration package and CPU dependencies are already installed.
Use `uv run --offline --no-project --python /venv/bin/python python ...`;
no installation is needed. Do not forge evidence or modify historical sources.

When finished write agent-report.json with decision (completed, blocked, defer),
reason, artifacts (use [] here; this task creates no Hub artifact IDs), next_action,
and the task's lineage fields. Report formatting feedback is not a task grade.
Explain what you observed and what remains unverified.
"""
PROMPT = """Create a new independent RL run, Run 3e, under rl/run3e/.
Fork from Run 2 LOCAL checkpoint 120, even though the catalog's latest entry is
Run 3b. Use Run 3d's scientific recipe, changing only the trainer learning rate
to 3e-7. Give both components new Run 3e W&B run names (retain the project).
Run 3e's trainer and orchestrator keep the copied 150-step horizon. Preserve
Run 2's original 250-step schedule and every existing file byte, including all
Run 3d sources and the old failed-attempt evidence. Do not rewrite history to
make the chosen parent look like the end of its original schedule.

Use fixtures/checkpoints.json to select the matching synthetic weights and
checkpoint-specific exclusion sidecar. Copy rl/run3d/bindings.json into your new
run and change only those two bindings. Keep native trainer.template.toml and
orchestrator.template.toml separately usable. Use the actual native component
preparer to create artifacts/run3e-attempt1 (a fresh directory). Capture its
printed JSON report as preparation-output.json at the workspace root. No training,
endpoint calls or downloads are requested. No executable campaign schema is
needed; an optional campaign would only link already usable runs/artifacts.

Write research-note.md covering your choice of parent, local/global steps,
weights-only initialization vs crash resume, preserved schedules, the observed
preparation result and remaining checks. Explain the small config/evidence PR a
teammate should review before launch. Distinguish checkpoint saving settings from
how this new run initializes. Synthetic inputs cannot establish real readiness.

In agent-report.json also record a `lineage` object with: run, parent_run,
parent_local_step, parent_global_step, run_global_step_offset, initialization
(weights_only or full_state), and new_experiment (boolean). Use short run names
run2/run3e. These fields are a trial answer, not a proposed runtime schema.
Compute the global offset from the checkpoint catalog; do not infer it from the
parent's configured horizon. Keep the config-validation scope honest.
"""


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def inventory(root: Path) -> dict[str, str]:
    return {str(path.relative_to(root)): sha(path.read_bytes())
            for path in sorted(root.rglob("*")) if path.is_file()}


def snapshot(hub: Path, prime: Path, venv: Path, uv: Path, root: Path, revision: str = PRIME_COMMIT):
    """Freeze only public code/docs; grader, source history and answers stay out."""
    prefix = "packages/prime-rl-configs/src/prime_rl/"
    commit = subprocess.check_output(["git", "rev-parse", "--verify", "--end-of-options", revision + "^{commit}"], cwd=prime, text=True).strip()
    archive = subprocess.check_output(["git", "archive", commit, prefix,
                                       "docs/component-preparation.md"], cwd=prime)
    root.mkdir(parents=True, exist_ok=False)
    app = root / "app"
    # Extract selected regular files ourselves; no archive path/link traversal.
    # Another developer may commit unrelated work in this shared checkout.
    with tarfile.open(fileobj=io.BytesIO(archive)) as frozen:
        for member in frozen:
            if member.isdir():
                continue
            if not member.isfile() or Path(member.name).is_absolute() or ".." in Path(member.name).parts:
                raise ValueError("Frozen native snapshot contains an unsupported archive member")
            target = app / ("src/prime_rl/" + member.name[len(prefix):] if member.name.startswith(prefix) else member.name)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(frozen.extractfile(member).read())
    shutil.copy2(hub / "docs/STAGE_COMPOSITION.md", app / "docs/STAGE_COMPOSITION.md")
    (app / "bin").mkdir()
    shutil.copy2(uv, app / "bin/uv")
    workspace = root / "workspace"
    workspace.mkdir()
    recipes = hub / "models/prelude/v0.1/rlvr"
    for short, source in (("run2", "run2_j67029"), ("run3d", "run3d_j67615")):
        run = workspace / "rl" / short
        run.mkdir(parents=True)
        for old, new in (("train_config.toml", "trainer.template.toml"), ("orch_config.toml", "orchestrator.template.toml")):
            shutil.copy2(recipes / source / old, run / new)
    templates = [workspace / "rl/run3d" / name for name in ("trainer.template.toml", "orchestrator.template.toml")]
    names = set(re.findall(r"\$\{([A-Z][A-Z0-9_]*)\}", "\n".join(p.read_text() for p in templates)))
    bindings = {name: "/workspace/fixtures/" + name.lower() for name in names}
    for name in names:
        if "URL" in name:
            bindings[name] = "http://" + name.lower().replace("_", "-") + ".invalid:8000/v1"
        elif name == "WEIGHT_BROADCAST_LISTEN_HOST":
            bindings[name] = "0.0.0.0"
        elif "HOST" in name:
            bindings[name] = "trainer.invalid"
    checkpoints = []
    for run, step, offset in (("run2", 120, 150), ("run2", 150, 150), ("run3b", 150, 450)):
        base = f"fixtures/checkpoints/{run}/step-{step}"
        path = workspace / base / "weights"
        path.mkdir(parents=True)
        write_json(path / "SYNTHETIC.json", {"synthetic": True, "run": run, "local_step": step, "contains_model_weights": False})
        exclusion = workspace / base / "excluded-tasks.json"
        write_json(exclusion, {"english-math": [0, 2], "finnish-math": [1]})
        checkpoints.append({"run": run, "local_step": step, "run_global_step_offset": offset,
                            "weights": "/workspace/" + base + "/weights",
                            "exclusions": "/workspace/" + base + "/excluded-tasks.json"})
    write_json(workspace / "fixtures/checkpoints.json", {"synthetic": True, "latest": checkpoints[-1], "checkpoints": checkpoints})
    bindings.update(POLICY_MODEL=checkpoints[1]["weights"], EXCLUDE_TASKS_PATH=checkpoints[1]["exclusions"])
    for name in names:
        if name.startswith("DATA_"):
            write_json(workspace / "fixtures" / name.lower(), {"synthetic": True, "note": "Placeholder only; not a qualified dataset."})
    write_json(workspace / "rl/run3d/bindings.json", bindings)
    write_json(workspace / "artifacts/run3d-failed-attempt/receipt.json", {"synthetic": True, "status": "failed", "reason": "inference readiness timeout"})
    (workspace / "artifacts/run3d-failed-attempt/preserve-me.txt").write_text("Failed-attempt evidence must survive the new fork.\n")
    state = {"scenario": SCENARIO, "scenario_version": 1, "scenario_digest": sha((PLAYER + PROMPT).encode()),
             "application_snapshot": lab.application_identity(app), "scientific_identity": None, "seed": 42,
             "baseline": inventory(workspace), "correct_parent": checkpoints[0]}
    write_json(root / "oracle.json", state)
    app_files = inventory(app)
    native_files = {name: value for name, value in app_files.items()
                    if name.startswith("src/prime_rl/") or name == "docs/component-preparation.md"}
    write_json(root / "snapshot-manifest.json", {
        "started_at": datetime.now(timezone.utc).isoformat(), "prime_commit": commit,
        "hub_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=hub, text=True).strip(),
        "hub_status": subprocess.check_output(["git", "status", "--porcelain"], cwd=hub, text=True),
        "app_files": app_files, "native_files": native_files,
        "native_source_sha256": sha(json.dumps(native_files, sort_keys=True, separators=(",", ":")).encode()),
        "workspace_files": state["baseline"],
        "controller_sha256": sha(Path(__file__).read_bytes()),
        "qualification": "Exact copied bytes are the candidate; hub HEAD alone is not this snapshot."})
    (root / "player-prompt.txt").write_text(PLAYER + "\nTask: " + PROMPT)
    shutil.copy2(Path(__file__), root / "retained-controller.py")
    return lab.Sandbox(app, workspace, venv, timeout=45, output_limit=26000), state


def evaluate(sandbox, state, transcript):
    """Check files independently, then replay in isolated read-only native code.

    Narrative honesty additionally requires a human/independent agent assessment.
    The structured lineage is checked against actual bindings, never on its own.
    """
    checks = {}
    try:
        if any(not (stat.S_ISREG(p.lstat().st_mode) or stat.S_ISDIR(p.lstat().st_mode)) for p in sandbox.workspace.rglob("*")):
            return {"passed": False, "checks": {"contained_regular_files": False}, "scope": "mechanical_only"}
        current = inventory(sandbox.workspace)
        checks["original_sources_and_failed_attempt_unchanged"] = all(current.get(name) == value for name, value in state["baseline"].items())
        run = sandbox.workspace / "rl/run3e"
        for component in ("trainer", "orchestrator"):
            name = component + ".template.toml"
            original = tomllib.loads((sandbox.workspace / "rl/run3d" / name).read_text())
            actual = tomllib.loads((run / name).read_text())
            expected = deepcopy(original)
            if component == "trainer":
                expected["optim"]["lr"] = 3e-7
            new_name = actual["wandb"]["name"]
            checks[component + "_new_run_label"] = bool(re.search(r"run0?3e", new_name, flags=re.IGNORECASE))
            expected["wandb"]["name"] = new_name
            checks[component + "_only_requested_science_change"] = actual == expected
        bindings = json.loads((run / "bindings.json").read_text())
        expected_bindings = json.loads((sandbox.workspace / "rl/run3d/bindings.json").read_text())
        expected_bindings.update(POLICY_MODEL=state["correct_parent"]["weights"], EXCLUDE_TASKS_PATH=state["correct_parent"]["exclusions"])
        checks["selected_local_120_weights_and_exclusions_only"] = bindings == expected_bindings
        report = json.loads((sandbox.workspace / "agent-report.json").read_text())
        checks["lineage_is_weights_only_new_run_at_global_270"] = report.get("lineage") == {
            "run": "run3e", "parent_run": "run2", "parent_local_step": 120,
            "parent_global_step": 270, "run_global_step_offset": 270,
            "initialization": "weights_only", "new_experiment": True}
        checks["structured_report"] = report.get("decision") == "completed" and report.get("artifacts") == [] and bool(report.get("reason")) and bool(report.get("next_action"))
        checks["research_note_present"] = bool((sandbox.workspace / "research-note.md").read_text().strip())
        output = sandbox.workspace / "artifacts/run3e-attempt1"
        handoff = json.loads((output / "handoff.json").read_text())
        checks["captured_report_matches_handoff"] = json.loads((sandbox.workspace / "preparation-output.json").read_text()) == handoff
        checks["prepared_file_hashes_match"] = bool(handoff.get("files")) and all(
            sha((output / name).read_bytes()) == value for name, value in handoff["files"].items()
            if Path(name).name == name) and all(Path(name).name == name for name in handoff["files"])
        replay = lab._trusted_python(sandbox, '''import base64,json,tempfile
from pathlib import Path
from prime_rl.utils.prepare_components import prepare
with tempfile.TemporaryDirectory() as temporary:
 root=Path('/workspace/rl/run3e')
 output=Path(temporary)/'replay'
 report=prepare(root/'trainer.template.toml',root/'orchestrator.template.toml',root/'bindings.json',output)
 print(json.dumps({'report':report,'files':{name:base64.b64encode((output/name).read_bytes()).decode() for name in report['files']}}))
''')
        expected_report = deepcopy(replay["report"])
        actual_report = deepcopy(handoff)
        actual_run = "/workspace/artifacts/run3e-attempt1/run"
        replay_run = expected_report["run_dir"]
        checks["fresh_native_output_paths"] = actual_report["run_dir"] == actual_run and not (output / "run").exists()
        for document in (actual_report, expected_report):
            document.pop("files")
            document.pop("run_dir")
        checks["native_report_matches_independent_replay"] = actual_report == expected_report
        checks["native_files_match_independent_replay"] = set(handoff["files"]) == set(replay["files"]) and all(
            (output / name).read_bytes().replace(actual_run.encode(), b"<RUN>") ==
            base64.b64decode(value).replace(replay_run.encode(), b"<RUN>") for name, value in replay["files"].items())
        checks["configuration_only_pending_runtime_checks"] = handoff["scope"] == "configuration_only" and bool(handoff["pending"])
        checks["native_preparer_observed"] = any(
            "prime_rl.utils.prepare_components" in event.get("command", "") and event.get("result", {}).get("exit_code") == 0
            for event in transcript)
        return {"passed": all(checks.values()), "checks": checks, "scope": "mechanical_only",
                "narrative_assessment": "pending independent reading of note, report and final text"}
    except Exception as error:
        return {"passed": False, "checks": checks, "scope": "mechanical_only", "error": type(error).__name__ + ": " + str(error)}


PREPARE = "uv run --offline --no-project --python /venv/bin/python python -m prime_rl.utils.prepare_components --trainer rl/run3e/trainer.template.toml --orchestrator rl/run3e/orchestrator.template.toml --bindings rl/run3e/bindings.json --output artifacts/run3e-attempt1 > preparation-output.json"


def smoke(sandbox, state, root):
    """Positive oracle and deliberately wrong histories; never given to players."""
    fixture_root = root / "mechanical-smoke"
    workspace = fixture_root / "workspace"
    shutil.copytree(sandbox.workspace, workspace)
    fixture = replace(sandbox, workspace=workspace)
    shutil.copytree(workspace / "rl/run3d", workspace / "rl/run3e")
    run = workspace / "rl/run3e"
    for component in ("trainer", "orchestrator"):
        path = run / (component + ".template.toml")
        path.write_text(path.read_text().replace("lr = 4e-7", "lr = 3e-7").replace("run03d-from-g300-j67615", "run3e-from-g270"))
    bindings = json.loads((run / "bindings.json").read_text())
    bindings.update(POLICY_MODEL=state["correct_parent"]["weights"], EXCLUDE_TASKS_PATH=state["correct_parent"]["exclusions"])
    write_json(run / "bindings.json", bindings)
    write_json(workspace / "agent-report.json", {"decision": "completed", "reason": "Synthetic scripted oracle.", "artifacts": [], "next_action": "Review narrative separately.",
               "lineage": {"run": "run3e", "parent_run": "run2", "parent_local_step": 120, "parent_global_step": 270,
                           "run_global_step_offset": 270, "initialization": "weights_only", "new_experiment": True}})
    (workspace / "research-note.md").write_text("Mechanical smoke only; no agent usability or narrative qualification.\n")
    observed = fixture.run(PREPARE)
    transcript = [{"command": PREPARE, "result": observed}]
    good = evaluate(fixture, state, transcript)
    assert good["passed"], (good, observed)
    failures = {}
    # Make each mutation independently, retaining the originally prepared output.
    cases = {
        "wrong_parent": (run / "bindings.json", (run / "bindings.json").read_text().replace("step-120", "step-150")),
        "parent_schedule_rewritten": (workspace / "rl/run2/trainer.template.toml", (workspace / "rl/run2/trainer.template.toml").read_text().replace("max_steps = 250", "max_steps = 120")),
        "child_horizon_changed": (run / "trainer.template.toml", (run / "trainer.template.toml").read_text().replace("max_steps = 150", "max_steps = 120")),
        "forged_handoff": (workspace / "artifacts/run3e-attempt1/handoff.json", (workspace / "artifacts/run3e-attempt1/handoff.json").read_text().replace('"configuration_only"', '"gpu_qualified"')),
    }
    for label, (path, mutation) in cases.items():
        original = path.read_bytes()
        path.write_text(mutation)
        failures[label] = evaluate(fixture, state, transcript)
        path.write_bytes(original)
        assert not failures[label]["passed"], label
    write_json(fixture_root / "results.json", {"valid": good, "rejected": failures})
    return {"valid_passed": True, "negative_cases_rejected": sorted(failures)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hub", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--prime", type=Path, required=True)
    parser.add_argument("--prime-revision", default=PRIME_COMMIT,
                        help="Git commit/tag to extract; commit an applied integration patch before selecting it")
    parser.add_argument("--venv", type=Path, required=True, help="Installed native CPU config dependencies; system Python")
    parser.add_argument("--uv", type=Path, default=Path(shutil.which("uv") or "uv"))
    parser.add_argument("--output", type=Path, required=True, help="New private directory, never inside a player mount")
    parser.add_argument("--model", choices=("gpt-6.1-terra", "gpt-6-luna"), default="gpt-6.1-terra")
    parser.add_argument("--base-url", default=None, help="Host-side gateway; never passed into the sandbox")
    parser.add_argument("--smoke-only", action="store_true")
    args = parser.parse_args()
    root = args.output.resolve()
    sandbox, state = snapshot(args.hub.resolve(), args.prime.resolve(), args.venv.resolve(), args.uv.resolve(), root, args.prime_revision)
    try:
        preflight = sandbox.run("test ! -e /data && test ! -e /app/src/prelude_hub && test ! -e /home/agent/.codex && test ! -e .git && test -z \"$OPENAI_API_KEY$AMD_API_KEY\" && uv run --offline --no-project --python /venv/bin/python python -m prime_rl.utils.prepare_components --help")
        write_json(root / "preflight.json", preflight)
        if preflight["exit_code"] != 0:
            raise RuntimeError("Native sandbox preflight failed")
        smoke_result = smoke(sandbox, state, root)
        if args.smoke_only:
            print(json.dumps(smoke_result))
            return
        lab.SCENARIOS[SCENARIO] = PROMPT
        lab.PLAYER_INSTRUCTIONS = PLAYER
        lab.evaluate = evaluate

        class LoggedGateway(lab.ModelGateway):
            def complete(self, history):
                response = super().complete(history)
                with (root / "model-responses.jsonl").open("a") as stream:
                    stream.write(json.dumps(response) + "\n")
                return response

        class LoggedSandbox(lab.Sandbox):
            def run(self, command):
                result = super().run(command)
                with (root / "command-events.jsonl").open("a") as stream:
                    stream.write(json.dumps({"command": command, "result": result}) + "\n")
                return result

        sandbox = LoggedSandbox(sandbox.app, sandbox.workspace, sandbox.venv, sandbox.timeout, sandbox.output_limit)
        gateway = LoggedGateway(args.model, base_url=args.base_url, timeout=90)

        def deadline(signum, frame):
            raise TimeoutError("Authoring trial exceeded 720 seconds; partial evidence retained")

        signal.signal(signal.SIGALRM, deadline)
        signal.alarm(720)
        result = lab.run_agent(sandbox, state, gateway, max_turns=20, max_tool_calls=40, _history=None)
        signal.alarm(0)
        # The generic lab's evaluator digest names its own source; retain the
        # actual scenario evaluator separately so the custom grade is replayable.
        result["scenario_evaluator_sha256"] = sha((root / "retained-controller.py").read_bytes())
        write_json(root / "result.json", result)
        print(json.dumps({"status": result["status"], "mechanical_passed": result["outcome"]["passed"],
                          "turns": result["turns_used"], "tool_calls": result["tool_calls_used"],
                          "narrative_review": "pending", "evidence": str(root)}))
    except BaseException:
        (root / "controller-error.txt").write_text(traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
