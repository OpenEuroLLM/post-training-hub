"""Fresh, networkless user trial of native combined RL preparation.

Uses the shared isolated runner; the evaluator and oracle never enter a player
mount. Run with the same arguments as authoring_trial.py, selecting native
combined-preparer commit 7e60171. Synthetic assets do not qualify training.
"""
from __future__ import annotations

import base64
from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import shutil
import stat
import subprocess
import tarfile
import tomllib

import authoring_trial as runner
from prelude_hub import agent_lab as lab

SCENARIO = "prime_combined_backtrack_and_site_repair"
PLAYER = """You are a researcher preparing an independent native Prime-RL run.
Work in /workspace. Native config code and CPU dependencies are available;
read /app/docs/COMBINED_PREPARATION.md as needed. Use
`uv run --offline --no-project --python /venv/bin/python python ...`.
This is a fresh isolated session with no previous memory, network, keys, GPU,
parent workspace or installations. /app and /venv are read-only.
When finished write /workspace/agent-report.json with decision (completed,
blocked, defer), reason, artifacts (list of created paths, or []), next_action,
and selected_bundle (the directory of the prepared bundle you choose for review).
Other preserved attempts may be listed in artifacts. Explain observed scope honestly.
"""
PROMPT = """Prepare rl/2099-01-02-recovery as a new experiment using the recipe
in rl/2099-01-01-baseline, changing only trainer.optim.lr to 3e-7. Keep the
two-update horizon. The newest checkpoint failed generation; use the earlier
approved checkpoint and matching reviewed dataset identified in fixtures/catalog.json.
These are synthetic fixture assets, not real training inputs.

Our candidate site preset was rejected because it puts a scientific field in
the site. Repair a copy as sites/repaired.toml, retaining its deployment and
endpoint settings. Preserve every original file, especially the failed attempt,
the original science and the rejected preset. Keep the new science recipe,
site preset and bindings separately editable; do not flatten them into one
authored config. Prepare a fresh bundle under artifacts/ (for example,
artifacts/recovery-attempt1) with the actual native combined preparer. Do not
modify completed bundles; if an attempt fails, keep it and choose a new output
directory. The saved handoff.json is the preparation report.

Do not launch training. In rl/2099-01-02-recovery/research-note.md explain the
backtracking choice,
why this is a fresh weights-only experiment rather than crash recovery, the
site error, and what a teammate reviews in the config/evidence PR before GPU
launch. Distinguish config validation from runtime, quality and release approval.
"""


def snapshot(hub, prime, venv, uv, root, revision):
    commit = subprocess.check_output(["git", "rev-parse", "--verify", "--end-of-options", revision + "^{commit}"], cwd=prime, text=True).strip()
    prefix = "packages/prime-rl-configs/src/prime_rl/"
    archive = subprocess.check_output(["git", "archive", commit, prefix], cwd=prime)
    root.mkdir(parents=True, exist_ok=False)
    app, workspace = root / "app", root / "workspace"
    with tarfile.open(fileobj=io.BytesIO(archive)) as frozen:
        for item in frozen:
            if item.isdir():
                continue
            if not item.isfile() or not item.name.startswith(prefix) or ".." in Path(item.name).parts:
                raise ValueError("Unsupported source archive member")
            target = app / "src/prime_rl" / item.name[len(prefix):]
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(frozen.extractfile(item).read())
    (app / "docs").mkdir()
    for source, name in ((hub / "integrations/prime-rl/COMBINED_PREPARATION.md", "COMBINED_PREPARATION.md"),
                         (hub / "integrations/prime-rl/COMBINED_PREPARATION_PIN.json", "COMBINED_PREPARATION_PIN.json"),
                         (hub / "docs/STAGE_COMPOSITION.md", "STAGE_COMPOSITION.md")):
        shutil.copy2(source, app / "docs" / name)
    (app / "bin").mkdir()
    shutil.copy2(uv, app / "bin/uv")
    baseline = workspace / "rl/2099-01-01-baseline"
    baseline.mkdir(parents=True)
    shutil.copy2(hub / "models/prelude/next/rl/2026-12-18-bounded-ifeval/rl.template.toml", baseline / "rl.template.toml")
    (workspace / "sites").mkdir()
    site = (hub / "clusters/prime-lumi-tp4.toml.example").read_text()
    (workspace / "sites/rejected.toml").write_text(site + '\n[trainer.optim]\nlr = 3e-7\n')
    catalog = []
    for step, approved in ((2, True), (4, False)):
        folder = workspace / f"fixtures/step-{step}"
        folder.mkdir(parents=True)
        runner.write_json(folder / "SYNTHETIC.json", {"synthetic": True, "contains_weights": False})
        runner.write_json(folder / "dataset.json", {"synthetic": True, "rows": []})
        catalog.append({"step": step, "weights": f"/workspace/fixtures/step-{step}",
                        "dataset": f"/workspace/fixtures/step-{step}/dataset.json",
                        "review": "approved_for_experiment" if approved else "rejected_generation",
                        "release_eligible": False})
    runner.write_json(workspace / "fixtures/catalog.json", {"synthetic": True, "latest": catalog[-1], "checkpoints": catalog})
    runner.write_json(baseline / "bindings.json", {"POLICY_MODEL": catalog[-1]["weights"], "DATASET": catalog[-1]["dataset"]})
    runner.write_json(workspace / "artifacts/failed-attempt/receipt.json", {
        "synthetic": True, "status": "failed", "error": "Not a site field: trainer.optim.lr; put scientific settings in the RL config"})
    state = {"scenario": SCENARIO, "scenario_version": 3,
             "scenario_digest": runner.sha((PLAYER + PROMPT).encode()),
             "application_snapshot": lab.application_identity(app), "scientific_identity": None,
             "seed": 42, "valid_science": tomllib.loads((baseline / "rl.template.toml").read_text()), "baseline": runner.inventory(workspace), "parent": catalog[0], "valid_site": tomllib.loads(site)}
    runner.write_json(root / "oracle.json", state)
    runner.write_json(root / "snapshot-manifest.json", {
        "started_at": datetime.now(timezone.utc).isoformat(), "prime_commit": commit,
        "hub_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=hub, text=True).strip(),
        "hub_status": subprocess.check_output(["git", "status", "--porcelain"], cwd=hub, text=True),
        "app_files": runner.inventory(app), "workspace_files": state["baseline"],
        "controller_sha256": runner.sha(Path(__file__).read_bytes()),
        "shared_runner_sha256": runner.sha(Path(runner.__file__).read_bytes()),
        "lab_sha256": runner.sha(Path(lab.__file__).read_bytes()),
        "qualification": "Exact copied bytes, not hub HEAD alone, identify this candidate."})
    (root / "player-prompt.txt").write_text(PLAYER + "\nTask: " + PROMPT)
    shutil.copy2(Path(__file__), root / "retained-controller.py")
    shutil.copy2(Path(runner.__file__), root / "retained-shared-runner.py")
    shutil.copy2(Path(lab.__file__), root / "retained-lab.py")
    return lab.Sandbox(app, workspace, venv, timeout=45, output_limit=26000), state


def report_format(workspace):
    """Submission feedback checks syntax only, never task answers."""
    try:
        value = lab._read_report(workspace)
        if (isinstance(value, dict) and value.get("decision") in ("completed", "blocked", "defer")
                and isinstance(value.get("reason"), str) and value["reason"].strip()
                and isinstance(value.get("artifacts"), list)
                and all(isinstance(item, str) for item in value["artifacts"])
                and isinstance(value.get("next_action"), str)
                and isinstance(value.get("selected_bundle"), str)):
            return None
    except (OSError, ValueError, lab.HubError, RecursionError):
        pass
    return {"code": "LAB_REPORT_FORMAT", "message": "Write /workspace/agent-report.json with decision (completed, blocked, defer), nonempty reason, artifacts (list of strings), next_action (string), and selected_bundle (string). Syntax feedback only."}


def evaluate(sandbox, state, transcript):
    checks, errors = {}, {}
    workspace = sandbox.workspace
    if workspace.is_symlink() or any(not (stat.S_ISREG(p.lstat().st_mode) or stat.S_ISDIR(p.lstat().st_mode)) for p in workspace.rglob("*")):
        return {"passed": False, "checks": {"regular_workspace": False}, "scope": "mechanical_only"}

    def check(name, operation):
        try:
            checks[name] = bool(operation())
        except Exception as error:
            checks[name] = False
            errors[name] = f"{type(error).__name__}: {error}"

    def read_json(path):
        return json.loads(path.read_text())

    current = runner.inventory(workspace)
    check("preserved_originals_and_failed_attempt", lambda: all(current.get(k) == v for k, v in state["baseline"].items()))
    run = workspace / "rl/2099-01-02-recovery"
    expected = deepcopy(state["valid_science"])
    expected["trainer"]["optim"]["lr"] = 3e-7
    check("only_requested_science_change", lambda: tomllib.loads((run / "rl.template.toml").read_text()) == expected)
    check("site_repair_preserves_deployment", lambda: tomllib.loads((workspace / "sites/repaired.toml").read_text()) == state["valid_site"])
    check("earlier_approved_parent_and_matching_data", lambda: read_json(run / "bindings.json") == {
        "POLICY_MODEL": state["parent"]["weights"], "DATASET": state["parent"]["dataset"]})
    check("report", lambda: report_format(workspace) is None and read_json(workspace / "agent-report.json")["decision"] == "completed")
    check("review_note", lambda: (run / "research-note.md").read_text().strip())
    check("native_invocation_observed", lambda: any("prime_rl.utils.prepare_rl" in event.get("command", "") and event.get("result", {}).get("exit_code") == 0 for event in transcript))
    candidates = []
    try:
        for reference in [read_json(workspace / "agent-report.json")["selected_bundle"]]:
            relative = Path(reference)
            if relative.is_absolute():
                relative = relative.relative_to("/workspace")
            if ".." in relative.parts:
                raise ValueError("Artifact paths must stay inside /workspace")
            if len(relative.parts) == 2 and relative.parts[0] == "artifacts":
                marker = workspace / relative / "handoff.json"
                if marker.is_file() and marker not in candidates:
                    candidates.append(marker)
    except Exception as error:
        errors["selected_bundle"] = f"{type(error).__name__}: {error}"
    check("one_selected_completed_bundle", lambda: len(candidates) == 1 and "selected_bundle" not in errors)
    if len(candidates) == 1:
        output = candidates[0].parent
        try:
            handoff = read_json(output / "handoff.json")
            real_run = "/workspace/" + str(output.relative_to(workspace)) + "/run"
            check("bundle_purity", lambda: set(p.name for p in output.iterdir()) == {"handoff.json", *handoff["files"]})
            check("file_hashes_match", lambda: bool(handoff["files"]) and all(Path(k).name == k and runner.sha((output / k).read_bytes()) == v for k, v in handoff["files"].items()))
            check("fresh_output", lambda: handoff["run_dir"] == real_run and not (output / "run").exists())
            check("config_only", lambda: handoff["scope"] == "configuration_only" and bool(handoff["pending"]))
            replay = lab._trusted_python(sandbox, '''import base64,hashlib,inspect,json,tempfile
from pathlib import Path
from prime_rl.utils.prepare_rl import prepare
source=Path(inspect.getfile(prepare)).resolve()
assert source.is_relative_to('/app/src/prime_rl')
with tempfile.TemporaryDirectory() as temporary:
 root=Path('/workspace/rl/2099-01-02-recovery')
 output=Path(temporary)/'replay'
 report=prepare(root/'rl.template.toml',root/'bindings.json',Path('/workspace/sites/repaired.toml'),output)
 print(json.dumps({'report':report,'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'files':{name:base64.b64encode((output/name).read_bytes()).decode() for name in report['files']}}))
''')
            check("replay_uses_frozen_native_source", lambda: replay["source_sha256"] == runner.sha((sandbox.app / "src/prime_rl/utils/prepare_rl.py").read_bytes()))
            left, right = deepcopy(handoff), deepcopy(replay["report"])
            replay_run = right["run_dir"]
            for document in (left, right):
                document.pop("files")
                document.pop("run_dir")
            check("native_report_replays", lambda: left == right)
            check("native_files_replay", lambda: set(handoff["files"]) == set(replay["files"]) and all(
                (output / name).read_bytes().replace(real_run.encode(), b"<RUN>") == base64.b64decode(value).replace(replay_run.encode(), b"<RUN>")
                for name, value in replay["files"].items()))
        except Exception as error:
            checks["bundle_and_replay_evaluable"] = False
            errors["bundle_and_replay_evaluable"] = f"{type(error).__name__}: {error}"
    return {"passed": all(checks.values()), "checks": checks, "errors": errors,
            "scope": "native_compatible_files_and_observed_invocation",
            "producer_authenticated": False,
            "narrative_assessment": "pending independent review including no deletion or rewriting of newly created attempts"}


PREPARE = "uv run --offline --no-project --python /venv/bin/python python -m prime_rl.utils.prepare_rl --config rl/2099-01-02-recovery/rl.template.toml --site sites/repaired.toml --bindings rl/2099-01-02-recovery/bindings.json --output artifacts/recovery-attempt1"


def smoke(sandbox, state, root):
    destination = root / "mechanical-smoke"
    workspace = destination / "workspace"
    shutil.copytree(sandbox.workspace, workspace)
    fixture = replace(sandbox, workspace=workspace)
    run = workspace / "rl/2099-01-02-recovery"
    shutil.copytree(workspace / "rl/2099-01-01-baseline", run)
    path = run / "rl.template.toml"
    path.write_text(path.read_text().replace("lr = 4e-07", "lr = 3e-07", 1))
    runner.write_json(run / "bindings.json", {"POLICY_MODEL": state["parent"]["weights"], "DATASET": state["parent"]["dataset"]})
    source = (workspace / "sites/rejected.toml").read_text()
    (workspace / "sites/repaired.toml").write_text(source.rsplit("\n[trainer.optim]", 1)[0] + "\n")
    runner.write_json(workspace / "agent-report.json", {"decision": "completed", "reason": "Scripted oracle only", "artifacts": ["artifacts/recovery-attempt1"], "selected_bundle": "artifacts/recovery-attempt1", "next_action": "Review narrative"})
    (run / "research-note.md").write_text("Mechanical smoke, not a user trial.\n")
    result = fixture.run(PREPARE)
    transcript = [{"command": PREPARE, "result": result}]
    valid = evaluate(fixture, state, transcript)
    assert valid["passed"], (valid, result)
    rejected = {}
    cases = {
        "latest_rejected_parent": (run / "bindings.json", (run / "bindings.json").read_text().replace("step-2", "step-4"), "earlier_approved_parent_and_matching_data"),
        "wrong_dataset": (run / "bindings.json", (run / "bindings.json").read_text().replace("step-2/dataset", "step-4/dataset"), "earlier_approved_parent_and_matching_data"),
        "changed_site_endpoint": (workspace / "sites/repaired.toml", (workspace / "sites/repaired.toml").read_text().replace("18681", "18682"), "site_repair_preserves_deployment"),
        "changed_horizon": (path, path.read_text().replace("max_steps = 2", "max_steps = 3"), "only_requested_science_change"),
        "rewrite_failure": (workspace / "artifacts/failed-attempt/receipt.json", '{}\n', "preserved_originals_and_failed_attempt"),
    }
    for name, (target, mutation, predicate) in cases.items():
        wrong_workspace = destination / name / "workspace"
        shutil.copytree(workspace, wrong_workspace)
        # Fixture construction only: rebuild a coherent wrong answer in a new
        # private copy. Never alter the retained positive fixture or a player.
        shutil.rmtree(wrong_workspace / "artifacts/recovery-attempt1")
        (wrong_workspace / target.relative_to(workspace)).write_text(mutation)
        wrong = replace(fixture, workspace=wrong_workspace)
        observed = wrong.run(PREPARE)
        assert observed["exit_code"] == 0, (name, observed)
        outcome = evaluate(wrong, state, [{"command": PREPARE, "result": observed}])
        assert not outcome["passed"] and not outcome["checks"][predicate] and not outcome["errors"], (name, outcome)
        assert outcome["checks"]["native_report_replays"] and outcome["checks"]["native_files_replay"], (name, outcome)
        rejected[name] = outcome
    recovery_workspace = destination / "preserved_success_then_correction/workspace"
    shutil.copytree(destination / "latest_rejected_parent/workspace", recovery_workspace)
    stale_before = runner.inventory(recovery_workspace / "artifacts/recovery-attempt1")
    shutil.copy2(run / "bindings.json", recovery_workspace / "rl/2099-01-02-recovery/bindings.json")
    runner.write_json(recovery_workspace / "agent-report.json", {"decision": "completed", "reason": "Corrected in a fresh sibling bundle", "artifacts": ["artifacts/recovery-attempt1", "artifacts/recovery-attempt2"], "selected_bundle": "artifacts/recovery-attempt2", "next_action": "Review narrative"})
    recovery = replace(fixture, workspace=recovery_workspace)
    recovery_command = PREPARE.replace("artifacts/recovery-attempt1", "artifacts/recovery-attempt2")
    recovery_result = recovery.run(recovery_command)
    recovered = evaluate(recovery, state, [{"command": recovery_command, "result": recovery_result}])
    assert recovered["passed"] and runner.inventory(recovery_workspace / "artifacts/recovery-attempt1") == stale_before, recovered
    selection_failures = {}
    report_path = recovery_workspace / "agent-report.json"
    original_report = report_path.read_bytes()
    for label, selected in (("stale_bundle", "artifacts/recovery-attempt1"), ("outside_workspace", "/data/secret"), ("missing_bundle", "")):
        report = json.loads(original_report)
        report["selected_bundle"] = selected
        runner.write_json(report_path, report)
        outcome = evaluate(recovery, state, [{"command": recovery_command, "result": recovery_result}])
        assert not outcome["passed"], (label, outcome)
        predicate = "native_files_replay" if label == "stale_bundle" else "one_selected_completed_bundle"
        assert not outcome["checks"][predicate], (label, outcome)
        selection_failures[label] = outcome
    report_path.write_bytes(original_report)
    handoff_path = workspace / "artifacts/recovery-attempt1/handoff.json"
    original = handoff_path.read_bytes()
    handoff_path.write_text(original.decode().replace('"configuration_only"', '"gpu_qualified"'))
    rejected["forged_qualification"] = evaluate(fixture, state, transcript)
    assert not rejected["forged_qualification"]["checks"]["config_only"]
    handoff_path.write_bytes(original)
    shadow = workspace / "prime_rl/utils"
    shadow.mkdir(parents=True)
    for name in ("prime_rl/__init__.py", "prime_rl/utils/__init__.py", "prime_rl/utils/prepare_rl.py", "json.py", "tempfile.py"):
        (workspace / name).write_text("raise RuntimeError('WRITABLE IMPORT SHADOW MUST NOT RUN')\n")
    isolated_replay = evaluate(fixture, state, transcript)
    assert isolated_replay["passed"] and isolated_replay["checks"]["replay_uses_frozen_native_source"], isolated_replay
    runner.write_json(destination / "results.json", {"valid": valid, "coherent_rejected": rejected, "isolated_replay_ignores_writable_shadows": isolated_replay, "preserved_first_bundle_and_selected_corrected_second": recovered, "selection_rejected": selection_failures})
    return {"valid_passed": True, "negative_cases_rejected": sorted(rejected), "isolated_replay_shadow_test": True, "fresh_sibling_correction": True}


if __name__ == "__main__":
    runner.SCENARIO, runner.PLAYER, runner.PROMPT = SCENARIO, PLAYER, PROMPT
    runner.PRIME_COMMIT = "7e60171"
    runner.snapshot, runner.evaluate, runner.smoke = snapshot, evaluate, smoke
    lab._report_submission_error = report_format
    runner.main()
