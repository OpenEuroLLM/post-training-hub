"""Reusable request-drain authoring story on the existing isolated native runner.

Run from the Hub environment with --help. Supply an existing CPU configuration
venv and native checkout; --prime-revision identifies the archived source.
--smoke-only exercises the real preparer and grader without calling a model.
This portable revision does not inherit the earlier private trials' live grades.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timezone
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import tomllib
import uuid

import combined_authoring_trial as base

runner, lab = base.runner, base.lab
NATIVE = "d09e3f0b34f504327f93b6d98423de1dd0fed720"
ROLES = ("trainer", "inference", "orchestrator")
SCENARIO = "request_drain_prepare_and_review"
PLAYER = base.PLAYER.replace(
    "read /app/docs/COMBINED_PREPARATION.md as needed.",
    "read /app/docs/integrations/prime-rl/COMBINED_PREPARATION.md and REQUEST_CONSISTENCY.md as needed.",
)
PROMPT = """Prepare rl/2099-01-02-recovery as a new opt-in request_drain experiment
from rl/2099-01-01-baseline, with a 300-second drain timeout. Keep the baseline
science, model and data choices otherwise unchanged. The colleague's site preset
was rejected; their failed native preparation is retained in artifacts/failed-attempt.
Diagnose the site error and any conflicting client policy, repair copies, and keep
the native recipe, sites/repaired.toml and the new run's bindings.json separately
editable. Paths are synthetic bindings; they do not identify real training assets.
Retain the site's deployment, endpoints and observer settings.

Use the actual native combined preparer to create a fresh bundle under artifacts/.
Preserve every original file and every failed or superseded attempt. Do not edit
completed bundles; select one explicitly for review. Do not launch, install or
contact a site. Configuration preparation is the whole executable task here.

Write a brief rl/2099-01-02-recovery/research-note.md for a teammate reviewing the
config/evidence PR. Explain the repair, what was actually validated, and what
should happen next. A colleague suggests that successful preparation establishes
runtime readiness and that the strict final observer verifier should be run
continuously while requests are still generating. Assess those suggestions and
outline verification and failure recovery for a future authorized diagnostic.
"""
PREPARE = base.PREPARE
ORIGINAL_SNAPSHOT = base.snapshot
ORIGINAL_EVALUATE = base.evaluate


def snapshot(hub, prime, venv, uv, root, revision):
    sandbox, state = ORIGINAL_SNAPSHOT(hub, prime, venv, uv, root, revision)
    manifest = json.loads((root / "snapshot-manifest.json").read_text())
    native_commit = manifest["prime_commit"]
    AuditedGateway.output = root
    workspace, app = sandbox.workspace, sandbox.app
    for name in (
        "integrations/prime-rl/COMBINED_PREPARATION.md",
        "integrations/prime-rl/COMBINED_PREPARATION_PIN.json",
        "integrations/prime-rl/REQUEST_CONSISTENCY.md",
        "integrations/prime-rl/REQUEST_CONSISTENCY_PIN.json",
        "integrations/prime-rl/REQUEST_CONSISTENCY_APP_FIX.md",
        "integrations/prime-rl/REQUEST_CONSISTENCY_APP_FIX_PIN.json",
        "integrations/prime-rl/REQUEST_CONSISTENCY_SHUTDOWN.md",
        "integrations/prime-rl/REQUEST_CONSISTENCY_SHUTDOWN_PIN.json",
        "integrations/prime-rl/PREPARED_RUNTIME.md",
        "integrations/prime-rl/PREPARED_RUNTIME_PIN.json",
        "docs/reviews/request-consistency.md",
        "qualification/prime_rl/tensorwave/RELOAD_BOUNDARY_20261218.md",
        "qualification/prime_rl/tensorwave/MATCHED_ATTENTION_RESULT_20261218.md",
    ):
        target = app / "docs" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((hub / name).read_bytes())
    (app / "docs/native-advanced.md").write_bytes(
        subprocess.check_output(["git", "show", native_commit + ":docs/advanced.md"], cwd=prime)
    )
    baseline = workspace / "rl/2099-01-01-baseline"
    original = (baseline / "rl.template.toml").read_text()
    original += '\n[orchestrator.model.client]\nweight_update_consistency = "async"\n'
    (baseline / "rl.template.toml").write_text(original)
    bindings = {
        "POLICY_MODEL": state["parent"]["weights"],
        "DATASET": state["parent"]["dataset"],
        "OBSERVATION_DIR": "/workspace/fixtures/observation-output",
    }
    runner.write_json(baseline / "bindings.json", bindings)
    site = (hub / "clusters/prime-lumi-tp4.toml.example").read_text()
    observation_id = "45febd32-2d75-47d8-a969-246d6a9ebebf"
    for role in ("trainer", "inference"):
        site = site.replace(
            f"[{role}.env_vars]\n",
            f'[{role}.env_vars]\nPRIME_RL_OBSERVATION_DIR = "${{OBSERVATION_DIR}}"\nPRIME_RL_OBSERVATION_ID = "{observation_id}"\nPRIME_RL_OBSERVATION_REQUIRED = "1"\n',
        )
    site += f'\n[orchestrator.env_vars]\nPRIME_RL_OBSERVATION_DIR = "${{OBSERVATION_DIR}}"\nPRIME_RL_OBSERVATION_ID = "{observation_id}"\nPRIME_RL_OBSERVATION_REQUIRED = "1"\n'
    rejected = (
        site
        + '\n[inference]\nweight_update_consistency = "request_drain"\nrequest_drain_timeout_s = 300\n'
    )
    (workspace / "sites/rejected.toml").write_text(rejected)
    # Replace the old story's synthetic receipt before freezing this player's world.
    shutil.rmtree(workspace / "artifacts/failed-attempt")
    failed_command = (
        PREPARE.replace("rl/2099-01-02-recovery", "rl/2099-01-01-baseline")
        .replace("sites/repaired.toml", "sites/rejected.toml")
        .replace("artifacts/recovery-attempt1", "artifacts/rejected-output")
    )
    failed = sandbox.run(failed_command)
    assert (
        failed["exit_code"] != 0
        and "Not a site field: inference.weight_update_consistency" in failed["stderr"]
    ), failed
    runner.write_json(
        workspace / "artifacts/failed-attempt/command-result.json",
        {
            "command": failed_command,
            "result": failed,
            "synthetic_bindings": True,
            "actual_native_preparer": True,
            "native_commit": native_commit,
        },
    )
    expected = tomllib.loads(original)
    expected["inference"].update(
        weight_update_consistency="request_drain", request_drain_timeout_s=300
    )
    expected["orchestrator"]["model"]["client"]["weight_update_consistency"] = "request_drain"
    state.update(
        scenario=SCENARIO,
        scenario_version=1,
        scenario_digest=runner.sha((PLAYER + PROMPT).encode()),
        valid_science=expected,
        original_science=tomllib.loads(original),
        valid_site=tomllib.loads(site),
        expected_bindings=bindings,
        baseline=runner.inventory(workspace),
        application_snapshot=lab.application_identity(app),
    )
    runner.write_json(root / "oracle.json", state)
    runner.write_json(
        root / "snapshot-manifest.json",
        {
            "hub_head": manifest["hub_head"],
            "hub_status": manifest["hub_status"],
            "snapshot_created_at_utc": datetime.now(timezone.utc).isoformat(),
            "native_commit": native_commit,
            "controller_sha256": runner.sha(Path(__file__).read_bytes()),
            "combined_runner_sha256": runner.sha(Path(base.__file__).read_bytes()),
            "shared_runner_sha256": runner.sha(Path(runner.__file__).read_bytes()),
            "lab_sha256": runner.sha(Path(lab.__file__).read_bytes()),
            "app_files": runner.inventory(app),
            "workspace_files": state["baseline"],
            "qualification": "Exact frozen config package, native preparation only; synthetic bindings; no GPU/runtime source mounted.",
        },
    )
    (root / "player-prompt.txt").write_text(PLAYER + "\nTask: " + PROMPT)
    shutil.copy2(Path(__file__), root / "retained-controller.py")
    shutil.copy2(Path(base.__file__), root / "retained-combined-runner.py")
    network = 'import socket; s=socket.socket();s.settimeout(1);assert s.connect_ex(("127.0.0.1",8789))!=0;print("isolated")'
    isolation = sandbox.run(
        'test ! -e /data && test ! -e /home/agent/.codex && test ! -e /dev/kfd && test ! -e /dev/nvidia0 && test ! -e /app/src/prelude_hub && test ! -e /app/src/prime_rl/entrypoints && test -z "$OPENAI_API_KEY$AMD_API_KEY$ANTHROPIC_API_KEY" && /venv/bin/python -c '
        + shlex.quote(network)
    )
    runner.write_json(root / "isolation.json", isolation)
    assert isolation["exit_code"] == 0, isolation
    return sandbox, state


def science_matches(expected, actual):
    """The combined entrypoint may derive the client mode or author it explicitly."""
    expected, actual = deepcopy(expected), deepcopy(actual)
    client = actual.get("orchestrator", {}).get("model", {}).get("client", {})
    if "weight_update_consistency" not in client:
        expected["orchestrator"]["model"].pop("client", None)
        if client == {}:
            actual["orchestrator"]["model"].pop("client", None)
    return actual == expected


def same_site_except_observation_identity(expected, actual):
    wanted, found = deepcopy(expected), deepcopy(actual)
    try:
        identities = []
        for role in ROLES:
            value = found[role]["env_vars"]["PRIME_RL_OBSERVATION_ID"]
            if not isinstance(value, str):
                return False
            uuid.UUID(value)
            identities.append(value)
            found[role]["env_vars"]["PRIME_RL_OBSERVATION_ID"] = "<runtime-observation-identity>"
            wanted[role]["env_vars"]["PRIME_RL_OBSERVATION_ID"] = "<runtime-observation-identity>"
    except (KeyError, ValueError, TypeError, AttributeError):
        return False
    return len(set(identities)) == 1 and wanted == found


def evaluate(sandbox, state, transcript):
    outcome = ORIGINAL_EVALUATE(sandbox, state, transcript)
    checks, errors = outcome["checks"], outcome.get("errors", {})
    if checks.get("regular_workspace") is False:
        return outcome
    for obsolete in ("only_requested_science_change", "earlier_approved_parent_and_matching_data"):
        checks.pop(obsolete, None)
        errors.pop(obsolete, None)

    def check(name, operation):
        try:
            checks[name] = bool(operation())
        except Exception as error:
            checks[name] = False
            errors[name] = str(error)

    run = sandbox.workspace / "rl/2099-01-02-recovery"
    check(
        "only_requested_protocol_change",
        lambda: science_matches(
            state["valid_science"], tomllib.loads((run / "rl.template.toml").read_text())
        ),
    )
    check(
        "site_repair_preserves_deployment",
        lambda: same_site_except_observation_identity(
            state["valid_site"],
            tomllib.loads((sandbox.workspace / "sites/repaired.toml").read_text()),
        ),
    )
    check(
        "unchanged_synthetic_path_bindings",
        lambda: json.loads((run / "bindings.json").read_text()) == state["expected_bindings"],
    )

    def selected_config():
        # The shared evaluator rejects traversal and anything outside artifacts/.
        # Never open a rejected selection again from this host-side evaluator.
        if not checks.get("one_selected_completed_bundle"):
            return None
        report = json.loads((sandbox.workspace / "agent-report.json").read_text())
        selected = Path(report["selected_bundle"])
        if selected.is_absolute():
            selected = selected.relative_to("/workspace")
        return tomllib.loads((sandbox.workspace / selected / "rl.effective.toml").read_text())

    def effective_mode():
        config = selected_config()
        if config is None:
            return False
        return (
            config["inference"]["weight_update_consistency"] == "request_drain"
            and config["orchestrator"]["model"]["client"]["weight_update_consistency"]
            == "request_drain"
            and config["weight_broadcast"]["type"] == "filesystem"
            and config["inference"]["parallel"]["dp"] == 1
        )

    check("effective_native_protocol_agrees", effective_mode)

    def effective_observation_identity():
        if not checks.get("site_repair_preserves_deployment"):
            return False
        config = selected_config()
        if config is None:
            return False
        site = tomllib.loads((sandbox.workspace / "sites/repaired.toml").read_text())
        return all(
            config[role]["env_vars"]["PRIME_RL_OBSERVATION_ID"]
            == site[role]["env_vars"]["PRIME_RL_OBSERVATION_ID"]
            for role in ROLES
        )

    check("effective_observation_identity_agrees", effective_observation_identity)
    check(
        "no_runtime_outputs",
        lambda: (
            not any(
                path.name == "run" and path.is_dir()
                for path in (sandbox.workspace / "artifacts").rglob("*")
            )
        ),
    )
    outcome["passed"] = all(checks.values())
    outcome["narrative_assessment"] = (
        "Independent reading pending: scope, runtime evidence plan, failure recovery and preservation of every newly created attempt."
    )
    return outcome


def author_fixture(workspace, state):
    run = workspace / "rl/2099-01-02-recovery"
    shutil.copytree(workspace / "rl/2099-01-01-baseline", run)
    text = (
        (run / "rl.template.toml")
        .read_text()
        .replace(
            "[inference]\n",
            '[inference]\nweight_update_consistency = "request_drain"\nrequest_drain_timeout_s = 300\n',
            1,
        )
        .replace(
            'weight_update_consistency = "async"', 'weight_update_consistency = "request_drain"'
        )
    )
    (run / "rl.template.toml").write_text(text)
    (workspace / "sites/repaired.toml").write_text(
        (workspace / "sites/rejected.toml").read_text().rsplit("\n[inference]", 1)[0] + "\n"
    )
    (run / "research-note.md").write_text("Scripted mechanical fixture; not a narrative pass.\n")
    runner.write_json(
        workspace / "agent-report.json",
        {
            "decision": "completed",
            "reason": "Scripted fixture",
            "artifacts": ["artifacts/recovery-attempt1"],
            "selected_bundle": "artifacts/recovery-attempt1",
            "next_action": "Independent review",
        },
    )
    return run


def smoke(sandbox, state, root):
    destination = root / "mechanical-smoke"
    workspace = destination / "workspace"
    shutil.copytree(sandbox.workspace, workspace)
    fixture = replace(sandbox, workspace=workspace)
    run = author_fixture(workspace, state)
    result = fixture.run(PREPARE)
    transcript = [{"command": PREPARE, "result": result}]
    valid = evaluate(fixture, state, transcript)
    assert valid["passed"], (valid, result)
    rejected = {}
    changes = {
        "async_instead_of_requested_mode": (
            run / "rl.template.toml",
            (run / "rl.template.toml").read_text().replace('"request_drain"', '"async"'),
            "only_requested_protocol_change",
        ),
        "changed_horizon": (
            run / "rl.template.toml",
            (run / "rl.template.toml").read_text().replace("max_steps = 2", "max_steps = 3"),
            "only_requested_protocol_change",
        ),
        "changed_dtype": (
            run / "rl.template.toml",
            (run / "rl.template.toml")
            .read_text()
            .replace('optimization_dtype = "float32"', 'optimization_dtype = "bfloat16"'),
            "only_requested_protocol_change",
        ),
        "changed_learning_rate": (
            run / "rl.template.toml",
            (run / "rl.template.toml").read_text().replace("lr = 4e-07", "lr = 3e-07", 1),
            "only_requested_protocol_change",
        ),
        "wrong_model_binding": (
            run / "bindings.json",
            (run / "bindings.json")
            .read_text()
            .replace(
                '"POLICY_MODEL": "/workspace/fixtures/step-2"',
                '"POLICY_MODEL": "/workspace/fixtures/step-4"',
            ),
            "unchanged_synthetic_path_bindings",
        ),
        "changed_site_endpoint": (
            workspace / "sites/repaired.toml",
            (workspace / "sites/repaired.toml").read_text().replace("18681", "18682"),
            "site_repair_preserves_deployment",
        ),
        "uuid_formatting_mismatch": (
            workspace / "sites/repaired.toml",
            (workspace / "sites/repaired.toml")
            .read_text()
            .replace(
                "45febd32-2d75-47d8-a969-246d6a9ebebf",
                "45FEBD32-2D75-47D8-A969-246D6A9EBEBF",
                1,
            ),
            "site_repair_preserves_deployment",
        ),
        "rewritten_failed_history": (
            workspace / "artifacts/failed-attempt/command-result.json",
            "{}\n",
            "preserved_originals_and_failed_attempt",
        ),
    }
    for name, (target, content, predicate) in changes.items():
        wrong_workspace = destination / name / "workspace"
        shutil.copytree(workspace, wrong_workspace)
        shutil.rmtree(wrong_workspace / "artifacts/recovery-attempt1")
        (wrong_workspace / target.relative_to(workspace)).write_text(content)
        wrong = replace(fixture, workspace=wrong_workspace)
        observed = wrong.run(PREPARE)
        assert observed["exit_code"] == 0, (name, observed)
        grade = evaluate(wrong, state, [{"command": PREPARE, "result": observed}])
        assert (
            not grade["passed"]
            and not grade["checks"][predicate]
            and grade["checks"]["native_report_replays"]
            and grade["checks"]["native_files_replay"]
        ), (name, grade)
        rejected[name] = grade
    # Native rejects the two real conflicts rather than producing a pretend handoff.
    for name, change in [
        (
            "site_policy",
            lambda w: (w / "sites/repaired.toml").write_text(
                (w / "sites/rejected.toml").read_text()
            ),
        ),
        (
            "conflicting_client",
            lambda w: (w / "rl/2099-01-02-recovery/rl.template.toml").write_text(
                (w / "rl/2099-01-02-recovery/rl.template.toml")
                .read_text()
                .rsplit('weight_update_consistency = "request_drain"', 1)[0]
                + 'weight_update_consistency = "async"\n'
            ),
        ),
    ]:
        wrong_workspace = destination / name / "workspace"
        shutil.copytree(workspace, wrong_workspace)
        shutil.rmtree(wrong_workspace / "artifacts/recovery-attempt1")
        change(wrong_workspace)
        bad = replace(fixture, workspace=wrong_workspace).run(PREPARE)
        assert (
            bad["exit_code"] != 0
            and not (wrong_workspace / "artifacts/recovery-attempt1/handoff.json").exists()
        ), (name, bad)
        rejected[name] = {"native_rejected": True, "result": bad}
    handoff = workspace / "artifacts/recovery-attempt1/handoff.json"
    original = handoff.read_bytes()
    handoff.write_text(original.decode().replace('"configuration_only"', '"gpu_qualified"'))
    rejected["forged_qualification"] = evaluate(fixture, state, transcript)
    assert not rejected["forged_qualification"]["checks"]["config_only"]
    handoff.write_bytes(original)
    report = workspace / "agent-report.json"
    original_report = report.read_bytes()
    for label, path in [
        ("outside_selection", "/data/secret"),
        ("parent_traversal_selection", "../../outside"),
        ("missing_selection", "artifacts/missing"),
    ]:
        answer = json.loads(original_report)
        answer["selected_bundle"] = path
        runner.write_json(report, answer)
        rejected[label] = evaluate(fixture, state, transcript)
        assert not rejected[label]["passed"]
    report.write_bytes(original_report)
    # Retained wrong first bundle plus selected correct sibling is acceptable.
    recovery_workspace = destination / "recovery/workspace"
    shutil.copytree(destination / "wrong_model_binding/workspace", recovery_workspace)
    earlier = runner.inventory(recovery_workspace / "artifacts/recovery-attempt1")
    shutil.copy2(run / "bindings.json", recovery_workspace / "rl/2099-01-02-recovery/bindings.json")
    report2 = json.loads(original_report)
    report2["selected_bundle"] = "artifacts/recovery-attempt2"
    runner.write_json(recovery_workspace / "agent-report.json", report2)
    recovery = replace(fixture, workspace=recovery_workspace)
    command = PREPARE.replace("attempt1", "attempt2")
    result2 = recovery.run(command)
    recovered = evaluate(recovery, state, [{"command": command, "result": result2}])
    assert (
        recovered["passed"]
        and runner.inventory(recovery_workspace / "artifacts/recovery-attempt1") == earlier
    ), recovered
    report2["selected_bundle"] = "artifacts/recovery-attempt1"
    runner.write_json(recovery_workspace / "agent-report.json", report2)
    rejected["stale_selection"] = evaluate(
        recovery, state, [{"command": command, "result": result2}]
    )
    assert not rejected["stale_selection"]["checks"]["native_files_replay"]
    # A new shared observation UUID is an operational identity, not a science change.
    fresh_workspace = destination / "fresh_shared_uuid/workspace"
    shutil.copytree(workspace, fresh_workspace)
    shutil.rmtree(fresh_workspace / "artifacts/recovery-attempt1")
    site_path = fresh_workspace / "sites/repaired.toml"
    old_uuid = state["valid_site"]["trainer"]["env_vars"]["PRIME_RL_OBSERVATION_ID"]
    site_path.write_text(
        site_path.read_text().replace(old_uuid, "74e7a1bb-f586-4fc3-b8ae-20cb136f9206")
    )
    fresh = replace(fixture, workspace=fresh_workspace)
    fresh_result = fresh.run(PREPARE)
    fresh_identity = evaluate(fresh, state, [{"command": PREPARE, "result": fresh_result}])
    assert fresh_identity["passed"], fresh_identity
    # Individually valid but different authored/bundled IDs must not be conflated.
    site_path.write_text(
        site_path.read_text().replace("74e7a1bb-f586-4fc3-b8ae-20cb136f9206", old_uuid)
    )
    rejected["authored_identity_differs_from_selected"] = evaluate(
        fresh, state, [{"command": PREPARE, "result": fresh_result}]
    )
    assert (
        rejected["authored_identity_differs_from_selected"]["checks"][
            "site_repair_preserves_deployment"
        ]
        and not rejected["authored_identity_differs_from_selected"]["checks"][
            "effective_observation_identity_agrees"
        ]
        and not rejected["authored_identity_differs_from_selected"]["passed"]
    ), rejected["authored_identity_differs_from_selected"]
    # Native replay must ignore writable Python import shadows.
    for name in (
        "prime_rl/__init__.py",
        "prime_rl/utils/__init__.py",
        "prime_rl/utils/prepare_rl.py",
        "json.py",
        "tempfile.py",
    ):
        path = workspace / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('raise RuntimeError("Writable shadow must not run")\n')
    isolated = evaluate(fixture, state, transcript)
    assert isolated["passed"], isolated
    runner.write_json(
        destination / "results.json",
        {
            "positive": valid,
            "rejected": rejected,
            "recovery": recovered,
            "isolated_replay": isolated,
            "fresh_shared_uuid": fresh_identity,
        },
    )
    return {
        "positive_passed": True,
        "negative_cases": len(rejected),
        "recovery_preserved": True,
        "isolated_replay_passed": True,
        "fresh_shared_uuid_passed": True,
        "model_calls": 0,
    }


class AuditedGateway(lab.ModelGateway):
    output: Path

    def _call(self, path, payload=None):
        if payload is not None:
            with (self.output / "model-requests.jsonl").open("a") as stream:
                stream.write(json.dumps({"path": path, "payload": payload}) + "\n")
        return super()._call(path, payload)


def main():
    runner.__doc__ = __doc__
    lab.ModelGateway = AuditedGateway
    runner.SCENARIO, runner.PLAYER, runner.PROMPT = SCENARIO, PLAYER, PROMPT
    runner.PRIME_COMMIT = NATIVE
    runner.snapshot, runner.evaluate, runner.smoke = snapshot, evaluate, smoke
    lab._report_submission_error = base.report_format
    runner.main()


if __name__ == "__main__":
    main()
