"""Human and machine CLI stories exercise the same application service."""
import json
import sys

import pytest
import yaml

from prelude_hub.cli import main
from prelude_hub.service import Hub


def invoke(capsys, workspace, *arguments):
    code = main([*map(str, arguments), "--workspace", str(workspace), "--json"])
    captured = capsys.readouterr()
    value = json.loads(captured.out)
    assert (code == 0) == value["ok"], value
    return code, value.get("result", value.get("error"))


def test_cli_full_edit_freeze_run_compare_repair_decide_story(tmp_path, capsys):
    workspace = tmp_path / "research"
    code, created = invoke(capsys, workspace, "init", workspace)
    assert code == 0
    experiment = created["experiment"]
    for command in ("plan", "diff", "validate"):
        code, plan = invoke(capsys, workspace, command, experiment)
        assert code == 0 and plan["changes"] == ["data_build"]
    code, stale = invoke(capsys, workspace, "run", experiment)
    assert code == 2 and stale["code"] == "STALE_LOCK"
    _, frozen = invoke(capsys, workspace, "freeze", experiment)
    _, baseline = invoke(capsys, workspace, "run", experiment)
    _, treatment = invoke(capsys, workspace, "run", frozen["locks"]["treatment"], "--site", "slurm-shim")
    _, comparison = invoke(capsys, workspace, "compare", baseline["evaluation"], treatment["evaluation"])
    assert comparison["eligible"] and comparison["simulation"]
    _, remaining = invoke(capsys, workspace, "remaining", baseline["checkpoint"], created["canonical"])
    assert remaining["status"] == "verified"
    _, merged = invoke(capsys, workspace, "merge", baseline["checkpoint"], treatment["checkpoint"])
    assert merged["checkpoint"]
    changes = tmp_path / "repair.json"
    changes.write_text('{"scorer":"fixture-score-v2"}')
    _, repaired = invoke(capsys, workspace, "replay", baseline["evaluation"], "--repair", "numeric", "--changes", changes)
    assert repaired["parent"] == baseline["evaluation"]
    _, extracted = invoke(capsys, workspace, "replay", baseline["evaluation"], "--repair", "extraction")
    assert extracted["parent"] == baseline["evaluation"]
    target = frozen["plan"]["arms"]["treatment"]["data_build"]
    _, decision = invoke(capsys, workspace, "recommend", "simulation/prelude/reference/sft", target,
                         "--evidence", comparison["comparison"], "--rationale", "Checked CPU reference")
    _, retained = invoke(capsys, workspace, "recommend", "simulation/prelude/reference/sft", target,
                         "--evidence", comparison["comparison"], "--rationale", "Retain pending real qualification",
                         "--action", "retain", "--expected", decision["decision"])
    assert retained["decision"] != decision["decision"]
    _, verified = invoke(capsys, workspace, "verify", retained["decision"])
    assert baseline["lock"] in verified["verified"]
    _, retried = invoke(capsys, workspace, "retry", baseline["run"])
    assert retried["run"] != baseline["run"]
    _, status = invoke(capsys, workspace, "status")
    assert sum(item["kind"] == "run" for item in status["runs"]) == 3
    assert sum(item["kind"] == "merge_run" for item in status["runs"]) == 1
    assert len(status["runs"]) == 4 and status["unresolved_requests"] == []
    for item in status["runs"]:
        kind = "merge-run" if item["kind"] == "merge_run" else "run"
        code, inspected = invoke(capsys, workspace, "inspect", kind + ":" + item["id"][7:19])
        assert code == 0 and inspected["id"] == item["id"]


def test_run_lock_rejects_conflicting_explicit_arm_before_work(tmp_path, capsys):
    workspace = tmp_path / "research"
    _, created = invoke(capsys, workspace, "init", workspace)
    _, frozen = invoke(capsys, workspace, "freeze", created["experiment"])
    hub = Hub(workspace)
    before = hub.store.list()
    for arm, requested in (("baseline", "treatment"), ("treatment", "baseline")):
        code, error = invoke(capsys, workspace, "run", frozen["locks"][arm], "--arm", requested)
        assert code == 2 and error["code"] == "LOCK_ARM_MISMATCH"
        assert error["location"] == frozen["locks"][arm]
        assert arm in error["message"] and requested in error["message"]
        assert "hub inspect --kind lock" in error["hint"] and requested in error["hint"]
        assert hub.store.list() == before
        assert not (hub.store.root / "work").exists()
    for reference in (frozen["locks"]["treatment"], created["experiment"]):
        code, treatment = invoke(capsys, workspace, "run", reference, "--arm", "treatment")
        assert code == 0 and treatment["lock"] == frozen["locks"]["treatment"]


def test_cli_discovery_doctor_build_and_custom_site(tmp_path, capsys):
    workspace = tmp_path / "workspace"
    for schema in ("experiment", "site", "mapping"):
        code, example = invoke(capsys, workspace, "inspect", "--schema", schema)
        assert code == 0 and example
    _, doctor = invoke(capsys, workspace, "doctor")
    assert doctor["ready"] and doctor["cpu_mask_check"]
    source = tmp_path / "rows.jsonl"
    source.write_text('{"question":"Hello?","response":"Hi!","private_note":"retain separately"}\n')
    mapping = tmp_path / "mapping.json"
    mapping.write_text(json.dumps({"rename": {"question": "prompt"}, "retain": {"private_note": "note"}}))
    code, built = invoke(capsys, workspace, "build", source, "--adapter", "prompt-response", "--mapping", mapping, "--max-rows", "1")
    assert code == 0, built
    _, selected = invoke(capsys, workspace, "select", built["canonical"], "--threshold", "0")
    _, artifacts = invoke(capsys, workspace, "inspect", "--limit", "2")
    assert len(artifacts["artifacts"]) == 2 and artifacts["total"] > 2
    _, summary = invoke(capsys, workspace, "inspect", selected["build"])
    assert summary["simulation"] and "labels" in summary
    _, full = invoke(capsys, workspace, "inspect", selected["build"], "--full")
    assert full["payload"]["population"] == built["canonical"]
    site = tmp_path / "site.yaml"
    site.write_text(yaml.safe_dump({"schema_version": 1, "name": "site-a", "scheduler": "local",
                                    "work_root": str(tmp_path / "workers"), "storage_root": str(workspace / ".hub")}))
    _, site_seen = invoke(capsys, workspace, "inspect", site)
    assert site_seen["name"] == "site-a"
    fresh = tmp_path / "campaign"
    _, created = invoke(capsys, fresh, "init", fresh)
    _, frozen = invoke(capsys, fresh, "freeze", created["experiment"])
    code, ran = invoke(capsys, fresh, "run", frozen["locks"]["baseline"], "--site", site)
    assert code == 0 and ran["state"] == "succeeded"


def test_cli_errors_are_structured_with_next_action(tmp_path, capsys):
    for args, expected in [((), "USAGE"), (("unknown",), "USAGE"), (("inspect", "--limit", "0"), "USAGE"),
                           (("inspect", "bad-ref"), "INVALID_REFERENCE")]:
        code, error = invoke(capsys, tmp_path, *args)
        assert code == 2 and error["code"] == expected
        assert set(error) == {"code", "message", "location", "hint"}
    for flag in ("--workspace", "--state"):
        assert main(["status", "--json", flag]) == 2
        assert json.loads(capsys.readouterr().out)["error"]["code"] == "USAGE"
    missing = tmp_path / "not-here.json"
    code, error = invoke(capsys, tmp_path, "build", missing, "--mapping", missing)
    assert code == 2 and error["code"] == "JSON_READ"
    mapping = tmp_path / "invalid.json"
    mapping.write_text("[]")
    code, error = invoke(capsys, tmp_path, "build", missing, "--mapping", mapping)
    assert code == 2 and error["code"] == "INVALID_CONFIG"


def test_yaml_policy_fragments_and_public_build_discovery(tmp_path, capsys):
    source = tmp_path / "rows.jsonl"
    source.write_text('\n'.join(json.dumps(row) for row in [
        {"question": "Hi", "response": "Hello", "private_note": "retained", "language": "no"},
        {"question": "Broken", "response": "Bad <unused17> answer", "private_note": "retained", "language": "no"},
    ]) + '\n')
    mapping, cleaning, preparation = (tmp_path / name for name in ("mapping.yaml", "cleaning.yml", "preparation.yaml"))
    mapping.write_text("rename:\n  question: prompt\nretain:\n  private_note: note\n")
    cleaning.write_text("reject_unused_tokens: true\n")
    preparation.write_text("supervision: all_assistant\nreasoning: preserve\nmax_tokens: 8192\ntruncation: reject\n")
    workspace = tmp_path / "workspace"
    code, built = invoke(capsys, workspace, "build", source, "--adapter", "prompt-response", "--mapping", mapping, "--cleaning", cleaning)
    assert code == 0 and built["rows"] == 1 and built["rejected_rows"] == 1
    hub = Hub(workspace)
    record = hub.store.get(built["canonical"])["payload"]["records"][0]
    assert record["declared_language"] == "no"
    code, selected = invoke(capsys, workspace, "select", built["canonical"], "--threshold", "0", "--preparation", preparation)
    assert code == 0
    for kind in ("build", "selection"):
        code, discovered = invoke(capsys, workspace, "inspect", "--kind", kind)
        assert code == 0 and discovered == {"artifacts": [{"id": selected["build"], "kind": "selection"}], "total": 1}
    before = {item["id"] for item in hub.store.list()}
    cleaning.write_text("reject_unused_tokens: true\nreject_unused_tokens: false\n")
    code, error = invoke(capsys, workspace, "build", source, "--adapter", "prompt-response", "--mapping", mapping, "--cleaning", cleaning)
    assert code == 2 and error["code"] == "DUPLICATE_KEY"
    assert {item["id"] for item in hub.store.list()} == before


def test_human_output_help_sysargv_and_external_state(tmp_path, capsys, monkeypatch):
    assert main(["status", "--workspace", str(tmp_path), "--state", str(tmp_path / "retained")]) == 0
    assert "runs" in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", ["hub", "--workspace", str(tmp_path), "--json", "status"])
    assert main() == 0
    assert json.loads(capsys.readouterr().out)["ok"]
    with pytest.raises(SystemExit) as error:
        main(["--help"])
    assert error.value.code == 0
    assert "Start:" in capsys.readouterr().out
    assert main(["unknown"]) == 2
    assert "USAGE" in capsys.readouterr().out


def test_cli_full_demo_human_output(tmp_path, capsys):
    assert main(["demo", "--workspace", str(tmp_path / "demo")]) == 0
    output = capsys.readouterr().out
    assert "CPU reference campaign completed" in output
    assert "simulated" in output and "Next:" in output
    assert len(output.splitlines()) < 20


def test_cli_unexpected_input_errors_are_reported(tmp_path, capsys, monkeypatch):
    def fail(*args, **kwargs):
        raise OSError("filesystem unavailable")
    monkeypatch.setattr("prelude_hub.cli.dispatch", fail)
    assert main(["status", "--workspace", str(tmp_path), "--json"]) == 2
    assert json.loads(capsys.readouterr().out)["error"]["code"] == "OPERATION_FAILED"
    assert main(["status", "--workspace", str(tmp_path)]) == 2
    assert "OPERATION_FAILED" in capsys.readouterr().out


def test_human_story_stays_readable_through_failures_and_recovery(tmp_path, capsys):
    workspace = tmp_path / "human"
    def human(*args):
        assert main([*map(str, args), "--workspace", str(workspace)]) == 0
        text = capsys.readouterr().out
        assert len(text.splitlines()) < 40
        return text
    assert "Edit:" in human("init", workspace)
    experiment = workspace / "models/prelude/reference/experiments/judge-ab.yaml"
    preview = human("plan", experiment)
    assert "Matched budget" in preview and "baseline" in preview and "treatment" in preview
    assert "Frozen arm locks" in human("freeze", experiment)
    hub = Hub(workspace)
    locks = {item["payload"]["arm"]: item["id"] for item in hub.store.list("lock")}
    assert "Checkpoint:" in human("run", locks["baseline"])
    first = hub.status()["runs"][0]
    assert "CPU run succeeded" in human("retry", first["id"])
    assert "Tokeniz" in human("doctor")
    assert "recorded runs" in human("status")
    population = hub.store.list("canonical")[0]["id"]
    assert "Verified remaining rows" in human("remaining", first["checkpoint"], population)
    second = hub.run(locks["treatment"])
    assert "fixture, not model quality" in human("compare", first["evaluation"], second["evaluation"])
    assert "Unmatched training quantities:" in human("compare", first["evaluation"], second["evaluation"])
    assert '"kind": "checkpoint"' in human("inspect", first["checkpoint"])
    coarse = hub.run(locks["treatment"], granularity="checkpoint")
    assert "Row exclusion is blocked" in human("remaining", coarse["checkpoint"], population)
    hub.store.put("run_request", {"request_id": "controller-interrupted", "simulation": True})
    assert "unknown" in human("status")


def test_cli_records_blocked_note_and_discloses_incomplete_training(tmp_path, capsys):
    workspace = tmp_path / "incomplete"
    _, initialized = invoke(capsys, workspace, "init", workspace)
    _, frozen = invoke(capsys, workspace, "freeze", initialized["experiment"])
    assert main(["run", frozen["locks"]["baseline"], "--fault", "uncommitted", "--workspace", str(workspace)]) == 0
    output = capsys.readouterr().out
    assert "CPU run incomplete" in output and "succeeded" not in output
    assert main(["note", "simulation/prelude/reference", "--decision", "defer", "--reason", "Await complete commitment", "--workspace", str(workspace)]) == 0
    assert "defer" in capsys.readouterr().out
    code, result = invoke(capsys, workspace, "recommendation", "simulation/prelude/reference")
    assert code == 0
    assert result["current"] is None
    code, listed = invoke(capsys, workspace, "recommendation")
    assert code == 0
    assert any(scope["scope"] == "simulation/prelude/reference" and scope["notes"] == 1 for scope in listed["scopes"])
