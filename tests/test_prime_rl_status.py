"""Offline observation remains distinct from acceptance and live worker state."""

import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from prelude_hub import entrypoint, native_cli, prime_rl_status as status
from prelude_hub.errors import HubError
from prepared_rl_fixture import save
from test_prime_rl_prepared import bundle, run
from test_execution_gpu_slurm import cluster as cluster, facts


@pytest.fixture
def prep(tmp_path):
    root = tmp_path / "prepared"
    save(root / "handoff.json", {"schema_version": 1, "status": "native_combined_config_validated"})
    return root


def completion(prep, **changes):
    value = {"schema_version": 1, "kind": "prime_rl_run_completion", "status": "incomplete",
             "failure": None, "lifecycle": None}
    save(prep / "run-completion.json", {**value, **changes})


def snapshot(root):
    return {str(p.relative_to(root)): (p.stat().st_mtime_ns, p.read_bytes())
            for p in root.rglob("*") if p.is_file()}


@pytest.mark.parametrize("schema", [1, 2])
def test_fresh_and_claimed_preparations_are_read_only(prep, schema):
    save(prep / "handoff.json", {"schema_version": schema, "status":
         "native_combined_config_validated" if schema == 1 else "native_component_plan_validated"})
    before = snapshot(prep)
    result = status.status_prepared(prep)
    assert result["status"] == "prepared" and result["simulation"] is None
    assert result["hub_acceptance"] == "not_recorded" and result["liveness"] == "unknown"
    assert snapshot(prep) == before and not (prep / "execution").exists()
    (prep / "execution").mkdir()
    assert status.status_prepared(prep)["status"] == "incomplete"


@pytest.mark.parametrize("changes,expected", [
    ({}, "provisional"), ({"status": "failed"}, "provisional"),
    ({"status": "failed", "failure": "trainer exited 9"}, "failed_recorded"),
    ({"status": "completed"}, "completed_recorded"),
    ({"status": "completed", "failure": "contradiction"}, "unknown"),
    ({"schema_version": True}, "unknown"), ({"schema_version": 3}, "unknown"),
    ({"kind": "other"}, "unknown"), ({"status": "running"}, "unknown"),
    ({"status": "failed", "failure": {}}, "unknown"),
    ({"status": "failed", "failure": " "}, "unknown"),
    ({"lifecycle": {"path": "pending"}}, "unknown"),
])
def test_native_completion_never_proves_hub_acceptance_or_current_liveness(prep, changes, expected):
    completion(prep, **changes)
    result = status.status_prepared(prep)
    assert result["native_completion"] == expected
    assert result["hub_acceptance"] == "not_recorded" and result["liveness"] == "unknown"
    assert result["status"] == ("failed" if expected == "failed_recorded" else "incomplete")
    assert "resume is unavailable" in result["next"]


def test_actual_cpu_run_has_separate_verified_acceptance_and_no_payload_reads(tmp_path, monkeypatch):
    case = bundle(tmp_path)
    run(case)
    prep = case["prepared"]
    before = snapshot(prep)
    original = status._bytes

    def controls_only(path):
        assert path.suffix == ".json" and path.parent != prep / "run"
        return original(path)

    monkeypatch.setattr(status, "_bytes", controls_only)
    result = status.status_prepared(prep)
    assert result["status"] == "completed" and result["hub_acceptance"] == "recorded"
    assert result["native_completion"] == "completed_recorded" and result["simulation"] is True
    assert result["qualification"] == "unassessed" and not result["release_eligible"]
    assert result["process_records"][0]["exit_code"] == 0
    assert snapshot(prep) == before
    monkeypatch.setattr(status, "_bytes", original)
    path = capture(prep)
    (prep / "run-lifecycle.json").write_text("{")
    result = status.status_prepared(prep)
    assert result["status"] == "completed" and result["scheduler"]["query_command"]
    path.write_text("partial")
    result = status.status_prepared(prep)
    assert result["status"] == "completed" and result["scheduler"]["query_command"] is None
    # Changes to a referenced control remove acceptance without reading checkpoints.
    with (prep / "inputs.json").open("a") as stream:
        stream.write(" ")
    result = status.status_prepared(prep)
    assert result["status"] == "incomplete" and result["hub_acceptance"] == "inconsistent"
    assert result["notes"]


def test_actual_slurm_writer_records_are_readable_without_observing_slurm(prep, cluster, monkeypatch):
    from prelude_hub.execution import JobSpec
    from prelude_hub.pinned_files import file_entry
    training = prep / "execution/training"
    training.mkdir(parents=True)
    (cluster.site.work_root / "scontrol.out").write_text(facts(Restarts="0"))
    identity = cluster.submit(JobSpec((sys.executable, "-c", "print('fixture worker')"), training, simulation=True))
    receipt = cluster.wait(identity)
    save(prep / "execution/receipt.json", receipt)

    def control(argv, **kwargs):
        output = ("42.3|COMPLETED|0:0|2026-12-17T16:00:00|nodeA|1|1\n" if argv[0] == "sacct"
                  else "nodeA\n" if argv[2] == "hostnames" else "ProctrackType = proctrack/cgroup\n")
        return SimpleNamespace(stdout=output, stderr="", returncode=0)

    monkeypatch.setattr(cluster, "_control", control)
    save(prep / "execution/terminal.json", cluster.terminal_step(identity))
    completion(prep, status="completed")
    save(prep / "inputs.json", {"simulation": True, "allocation": "42"})
    result = {"kind": "native_prime_run", "status": "completed", "prepared": str(prep),
              "execution": str(prep / "execution"), "simulation": True}
    for key, name in (("inputs", "inputs.json"), ("completion", "run-completion.json"), ("receipt", "execution/receipt.json")):
        result[key] = {"path": str(prep / name), **file_entry(prep / name)}
    save(prep / "execution/result.json", result)
    before = snapshot(prep)
    observed = status.status_prepared(prep)
    assert observed["status"] == "completed" and observed["terminal_states_recorded"] == ["COMPLETED"]
    assert observed["scheduler"]["query_argv"][3] == "--jobs=42.3"
    assert len(observed["scheduler"]["observations"]) == 3 and not observed["notes"]
    assert snapshot(prep) == before


@pytest.mark.parametrize("fault", ["missing", "bad_pin", "foreign_path", "failure", "empty_result", "wrong_kind"])
def test_completion_controls_cannot_be_laundered(prep, fault):
    from prelude_hub.pinned_files import file_entry
    completion(prep, status="completed")
    save(prep / "inputs.json", {"simulation": False})
    save(prep / "execution/receipt.json", {"simulation": False, "state": "completed", "exit_code": 0})
    result = {"kind": "native_prime_run", "status": "completed", "prepared": str(prep),
              "execution": str(prep / "execution"), "simulation": False}
    for key, name in (("inputs", "inputs.json"), ("completion", "run-completion.json"), ("receipt", "execution/receipt.json")):
        path = prep / name
        result[key] = {"path": str(path), **file_entry(path)}
    if fault == "missing":
        (prep / "inputs.json").unlink()
    elif fault == "bad_pin":
        result["receipt"] = "bad"
    elif fault == "foreign_path":
        result["inputs"]["path"] = "/unrelated/inputs.json"
    elif fault == "failure":
        save(prep / "execution/failure.json", {"error": "accounting expired"})
    elif fault == "empty_result":
        result = {}
    else:
        result["kind"] = "other"
    save(prep / "execution/result.json", result)
    observed = status.status_prepared(prep)
    assert observed["status"] != "completed" and observed["liveness"] == "unknown"


def capture(prep, *, multi=False, step="3", job="42", name="slurm-allocation-one"):
    training = prep / "execution/training"
    path = training / (name + ".step")
    save(training / (name + ".submission.json"), {"kind": "slurm_submission", "capture": str(path),
         "allocation_id": job, "cwd": str(training)})
    fields = [job, step, "worker", "4", "0"]
    if multi:
        fields += ["0", "2", "0", "0", "1", "2"]
        path = path.with_name(path.name + ".0")
    path.write_text("\n".join(fields) + "\n")
    return path


@pytest.mark.parametrize("multi", [False, True])
def test_in_progress_capture_offers_exact_read_only_query(prep, multi):
    capture(prep, multi=multi)
    completion(prep, status="failed")
    before = snapshot(prep)
    result = status.status_prepared(prep)
    assert result["status"] == "incomplete"
    assert result["scheduler"]["query_argv"][3] == "--jobs=42.3"
    assert "sacct --noheader" in result["scheduler"]["query_command"]
    assert result["scheduler"]["observations"][0]["restart_count"] == ("1" if multi else None)
    assert snapshot(prep) == before


def test_receipt_and_terminal_supply_same_handle_without_live_observation(prep):
    step = {"job_id": "42", "step_id": "3", "restart_count": 0}
    save(prep / "execution/receipt.json", {"state": "completed", "exit_code": 0,
         "scheduler": {"name": "slurm", "allocation_id": "42", "step": step}})
    save(prep / "execution/terminal.json", {**step, "state": "COMPLETED"})
    save(prep / "run-lifecycle.json", {"owned_processes_stopped": True})
    result = status.status_prepared(prep)
    assert result["terminal_states_recorded"] == ["COMPLETED"] and result["liveness"] == "unknown"
    assert result["native_owned_processes_stopped_recorded"] is True
    assert result["scheduler"]["query_command"] and result["status"] == "incomplete"


@pytest.mark.parametrize("scheduler", [None, {}, {"step": None}, {"step": {"job_id": "42"}, "allocation_id": "42"}])
def test_receipt_without_exact_step_is_not_a_live_status(prep, scheduler):
    save(prep / "execution/receipt.json", {"scheduler": scheduler})
    result = status.status_prepared(prep)
    assert result["scheduler"]["query_command"] is None and result["liveness"] == "unknown"


@pytest.mark.parametrize("restart", [2, "unknown"])
def test_restart_conflicts_suppress_the_query(prep, restart):
    capture(prep, multi=True)
    save(prep / "execution/terminal.json", {"job_id": "42", "step_id": "3", "restart_count": restart})
    result = status.status_prepared(prep)
    assert result["scheduler"]["query_command"] is None and result["notes"]


@pytest.mark.parametrize("allocation", ["42", "43", None])
def test_manifest_allocation_must_match_retained_query(prep, allocation):
    capture(prep)
    save(prep / "inputs.json", {"allocation": allocation})
    result = status.status_prepared(prep)
    assert bool(result["scheduler"]["query_command"]) is (allocation != "43")


def test_result_simulation_conflict_remains_visible(prep):
    save(prep / "inputs.json", {"simulation": True})
    save(prep / "execution/result.json", {"simulation": False})
    result = status.status_prepared(prep)
    assert result["simulation"] is True and "simulation lineage" in result["notes"][-1]


@pytest.mark.parametrize("fault", ["other_step", "wrong_job", "bad_step", "unicode_id", "partial", "utf8", "symlink", "foreign_capture", "bad_receipt", "bad_terminal", "bad_submission"])
def test_ambiguous_or_unsafe_scheduler_records_never_offer_a_command(prep, fault):
    path = capture(prep)
    if fault == "other_step":
        capture(prep, step="4", name="slurm-allocation-two")
    elif fault == "wrong_job":
        path.write_text("43\n3\nworker\n4\n0\n")
    elif fault in ("bad_step", "unicode_id"):
        path.write_text("42\n" + ("3; touch /tmp/unsafe" if fault == "bad_step" else "٣") + "\nworker\n4\n0\n")
    elif fault == "partial":
        path.write_text("42\n3\n")
    elif fault == "utf8":
        path.write_bytes(b"\xff")
    elif fault == "symlink":
        path.unlink()
        path.symlink_to(prep / "handoff.json")
    elif fault == "foreign_capture":
        save(path.with_name("slurm-allocation-one.submission.json"), {"kind": "slurm_submission", "capture": "/foreign/file"})
    elif fault == "bad_receipt":
        save(prep / "execution/receipt.json", {"scheduler": {"allocation_id": "43", "step": {"job_id": "42", "step_id": "3"}}})
    elif fault == "bad_terminal":
        save(prep / "execution/terminal.json", {"job_id": "42", "step_id": 3})
    else:
        path.with_name("slurm-allocation-one.submission.json").write_text("{")
    result = status.status_prepared(prep)
    assert result["scheduler"]["query_argv"] is None and result["notes"]


@pytest.mark.parametrize("raw", [b"{", b"[]", b'{"status":NaN}', b'{"status":1,"status":2}', b"\xff"])
def test_partially_written_optional_records_remain_incomplete(prep, raw):
    (prep / "run-completion.json").write_bytes(raw)
    result = status.status_prepared(prep)
    assert result["status"] == "incomplete" and result["notes"]


def test_fifo_and_broken_link_never_block_or_become_fresh(prep):
    os.mkfifo(prep / "run-completion.json")
    assert status.status_prepared(prep)["notes"]
    (prep / "run-completion.json").unlink()
    (prep / "inputs.json").symlink_to(prep / "missing")
    assert status.status_prepared(prep)["status"] == "incomplete"


@pytest.mark.parametrize("value", [{}, {"schema_version": True}, {"schema_version": 3}, {"schema_version": 1, "status": "other"}])
def test_invalid_preparation_is_actionable(prep, value):
    save(prep / "handoff.json", value)
    with pytest.raises(HubError, match="PRIME_STATUS_INPUT"):
        status.status_prepared(prep)


@pytest.mark.parametrize("machine", [False, True])
def test_cli_reports_failures_and_queries_without_optional_dependencies(prep, machine, capsys):
    capture(prep)
    save(prep / "execution/failure.json", {"error": "accounting expired"})
    argv = ["prime-rl", "status", prep.name, "--workspace", str(prep.parent)] + (["--json"] if machine else [])
    assert entrypoint.main(argv) == 0
    text = capsys.readouterr().out
    assert "accounting expired" in text and "--jobs=42.3" in text
    if machine:
        assert json.loads(text)["result"]["status"] == "failed"
    else:
        assert "Current liveness: unknown" in text
    repo = Path(__file__).resolve().parents[1]
    child = subprocess.run([sys.executable, "-S", "-B", "-m", "prelude_hub", *argv],
                           env={"PATH": "/usr/bin:/bin", "PYTHONPATH": str(repo / "src")},
                           text=True, capture_output=True)
    assert child.returncode == 0 and not child.stderr


def test_cli_prepared_and_bad_optional_notes(prep, capsys):
    assert native_cli.main(["prime-rl", "status", str(prep)]) == 0
    assert "Scheduler query: unavailable" in capsys.readouterr().out
    (prep / "run-completion.json").write_text("{")
    assert native_cli.main(["prime-rl", "status", str(prep)]) == 0
    assert "Evidence note:" in capsys.readouterr().out


def test_cli_generic_status_error_has_status_guidance(monkeypatch, capsys):
    def fail(*args):
        raise OSError("unreadable")
    monkeypatch.setattr(status, "status_prepared", fail)
    assert native_cli.main(["prime-rl", "status", "absent", "--json"]) == 2
    result = json.loads(capsys.readouterr().out)
    assert "prime-rl status --help" in result["error"]["hint"]


def test_status_help(capsys):
    with pytest.raises(SystemExit):
        native_cli.main(["prime-rl", "status", "--help"])
    assert "No bindings or allocation needed" in capsys.readouterr().out
