"""Provisional native snapshots cannot establish failure, liveness or completion."""
import json
import subprocess
import sys

import pytest

from prelude_hub import entrypoint
from prelude_hub.execution import LocalBackend
from prepared_rl_fixture import save
from test_prime_rl_prepared import prepared as prepared


@pytest.mark.parametrize("schema", [1, 2])
@pytest.mark.parametrize("status", ["incomplete", "failed"])
def test_public_postrun_refuses_active_and_stale_provisional_snapshots(prepared, tmp_path, monkeypatch, capsys, schema, status):
    root = prepared["prepared"]
    (root / "execution/training/runtime").mkdir(parents=True)
    output = tmp_path / "postrun"
    snapshot = {"schema_version": schema, "kind": "prime_rl_run_completion", "status": status,
                "prepared": {"directory": str(root), "run_dir": str(root / "run")},
                "qualification": "unassessed", "qualified": False, "release_eligible": False,
                "descendant_reuse": False, "optimizer_completion_verified": False,
                "export_and_evaluation_verified": False, "updates": None, "artifacts": None,
                "final_saves": None, "observation": None, "observation_journals": None,
                "failure": None, "lifecycle": None}
    # A real CPU fixture owner holds the provisional snapshot until explicitly released.
    producer = """import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
(root / 'run-completion.json').write_text(sys.argv[2])
print('provisional snapshot ready', flush=True)
sys.stdin.read()
"""
    def no_worker(*args, **kwargs):
        raise AssertionError("Provisional completion reached a postrun worker")

    monkeypatch.setattr(LocalBackend, "run", no_worker)
    argv = ["prime-rl", "postrun", str(root), "--bindings", str(tmp_path / "unread-bindings.json"),
            "--evaluation-options", str(tmp_path / "unread-options.json"), "--output", str(output), "--json"]
    with subprocess.Popen([sys.executable, "-c", producer, str(root), json.dumps(snapshot)],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as owner:
        try:
            assert owner.stdout.readline().strip() == "provisional snapshot ready"
            assert owner.poll() is None
            before = {str(path.relative_to(root)): path.read_bytes()
                      for path in root.rglob("*") if path.is_file()}
            for active in (True, False):
                if not active:
                    owner.communicate(timeout=10)
                    assert owner.returncode == 0
                assert entrypoint.main(argv) == 2
                error = json.loads(capsys.readouterr().out)["error"]
                message = error["message"] + " " + error["hint"]
                assert "no successful completion" in message
                assert "may still be active" in message and "exact scheduler step" in message
                assert "failed attempt" not in message and "prepare a new run" not in message
                assert not output.exists()
                assert not (root / "execution/receipt.json").exists()
                assert not (root / "execution/result.json").exists()
                assert not (root / "run-lifecycle.json").exists()
                assert {str(path.relative_to(root)): path.read_bytes()
                        for path in root.rglob("*") if path.is_file()} == before
        finally:
            if owner.poll() is None:
                owner.communicate(timeout=10)


@pytest.mark.parametrize("schema,status,failure,kind,explicit", [
    (1, "failed", "ValueError: trainer exited 9", "prime_rl_run_completion", True),
    (2, "failed", "ValueError: collector rejected missing export", "prime_rl_run_completion", True),
    (1, "failed", "", "prime_rl_run_completion", False),
    (2, "failed", "  ", "prime_rl_run_completion", False),
    (1, "failed", {"malformed": "failure"}, "prime_rl_run_completion", False),
    (1, "running", None, "prime_rl_run_completion", False),
    (2, "unknown", None, "prime_rl_run_completion", False),
    (1, None, None, "prime_rl_run_completion", False),
    (1, "completed", "contradictory failure", "prime_rl_run_completion", False),
    (3, "completed", None, "prime_rl_run_completion", False),
    (True, "completed", None, "prime_rl_run_completion", False),
    (3, "failed", "unrecognized version", "prime_rl_run_completion", False),
    (True, "failed", "boolean schema version", "prime_rl_run_completion", False),
    (1, "failed", "unrecognized kind", "other_completion", False),
])
def test_public_postrun_preserves_explicit_failures_and_rejects_unknown_records(
        tmp_path, capsys, schema, status, failure, kind, explicit):
    prepared = tmp_path / "prepared"
    save(prepared / "run-completion.json", {"schema_version": schema, "kind": kind,
         "status": status, "failure": failure, "lifecycle": None})
    save(prepared / "execution/receipt.json", {"backend": "local", "simulation": True})
    output = tmp_path / "postrun"
    assert entrypoint.main(["prime-rl", "postrun", str(prepared), "--bindings", "unread.json",
                           "--evaluation-options", "unread.json", "--output", str(output), "--json"]) == 2
    error = json.loads(capsys.readouterr().out)["error"]
    message = error["message"] + " " + error["hint"]
    assert "no successful completion" in message
    if explicit:
        assert failure in message and "Retain the failed attempt" in message
        assert "Confirm the owning process and exact scheduler step have stopped" in message
    else:
        assert "may still be active" in message and "prepare a new run" not in message
    assert not output.exists()
