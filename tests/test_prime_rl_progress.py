"""Public progress follows actual verification, worker and acceptance boundaries."""

import json

import pytest

from prelude_hub import native_cli
from prelude_hub import prime_rl_postrun as service
from prelude_hub import prime_rl_postrun_entrypoint as entry
from prelude_hub.errors import HubError
from prelude_hub.execution import LocalBackend
from test_prime_rl_prepared import prepared as prepared, run, save
from test_prime_rl_postrun_entrypoint import assembled as assembled, configure_cluster, repin


def observe(monkeypatch):
    """Retain actual boundary order without replacing worker execution or checks."""
    events = []
    original_progress, original_verify = service._progress, entry._verify
    original_run, original_save = LocalBackend.run, entry._save

    def progress(message):
        events.append(message)
        original_progress(message)

    def verify(*args):
        events.append("verify")
        return original_verify(*args)

    def worker(self, job):
        events.append(f"worker call: {job.cwd.name}")
        receipt = original_run(self, job)
        events.append(f"worker returned: {job.cwd.name}")
        return receipt

    def persist(path, value):
        original_save(path, value)
        if path.name == "result.json":
            events.append(f"result saved: {path}")

    monkeypatch.setattr(service, "_progress", progress)
    monkeypatch.setattr(entry, "_verify", verify)
    monkeypatch.setattr(LocalBackend, "run", worker)
    monkeypatch.setattr(entry, "_save", persist)
    return events


def index(events, text):
    matches = [i for i, event in enumerate(events) if text in event]
    assert len(matches) == 1, (text, matches, events)
    return matches[0]


def worker_order(events, stage):
    before = index(events, f"{stage}: verifying inputs before submission")
    submit = index(events, f"{stage}: submitting worker and waiting for return")
    assert before < submit
    assert "verify" in events[before + 1:submit]
    returned = index(events, f"{stage}: worker returned; verifying receipt")
    assert submit < index(events, f"worker call: {stage}")
    assert index(events, f"worker call: {stage}") < index(events, f"worker returned: {stage}") < returned
    assert "verify" in events[returned + 1:]


@pytest.mark.parametrize("machine", [False, True])
def test_run_progress_brackets_real_checks_and_preserves_cli_output(prepared, monkeypatch, capsys, machine):
    events = observe(monkeypatch)
    args = ["prime-rl", "run", str(prepared["prepared"]), "--bindings", str(prepared["bindings"])]
    assert native_cli.main(args + (["--json"] if machine else [])) == 0
    captured = capsys.readouterr()
    if machine:
        payload = json.loads(captured.out)
        assert payload["ok"] and payload["result"]["status"] == "completed"
        assert payload["result"]["simulation"] is True
    else:
        assert "Prime-RL run: completed" in captured.out
    assert index(events, "verifying runtime profile") < events.index("verify")
    worker_order(events, "training")
    completion = index(events, "verifying native completion and artifacts")
    result = prepared["prepared"] / "execution/result.json"
    assert completion < index(events, f"result saved: {result}") < index(events, "run accepted;")
    assert "verify" in events[completion:index(events, f"result saved: {result}")]
    assert "native execution starting" not in captured.err and "training started" not in captured.err
    assert "startup may include runtime checks" in captured.err
    assert f"receipt={prepared['prepared'] / 'execution/training/receipt.json'}" in captured.err
    assert f"result={result}" in captured.err
    assert "[prime-rl run]" not in captured.out


@pytest.mark.parametrize("cluster", [False, True])
def test_postrun_progress_separates_all_workers_from_final_acceptance(assembled, tmp_path, monkeypatch, capsys, cluster):
    if cluster:
        configure_cluster(assembled, tmp_path, monkeypatch)
    events = observe(monkeypatch)
    args = ["prime-rl", "postrun", str(assembled["attempt"]), "--bindings", str(assembled["bindings"]),
            "--evaluation-options", str(assembled["evaluation_options"]), "--output", str(assembled["output"]), "--json"]
    assert native_cli.main(args + (["--allocation", "42"] if cluster else [])) == 0
    captured = capsys.readouterr()
    result = json.loads(captured.out)
    assert result["ok"] and result["result"]["status"] == "complete"
    assert result["result"]["simulation"] is True
    assert index(events, "verifying runtime profile") < events.index("verify")
    for stage in ("audit", "readback", "evaluation"):
        worker_order(events, stage)
        assert index(events, f"{stage} checking retained inputs") < index(events, f"{stage}: verifying inputs")
        assert index(events, f"{stage}: worker returned;") < index(events, f"{stage} evidence checks passed")
        location = assembled["output"] / "execution" / stage / ("logs" if cluster else "receipt.json")
        assert f"{'logs' if cluster else 'receipt'}={location}" in captured.err
    final = index(events, "verifying final postrun evidence")
    saved = index(events, f"result saved: {assembled['output'] / 'result.json'}")
    assert "verify" in events[final:saved]
    assert final < saved < index(events, "postrun accepted;")
    assert "[postrun]" not in captured.out


@pytest.mark.parametrize("fault", ["profile", "launch", "submission", "worker", "timeout", "completion", "result_write"])
def test_run_failure_progress_stops_at_the_observed_boundary(prepared, monkeypatch, capsys, fault):
    if fault == "worker":
        save(prepared["native"] / "fault.json", True)
        repin(prepared)
    elif fault == "timeout":
        owner = prepared["native"] / "prime_rl/utils/run_prepared.py"
        owner.write_text("import time\ntime.sleep(60)\n" + owner.read_text())
        prepared["profile"]["stages"]["training"].update(timeout_seconds=0.1, native_timeout_seconds=0.05)
        repin(prepared)
    events = observe(monkeypatch)
    if fault in {"profile", "launch"}:
        original = entry._verify
        calls = 0

        def changed(*args):
            nonlocal calls
            calls += 1
            if calls == (1 if fault == "profile" else 3):
                raise HubError("changed", "Input changed at verification boundary.")
            return original(*args)

        monkeypatch.setattr(entry, "_verify", changed)
    elif fault == "submission":
        def unavailable(self, job):
            raise HubError("unavailable", "Worker could not be submitted.")
        monkeypatch.setattr(LocalBackend, "submit", unavailable)
    elif fault == "completion":
        original = LocalBackend.run

        def invalidate(self, job):
            receipt = original(self, job)
            (prepared["prepared"] / "run-completion.json").write_text("{}")
            return receipt

        monkeypatch.setattr(LocalBackend, "run", invalidate)
    elif fault == "result_write":
        original = entry._save

        def unavailable(path, value):
            if path == prepared["prepared"] / "execution/result.json":
                raise OSError("Could not persist final acceptance.")
            return original(path, value)

        monkeypatch.setattr(entry, "_save", unavailable)
    assert native_cli.main(["prime-rl", "run", str(prepared["prepared"]), "--bindings",
                            str(prepared["bindings"]), "--json"]) == 2
    captured = capsys.readouterr()
    assert json.loads(captured.out)["ok"] is False
    assert "run accepted;" not in captured.err
    assert "native execution starting" not in captured.err
    assert not (prepared["prepared"] / "execution/result.json").exists()
    if fault in {"profile", "launch"}:
        assert "submitting worker" not in captured.err
        assert not any(e.startswith("worker call:") for e in events)
        assert (prepared["prepared"] / "execution").exists() is (fault == "launch")
    elif fault == "submission":
        assert "submitting worker and waiting" in captured.err
        assert "worker returned;" not in captured.err
    else:
        assert "worker returned; verifying receipt" in captured.err
        receipt = json.loads((prepared["prepared"] / "execution/receipt.json").read_text())
        assert receipt["state"] == ("timed_out" if fault == "timeout" else "failed" if fault == "worker" else "completed")
        assert ("verifying native completion" in captured.err) is (fault in {"completion", "result_write"})


@pytest.mark.parametrize("fault", ["profile", "audit_launch", "audit_worker", "final_verification"])
def test_postrun_failure_never_announces_unaccepted_result(prepared, monkeypatch, capsys, fault):
    run(prepared)
    capsys.readouterr()
    if fault == "audit_worker":
        # Preserve completed native source; inject a failed worker receipt.
        original = LocalBackend.run

        def failed(self, job):
            receipt = original(self, job)
            return {**receipt, "state": "failed", "exit_code": 9}

        monkeypatch.setattr(LocalBackend, "run", failed)
    events = observe(monkeypatch)
    original_verify = entry._verify

    def verify(*args):
        if fault == "profile" or fault == "audit_launch" and any("audit: verifying inputs before submission" in e for e in events):
            raise HubError("changed", "Input changed before worker submission.")
        if fault == "final_verification" and any("verifying final postrun evidence" in e for e in events):
            raise HubError("changed", "Input changed before final acceptance.")
        return original_verify(*args)

    monkeypatch.setattr(entry, "_verify", verify)
    args = ["prime-rl", "postrun", str(prepared["prepared"]), "--bindings", str(prepared["bindings"]),
            "--evaluation-options", str(prepared["evaluation_options"]), "--output", str(prepared["output"]), "--json"]
    assert native_cli.main(args) == 2
    captured = capsys.readouterr()
    assert json.loads(captured.out)["ok"] is False
    assert "postrun accepted;" not in captured.err
    assert not (prepared["output"] / "result.json").exists()
    if fault in {"profile", "audit_launch"}:
        assert "submitting worker" not in captured.err
    elif fault == "audit_worker":
        assert "audit: worker returned; verifying receipt" in captured.err
        assert "audit failed after" in captured.err
        assert "evaluation checking retained inputs" not in captured.err
    else:
        assert "evaluation evidence checks passed" in captured.err
        assert "verifying final postrun evidence" in captured.err
        assert (prepared["output"] / "postrun/result.json").is_file()
