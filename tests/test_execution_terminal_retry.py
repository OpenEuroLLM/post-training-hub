"""Accounting publication can lag process exit without authorizing worker retries."""

from copy import deepcopy
import json
import subprocess
from types import SimpleNamespace

import pytest

from prelude_hub import execution
from prelude_hub.errors import HubError
from test_execution_gpu_slurm import cluster as cluster
from test_execution_terminal import terminal as terminal


@pytest.fixture
def clock(monkeypatch):
    value = SimpleNamespace(now=0.0)
    monkeypatch.setattr(execution, "time", SimpleNamespace(
        monotonic=lambda: value.now,
        sleep=lambda seconds: setattr(value, "now", value.now + seconds),
    ))
    return value


def observations(backend):
    root, = backend.site.work_root.glob("*.terminal-wait-*")
    return root, json.loads((root / "observation.json").read_text())


def test_pending_then_failed_terminal_retains_every_attempt_and_receipt(terminal, clock, monkeypatch):
    backend, identity, mode = terminal
    before = deepcopy(backend.wait(identity))
    original = backend._control
    rows = iter(["", "42.3|COMPLETING|0:0|Unknown|nodeA|1|1\n",
                 "42.3|FAILED|1:0|2026-12-17T16:00:00|nodeA|1|1\n"])
    calls = []

    def control(argv, **kwargs):
        calls.append((argv, kwargs))
        if argv[0] == "sacct":
            mode["accounting"] = next(rows)
        return original(argv, **kwargs)

    monkeypatch.setattr(backend, "_control", control)
    result = backend.wait_terminal_step(identity, timeout_seconds=9, interval_seconds=2)
    assert result["state"] == "FAILED" and result["exit_code"] == {"status": 1, "signal": 0}
    assert backend.wait(identity) == before
    assert all(argv[0] in ("sacct", "scontrol") for argv, _ in calls)
    assert all(0 < options["timeout_seconds"] <= 9 for _, options in calls)
    root, report = observations(backend)
    assert json.loads((root / "receipt.json").read_text()) == before
    assert report["status"] == "terminal" and len(report["attempts"]) == 3
    assert (root / "attempt-0001/accounting.stdout").read_text() == ""
    assert "COMPLETING" in (root / "attempt-0002/accounting.stdout").read_text()
    assert "FAILED" in (root / "attempt-0003/accounting.stdout").read_text()
    for name in ("accounting", "hostnames", "configuration"):
        assert (root / f"attempt-0003/{name}.stderr").read_text() == ""
        assert json.loads((root / f"attempt-0003/{name}.json").read_text())["returncode"] == 0
    assert clock.now == 4


@pytest.mark.parametrize("pending", ["", "42.3|FAILED|1:0|Unknown|nodeA|1|1\n",
                                     "42.3|RUNNING|0:0|2026-12-17T16:00:00|nodeA|1|1\n"])
def test_expiry_preserves_pending_status_and_does_not_launch_or_cancel(terminal, clock, pending):
    backend, identity, mode = terminal
    mode["accounting"] = pending
    before = deepcopy(backend.wait(identity))
    with pytest.raises(HubError, match="bounded window") as caught:
        backend.wait_terminal_step(identity, timeout_seconds=3, interval_seconds=2)
    assert caught.value.code == "execution_terminal_timeout"
    assert "diagnostic only" in caught.value.hint and "cannot re-admit" in caught.value.hint
    assert backend.wait(identity) == before and clock.now == 3
    root, report = observations(backend)
    assert report["status"] == "pending" and len(report["attempts"]) == 3
    assert report["error"] == caught.value.as_dict()
    assert (root / "attempt-0001/accounting.stdout").read_text() == pending


@pytest.mark.parametrize("changes", [
    {"accounting": "42.4|COMPLETED|0:0|2026-12-17T16:00:00|nodeA|1|1\n"},
    {"accounting": "42.3|partial\n"},
    {"accounting": "42.3|x\n42.3|x\n"},
    {"accounting_exit": 1},
    {"accounting": "42.3|FAILED|1:0|not-a-date|nodeA|1|1\n"},
    {"accounting": "42.3|COMPLETED|1:0|Unknown|nodeA|1|1\n"},
    {"accounting": "42.3|RUNNING nonsense|0:0|Unknown|nodeA|1|1\n"},
    {"accounting": "42.3|RUNNING|bad|Unknown|nodeA|1|1\n"},
    {"accounting": "42.3|RUNNING|0:0|Unknown|nodeA|2|1\n"},
    {"accounting": "42.3|RUNNING|0:0|Unknown|nodeA|1|1\n", "hostnames": "other\n"},
    {"accounting": "42.3|RUNNING|0:0|Unknown|nodeA|1|1\n", "configuration": "ProctrackType = proctrack/linuxproc\n"},
])
def test_permanent_error_is_never_retried_even_with_pending_end(terminal, clock, changes):
    backend, identity, mode = terminal
    mode.update(changes)
    with pytest.raises(HubError) as caught:
        backend.wait_terminal_step(identity)
    assert caught.value.code not in ("execution_terminal_pending", "execution_terminal_timeout")
    _, report = observations(backend)
    assert report["status"] == "failed" and len(report["attempts"]) == 1
    assert clock.now == 0


def test_control_error_retains_argv_and_error_without_retry(terminal, clock, monkeypatch):
    backend, identity, _ = terminal
    error = HubError("slurm_control", "unavailable")

    def fail(argv, **kwargs):
        raise error

    monkeypatch.setattr(backend, "_control", fail)
    with pytest.raises(HubError) as caught:
        backend.wait_terminal_step(identity)
    assert caught.value is error
    root, report = observations(backend)
    assert len(report["attempts"]) == 1
    retained = json.loads((root / "attempt-0001/accounting.json").read_text())
    assert retained["argv"][0] == "sacct" and retained["error"] == error.as_dict()


@pytest.mark.parametrize("stdout,stderr", [(b"partial accounting\n", "slurm warning\n"), (None, None)])
def test_control_timeout_retains_partial_streams_without_retry(terminal, clock, monkeypatch, stdout, stderr):
    backend, identity, _ = terminal

    def fail(argv, **kwargs):
        try:
            raise subprocess.TimeoutExpired(argv, kwargs["timeout_seconds"], output=stdout, stderr=stderr)
        except subprocess.TimeoutExpired as exc:
            raise HubError("slurm_control", "command timed out") from exc

    monkeypatch.setattr(backend, "_control", fail)
    with pytest.raises(HubError, match="command timed out"):
        backend.wait_terminal_step(identity)
    root, report = observations(backend)
    assert report["status"] == "failed" and len(report["attempts"]) == 1
    for name, raw in (("stdout", stdout), ("stderr", stderr)):
        path = root / ("attempt-0001/accounting." + name)
        assert path.exists() is (raw is not None)
        if raw is not None:
            assert path.read_bytes() == (raw if isinstance(raw, bytes) else raw.encode())


@pytest.mark.parametrize("command", ["sacct", "hostnames", "config"])
def test_deadline_capped_command_timeout_is_observation_expiry(terminal, clock, monkeypatch, command):
    backend, identity, mode = terminal
    mode["accounting"] = "42.3|FAILED|1:0|2026-12-17T16:00:00|nodeA|1|1\n"
    control = backend._control
    calls = []

    def slow(argv, **kwargs):
        calls.append(argv)
        if argv[0] == command or argv[-2:-1] == [command] or argv[-1:] == [command]:
            assert kwargs["timeout_seconds"] < 10
            clock.now += kwargs["timeout_seconds"]
            try:
                raise subprocess.TimeoutExpired(argv, kwargs["timeout_seconds"], output=b"partial\n", stderr=b"warning\n")
            except subprocess.TimeoutExpired as exc:
                raise HubError("slurm_control", "command timed out") from exc
        return control(argv, **kwargs)

    monkeypatch.setattr(backend, "_control", slow)
    with pytest.raises(HubError, match="Terminal observation did not finish") as caught:
        backend.wait_terminal_step(identity, timeout_seconds=3)
    assert caught.value.code == "execution_terminal_timeout" and clock.now == 3
    assert caught.value.__cause__.code == "execution_terminal_pending"
    assert caught.value.__cause__.__cause__.code == "slurm_control"
    root, report = observations(backend)
    assert report["status"] == "pending" and len(report["attempts"]) == 1
    prefix = {"sacct": "accounting", "hostnames": "hostnames", "config": "configuration"}[command]
    attempt = root / "attempt-0001"
    assert (attempt / f"{prefix}.stdout").read_bytes() == b"partial\n"
    assert (attempt / f"{prefix}.stderr").read_bytes() == b"warning\n"
    assert json.loads((attempt / f"{prefix}.json").read_text())["error"]["code"] == "slurm_control"
    if command != "sacct":
        assert "FAILED|1:0" in (attempt / "accounting.stdout").read_text()
        assert "accounting is still pending" not in str(caught.value)
    assert not (attempt / "terminal.json").exists()


def test_one_shot_timeout_keeps_original_error_and_argv_only_control(terminal, monkeypatch):
    backend, identity, _ = terminal

    def fail(argv):
        try:
            raise subprocess.TimeoutExpired(argv, 10, output=b"partial\n")
        except subprocess.TimeoutExpired as exc:
            raise HubError("slurm_control", "command timed out") from exc

    monkeypatch.setattr(backend, "_control", fail)
    with pytest.raises(HubError) as caught:
        backend.terminal_step(identity)
    assert caught.value.code == "slurm_control"
    attempt, = backend.site.work_root.glob("*.terminal-*")
    assert (attempt / "accounting.stdout").read_bytes() == b"partial\n"
    assert not (attempt / "terminal.json").exists()


@pytest.mark.parametrize("value", [0, -1, True, "3", float("inf"), float("nan")])
def test_invalid_retry_budget_refused(terminal, value):
    backend, identity, _ = terminal
    for name in ("timeout_seconds", "interval_seconds"):
        with pytest.raises(HubError, match="positive finite"):
            backend.wait_terminal_step(identity, **{name: value})
    assert not list(backend.site.work_root.glob("*.terminal-wait-*"))


def test_wait_receipt_required_before_retry_window(terminal):
    backend, identity, _ = terminal
    backend._get(identity).receipt = None
    with pytest.raises(HubError, match="Wait for"):
        backend.wait_terminal_step(identity)
