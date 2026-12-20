"""Initial progress precedes expensive assembly without changing CLI outcomes."""

import io
import json
from pathlib import Path
import sys

import pytest

from prelude_hub import entrypoint, prime_rl_postrun_entrypoint as entry
from test_prime_rl_postrun_entrypoint import assembled as assembled


def cli_args(case):
    return [
        "--json", "prime-rl", "postrun", str(case["attempt"]),
        "--bindings", str(case["bindings"]),
        "--evaluation-options", str(case["evaluation_options"]),
        "--output", str(case["output"]),
    ]


def test_initial_progress_precedes_verification_and_keeps_json_stdout(assembled, monkeypatch, capsys):
    messages, checked = [], []
    progress, profile, inventory, bound = entry.service._progress, entry._profile, entry._inventory, entry._bound
    phases = [
        "[postrun] checking retained attempt and runtime inputs",
        f"[postrun] verifying runtime profile and assets on controller (may take several minutes); bindings={assembled['bindings']}",
        f"[postrun] verifying checkpoint export; export={assembled['case']['export']}",
        "[postrun] assembling jobs and checking runtime inputs",
    ]

    def observe_progress(message):
        progress(message)
        messages.append(message)

    def check_profile(*args, **kwargs):
        assert messages == phases[:2]
        checked.append("profile")
        return profile(*args, **kwargs)

    def check_inventory(root, **kwargs):
        if Path(root) == assembled["case"]["export"]:
            assert messages == phases[:3]
            checked.append("export")
        return inventory(root, **kwargs)

    def check_bound(*args, **kwargs):
        assert messages == phases
        checked.append("job")
        return bound(*args, **kwargs)

    monkeypatch.setattr(entry.service, "_progress", observe_progress)
    monkeypatch.setattr(entry, "_profile", check_profile)
    monkeypatch.setattr(entry, "_inventory", check_inventory)
    monkeypatch.setattr(entry, "_bound", check_bound)
    assert entrypoint.main(cli_args(assembled)) == 0
    captured = capsys.readouterr()
    document = json.loads(captured.out)
    assert document["ok"] is True and document["result"]["status"] == "complete"
    assert document["result"]["simulation"] is True
    assert document["result"]["release_eligible"] is False
    assert captured.err.splitlines()[:4] == phases
    assert "[postrun] audit checking retained inputs" in captured.err
    assert checked == ["profile", "export", "job", "job", "job"]
    assert json.loads((assembled["output"] / "result.json").read_text()) == document["result"]


def test_validation_failure_reports_initial_phase_without_claiming_later_work(assembled, capsys):
    assembled["bindings"].write_text("{}")
    assert entrypoint.main(cli_args(assembled)) == 2
    captured = capsys.readouterr()
    assert captured.err.splitlines() == [
        "[postrun] checking retained attempt and runtime inputs",
        f"[postrun] verifying runtime profile and assets on controller (may take several minutes); bindings={assembled['bindings']}",
    ]
    assert json.loads(captured.out)["error"]["code"] == "PRIME_POSTRUN_INPUT"
    assert not assembled["output"].exists()


@pytest.mark.parametrize("fault", ["none", "closed", "write", "flush"])
@pytest.mark.parametrize("invalid_profile", [False, True])
def test_initial_progress_stream_failure_preserves_cli_result(assembled, monkeypatch, capsys, fault, invalid_profile):
    class BrokenStream(io.StringIO):
        def write(self, value):
            if fault == "write":
                raise BrokenPipeError("progress disconnected")
            return super().write(value)

        def flush(self):
            if fault == "flush":
                raise OSError("progress flush disconnected")
            return super().flush()

    stream = None if fault == "none" else BrokenStream()
    if fault == "closed":
        stream.close()
    if invalid_profile:
        assembled["bindings"].write_text("{}")
    with monkeypatch.context() as patch:
        patch.setattr(sys, "stderr", stream)
        code = entrypoint.main(cli_args(assembled))
    captured = capsys.readouterr()
    document = json.loads(captured.out)
    assert captured.err == ""
    if invalid_profile:
        assert code == 2 and document["ok"] is False
        assert document["error"]["code"] == "PRIME_POSTRUN_INPUT"
        assert "Unknown fields" in document["error"]["message"]
        assert not assembled["output"].exists()
    else:
        assert code == 0 and document["ok"] is True
        assert document["result"]["status"] == "complete"
        assert json.loads((assembled["output"] / "result.json").read_text()) == document["result"]
