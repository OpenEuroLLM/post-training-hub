"""The local observation reviewer preserves saved evidence and keeps claims narrow."""

import importlib.util
import json
from pathlib import Path
import runpy
import sys

import pytest

from prelude_hub.errors import HubError
from prelude_hub import native_runtime_review


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "qualification/environment/review_native.py"
SPEC = importlib.util.spec_from_file_location("native_runtime_review_cli", SCRIPT)
cli = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(cli)


def report(**changes):
    return {"schema_version": 1, "kind": "native_runtime_review",
            "status": "observations_complete", "expected_ranks": 2,
            "training_status": "failed", "process_exit_code": 1,
            "observed_ranks": [0, 1], "complete_ranks": [0, 1],
            "excluded_traces": 1, "unattributed_traces": 0, "gaps": [],
            "qualification_gaps": ["runtime_identity_unverified"],
            "simulation": True, "runtime_qualified": False,
            "registry_eligible": False, "release_eligible": False, **changes}


def test_human_output_separates_coverage_from_qualification():
    text = cli.human(report())
    assert text.startswith("Retained runtime observations: complete (not runtime-qualified)\n")
    assert "Ranks with usable observations: 2/2 (2 ranks observed)" in text
    assert "Training outcome: failed (exit 1)" in text
    assert "Earlier traces excluded: 1; unattributed traces: 0" in text
    assert "Simulation: true" in text and text.endswith(cli.ADVISORY)
    assert "Qualification gaps: 1 (details in --json)" in text
    assert "passed" not in text.lower()


@pytest.mark.parametrize("simulation,label", [(None, "unknown"), (False, "false")])
def test_unknown_ranks_and_stage_gaps_are_visible(simulation, label):
    text = cli.human(report(status="observations_incomplete", expected_ranks=None,
                           observed_ranks=[0], complete_ranks=[], simulation=simulation,
                           process_exit_code=None,
                           gaps=[{"code": "missing_process_receipt"},
                                 {"code": "missing_stage", "rank": 0,
                                  "stage": "after_first_training_microstep"}]))
    assert "incomplete" in text and "0/unknown (1 ranks observed)" in text
    assert "exit unknown" in text
    assert "Observation gap: missing process receipt" in text
    assert "rank 0: missing stage (after first training microstep)" in text
    assert "Simulation: " + label in text


def test_json_and_new_saved_report_match(monkeypatch, tmp_path, capsys):
    collection = tmp_path / "collection"
    collection.mkdir()
    output = tmp_path / "review.json"
    value = report()
    monkeypatch.setattr(cli, "review_collection", lambda path: value)
    assert cli.main([str(collection), "--json", "--output", str(output)]) == 0
    out, err = capsys.readouterr()
    assert not err and json.loads(out) == json.loads(output.read_bytes()) == value
    assert not list(collection.iterdir())
    assert not list(tmp_path.glob(".runtime-review-*"))


def test_existing_output_survives_and_error_keeps_stdout_empty(monkeypatch, tmp_path, capsys):
    output = tmp_path / "review.json"
    output.write_bytes(b"prior evidence")
    monkeypatch.setattr(cli, "review_collection", lambda path: report())
    assert cli.main([str(tmp_path / "collection"), "--json", "--output", str(output)]) == 2
    out, err = capsys.readouterr()
    assert not out and "cannot save the new review" in err and "unused output" in err
    assert output.read_bytes() == b"prior evidence"
    assert not list(tmp_path.glob(".runtime-review-*"))


@pytest.mark.parametrize("linked", [False, True])
def test_cannot_write_into_collection_even_through_alias(monkeypatch, tmp_path, capsys, linked):
    collection = tmp_path / "collection"
    collection.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(collection, target_is_directory=True)
    output = (alias if linked else collection) / "review.json"
    monkeypatch.setattr(cli, "review_collection", lambda path: report())
    assert cli.main([str(collection), "--output", str(output)]) == 2
    out, err = capsys.readouterr()
    assert not out and "outside its immutable collection" in err
    assert not list(collection.iterdir())


def test_write_failure_cannot_publish_partial_report(monkeypatch, tmp_path):
    def fail(_):
        raise OSError("injected fsync error")

    monkeypatch.setattr(cli.os, "fsync", fail)
    output = tmp_path / "review.json"
    with pytest.raises(OSError):
        cli.retain(output, tmp_path / "collection", b"new evidence")
    assert not output.exists() and not list(tmp_path.glob(".runtime-review-*"))


def test_output_symlink_loop_is_an_actionable_error(monkeypatch, tmp_path, capsys):
    loop = tmp_path / "canary-private-loop"
    loop.symlink_to(loop.name)
    monkeypatch.setattr(cli, "review_collection", lambda path: report())
    assert cli.main([str(tmp_path / "collection"), "--output", str(loop / "review.json")]) == 2
    out, err = capsys.readouterr()
    assert not out and "symbolic-link loop" in err and "canary" not in err


def test_errors_do_not_print_private_locations(monkeypatch, capsys):
    def fail(_):
        raise HubError("NATIVE_RUNTIME_REVIEW", "Invalid receipt.\nKeep original evidence.",
                       "/private/canary-secret", "canary-secret")

    monkeypatch.setattr(cli, "review_collection", fail)
    assert cli.main(["unused", "--json"]) == 2
    out, err = capsys.readouterr()
    assert not out and "canary" not in err and len(err.splitlines()) == 2
    assert "Invalid receipt." in err and "new directory" in err


def test_filesystem_error_does_not_disclose_source_path(monkeypatch, capsys):
    def fail(_):
        raise FileNotFoundError(2, "canary-secret", "/private/canary-secret")

    monkeypatch.setattr(cli, "review_collection", fail)
    assert cli.main(["unused"]) == 2
    out, err = capsys.readouterr()
    assert not out and "cannot read the collection" in err and "errno 2" in err and "canary" not in err


def test_main_guard_and_human_default(monkeypatch, capsys):
    monkeypatch.setattr(native_runtime_review, "review_collection", lambda path: report())
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "unused"])
    with pytest.raises(SystemExit) as error:
        runpy.run_path(str(SCRIPT), run_name="__main__")
    assert error.value.code == 0
    assert capsys.readouterr().out == cli.human(report()) + "\n"
