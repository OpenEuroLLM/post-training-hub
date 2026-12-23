"""Human CI presentation must preserve separate claims and machine results."""

from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import runpy
import sys

import pytest

from prelude_hub.errors import HubError
from prelude_hub import qualification_registry as registry


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("qualification_registry_cli", ROOT / "qualification/environment/check_registry.py")
cli = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(cli)


def result(capability="sft_capacity", **changes):
    return {"target": "prelude", "capability": capability, "status": "unknown",
            "differences": ["runtime.driver"], "evidence": [], "scopes": [],
            "basis": None, "release_eligible": False, "claim": "Advisory", **changes}


def scope(**changes):
    return {"native_scope": "8 GPUs; dense 64K", "checkpoint_content_id": "checkpoint-a",
            "limits": "Two synthetic steps only", "evidence": "receipt-a", "outcome": "passed",
            "simulation": False, **changes}


def invoke(monkeypatch, report, *args):
    monkeypatch.setattr(cli, "check_registry", lambda _: report)
    monkeypatch.setattr(sys, "argv", ["check_registry.py", "--targets", "unused", *args])
    return cli.main()


def test_grouping_preserves_order_and_original_capability_results():
    rows = [result("sft_implementation"), result("sft_capacity"),
            result("sft_optimizer_resume", status="missing"), result("sft_checkpoint_roundtrip")]
    before = deepcopy(rows)
    groups = cli.group_results(rows)
    assert len(groups) == 2
    assert groups[0]["capabilities"] == ["sft_implementation", "sft_capacity", "sft_checkpoint_roundtrip"]
    assert groups[1]["capabilities"] == ["sft_optimizer_resume"]
    assert rows == before


def test_unknown_coverage_keeps_related_checkpoint_scope_explicit(monkeypatch, capsys):
    report = {"results": [result(related_scopes=[scope()])]}
    assert invoke(monkeypatch, report, "--github") == 0
    text = capsys.readouterr().out
    assert "coverage unknown" in text and "checkpoint checkpoint-a" in text
    assert "Two synthetic steps only" in text and "simulation False" in text
    assert "::warning" in text and "matched" not in text


@pytest.mark.parametrize("changes", [
    {"target": "other"}, {"status": "failed"}, {"differences": ["runtime.hardware"]},
    {"basis": "reviewed_architecture"}, {"evidence": ["other-receipt"]},
    {"release_eligible": True}, {"claim": "Different assertion"},
    {"scopes": [scope(limits="Sparse answers only")]},
    {"scopes": [scope(native_scope="1 GPU; 64 tokens")]},
    {"scopes": [scope(checkpoint_content_id="checkpoint-b")]},
    {"scopes": [scope(simulation=True)]}, {"scopes": [scope(outcome="failed")]},
    {"scopes": [scope(evidence="receipt-b")]},
    {"unregistered_profiles": ["new-profile.yaml"]}, {"future_claim": "unrecognized"},
])
def test_distinct_claims_never_collapse(changes):
    first = result(scopes=[scope()])
    second = {**first, "capability": "sft_implementation", **changes}
    assert len(cli.group_results([first, second])) == 2


def test_human_and_warning_outputs_group_and_retain_scope(monkeypatch, capsys):
    report = {"results": [result("sft_implementation"), result(),
                           result("sft_checkpoint_roundtrip", status="changed", scopes=[scope()]),
                           result("sft_optimizer_resume", status="matched", differences=[], scopes=[scope()])]}
    assert invoke(monkeypatch, report, "--github") == 0
    out, err = capsys.readouterr()
    assert not err
    warnings = [line for line in out.splitlines() if line.startswith("::warning")]
    assert len(warnings) == 2
    assert "sft_implementation, sft_capacity — unknown" in warnings[0]
    assert all(text in warnings[1] for text in ("8 GPUs; dense 64K", "checkpoint-a",
               "Two synthetic steps only", "receipt-a", "outcome passed", "simulation False"))
    assert "sft_optimizer_resume — matched" in out
    assert cli.ADVISORY in out


def test_json_is_unmodified_with_annotations_and_summary(monkeypatch, tmp_path, capsys):
    report = {"schema_version": 1, "results": [result("sft_implementation"), result()]}
    path = tmp_path / "summary.md"
    path.write_text("Prior step\n\n")
    assert invoke(monkeypatch, report, "--json", "--github", "--summary", str(path)) == 0
    out, err = capsys.readouterr()
    assert json.loads(out) == report
    assert err.count("::warning") == 1
    text = path.read_text()
    assert text.startswith("Prior step\n\n") and text.count("| prelude |") == 1
    assert "sft&#95;implementation, sft&#95;capacity" in text
    assert invoke(monkeypatch, report, "--json") == 0
    out, err = capsys.readouterr()
    assert json.loads(out) == report and not err


@pytest.mark.parametrize("prefix", ["::error::", "::warning::", "##[error]"])
def test_untrusted_text_cannot_inject_annotations_or_markdown(monkeypatch, tmp_path, capsys, prefix):
    payload = prefix + 'bad|row\r\n::error::forged %0A <img src=x> ![image](https://example.test) `code` **bold** \\ \x1b[31m'
    report = {"results": [result(target=payload, differences=[payload], scopes=[scope(limits=payload)])]}
    path = tmp_path / "summary.md"
    assert invoke(monkeypatch, report, "--github", "--summary", str(path)) == 0
    out, err = capsys.readouterr()
    assert not err
    assert len(out.splitlines()) == 6  # Heading, three scope lines, advisory, one warning.
    assert not any(line.startswith(("::error", "##[error]")) for line in out.splitlines())
    assert len([line for line in out.splitlines() if line.startswith("::warning")]) == 1
    assert out.startswith("Target " + prefix)
    assert "\x1b" not in out and "%250A" in out
    annotation = out.splitlines()[-1]
    assert "\\r\\n::error::forged" in annotation
    text = path.read_text()
    row = next(line for line in text.splitlines() if "bad&#124;row" in line)
    assert row.count("|") == 6
    assert all(value not in row for value in ("<img", "![", "`code`", "**bold**", "\x1b"))
    assert "&#60;img src=x&#62;" in row and "bad&#124;row" in row


def test_summary_includes_measured_scope_and_empty_reports(monkeypatch, tmp_path, capsys):
    path = tmp_path / "summary.md"
    report = {"results": [result(status="matched", differences=[], scopes=[scope()])]}
    assert invoke(monkeypatch, report, "--summary", str(path)) == 0
    capsys.readouterr()
    text = path.read_text()
    assert all(item in text for item in ("8 GPUs; dense 64K", "Two synthetic steps only", "simulation False"))
    assert len(cli.summary([]).splitlines()) == 6
    assert invoke(monkeypatch, {"results": []}) == 0
    assert capsys.readouterr().out.strip() == cli.ADVISORY


def test_summary_io_failure_is_actionable_and_keeps_stdout_clean(monkeypatch, tmp_path, capsys):
    assert invoke(monkeypatch, {"results": [result()]}, "--json", "--summary", str(tmp_path)) == 2
    out, err = capsys.readouterr()
    assert not out and "directory" in err.lower()


def test_oserror_cannot_be_a_workflow_command(monkeypatch, capsys):
    def fail(_):
        raise OSError("::error::forged\n##[error]second")

    monkeypatch.setattr(cli, "check_registry", fail)
    monkeypatch.setattr(sys, "argv", ["check_registry.py", "--targets", "unused", "--github"])
    assert cli.main() == 2
    out, err = capsys.readouterr()
    assert not out and err == "Error: ::error::forged\\n##[error]second\n"


def test_registry_error_and_script_entrypoint(monkeypatch, capsys):
    def fail(_):
        raise HubError("REGISTRY_TEST", "Broken manifest\n::error::untrusted")

    monkeypatch.setattr(registry, "check_registry", fail)
    monkeypatch.setattr(sys, "argv", ["check_registry.py", "--targets", "missing"])
    with pytest.raises(SystemExit, match="2"):
        runpy.run_path(str(ROOT / "qualification/environment/check_registry.py"), run_name="__main__")
    out, err = capsys.readouterr()
    assert not out and len(err.splitlines()) == 1


def test_checked_in_warning_count_and_ci_summary(monkeypatch, capsys, tmp_path):
    report = registry.check_registry(ROOT / "qualification/environment/targets.yaml")
    path = tmp_path / "summary.md"
    assert invoke(monkeypatch, report, "--github", "--summary", str(path)) == 0
    out, _ = capsys.readouterr()
    # New experiments add discovery warnings without changing the CLI contract.
    # This empty evidence registry must retain every capability while grouping
    # warnings once per intended or discovered target, regardless of repo size.
    assert report["results"] and all(row["status"] == "unknown" for row in report["results"])
    targets = {row["target"] for row in report["results"]}
    assert {"prelude-capacity-lumi", "prelude-scale-lumi", "prelude-capacity-tensorwave"} <= targets
    assert len(report["results"]) > len(targets)
    assert out.count("::warning") == len(targets)
    assert path.read_text().count("| unknown |") == len(targets)
    ci = (ROOT / ".github/workflows/ci.yml").read_text()
    assert '--github --summary "$GITHUB_STEP_SUMMARY"' in ci
