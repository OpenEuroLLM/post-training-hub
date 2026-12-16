"""The author and independent reviewer can use one ordinary CLI throughout."""
import json
import shutil

from prelude_hub.cli import main


def machine(capsys, workspace, *args):
    code = main([*map(str, args), "--workspace", str(workspace), "--json"])
    result = json.loads(capsys.readouterr().out)
    assert code == 0, result
    assert result["ok"]
    return result["result"]


def make_comparison(capsys, workspace):
    created = machine(capsys, workspace, "init", workspace)
    frozen = machine(capsys, workspace, "freeze", created["experiment"])
    partial = machine(capsys, workspace, "run", frozen["locks"]["baseline"], "--fault", "uncommitted")
    baseline = machine(capsys, workspace, "run", frozen["locks"]["baseline"], "--parent", partial["checkpoint"], "--continuation", "resume")
    treatment = machine(capsys, workspace, "run", frozen["locks"]["treatment"], "--site", "slurm-shim")
    compared = machine(capsys, workspace, "compare", baseline["evaluation"], treatment["evaluation"])
    return frozen, compared


def test_cli_author_committed_report_reviewer_verifies_imports_and_reruns(capsys, tmp_path):
    author, reviewer = tmp_path / "author", tmp_path / "reviewer"
    frozen, compared = make_comparison(capsys, author)
    packet = tmp_path / "private-packet"
    exported = machine(capsys, author, "review", "prepare", compared["comparison"], "--output", packet)
    committed = tmp_path / "reports" / "experiment.json"
    committed.parent.mkdir()
    shutil.copyfile(packet / "review.json", committed)
    assert machine(capsys, reviewer, "review", "verify", packet, "--report", committed)["verified"]
    imported = machine(capsys, reviewer, "review", "import", packet)
    assert imported["report"] == exported["report"]
    assert imported["locks"] == frozen["locks"]
    reruns = [machine(capsys, reviewer, "run", imported["locks"][arm], "--site", "local") for arm in ("baseline", "treatment")]
    rerun_comparison = machine(capsys, reviewer, "compare", *(run["evaluation"] for run in reruns))
    assert rerun_comparison["metrics"] == compared["metrics"]
    assert rerun_comparison["realized_training_budgets"] == compared["realized_training_budgets"]
    assert len(machine(capsys, reviewer, "status")["runs"]) == 5
    assert not (reviewer / "models").exists()  # importing evidence does not invent authored configs


def test_review_human_output_explains_private_packet_and_compact_report(capsys, tmp_path):
    author, reviewer = tmp_path / "author", tmp_path / "reviewer"
    _, compared = make_comparison(capsys, author)
    packet = tmp_path / "private-packet"
    for expected, workspace, args in [
        ("Prepared", author, ["prepare", compared["comparison"], "--output", packet]),
        ("Verified", reviewer, ["verify", packet]),
        ("Imported", reviewer, ["import", packet]),
    ]:
        assert main(["review", *map(str, args), "--workspace", str(workspace)]) == 0
        output = capsys.readouterr().out
        assert expected + " private CPU evidence packet:" in output
        assert "review.json" in output and "source rows and traces" in output
        assert len(output.splitlines()) <= 8
        if expected == "Imported":
            assert "baseline: lock:" in output and "treatment: lock:" in output
            assert "Next: hub run" in output


def test_review_cli_failures_are_actionable(capsys, tmp_path):
    packet = tmp_path / "missing"
    for args, code in [(["review"], "USAGE"), (["review", "verify", packet], "REVIEW_PATH"),
                       (["review", "verify", packet, "--report", tmp_path / "missing-report.json"], "JSON_READ")]:
        assert main([*map(str, args), "--workspace", str(tmp_path), "--json"]) == 2
        error = json.loads(capsys.readouterr().out)["error"]
        assert error["code"] == code and error["message"]
