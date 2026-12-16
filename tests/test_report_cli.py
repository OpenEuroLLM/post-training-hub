"""Report export is one CLI step for authors and independent reviewers."""
import json

import pytest

from prelude_hub.cli import main
from prelude_hub.config import load_config
from prelude_hub.review import import_review, prepare_review
from prelude_hub.service import Hub, initialize


def test_report_cli_exports_identical_author_and_imported_reviewer_data(tmp_path, capsys):
    created = initialize(tmp_path / "author")
    hub = Hub(created["workspace"])
    frozen = hub.freeze(load_config(created["experiment"]))
    runs = [hub.run(frozen["locks"][arm]) for arm in ("baseline", "treatment")]
    comparison = hub.compare(*(run["evaluation"] for run in runs))["comparison"]
    packet = tmp_path / "private"
    prepare_review(hub, comparison, packet)
    reviewer = Hub(tmp_path / "reviewer")
    import_review(reviewer, packet)
    first, second = tmp_path / "tables-author", tmp_path / "tables-reviewer"
    assert main(["report", comparison, "--output", str(first), "--packet", str(packet),
                 "--workspace", str(hub.workspace)]) == 0
    output = capsys.readouterr().out
    assert "1 protocol panels; 2 evaluations; 8 retained attempts" in output
    assert "synthetic CPU telemetry" in output and "availability gaps" in output
    assert main(["report", comparison, "--output", str(second), "--packet", str(packet),
                 "--workspace", str(reviewer.workspace), "--json"]) == 0
    result = json.loads(capsys.readouterr().out)["result"]
    assert result["simulation"]
    assert {p.name: p.read_bytes() for p in first.iterdir()} == {p.name: p.read_bytes() for p in second.iterdir()}
    assert main(["report", "--verify", str(first), "--workspace", str(reviewer.workspace)]) == 0
    assert "bytes verified" in capsys.readouterr().out
    assert main(["report", "--verify", str(second), "--json"]) == 0
    checked = json.loads(capsys.readouterr().out)["result"]
    assert checked["verified"] and not checked["evidence_verified"]


@pytest.mark.parametrize("args", [[], ["compare:abcdef"], ["--output", "tables"],
    ["--verify", "tables", "compare:abcdef"], ["--verify", "tables", "--output", "other"],
    ["--verify", "tables", "--packet", "private"]])
def test_report_cli_usage_errors_name_the_two_supported_forms(args, tmp_path, capsys):
    assert main(["report", *args, "--workspace", str(tmp_path), "--json"]) == 2
    error = json.loads(capsys.readouterr().out)["error"]
    assert error["code"] == "USAGE" and "report --verify DIR" in error["message"]
