"""The public report importer keeps missing upstream jobs visible."""

import json

import pytest

from prelude_hub.cli import main
from test_native_evaluation import evidence as evidence


@pytest.mark.parametrize("missing,machine", [(False, False), (True, True)])
def test_collect_eval_cli(evidence, capsys, missing, machine):
    e = evidence
    if missing:
        for path in (e["attempt"] / "results").rglob("*.json"):
            path.unlink()
    args = [
        "--workspace",
        str(e["root"]),
        "campaign",
        "collect-eval",
        e["training"].name,
        "--checkpoint",
        e["checkpoint"],
        "--attempt",
        e["attempt"].name,
        "--request",
        "request.json",
        "--output",
        e["output"].name,
    ]
    if machine:
        args.append("--json")
    assert main(args) == 0
    output = capsys.readouterr().out
    if machine:
        result = json.loads(output)["result"]
        assert result["status"] == "partial" and result["gaps"]
        assert result["runtime_qualified"] is result["release_eligible"] is False
    else:
        assert "reports_complete" in output and "Jobs: 1/1; 0 gaps" in output
    assert (e["output"] / "report.json").exists() and not (e["root"] / ".hub").exists()
