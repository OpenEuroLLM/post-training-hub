"""Cross-boundary acceptance cases that do not depend on live services."""

import json
from pathlib import Path
import runpy
import subprocess
import sys

from hypothesis import given, settings, strategies as st
import pytest

from prelude_hub import catalog
from prelude_hub.cli import main
from prelude_hub.data import canonicalize
from prelude_hub.errors import HubError
from prelude_hub.identity import canonical_json, digest
from prelude_hub.preparation import END_TURN, prepare
from prelude_hub.store import ArtifactStore


def test_imported_real_receipt_cannot_bypass_cpu_qualification(tmp_path):
    store = ArtifactStore(tmp_path)
    manifest = {
        "schema_version": 1,
        "kind": "comparison",
        "files": {},
        "payload": {"simulation": False, "eligible": True},
    }
    artifact = digest(manifest)
    store.path(artifact).mkdir()
    (store.path(artifact) / "manifest.json").write_bytes(canonical_json(manifest))
    with pytest.raises(HubError, match="UNQUALIFIED_PRODUCER"):
        store.get(artifact)
    assert store.list()[0]["kind"] == "corrupt"


def test_real_data_does_not_make_simulated_judgment_real(tmp_path):
    store = ArtifactStore(tmp_path)
    data = store.put("selection", {"simulation": False})
    result = store.put("comparison", {"eligible": True, "simulation": True, "data_builds": [data]})
    with pytest.raises(HubError, match="Simulated evidence"):
        store.decide("prelude/v1/sft", data, [result], "A real source was used")


def test_catalog_cli_accounts_for_unavailable_historical_input(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(catalog, "existing_hf_token", lambda: None)
    inventory = tmp_path / "inventory.json"
    inventory.write_text(
        json.dumps(
            {"schema_version": 1, "datasets": [{"id": "local-history"}], "propella_subsources": []}
        )
    )
    assert (
        main(
            [
                "sample",
                "--inventory",
                str(inventory),
                "--output",
                str(tmp_path / "samples"),
                "--report-path",
                str(tmp_path / "acquired.md"),
                "--json",
            ]
        )
        == 0
    )
    report = json.loads(capsys.readouterr().out)
    assert report["ok"]
    assert report["result"]["datasets"][0]["status"] == "blocked"
    assert (
        main(
            [
                "sample",
                "--mode",
                "report",
                "--output",
                str(tmp_path / "empty"),
                "--report-path",
                str(tmp_path / "empty.md"),
                "--json",
            ]
        )
        == 0
    )
    empty = json.loads(capsys.readouterr().out)
    assert empty["ok"] and empty["result"]["datasets"] == []
    assert "0 catalog entries" in (tmp_path / "empty.md").read_text()


def test_package_module_is_a_working_machine_entrypoint(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["hub", "inspect", "--schema", "mapping", "--json"])
    with pytest.raises(SystemExit) as exited:
        runpy.run_module("prelude_hub", run_name="__main__")
    assert exited.value.code == 0
    assert "retain" in json.loads(capsys.readouterr().out)["result"]


@pytest.mark.parametrize("script", ["sample_catalog.py", "run_agent_campaign.py"])
def test_operator_wrappers_offer_help_without_connecting(script):
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, str(root / "scripts" / script), "--help"],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0
    assert "usage:" in result.stdout


@settings(max_examples=30, derandomize=True, deadline=None)
@given(st.text(alphabet=st.characters(blacklist_categories=("Cs",)), min_size=1, max_size=40))
def test_multilingual_targets_round_trip_without_partial_byte_masks(answer):
    records = canonicalize(
        [
            {
                "messages": [
                    {"role": "user", "content": "Respond"},
                    {"role": "assistant", "content": answer},
                ]
            }
        ]
    )
    result = prepare(records)
    assert result["examples"][0]["supervised_text"] == answer + END_TURN


@settings(max_examples=30, derandomize=True, deadline=None)
@given(
    st.dictionaries(st.text(alphabet="abcdef", min_size=1, max_size=5), st.integers(), max_size=10)
)
def test_artifact_identity_never_depends_on_field_insertion_order(value):
    assert digest(value) == digest(dict(reversed(list(value.items()))))
