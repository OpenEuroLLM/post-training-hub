"""Old immutable bytes must remain readable without silently rewritten claims."""
import json
from pathlib import Path
import shutil

import pytest

from prelude_hub.cli import dispatch, parser
from prelude_hub.identity import bytes_digest, digest
from prelude_hub.reporting import build_report, generate_report, verify_report
from prelude_hub.review import import_review, verify_review
from prelude_hub.service import Hub

CORPORA = {
    "v1-7fc6822": ("7fc6822d65989081ac6aad37e3d7489da53490aa", 24),
    "v2-2231eae": ("2231eae86014f5090dfd04163ddc98d739b405cd", 40),
}


@pytest.fixture(params=CORPORA)
def corpus(request):
    return Path(__file__).parent / "fixtures/compatibility" / request.param


@pytest.fixture
def historical(tmp_path, corpus):
    retained = json.loads((corpus / "fixture.json").read_bytes())
    shutil.copytree(corpus / "store", tmp_path / ".hub")
    return Hub(tmp_path), retained


def test_historical_corpus_is_exact_synthetic_sandbox_evidence(corpus):
    manifest = json.loads((corpus / "checksums.json").read_bytes())
    assert manifest["schema_version"] == 1
    assert manifest["content_id"] == digest(manifest["files"])
    files = {str(path.relative_to(corpus)) for path in corpus.rglob("*") if path.is_file()}
    assert files == set(manifest["files"]) | {"checksums.json"}
    for name, expected in manifest["files"].items():
        raw = (corpus / name).read_bytes()
        assert {"sha256": bytes_digest(raw), "size": len(raw)} == expected
        assert b"/data/" not in raw and b"/home/" not in raw
    meta = json.loads((corpus / "fixture.json").read_bytes())
    assert meta["producer_commit"] == CORPORA[corpus.name][0]
    assert meta["simulation"] is True
    assert len(meta["object_ids"]) == CORPORA[corpus.name][1]
    assert meta["source_data"].startswith("No downloaded dataset")


def test_current_verify_reads_every_historical_object_and_packet(historical, corpus):
    hub, meta = historical
    for reference in meta["object_ids"]:
        result = dispatch(parser().parse_args(["verify", reference]), hub)
        assert result["verified"]
    result = verify_review(corpus / "packet")
    assert result["verified"]
    assert result["report"]["packet_id"] == meta["packet_id"]
    assert result["producer_authenticated"] is False
    assert result["report"]["comparison"] == meta["comparison"]
    assert result["report"]["code_digest"] == meta["scientific_identity"]["code_digest"]


def test_current_report_reads_old_tables_and_rebuilds_from_retained_evidence(historical, tmp_path, corpus):
    hub, meta = historical
    verified = verify_report(corpus / "report")
    assert verified["verified"] and verified["report_id"] == meta["report_id"]
    built = build_report(hub, meta["comparison"], packet=corpus / "packet")
    assert built["simulation"] and built["scientific_evidence"] is False
    assert built["comparisons"][0]["comparison_id"] == meta["comparison"]
    assert built["tables"]["metrics"]
    # Report code may add explicitly unavailable columns. It may not invent
    # historical producer measurements or replace the retained input identities.
    generated = generate_report(hub, meta["comparison"], tmp_path / "rebuilt", packet=corpus / "packet")
    assert verify_report(tmp_path / "rebuilt")["report_id"] == generated["report_id"]
    current = json.loads((tmp_path / "rebuilt/report.json").read_bytes())
    assert set(meta["locks"].values()) <= set(current["evidence_objects"])


def test_current_remaining_and_decision_history_preserve_recorded_meaning(historical):
    hub, meta = historical
    result = dispatch(parser().parse_args(["remaining", meta["runs"]["baseline"]["checkpoint"], meta["canonical"]]), hub)
    assert result == meta["remaining"]
    history = dispatch(parser().parse_args(["recommendation", meta["scope"]]), hub)
    assert history["current"]["decision_id"] == meta["decisions"][-1]
    assert [entry["decision_id"] for entry in history["history"]] == list(reversed(meta["decisions"]))
    assert [entry["action"] for entry in history["history"]] == ["supersede", "promote"]
    assert history["current"]["evidence"] == [meta["comparison"]]


def test_historical_packet_import_needs_no_original_runtime_or_authored_files(tmp_path, corpus):
    meta = json.loads((corpus / "fixture.json").read_bytes())
    hub = Hub(tmp_path)
    imported = import_review(hub, corpus / "packet")
    assert imported["count"] > 0
    assert not (tmp_path / "models").exists()
    assert hub.remaining(meta["runs"]["baseline"]["checkpoint"], meta["canonical"]) == meta["remaining"]
    rebuilt = build_report(hub, meta["comparison"])
    assert rebuilt["simulation"]
    assert hub.store.recommendation(meta["scope"]) is None
