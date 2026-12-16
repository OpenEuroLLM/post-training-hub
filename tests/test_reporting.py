"""Independent regeneration, privacy and accounting checks for technical-report data."""
import csv
import io

from prelude_hub.reporting import _csv, _latex


from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json

import pytest

from prelude_hub.config import load_config
from prelude_hub.errors import HubError
from prelude_hub.evaluation import ShimEvaluationAdapter, _seal, validate_bundle
from prelude_hub.identity import canonical_json, digest
from prelude_hub.reporting import build_report, generate_report, verify_report
from prelude_hub.review import import_review, prepare_review
from prelude_hub.service import Hub, initialize
from prelude_hub.training import ShimTrainer


def test_table_renderers_preserve_zero_and_missing_values_and_escape_latex():
    rows = [{"metric": "A_1 & 2% $x$ #{} ~^" + chr(92), "score": 0.0}, {"metric": "missing", "score": None}]
    raw = _csv(("metric", "score"), rows).decode()
    parsed = list(csv.DictReader(io.StringIO(raw)))
    assert parsed == [{"metric": rows[0]["metric"], "score": "0.0"}, {"metric": "missing", "score": ""}]
    latex = _latex(("metric", "score"), rows).decode()
    assert r"A\_1 \& 2\% \$x\$ \#\{\} \textasciitilde{}\textasciicircum{}\textbackslash{}" in latex
    assert "missing & --" in latex and "0.0" in latex
    assert "Simulation: CPU plumbing only" in latex


@pytest.fixture(scope="module")
def campaign(tmp_path_factory):
    info = initialize(tmp_path_factory.mktemp("report-author") / "campaign")
    hub = Hub(info["workspace"])
    frozen = hub.freeze(load_config(info["experiment"]))
    partial = hub.run(frozen["locks"]["baseline"], fault="uncommitted")
    left = hub.run(frozen["locks"]["baseline"], parent=partial["checkpoint"], continuation="resume")
    right = hub.run(frozen["locks"]["treatment"], scheduler="slurm-shim")
    comparison = hub.compare(left["evaluation"], right["evaluation"])
    return hub, comparison["comparison"], frozen, [partial, left, right]


def test_export_is_deterministic_portable_text_free_and_independently_recomputable(campaign, tmp_path):
    hub, comparison, _, runs = campaign
    packet = tmp_path / "private"
    prepare_review(hub, comparison, packet)
    first = generate_report(hub, comparison, tmp_path / "first", packet=packet)
    reviewer = Hub(tmp_path / "reviewer")
    import_review(reviewer, packet)
    second = generate_report(reviewer, [comparison, comparison], tmp_path / "second", packet=packet)
    assert first["report_id"] == second["report_id"]
    assert first["panels"] == 1 and first["evaluations"] == 2 and first["attempts"] == 8
    for name in first["files"]:
        raw = (tmp_path / "first" / name).read_bytes()
        assert raw == (tmp_path / "second" / name).read_bytes()
        assert str(hub.workspace).encode() not in raw
        assert b"What is two plus two?" not in raw and b"Say a greeting" not in raw
    assert verify_report(tmp_path / "first")["report_id"] == first["report_id"]
    assert verify_report(tmp_path / "first")["evidence_verified"] is False
    report = json.loads((tmp_path / "first" / "report.json").read_bytes())
    assert report["simulation"] and not report["scientific_evidence"]
    tables = report["tables"]
    for metric in tables["metrics"]:
        trials = [row for row in tables["attempts"] if row["evaluation_id"] == metric["evaluation_id"] and row["task"] == metric["task"]
                  and (metric["language"] is None or metric["language"] == row["language"])]
        assert metric["expected"] == metric["present"] == len(trials)
        assert metric["mean"] == sum(row["score_contribution"] for row in trials) / len(trials)
    partial_rows = [row for row in tables["consumption"] if row["run_id"] == runs[0]["run"]]
    assert len(partial_rows) == 4 and sum(row["committed"] for row in partial_rows) == 3
    assert len(tables["consumption"]) == 9 and sum(row["committed"] for row in tables["consumption"]) == 8
    assert len(tables["training_curve"]) == 8
    assert {row["optimizer_step"] for row in tables["training_curve"] if row["run_id"] == runs[1]["run"]} == {4}
    assert all(row["simulation"] and row["loss_definition"] == "synthetic-reference-curve@2" for row in tables["training_curve"])
    assert any(row["measure"] == "measured_training_loss" for row in tables["availability"])
    for data_build in {row["data_build"] for row in tables["data_records"]}:
        rows = [row for row in tables["data_records"] if row["data_build"] == data_build]
        counts = [row for row in tables["data_counts"] if row["data_build"] == data_build]
        assert sum(row["rows"] for row in counts if row["stage"] == "selected") == sum(row["selected"] for row in rows)
    assert all(row["component"] is None and row["task"] is None for row in tables["data_records"])


class ErrorsEvaluator(ShimEvaluationAdapter):
    def run(self, *args, **kwargs):
        bundle = super().run(*args, **kwargs)
        for attempt, state in zip(bundle["attempts"], ("failed", "rejected")):
            attempt.update(status=state, finish_reason="error" if state == "failed" else "rejected", score=None, verdict=None, error={"code": "synthetic"})
        bundle["attempts"][2].update(finish_reason="length", score=0.0)
        from prelude_hub.producer_evidence import reference_capture
        bundle["metric_evidence"] = reference_capture(bundle)
        bundle = _seal(bundle)
        validate_bundle(bundle)
        return bundle


def test_failed_rejected_truncated_repeated_and_retried_attempts_keep_denominators(tmp_path):
    info = initialize(tmp_path / "author")
    hub = Hub(info["workspace"], evaluator=ErrorsEvaluator())
    spec = load_config(info["experiment"])
    suite = deepcopy(hub.store.get(spec["baseline"]["eval_suite"])["payload"])
    protocol = suite["protocol"]
    protocol.update(samples_per_item=2, retries_per_sample=1, serving_replicas=8, tolerated_errors=2, sampling={"temperature": 1, "top_p": 1})
    protocol["metrics"]["empty"] = {"name": "unavailable_metric", "units": "fraction"}
    protocol["items"] += [{"id": "extra-" + str(index), "language": "fi", "task": "nlp", "prompt": "PRIVATE PROMPT", "expected": "PRIVATE ANSWER"} for index in range(2)]
    spec["baseline"]["eval_suite"] = hub.store.put("suite", suite)
    for arm, judge in (("baseline", "judge-a"), ("treatment", "judge-b")):
        original = hub.store.get(spec[arm]["data_build"])["payload"]
        spec[arm]["data_build"] = hub.select(original["population"], judge, suite=spec["baseline"]["eval_suite"])
    frozen = hub.freeze(spec)
    runs = [hub.run(frozen["locks"][arm]) for arm in ("baseline", "treatment")]
    comparison = hub.compare(*(run["evaluation"] for run in runs))
    report = build_report(hub, comparison["comparison"])
    assert len(report["tables"]["attempts"]) == 48  # 6 items × 2 samples × 2 attempts × 2 arms, never × replicas
    assert sum(row["score"] is None for row in report["tables"]["attempts"]) == 4
    for row in report["tables"]["metrics"]:
        if row["task"] == "nlp" and row["language"] is None:
            assert row["expected"] == 12 and row["scored"] == 10
            assert row["failed"] == row["rejected"] == row["truncated"] == 1
            assert row["mean"] == 9 / 12  # distinct from macro-language (0.25 + 1) / 2
        if row["task"] == digest("empty"):
            assert row["mean"] is None and row["denominator"] == 0
    assert any(row["measure"].startswith("metric:") for row in report["tables"]["availability"])
    assert "PRIVATE PROMPT" not in canonical_json(report).decode()


def test_multiple_protocols_stay_separate_and_duplicate_evaluations_are_not_recounted(campaign, tmp_path):
    hub, comparison, _, runs = campaign
    repaired = [hub.replay(run["evaluation"], "numeric", {"scorer": "fixture-score-v2"})["evaluation"] for run in runs[1:]]
    revised = hub.compare(*repaired)["comparison"]
    reverse = hub.compare(*(run["evaluation"] for run in reversed(runs[1:])))["comparison"]
    exported = generate_report(hub, [comparison, reverse, revised, revised], tmp_path / "panels")
    assert exported["evaluations"] == 4 and exported["attempts"] == 16 and exported["panels"] == 2
    report = json.loads((tmp_path / "panels" / "report.json").read_bytes())
    assert len({row["run_id"] for row in report["tables"]["consumption"]}) == 3
    assert len(report["tables"]["training_curve"]) == 8
    assert all({row["panel_id"] for row in report["tables"]["attempts"] if row["evaluation_id"] == item["evaluation_id"]} == {item["panel_id"]} for item in report["tables"]["evaluations"])


class HistoricalTrainer(ShimTrainer):
    def run(self, *args, **kwargs):
        result = super().run(*args, **kwargs)
        result.pop("telemetry")
        return result


def test_historical_coarse_receipts_report_missing_rows_and_telemetry(tmp_path):
    info = initialize(tmp_path / "old")
    hub = Hub(info["workspace"], trainer=HistoricalTrainer())
    frozen = hub.freeze(load_config(info["experiment"]))
    runs = [hub.run(frozen["locks"][arm], granularity="checkpoint") for arm in ("baseline", "treatment")]
    compared = hub.compare(*(run["evaluation"] for run in runs))
    report = build_report(hub, compared["comparison"])
    assert report["tables"]["training_curve"] == report["tables"]["consumption"] == []
    missing = {row["measure"] for row in report["tables"]["availability"]}
    assert {"committed_rows", "loss_learning_rate_telemetry", "original_pool_epochs"} <= missing


def test_source_labels_are_pinned_readable_or_explicitly_ambiguous():
    from prelude_hub.reporting import _source_label
    source_id = "sha256:" + "b" * 64
    payload = {"namespace": {}, "provenance": {"local_file": "/PRIVATE/path"}}
    assert _source_label(source_id, payload) == "local-source-" + "b" * 12
    payload["namespace"] = {"repo": "org/dataset", "revision": "a" * 40}
    assert _source_label(source_id, payload) == "org/dataset"
    payload["namespace"] = {"declared": "other/source@" + "a" * 40 + "/config/train"}
    assert _source_label(source_id, payload) == "other/source"
    payload["provenance"]["upstream_sample"] = {"repo": "org/conflicting", "revision": "a" * 40}
    assert _source_label(source_id, payload) is None


def test_cleaning_reasons_unknown_language_and_prefix_lengths_are_explicit(tmp_path):
    from prelude_hub.preparation import prepare
    from prelude_hub.reporting import COLUMNS, _data_rows
    hub = Hub(tmp_path)
    source = tmp_path / "private-source.jsonl"
    rows = [
        {"id": "clean", "messages": [{"role": "user", "content": "Q?"}, {"role": "assistant", "content": "Answer"}, {"role": "user", "content": "Q2?"}, {"role": "assistant", "content": "Another answer"}]},
        {"id": "rejected", "language": "fi", "messages": [{"role": "user", "content": "SYNTHETIC-2 <unused1>"}, {"role": "assistant", "content": "PRIVATE REJECTED TEXT"}]},
    ]
    source.write_text("\n".join(json.dumps(row) for row in rows))
    built = hub.build(source, "openai", cleaning={"reject_synthetic_markers": True, "reject_unused_tokens": True})
    selected = hub.select(built["canonical"], "judge-a", 0)
    payload = hub.store.get(selected)["payload"]
    payload["preparation"] = prepare(payload["records"], {"supervision": "prefix"})
    prefixed = hub.store.put("selection", payload)
    tables = {name: [] for name in COLUMNS}
    _data_rows(hub, prefixed, tables, set())
    assert len(tables["preparation"]) == 2
    assert {row["source_record_id"] for row in tables["preparation"]} == {payload["records"][0]["record_id"]}
    assert len({row["variant_id"] for row in tables["preparation"]}) == 2
    assert sum(row["passed_cleaning"] for row in tables["data_records"]) == 1
    rejected = next(row for row in tables["data_records"] if not row["passed_cleaning"])
    assert rejected["cleaning_reasons"] == "synthetic_marker;unused_model_token"
    assert next(row for row in tables["data_records"] if row["passed_cleaning"])["declared_language"] is None
    assert "PRIVATE REJECTED TEXT" not in canonical_json(tables).decode()
    payload["selection"]["selected_count"] = 12345
    malformed = hub.store.put("selection", payload)
    with pytest.raises(HubError, match="REPORT_DATA_ACCOUNTING"):
        _data_rows(hub, malformed, {name: [] for name in COLUMNS}, set())


def test_ancestry_only_merge_reports_missing_model_parameters(campaign):
    from prelude_hub.lineage import merge
    from prelude_hub.reporting import COLUMNS, _training_rows
    hub, _, _, runs = campaign
    merged = merge(hub.store, [run["checkpoint"] for run in runs[1:]])
    tables = {name: [] for name in COLUMNS}
    _training_rows(hub, merged, tables, [])
    assert tables["training"] == []
    assert tables["availability"][0]["measure"] == "merge_parameters"


@pytest.mark.parametrize("references", [None, [], [None]])
def test_reporting_requires_a_nonempty_comparison_cohort(campaign, references):
    with pytest.raises(HubError, match="REPORT_INPUT"):
        build_report(campaign[0], references)


def test_packet_binding_refuses_an_unrelated_comparison(campaign, tmp_path):
    hub, comparison, _, runs = campaign
    packet = tmp_path / "packet"
    prepare_review(hub, comparison, packet)
    repaired = [hub.replay(run["evaluation"], "numeric", {"scorer": "fixture-score-v2"})["evaluation"] for run in runs[1:]]
    another = hub.compare(*repaired)["comparison"]
    with pytest.raises(HubError, match="REPORT_PACKET"):
        build_report(hub, another, packet=packet)


def test_csv_formula_guard_preserves_exact_json_and_safe_numeric_zero():
    from prelude_hub.reporting import _csv_cell, _label
    for value in ("=SUM(A1)", "+cmd", "-1+cmd", "@SUM(A1)", " \t=cmd"):
        assert _csv_cell(value) == "'" + value
        assert _label(value) == digest(value)
    assert _csv_cell(-1.5) == -1.5 and _csv_cell(0) == 0
    assert _label("TOPSECRET") == digest("TOPSECRET")


def test_concurrent_report_writers_publish_one_complete_directory(campaign, tmp_path, monkeypatch):
    from threading import Barrier
    import prelude_hub.reporting as reporting
    hub, comparison, _, _ = campaign
    target = tmp_path / "shared"
    original = reporting.build_report
    barrier = Barrier(2)
    def synchronized(*args, **kwargs):
        result = original(*args, **kwargs)
        barrier.wait(timeout=15)
        return result
    monkeypatch.setattr(reporting, "build_report", synchronized)
    def publish(_):
        try:
            return generate_report(hub, comparison, target)
        except HubError as error:
            return error.code
    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(publish, range(2)))
    assert sum(isinstance(result, dict) for result in results) == 1 and "REPORT_EXISTS" in results
    assert verify_report(target)["verified"]
    assert not list(tmp_path.glob(".pending-report-*"))
    with pytest.raises(HubError, match="REPORT_EXISTS"):
        generate_report(hub, comparison, target)


def test_interrupted_report_publication_leaves_no_partial_output(campaign, tmp_path, monkeypatch):
    import prelude_hub.reporting as reporting
    def fail(*args):
        raise OSError("interrupted")
    monkeypatch.setattr(reporting.os, "rename", fail)
    with pytest.raises(OSError, match="interrupted"):
        generate_report(campaign[0], campaign[1], tmp_path / "report")
    assert not (tmp_path / "report").exists() and not list(tmp_path.glob(".pending-report-*"))


@pytest.fixture
def exported(campaign, tmp_path):
    target = tmp_path / "report"
    generate_report(campaign[0], campaign[1], target)
    return target


def reseal_manifest(path, updates):
    target = path / "manifest.json"
    manifest = json.loads(target.read_bytes())
    manifest.update(updates)
    manifest["report_id"] = digest({key: value for key, value in manifest.items() if key != "report_id"})
    target.write_bytes(canonical_json(manifest))


@pytest.mark.parametrize("damage", ["bytes", "extra", "missing", "directory", "manifest_json", "report_json", "manifest_type", "metadata", "shape", "columns", "row_type"])
def test_export_verification_rejects_corruption_and_inconsistent_tables(exported, damage):
    path = exported
    if damage == "bytes":
        (path / "metrics.csv").write_text("invented,quality\n0,1\n")
    elif damage == "extra":
        (path / "unexpected").write_text("extra")
    elif damage == "missing":
        (path / "metrics.tex").unlink()
    elif damage == "directory":
        (path / "empty").mkdir()
    elif damage == "manifest_json":
        (path / "manifest.json").write_text("{")
    elif damage == "report_json":
        (path / "report.json").unlink()
    elif damage == "manifest_type":
        (path / "manifest.json").write_text("[]")
    elif damage == "metadata":
        reseal_manifest(path, {"comparisons": []})
    else:
        report = json.loads((path / "report.json").read_bytes())
        if damage == "shape":
            report["simulation"] = False
        elif damage == "columns":
            del report["tables"]["attempts"][0]["score"]
        else:
            report["tables"]["attempts"] = {}
        (path / "report.json").write_bytes(canonical_json(report))
    with pytest.raises(HubError, match="REPORT_"):
        verify_report(path)


def test_export_verifier_refuses_symlinks(exported, tmp_path):
    link = tmp_path / "link"
    link.symlink_to(exported, target_is_directory=True)
    with pytest.raises(HubError, match="REVIEW_PATH"):
        verify_report(link)


def test_tampered_comparison_cannot_be_exported(campaign, tmp_path):
    hub, comparison, _, _ = campaign
    payload = deepcopy(hub.store.get(comparison)["payload"])
    payload["metrics"]["nlp"]["right_mean"] = 100
    forged = hub.store.put("comparison", payload)
    with pytest.raises(HubError, match="REVIEW_COMPARISON"):
        generate_report(hub, forged, tmp_path / "forged")
    assert not (tmp_path / "forged").exists()
