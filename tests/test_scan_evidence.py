"""Exact scan evidence is bound, reproducible, bounded and safe to export."""
from copy import deepcopy
import json
import shutil

import pytest

from prelude_hub.data import annotate, canonicalize
from prelude_hub.config import load_config
from prelude_hub.errors import HubError
from prelude_hub.evaluation import make_protocol
from prelude_hub.evaluation_provenance import reference_protocol
from prelude_hub.identity import digest
from prelude_hub import scan_evidence as scans
from prelude_hub.service import Hub, initialize


def records():
    return canonicalize([
        {"id": "match", "messages": [{"role": "user", "content": "  PROTECTED benchmark"},
                                       {"role": "assistant", "content": "exact\ttext  "}]},
        {"id": "clear", "messages": [{"role": "user", "content": "Independent question"},
                                       {"role": "assistant", "content": "Independent answer"}]},
    ])


def retained(hub, protocol=None, values=None):
    values = records() if values is None else values
    canonical = hub.store.put("canonical", {"records": values, "rejected": [], "simulation": True})
    suite = hub.store.put("suite", {"protocol": protocol, "simulation": True}) if protocol is not None else None
    benchmarks = {suite: [item["prompt"] for item in protocol["items"]]} if suite else {"fixture-screen-v1": ["protected benchmark exact text"]}
    sidecar = annotate(values, build_id=canonical, kind="decontam", benchmarks=benchmarks)
    capture = scans.capture_scan(values, canonical, sidecar, suite_id=suite, protocol=protocol)
    payload = {"inputs": [canonical, *([suite] if suite else [])], "sidecar": sidecar,
               "scan_evidence": capture, "simulation": True}
    identifier = hub.store.put("annotation", payload)
    return identifier, payload


def tables():
    return {name: [] for name in [*scans.COLUMNS, "availability"]}


def test_exact_scan_records_normalized_whole_view_match_and_private_benchmark(tmp_path):
    hub = Hub(tmp_path)
    identifier, payload = retained(hub)
    capture = scans.verify_scan_evidence(hub, identifier, payload)
    assert capture["provenance_status"] == "synthetic_fixture"
    assert capture["coverage"] == {"record_ids": sorted(row["record_id"] for row in records()),
                                   "unsupported": [], "benchmark_items": 1}
    matched = [row for row in capture["rows"] if row["status"] == "matched"]
    assert len(matched) == 1 and len(matched[0]["matches"]) == 1
    assert matched[0]["matches"][0]["normalized_match_digest"] == digest("protected benchmark exact text")
    assert capture["matcher"]["comparison"] == "whole-normalized-view-equality"
    assert capture["matcher"]["tokenizer"] is None
    exported = tables()
    scans.append_scan_evidence(hub, identifier, payload, exported)
    summary = exported["decontamination_scans"][0]
    assert (summary["scanned_records"], summary["matched_records"], summary["clear_records"], summary["match_pairs"]) == (2, 1, 1, 1)
    assert len(exported["decontamination_rows"]) == 2
    assert exported["availability"] == []
    assert all(set(row) == set(scans.COLUMNS[name]) for name in scans.COLUMNS for row in exported[name])
    assert "protected benchmark" not in json.dumps(exported).lower()
    assert "fixture:prelude-hub" not in json.dumps(exported)
    other = Hub(tmp_path / "independent")
    shutil.copytree(hub.store.objects, other.store.objects, dirs_exist_ok=True)
    reproduced = tables()
    scans.append_scan_evidence(other, identifier, other.store.get(identifier)["payload"], reproduced)
    assert reproduced == exported


@pytest.mark.parametrize("rich", [False, True])
def test_suite_provenance_is_retained_or_explicitly_unavailable(tmp_path, rich):
    hub = Hub(tmp_path)
    overrides = {"items": [{"id": "=private-item", "prompt": "protected benchmark exact text", "expected": "Fixture answer",
                            "language": "en", "task": "nlp"}]}
    protocol = reference_protocol(overrides) if rich else make_protocol(overrides)
    identifier, payload = retained(hub, protocol)
    capture = scans.verify_scan_evidence(hub, identifier, payload)
    assert capture["provenance_status"] == ("retained" if rich else "unavailable")
    assert payload["inputs"] == [capture["canonical_id"], capture["suite_id"]]
    exported = tables()
    scans.append_scan_evidence(hub, identifier, payload, exported)
    row = exported["decontamination_benchmarks"][0]
    assert row["item_digest"] == digest("=private-item")
    assert bool(exported["availability"]) is not rich
    if rich:
        source = protocol["population_provenance"]["sources"][0]
        assert capture["sources"] == [source]
        assert row["revision"] == source["revision"] and row["source_content_digest"] == source["content_digest"]
    else:
        assert capture["sources"] == [] and row["revision"] is None


def test_duplicate_prompt_items_are_distinct_pairs_not_duplicate_scanned_rows(tmp_path):
    protocol = make_protocol({"items": [{"id": name, "prompt": "protected benchmark exact text", "expected": "Answer", "language": "en", "task": "nlp"}
                                       for name in ("one", "two")]})
    hub = Hub(tmp_path)
    identifier, payload = retained(hub, protocol)
    exported = tables()
    scans.append_scan_evidence(hub, identifier, payload, exported)
    assert exported["decontamination_scans"][0]["match_pairs"] == 2
    assert exported["decontamination_scans"][0]["matched_records"] == 1
    assert len(exported["decontamination_matches"]) == 2


def test_empty_canonical_is_an_explicit_zero_scan(tmp_path):
    hub = Hub(tmp_path)
    identifier, payload = retained(hub, values=[])
    output = tables()
    scans.append_scan_evidence(hub, identifier, payload, output)
    assert output["decontamination_scans"][0]["scanned_records"] == 0
    assert output["decontamination_rows"] == output["decontamination_matches"] == []


@pytest.mark.parametrize("change", [
    lambda x: x.update(schema_version=True),
    lambda x: x.update(schema_version=2),
    lambda x: x.update(simulation=False),
    lambda x: x.update(canonical_id="sha256:" + "0" * 64),
    lambda x: x.update(sidecar_digest="sha256:" + "0" * 64),
    lambda x: x.update(provenance_status="retained"),
    lambda x: x["matcher"].update(threshold=True),
    lambda x: x["matcher"].update(comparison="ngram-overlap"),
    lambda x: x["coverage"].update(record_ids=[]),
    lambda x: x["coverage"].update(unsupported=["hidden"]),
    lambda x: x["coverage"].update(benchmark_items=2),
    lambda x: x["benchmarks"][0]["items"][0].update(text="forged prompt"),
    lambda x: x["sources"][0].update(revision="0" * 40),
    lambda x: x["rows"].pop(),
    lambda x: x["rows"].append(deepcopy(x["rows"][0])),
    lambda x: x["rows"][0].update(input_view_hash=digest("changed")),
    lambda x: next(row for row in x["rows"] if row["status"] == "matched")["matches"].clear(),
])
def test_rehashed_forged_captures_still_fail_independent_rederivation(tmp_path, change):
    hub = Hub(tmp_path)
    _, payload = retained(hub)
    change(payload["scan_evidence"])
    identifier = hub.store.put("annotation", payload)
    with pytest.raises(HubError, match="SCAN_EVIDENCE"):
        scans.verify_scan_evidence(hub, identifier, payload)


@pytest.mark.parametrize("change", [
    lambda x: x.update(kind="judge-a"),
    lambda x: x.update(recipe_id="unsupported@1"),
    lambda x: x["coverage"].update(benchmarks={}),
    lambda x: x["rows"][0].update(status="unknown"),
    lambda x: x["rows"][0].update(matches=None),
    lambda x: x["rows"][0].update(matches=[1, "mixed"]),
    lambda x: x["rows"][0].update(matches=["forged-benchmark"]),
])
def test_sidecar_cannot_invent_scan_success(tmp_path, change):
    hub = Hub(tmp_path)
    _, payload = retained(hub)
    sidecar = payload["sidecar"]
    change(sidecar)
    with pytest.raises(HubError, match="SCAN_EVIDENCE"):
        scans.capture_scan(records(), payload["scan_evidence"]["canonical_id"], sidecar)


def test_invalid_bindings_and_resource_caps_are_actionable(tmp_path, monkeypatch):
    hub = Hub(tmp_path)
    identifier, payload = retained(hub)
    canonical = payload["scan_evidence"]["canonical_id"]
    for values, pin, sidecar, options in [
        (None, canonical, payload["sidecar"], {}),
        (records(), "short", payload["sidecar"], {}),
        (records(), canonical, None, {}),
        (records(), canonical, payload["sidecar"], {"protocol": make_protocol()}),
        (records(), canonical, payload["sidecar"], {"suite_id": "short", "protocol": make_protocol()}),
    ]:
        with pytest.raises(HubError, match="SCAN_EVIDENCE"):
            scans.capture_scan(values, pin, sidecar, **options)
    with monkeypatch.context() as patch:
        patch.setattr(scans, "MAX_BENCHMARK_ITEMS", 0)
        with pytest.raises(HubError, match="bound"):
            scans.capture_scan(records(), canonical, payload["sidecar"])
    with monkeypatch.context() as patch:
        patch.setattr(scans, "MAX_BENCHMARK_BYTES", 1)
        with pytest.raises(HubError, match="bound"):
            scans.capture_scan(records(), canonical, payload["sidecar"])
    wrong = deepcopy(payload)
    wrong["simulation"] = False
    with pytest.raises(HubError, match="identity"):
        scans.verify_scan_evidence(hub, identifier, wrong)


@pytest.mark.parametrize("fault", ["wrong_kind", "missing_capture", "wrong_dependency", "canonical_kind", "suite_kind"])
def test_artifact_dependencies_are_necessary_and_typed(tmp_path, fault):
    hub = Hub(tmp_path)
    _, payload = retained(hub, make_protocol() if fault == "suite_kind" else None)
    kind = "annotation"
    if fault == "wrong_kind":
        kind = "source"
    elif fault == "missing_capture":
        del payload["scan_evidence"]
    elif fault == "wrong_dependency":
        payload["inputs"] = []
    elif fault == "canonical_kind":
        other = hub.store.put("source", {"records": records()})
        payload["inputs"][0] = other
        payload["sidecar"]["build_id"] = other
    else:
        other = hub.store.put("source", {"protocol": make_protocol()})
        payload["inputs"][1] = other
        payload["scan_evidence"]["suite_id"] = other
    identifier = hub.store.put(kind, payload)
    with pytest.raises(HubError, match="SCAN_EVIDENCE"):
        scans.verify_scan_evidence(hub, identifier, payload)


def test_old_annotations_remain_readable_with_explicit_missing_evidence(tmp_path):
    hub = Hub(tmp_path)
    _, payload = retained(hub)
    del payload["scan_evidence"]
    identifier = hub.store.put("annotation", payload)
    output = tables()
    scans.append_scan_evidence(hub, identifier, payload, output)
    assert output["availability"][0]["status"] == "missing_capture_contract"
    payload["sidecar"]["kind"] = "dedup"
    scans.append_scan_evidence(hub, identifier, payload, output)
    assert len(output["availability"]) == 1


@pytest.mark.parametrize("sidecar", [None, [], "bad", {}, {"build_id": None}, {"build_id": 1}, {"build_id": "short"}])
def test_rehashed_imported_scan_with_malformed_sidecar_fails_actionably(tmp_path, sidecar):
    hub = Hub(tmp_path)
    payload = {"inputs": [], "scan_evidence": {}, "sidecar": sidecar, "simulation": True}
    identifier = hub.store.put("annotation", payload)
    with pytest.raises(HubError, match="sidecar with its full canonical"):
        scans.verify_scan_evidence(hub, identifier, payload)
    del payload["sidecar"]
    identifier = hub.store.put("annotation", payload)
    with pytest.raises(HubError, match="sidecar with its full canonical"):
        scans.verify_scan_evidence(hub, identifier, payload)


def test_service_retains_scan_capture_in_both_default_and_authored_scope(tmp_path):
    info = initialize(tmp_path / "campaign")
    hub = Hub(info["workspace"])
    default = [row for row in hub.store.list("annotation") if row["payload"]["sidecar"]["kind"] == "decontam"]
    assert default
    for row in default:
        expected = "unavailable" if row["payload"]["scan_evidence"]["suite_id"] else "synthetic_fixture"
        assert scans.verify_scan_evidence(hub, row["id"], row["payload"])["provenance_status"] == expected
    canonical = default[0]["payload"]["sidecar"]["build_id"]
    hub.select(canonical, "judge-a")
    fixture = next(row for row in hub.store.list("annotation") if row["payload"].get("scan_evidence", {}).get("provenance_status") == "synthetic_fixture")
    assert scans.verify_scan_evidence(hub, fixture["id"], fixture["payload"])["suite_id"] is None
    suite = hub.store.put("suite", {"protocol": reference_protocol(), "simulation": True})
    selected = hub.select(canonical, "judge-a", suite=suite)
    closure = hub.store.get(selected)["payload"]["inputs"]
    annotation = next(hub.store.get(ref) for ref in closure
                      if hub.store.get(ref)["kind"] == "annotation"
                      and hub.store.get(ref)["payload"]["sidecar"]["kind"] == "decontam")
    ref = digest(annotation)
    assert suite in annotation["payload"]["inputs"]
    assert scans.verify_scan_evidence(hub, ref, annotation["payload"])["provenance_status"] == "retained"


def test_scan_report_reproduces_from_only_private_packet_in_fresh_workspace(tmp_path):
    from prelude_hub.reporting import generate_report, verify_report
    from prelude_hub.review import import_review, prepare_review, verify_review

    info = initialize(tmp_path / "author")
    hub = Hub(info["workspace"])
    spec = load_config(info["experiment"])
    protocol = reference_protocol({"tokenizer": "reference-byte-bpe@1", "template": "all-assistant-tools@1"})
    suite = hub.store.put("suite", {"protocol": protocol, "simulation": True})
    spec["baseline"].update(data_build=hub.select(info["canonical"], "judge-a", suite=suite), eval_suite=suite)
    spec["treatment"]["data_build"] = hub.select(info["canonical"], "judge-b", suite=suite)
    frozen = hub.freeze(spec)
    runs = [hub.run(frozen["locks"][arm]) for arm in ("baseline", "treatment")]
    comparison = hub.compare(*(run["evaluation"] for run in runs))["comparison"]
    packet = tmp_path / "private-packet"
    prepare_review(hub, comparison, packet)
    assert verify_review(packet)["verified"]
    first = generate_report(hub, comparison, tmp_path / "author-report", packet=packet)
    reader = Hub(tmp_path / "reader")
    import_review(reader, packet)
    assert reader.store.get(suite)["kind"] == "suite"
    second = generate_report(reader, comparison, tmp_path / "reader-report", packet=packet)
    assert first["report_id"] == second["report_id"]
    assert verify_report(tmp_path / "reader-report")["verified"]
    document = json.loads((tmp_path / "reader-report/report.json").read_bytes())
    assert document["tables"]["decontamination_scans"]
    assert {row["provenance_status"] for row in document["tables"]["decontamination_scans"]} == {"retained"}
    assert {row["revision"] for row in document["tables"]["decontamination_benchmarks"]} == {protocol["population_provenance"]["sources"][0]["revision"]}
    for name in scans.COLUMNS:
        assert (tmp_path / "reader-report" / (name + ".csv")).read_bytes() == (tmp_path / "author-report" / (name + ".csv")).read_bytes()
    assert b"Say a greeting" not in (tmp_path / "reader-report/report.json").read_bytes()
    assert not (reader.workspace / "models").exists()


def test_review_prepare_rejects_rehashed_forged_scan_in_actual_run_closure(tmp_path):
    from prelude_hub.review import prepare_review

    info = initialize(tmp_path / "author")
    hub = Hub(info["workspace"])
    spec = load_config(info["experiment"])
    selection = hub.store.get(spec["baseline"]["data_build"])["payload"]
    reference = next(ref for ref in selection["inputs"]
                     if "scan_evidence" in hub.store.get(ref)["payload"])
    annotation = hub.store.get(reference)["payload"]
    # Retain all original valid objects. Publish a different content-addressed
    # annotation and selection whose forged optional capture claims zero scans.
    annotation["scan_evidence"]["coverage"]["record_ids"] = []
    forged = hub.store.put("annotation", annotation)
    selection["inputs"] = [forged if ref == reference else ref for ref in selection["inputs"]]
    spec["baseline"]["data_build"] = hub.store.put("selection", selection)
    frozen = hub.freeze(spec)
    runs = [hub.run(frozen["locks"][arm]) for arm in ("baseline", "treatment")]
    # Review recomputes the comparison before accepting a packet; the claimed
    # comparison cannot hide a forged scan anywhere in its execution closure.
    comparison = hub.store.put("comparison", {"inputs": [run["evaluation"] for run in runs], "simulation": True})
    destination = tmp_path / "rejected-packet"
    with pytest.raises(HubError, match="SCAN_EVIDENCE"):
        prepare_review(hub, comparison, destination)
    assert not destination.exists()
    assert hub.store.get(reference)["payload"]["scan_evidence"]["coverage"]["record_ids"]


@pytest.mark.parametrize("fault", ["missing_sidecar", "missing_kind", "disguised_kind", "forged_coverage"])
def test_unrun_lock_report_rejects_invalid_scan_before_rendering_annotations(tmp_path, fault):
    from prelude_hub.reporting import generate_report

    info = initialize(tmp_path / "author")
    hub = Hub(info["workspace"])
    spec = load_config(info["experiment"])
    selection = hub.store.get(spec["baseline"]["data_build"])["payload"]
    reference = next(ref for ref in selection["inputs"]
                     if "scan_evidence" in hub.store.get(ref)["payload"])
    annotation = hub.store.get(reference)["payload"]
    if fault == "missing_sidecar":
        annotation["sidecar"] = None
    elif fault == "missing_kind":
        # Keep nonempty rows: ordinary observation rendering also reads kind.
        del annotation["sidecar"]["kind"]
    else:
        annotation["scan_evidence"]["coverage"]["record_ids"] = []
        if fault == "disguised_kind":
            annotation["sidecar"]["kind"] = "dedup"
    forged = hub.store.put("annotation", annotation)
    selection["inputs"] = [forged if ref == reference else ref for ref in selection["inputs"]]
    spec["baseline"]["data_build"] = hub.store.put("selection", selection)
    lock = hub.freeze(spec)["locks"]["baseline"]
    assert hub.store.list("evaluation") == []
    destination = tmp_path / "rejected-report"
    with pytest.raises(HubError, match="SCAN_EVIDENCE"):
        generate_report(hub, lock, destination)
    assert not destination.exists()
    assert hub.store.get(reference)["payload"]["scan_evidence"]["coverage"]["record_ids"]
