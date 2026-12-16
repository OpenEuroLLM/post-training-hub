"""Bounded exact-match scan facts, independently reproduced from retained inputs.

This capability records whole normalized conversation-to-prompt equality. It
does not stand in for n-gram, fuzzy or semantic contamination detectors. Benchmark
texts remain in the private annotation; exported tables contain pins and counts.
"""
from __future__ import annotations

from copy import deepcopy
import re

from .data import content_text, input_view, join_annotations
from .errors import HubError
from .identity import canonical_json, digest


MAX_BENCHMARK_ITEMS = 10_000
MAX_BENCHMARK_BYTES = 16 * 1024 * 1024
MATCHER = {
    "id": "normalized-exact-scan@1",
    "normalization": "unicode-casefold-collapse-whitespace@1",
    "source_view": "ordered-message-content-newline@1",
    "target_view": "benchmark-prompt@1",
    "comparison": "whole-normalized-view-equality",
    "threshold": 1.0,
    "tokenizer": None,
}
COLUMNS = {
    "decontamination_scans": ("annotation_id", "canonical_id", "suite_id", "scan_digest", "matcher_digest", "normalization", "source_view", "comparison", "threshold", "benchmark_digest", "provenance_status", "scanned_records", "matched_records", "clear_records", "match_pairs", "simulation"),
    "decontamination_benchmarks": ("annotation_id", "benchmark_digest", "item_digest", "prompt_digest", "source_digest", "source_row_digest", "repository_digest", "revision", "configuration_digest", "split_digest", "source_content_digest", "provenance_status", "simulation"),
    "decontamination_rows": ("annotation_id", "record_id", "input_view_hash", "normalized_view_hash", "status", "matched_items"),
    "decontamination_matches": ("annotation_id", "record_id", "input_view_hash", "benchmark_digest", "item_digest", "prompt_digest", "normalized_match_digest", "comparison"),
}


def _need(condition, message):
    if not condition:
        raise HubError("SCAN_EVIDENCE", message, "scan_evidence",
                       "Reproduce the bounded scan from its retained canonical population and benchmark suite.")


def _normalized(text):
    return " ".join(text.casefold().split())


def _benchmarks(suite_id, protocol):
    if suite_id is None:
        _need(protocol is None, "A protocol requires its immutable suite identity.")
        text = "protected benchmark exact text"
        item = {"id": "fixture-protected-prompt", "text": text, "text_digest": digest(text),
                "source": "fixture-screen-v1", "source_row": "fixture-protected-prompt"}
        source = {"id": "fixture-screen-v1", "repository": "fixture:prelude-hub/decontamination",
                  "revision": digest([item]), "configuration": "default", "split": "fixture",
                  "content_digest": digest([item]), "simulation": True}
        return [{"name": "fixture-screen-v1", "items": [item]}], [source], "synthetic_fixture"
    _need(isinstance(suite_id, str) and re.fullmatch(r"sha256:[0-9a-f]{64}", suite_id),
          "A benchmark suite must have its full immutable artifact identity.")
    from .evaluation import validate_protocol
    validate_protocol(protocol)
    provenance = protocol.get("population_provenance")
    sources = deepcopy(provenance["sources"]) if provenance is not None else []
    origins = {item["item_id"]: item for item in provenance["items"]} if provenance is not None else {}
    items = [{"id": item["id"], "text": item["prompt"], "text_digest": digest(item["prompt"]),
              "source": origins[item["id"]]["source"] if provenance is not None else None,
              "source_row": origins[item["id"]]["row_id"] if provenance is not None else None}
             for item in protocol["items"]]
    return [{"name": suite_id, "items": items}], sources, "retained" if provenance is not None else "unavailable"


def capture_scan(records, canonical_id, sidecar, *, suite_id=None, protocol=None):
    """Produce and validate exact observations; no external model or network call."""
    _need(isinstance(canonical_id, str) and re.fullmatch(r"sha256:[0-9a-f]{64}", canonical_id)
          and isinstance(records, list), "Bind an explicit canonical artifact and bounded record list.")
    _need(isinstance(sidecar, dict) and sidecar.get("kind") == "decontam" and sidecar.get("recipe_id") == "decontam@1",
          "This producer accepts only the versioned exact decontamination sidecar.")
    joined = join_annotations(records, sidecar, build_id=canonical_id)
    benchmarks, sources, provenance_status = _benchmarks(suite_id, protocol)
    items = [item for benchmark in benchmarks for item in benchmark["items"]]
    _need(len(items) <= MAX_BENCHMARK_ITEMS
          and sum(len(item["text"].encode("utf-8")) for item in items) <= MAX_BENCHMARK_BYTES,
          "Benchmark capture exceeds its explicit item or UTF-8 byte bound.")
    expected_coverage = {benchmark["name"]: digest([item["text"] for item in benchmark["items"]])
                         for benchmark in benchmarks}
    _need(sidecar["coverage"]["benchmarks"] == expected_coverage,
          "The sidecar benchmark population differs from the retained suite prompts.")
    index = {}
    for benchmark in benchmarks:
        for item in benchmark["items"]:
            index.setdefault(_normalized(item["text"]), []).append({
                "benchmark": benchmark["name"], "item_id": item["id"],
                "prompt_digest": item["text_digest"],
                "normalized_match_digest": digest(_normalized(item["text"])),
            })
    observations = []
    for record in sorted(records, key=lambda row: row["record_id"]):
        text = "\n".join(content_text(message["content"]) for message in record["messages"])
        normalized = _normalized(text)
        matches = sorted(index.get(normalized, []), key=lambda match: (match["benchmark"], match["item_id"]))
        observed = joined[record["record_id"]]
        names = sorted({match["benchmark"] for match in matches})
        _need(observed["status"] == "ok" and isinstance(observed.get("matches"), list)
              and all(isinstance(name, str) for name in observed["matches"])
              and sorted(observed["matches"]) == names,
              "The sidecar match decisions do not reproduce from the exact retained text views.")
        observations.append({"record_id": record["record_id"], "input_view_hash": input_view(record),
                             "normalized_view_hash": digest(normalized),
                             "status": "matched" if matches else "clear", "matches": matches})
    return {"schema_version": 1, "canonical_id": canonical_id, "suite_id": suite_id,
            "sidecar_digest": digest(sidecar), "matcher": deepcopy(MATCHER),
            "benchmarks": benchmarks, "sources": sources, "provenance_status": provenance_status,
            "coverage": {"record_ids": sorted(joined), "unsupported": [], "benchmark_items": len(items)},
            "rows": observations, "simulation": True,
            "qualification": "Bounded exact whole-view scan; no corpus-wide, n-gram, fuzzy or semantic contamination claim."}


def verify_scan_evidence(hub, annotation_id, payload):
    """Recompute from canonical/suite dependencies, never from capture assertions."""
    retained = hub.store.get(annotation_id)
    _need(retained["kind"] == "annotation" and canonical_json(retained["payload"]) == canonical_json(payload),
          "Annotation payload differs from its immutable identity or kind.")
    capture = payload.get("scan_evidence")
    _need(isinstance(capture, dict), "Scan evidence must be a versioned object.")
    sidecar = payload.get("sidecar")
    _need(isinstance(sidecar, dict) and isinstance(sidecar.get("build_id"), str)
          and re.fullmatch(r"sha256:[0-9a-f]{64}", sidecar["build_id"]),
          "Scan evidence requires a sidecar with its full canonical build identity.")
    canonical_id = sidecar["build_id"]
    suite_id = capture.get("suite_id")
    _need(payload.get("inputs") == [canonical_id, *([suite_id] if suite_id is not None else [])],
          "Canonical and suite pins must be the annotation's complete immutable dependencies.")
    canonical = hub.store.get(canonical_id)
    _need(canonical["kind"] == "canonical", "Scan inputs must reference a canonical population.")
    protocol = None
    if suite_id is not None:
        suite = hub.store.get(suite_id)
        _need(suite["kind"] == "suite", "The benchmark dependency must be a registered suite.")
        protocol = suite["payload"].get("protocol")
    expected = capture_scan(canonical["payload"].get("records"), canonical_id, sidecar,
                            suite_id=suite_id, protocol=protocol)
    _need(canonical_json(capture) == canonical_json(expected),
          "Scan observations, provenance, matcher or coverage do not reproduce from retained inputs.")
    return expected


def _public_id(value):
    return value if isinstance(value, str) and re.fullmatch(r"sha256:[0-9a-f]{64}", value) else digest(value)


def _gap(tables, annotation_id, status, reason):
    tables["availability"].append({"subject": annotation_id, "requirement_id": "R07",
        "measure": "decontamination_provenance", "status": status, "reason": reason})


def append_scan_evidence(hub, annotation_id, payload, tables):
    """Append only generated identifiers and typed scalar facts to public tables."""
    if "scan_evidence" in payload:
        capture = verify_scan_evidence(hub, annotation_id, payload)
    else:
        if payload["sidecar"]["kind"] != "decontam":
            return
        _gap(tables, annotation_id, "missing_capture_contract",
             "This historical annotation has no retained matcher and benchmark-item evidence.")
        return
    status = capture["provenance_status"]
    if status == "unavailable":
        _gap(tables, annotation_id, "measurement_not_observed",
             "The retained suite has no upstream dataset revision/configuration/split provenance.")
    rows = capture["rows"]
    tables["decontamination_scans"].append({"annotation_id": annotation_id, "canonical_id": capture["canonical_id"],
        "suite_id": capture["suite_id"], "scan_digest": digest(capture), "matcher_digest": digest(capture["matcher"]),
        **{key: capture["matcher"][key] for key in ("normalization", "source_view", "comparison", "threshold")},
        "benchmark_digest": digest(capture["benchmarks"]), "provenance_status": status,
        "scanned_records": len(rows), "matched_records": sum(row["status"] == "matched" for row in rows),
        "clear_records": sum(row["status"] == "clear" for row in rows),
        "match_pairs": sum(len(row["matches"]) for row in rows), "simulation": True})
    sources = {source["id"]: source for source in capture["sources"]}
    for benchmark in capture["benchmarks"]:
        for item in benchmark["items"]:
            source = sources.get(item["source"])
            tables["decontamination_benchmarks"].append({"annotation_id": annotation_id,
                "benchmark_digest": _public_id(benchmark["name"]), "item_digest": _public_id(item["id"]),
                "prompt_digest": item["text_digest"], "source_digest": digest(source) if source is not None else None,
                "source_row_digest": digest(item["source_row"]) if source is not None else None,
                "repository_digest": digest(source["repository"]) if source is not None else None,
                "revision": source["revision"] if source is not None else None,
                "configuration_digest": digest(source["configuration"]) if source is not None else None,
                "split_digest": digest(source["split"]) if source is not None else None,
                "source_content_digest": source["content_digest"] if source is not None else None,
                "provenance_status": status, "simulation": True})
    for row in rows:
        tables["decontamination_rows"].append({"annotation_id": annotation_id,
            "record_id": _public_id(row["record_id"]), "input_view_hash": row["input_view_hash"],
            "normalized_view_hash": row["normalized_view_hash"], "status": row["status"], "matched_items": len(row["matches"])})
        for match in row["matches"]:
            tables["decontamination_matches"].append({"annotation_id": annotation_id,
                "record_id": _public_id(row["record_id"]), "input_view_hash": row["input_view_hash"],
                "benchmark_digest": _public_id(match["benchmark"]), "item_digest": _public_id(match["item_id"]),
                "prompt_digest": match["prompt_digest"], "normalized_match_digest": match["normalized_match_digest"],
                "comparison": capture["matcher"]["comparison"]})
