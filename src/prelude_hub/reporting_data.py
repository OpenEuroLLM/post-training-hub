"""Text-free typed data dimensions, token spans and per-source exposure tables."""
from __future__ import annotations

from collections import Counter
import re

from .errors import HubError
from .identity import digest
from .source_evidence import DIMENSIONS, canonical_sources, record_sources


COLUMNS = {
    "source_dimensions": ("data_build", "source_id", "record_id", "dimension", "value", "basis", "field_digest", "passed_cleaning", "selected"),
    "preparation_spans": ("data_build", "source_id", "source_record_id", "variant_id", "message_index", "channel", "token_start", "token_end", "input_tokens", "supervised_tokens", "tokenizer_digest"),
    "mixture_capacity": ("data_build", "source_id", "unique_rows", "row_share", "prepared_occurrences", "prepared_share", "input_tokens", "input_token_share", "supervised_tokens", "supervised_token_share", "scope"),
    "source_exposure": ("data_build", "checkpoint_id", "run_id", "source_id", "delivered_occurrences", "delivered_input_tokens", "delivered_supervised_tokens", "committed_occurrences", "committed_unique_rows", "committed_input_tokens", "committed_supervised_tokens", "granularity", "simulation"),
    "generation_counts": ("capture_id", "canonical_id", "producer_digest", "model_digest", "weights_id", "prompt_template_digest", "population_digest", "input_candidates", "generated", "failed", "scanned_unique", "eligible_unique", "delivered_occurrences", "delivered_unique", "denominator", "scope", "simulation"),
    "generation_candidates": ("capture_id", "candidate_id", "record_id", "status", "prompt_digest", "response_digest", "eligible", "delivered_occurrences"),
    "generation_scans": ("capture_id", "scan_digest", "input_candidates", "passed", "rejected", "unknown", "scope"),
    "replacement_edges": ("capture_id", "before_canonical", "after_canonical", "recipe_digest", "edge_index", "operation", "before_rows", "after_rows", "before_input_tokens", "before_supervised_tokens", "after_input_tokens", "after_supervised_tokens", "gross_removed_input_tokens", "gross_removed_supervised_tokens", "gross_added_input_tokens", "gross_added_supervised_tokens", "preparation_digest", "tokenizer_digest", "template_digest", "scope", "simulation"),
}
CHANNELS = {"format", "system", "user", "tool", "assistant_reasoning", "assistant_answer", "assistant_tool_call"}


def _identifier(value: str) -> str:
    return value if re.fullmatch(r"sha256:[0-9a-f]{64}", value) else digest(value)


def _gap(tables: dict, subject: str, requirement: str, measure: str, status: str, reason: str) -> None:
    tables["availability"].append({"subject": subject, "requirement_id": requirement, "measure": measure, "status": status, "reason": reason})


def _spans(example: dict) -> list[dict] | None:
    spans = example.get("token_spans")
    if spans is None:
        return None
    position = 0
    for span in spans:
        end = span.get("token_end")
        if (span.get("channel") not in CHANNELS or span.get("token_start") != position
                or type(end) is not int or end <= position or end > len(example["input_ids"])
                or span.get("input_tokens") != end - position
                or span.get("supervised_tokens") != sum(label != -100 for label in example["labels"][position:end])
                or (span.get("message_index") is not None and (type(span["message_index"]) is not int or span["message_index"] < 0))):
            raise HubError("REPORT_TOKEN_SPANS", "Prepared spans must partition the actual token sequence and agree with its label mask.")
        position = end
    if position != len(example["input_ids"]):
        raise HubError("REPORT_TOKEN_SPANS", "Prepared spans do not cover the complete input sequence.")
    return spans


def append_data_evidence(hub, data_build_id: str, tables: dict) -> None:
    build = hub.store.get(data_build_id)["payload"]
    canonical = hub.store.get(build["population"])["payload"]
    sources = canonical_sources(hub, canonical)
    ownership = record_sources(hub, canonical)
    cleaned = {record["record_id"]: record for record in canonical["records"]}
    original = {**cleaned, **{item["record_id"]: item["record"] for item in canonical["rejected"]}}
    selected = {record["record_id"] for record in build["records"]}
    missing_dimensions = set()
    for record_id, record in sorted(original.items()):
        dimensions = record.get("dimensions", {})
        missing_dimensions.update(DIMENSIONS - set(dimensions))
        for name in sorted(DIMENSIONS & set(dimensions)):
            entry = dimensions[name]
            if (dimensions.get("schema_version") != 1 or not isinstance(entry, dict)
                    or not isinstance(entry.get("value"), str) or entry.get("basis") not in {"source_metadata", "declared_constant"}):
                raise HubError("REPORT_DIMENSIONS", "Canonical dimensions need explicit typed values and source evidence.", record_id)
            value = entry["value"]
            public = name.endswith("language") and re.fullmatch(r"[a-z]{2,3}(?:-[A-Z][a-z]{3})?(?:-[A-Z]{2})?", value)
            tables["source_dimensions"].append({"data_build": data_build_id, "source_id": ownership[record_id],
                "record_id": _identifier(record_id), "dimension": name, "value": value if public else digest(value),
                "basis": entry["basis"], "field_digest": digest(entry["field"]) if entry.get("field") is not None else None,
                "passed_cleaning": record_id in cleaned, "selected": record_id in selected})
    if missing_dimensions:
        _gap(tables, data_build_id, "R01,R06", "typed_source_dimensions", "missing_capture_contract",
             "Some retained rows lack explicit dimensions: " + ", ".join(sorted(missing_dimensions)) + ". Arbitrary metadata is not inferred.")
    prepared = build["preparation"]
    counts = {source: Counter() for source in sources}
    for record_id in selected:
        counts[ownership[record_id]]["unique_rows"] += 1
    missing_spans = False
    for example in prepared["examples"]:
        record_id = example.get("source_record_id", example["record_id"])
        source = ownership[record_id]
        counts[source].update(prepared_occurrences=1, input_tokens=len(example["input_ids"]),
                              supervised_tokens=sum(label != -100 for label in example["labels"]))
        spans = _spans(example)
        if spans is None:
            missing_spans = True
            continue
        for span in spans:
            tables["preparation_spans"].append({"data_build": data_build_id, "source_id": source,
                "source_record_id": _identifier(record_id), "variant_id": _identifier(example.get("variant_id", example["record_id"])),
                **{key: span[key] for key in ("message_index", "channel", "token_start", "token_end", "input_tokens", "supervised_tokens")},
                "tokenizer_digest": prepared["receipt"]["tokenizer_digest"]})
    if missing_spans:
        _gap(tables, data_build_id, "R06", "prepared_channel_token_spans", "missing_capture_contract",
             "This preparation has no exact token-offset spans; whole-example token counts cannot establish reasoning, prompt or answer lengths.")
    totals = sum(counts.values(), Counter())
    for source, values in sorted(counts.items()):
        row = {"data_build": data_build_id, "source_id": source, "scope": "weighted_prepared_schedule"}
        for count, share in (("unique_rows", "row_share"), ("prepared_occurrences", "prepared_share"), ("input_tokens", "input_token_share"), ("supervised_tokens", "supervised_token_share")):
            row[count] = values[count]
            row[share] = values[count] / totals[count] if totals[count] else None
        tables["mixture_capacity"].append(row)


def append_source_exposure(hub, data_build: str, checkpoint_id: str, run_id: str, consumption: dict, tables: dict, *, simulation: bool = True) -> None:
    build = hub.store.get(data_build)["payload"]
    canonical = hub.store.get(build["population"])["payload"]
    ownership = record_sources(hub, canonical)
    examples = {example.get("variant_id", example["record_id"]): example for example in build["preparation"]["examples"]}
    counts = {source: Counter() for source in canonical_sources(hub, canonical)}
    committed = consumption["committed_occurrences"]
    known = committed is not None
    committed_ids = {item["occurrence_id"] for item in committed} if known else set()
    unique = {source: set() for source in counts}
    for occurrence in consumption["delivered_occurrences"]:
        example = examples.get(occurrence["variant_id"])
        if example is None or example.get("source_record_id", example["record_id"]) != occurrence["record_id"]:
            raise HubError("REPORT_SOURCE_EXPOSURE", "Delivered occurrence does not join to the retained prepared variant.", run_id)
        source = ownership[occurrence["record_id"]]
        for stage in ("delivered", "committed"):
            if stage == "committed" and occurrence["occurrence_id"] not in committed_ids:
                continue
            counts[source].update({stage + "_occurrences": 1, stage + "_input_tokens": len(example["input_ids"]),
                                   stage + "_supervised_tokens": sum(label != -100 for label in example["labels"])})
            if stage == "committed":
                unique[source].add(occurrence["record_id"])
    if not known:
        _gap(tables, run_id, "R05", "committed_source_exposure", "measurement_not_observed",
             "Checkpoint-granularity evidence does not identify which source rows committed; delivered rows remain observable.")
    for source, values in sorted(counts.items()):
        tables["source_exposure"].append({"data_build": data_build, "checkpoint_id": checkpoint_id, "run_id": run_id,
            "source_id": source, "granularity": consumption["granularity"], "simulation": simulation or build.get("simulation", True) or canonical.get("simulation", True),
            "committed_unique_rows": len(unique[source]) if known else None,
            **{stage + "_" + key: values[stage + "_" + key] if stage == "delivered" or known else None
               for stage in ("delivered", "committed") for key in ("occurrences", "input_tokens", "supervised_tokens")}})


def append_capture_evidence(hub, artifact_id: str, tables: dict) -> None:
    from .data_capture import verify_data_capture

    payload = verify_data_capture(hub, artifact_id)
    if "canonical" in payload:
        config = payload["authored_config"]
        producer = config["producer"]
        tables["generation_counts"].append({"capture_id": artifact_id, "canonical_id": payload["canonical"],
            "producer_digest": digest(producer["id"]), "model_digest": digest(producer["model"]), "weights_id": producer["weights"],
            "prompt_template_digest": digest(producer["prompt_template"]), "population_digest": payload["population_digest"],
            **payload["counts"], "denominator": payload["denominator"], "scope": payload["scope"], "simulation": payload["simulation"]})
        delivered = Counter(config["delivered"])
        for candidate in config["candidates"]:
            tables["generation_candidates"].append({"capture_id": artifact_id, "candidate_id": _identifier(candidate["id"]),
                "record_id": _identifier(candidate["record_id"]) if candidate["record_id"] is not None else None,
                "status": candidate["status"], "prompt_digest": digest({"messages": candidate["prompt_messages"], "tools": candidate["tools"]}),
                "response_digest": digest(candidate["raw_response"]) if candidate["raw_response"] is not None else None,
                "eligible": candidate["id"] in config["eligible"], "delivered_occurrences": delivered[candidate["id"]]})
        for scan in payload["scan_counts"]:
            tables["generation_scans"].append({"capture_id": artifact_id, "scan_digest": digest(scan["id"]), "scope": payload["scope"],
                **{key: scan[key] for key in ("input_candidates", "passed", "rejected", "unknown")}})
    else:
        receipt = payload["receipts"]["before"]
        for index, edge in enumerate(payload["edges"]):
            tables["replacement_edges"].append({"capture_id": artifact_id, "before_canonical": payload["before"], "after_canonical": payload["after"],
                "recipe_digest": digest(payload["recipe"]), "edge_index": index, "operation": edge["operation"],
                "before_rows": ";".join(_identifier(row) for row in edge["before"]), "after_rows": ";".join(_identifier(row) for row in edge["after"]),
                **{key: value for key, value in edge.items() if key not in {"operation", "before", "after"}},
                "preparation_digest": digest(payload["preparation"]), "tokenizer_digest": receipt["tokenizer_digest"], "template_digest": receipt["template_digest"],
                "scope": payload["scope"], "simulation": payload["simulation"]})
