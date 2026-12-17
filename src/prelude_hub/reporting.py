"""Deterministic, text-free table data derived from retained experiment evidence."""
from __future__ import annotations

import csv
import io
from collections import Counter
from copy import deepcopy
from datetime import datetime
import json
import os
from pathlib import Path
import re
import shutil
import tempfile

from .errors import HubError
from .identity import bytes_digest, canonical_json, digest
from .review import _closure, _context, _publication_lock, _tree, verify_review, validate_evaluation_evidence
from .service import Hub, implementation_identity
from .store import _read_regular, _sync, _write
from .verification import verification_operation
from .reporting_metrics import COLUMNS as METRIC_COLUMNS, append_metric_evidence, append_paired_metrics, append_cross_rankings
from .source_evidence import canonical_sources, record_sources
from .reporting_data import COLUMNS as DATA_COLUMNS, append_data_evidence, append_source_exposure, append_capture_evidence
from .evaluation_provenance import COLUMNS as POPULATION_COLUMNS, append_population
from .scan_evidence import COLUMNS as SCAN_COLUMNS, append_scan_evidence
from .context_evidence import COLUMNS as CONTEXT_COLUMNS, append_context


def _csv(columns: tuple[str, ...], rows: list[dict]) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(columns)
    writer.writerows([_csv_cell(row[column]) for column in columns] for row in rows)
    return stream.getvalue().encode("utf-8")


def _csv_cell(value: object) -> object:
    # JSON remains exact; this spreadsheet rendering cannot introduce formulas.
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@", "\t", "\r")):
        return "'" + value
    return value


def _latex_text(value: object) -> str:
    if value is None:
        return "--"
    replacements = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$",
                    "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
                    "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
    return "".join(replacements.get(character, character) for character in str(value))


def _latex(columns: tuple[str, ...], rows: list[dict]) -> bytes:
    lines = [r"% Simulation: CPU plumbing only; values are not model quality evidence.",
             r"% -- means unavailable; consult availability.csv and manifest.json.",
             r"\begin{tabular}{" + "l" * len(columns) + "}",
             " & ".join(_latex_text(column) for column in columns) + r" \\", r"\hline"]
    lines.extend(" & ".join(_latex_text(row[column]) for column in columns) + r" \\" for row in rows)
    lines.append(r"\end{tabular}")
    return ("\n".join(lines) + "\n").encode("utf-8")


COLUMNS = {
    "evaluations": ("evaluation_id", "panel_id", "protocol_id", "lock_id", "checkpoint_id", "arm", "model_home", "base_model", "mode", "suite_role", "scored_channel", "samples_per_item", "retries_per_sample", "serving_replicas", "fewshot", "context_tokens", "max_input_tokens", "max_output_tokens", "code_digest", "dependency_digest", "tokenizer_digest", "template_digest", "adapter_digest"),
    "attempts": ("evaluation_id", "panel_id", "attempt_id", "item_digest", "task", "language", "sample", "retry", "seed", "status", "finish_reason", "score", "verdict", "score_contribution", "input_tokens", "input_untruncated_tokens", "output_tokens", "reasoning_tokens", "observed_reasoning", "observed_tools", "final_present", "input_hash", "output_hash", "view_hash", "trace_digest"),
    "metrics": ("evaluation_id", "panel_id", "task", "language", "metric", "units", "aggregation", "expected", "present", "scored", "failed", "rejected", "truncated", "score_sum", "denominator", "mean", "missing"),
    "training": ("checkpoint_id", "lock_id", "data_build", "optimizer_steps", "scheduled_rows", "selected_rows", "prepared_examples", "input_tokens", "supervised_tokens", "prepared_input_capacity", "prepared_supervised_capacity", "prepared_example_passes", "input_token_passes", "supervised_token_passes", "granularity", "continuation", "parent_count", "simulation"),
    "training_curve": ("checkpoint_id", "run_id", "lock_id", "optimizer_step", "attempt_input_tokens", "attempt_supervised_tokens", "loss", "learning_rate", "optimizer", "loss_definition", "loss_units", "learning_rate_units", "simulation"),
    "lineage": ("checkpoint_id", "parent_id", "run_id", "lock_id", "state", "continuation", "committed_steps", "total_committed_steps"),
    "consumption": ("checkpoint_id", "run_id", "occurrence_id", "record_id", "variant_id", "committed"),
    "sources": ("source_id", "source_label", "namespace_digest", "bounded_rows", "retained_bytes", "scope"),
    "data_records": ("data_build", "canonical_id", "source_id", "record_id", "declared_language", "requested_language", "component", "task", "passed_cleaning", "selected", "cleaning_reasons", "selection_reasons"),
    "data_counts": ("data_build", "source_id", "stage", "language_basis", "language", "component", "task", "rows", "unit", "scope"),
    "observations": ("annotation_id", "canonical_id", "record_id", "kind", "recipe_digest", "input_view_hash", "status", "score", "family_id", "detected_language", "matched_benchmarks", "matches_digest"),
    "preparation": ("data_build", "source_record_id", "variant_id", "input_tokens", "supervised_tokens", "tokenizer_digest", "template_digest", "policy_digest"),
    "availability": ("subject", "requirement_id", "measure", "status", "reason"),
}

V1_COLUMNS = deepcopy(COLUMNS)
COLUMNS.update(METRIC_COLUMNS)
COLUMNS.update(DATA_COLUMNS)
COLUMNS["evaluations"] += ("experiment_label", "subject_label", "evaluation_mode", "subject_complete")
COLUMNS["metrics"] += ("experiment_label", "arm", "model_home", "mode")
COLUMNS["training"] += ("experiment_label", "arm", "model_home")
COLUMNS.update({
    "selections": ("root_id", "kind", "scope", "action", "selected_target", "selected_lock", "selected_checkpoint", "selected_arm"),
    "training_configuration": ("checkpoint_id", "run_id", "lock_id", "layer", "field", "value", "native_style", "configuration_digest"),
    "execution_attempts": ("run_id", "checkpoint_id", "job_id", "phase", "site_id", "backend", "state", "exit_code", "started_at", "finished_at", "elapsed_seconds", "allocation_digest", "requested_cpus", "requested_gpus", "requested_memory_mb", "resource_enforcement"),
    "tool_turns": ("evaluation_id", "attempt_id", "conversation_id", "turn", "call_digest", "constraints_digest", "parse_valid", "schema_valid", "ast_valid", "status", "before_hash", "after_hash", "side_effect", "execution_digest", "wall_seconds", "isolation_digest", "simulation"),
    "allocation_timeline": ("producer_id", "job_id", "site_id", "basis", "status", "submitted_at", "allocated_at", "started_at", "finished_at", "retry_of", "attempt_ordinal", "allocation_digest", "simulation"),
    "allocation_units": ("producer_id", "job_id", "basis", "phase", "unit", "quantity", "hardware_model", "simulation"),
    "merges": ("checkpoint_id", "parent_id", "parent_state", "coefficient", "method", "model_state", "request_digest", "result_digest", "simulation"),
})

V2_COLUMNS = deepcopy(COLUMNS)
COLUMNS.update(POPULATION_COLUMNS)
COLUMNS.update(SCAN_COLUMNS)
COLUMNS.update(CONTEXT_COLUMNS)
COLUMNS["training_curve"] += ("telemetry_version", "loss_numerator", "loss_denominator", "observed_at", "smoothing_method", "observation_clock")

CAPABILITIES = {
    'R01': ('partial', 'source_component_inventory', 'Pinned source versions, typed row-to-component/task declarations and separately attested license/review evidence are retained; missing historical declarations remain explicit.'),
    "R02": ("partial", "generation_judging_mix", "Optional bounded generation capture retains pinned producer, every candidate, scan partition, eligible and delivered occurrence counts. Full upstream populations and unmeasured near-dedup remain unavailable."),
    "R03": ("available", "cleaning_selection_accounting", "Bounded sample records reconcile cleaning and selection; rejection reasons may overlap."),
    "R04": ("available", "row_variant_occurrence_units", "Source rows, selected rows, prepared variants and delivered/committed occurrences remain distinct."),
    'R05': ('available', 'mixture_exposure', 'Versioned multi-source mix members/weights, per-source weighted prepared capacity and actual delivered/committed exposure remain distinct; original full-corpus epochs are not inferred.'),
    'R06': ('partial', 'reasoning_language_lengths', 'Actual CPU-tokenizer span offsets and loss-mask counts retain per-channel reasoning/answer lengths. Declared prompt/trace/answer languages remain separate from measured language detection.'),
    "R07": ("partial", "decontamination", "Optional scan facts rederive exact normalized matches and benchmark source pins; historical gaps and unperformed fuzzy/semantic scans stay explicit."),
    "R08": ("partial", "replacement_transformations", "Optional transformation capture retains source row edges, actual before/after preparation and gross token additions/removals; absent historical captures remain unknown."),
    'R09': ('available', 'stage_dag', 'Stage DAGs retain native/fork/resume state and worker-produced weighted merge coefficients, ordered parent states and simulated merged-model identity; no real tensor numerics are claimed.'),
    'R10': ('available', 'effective_training_configuration', 'Submitted/resolved/effective/native parameter receipts retain explicit learning rate, batching, sequence and packing requests. Translation is CPU qualified; actual distributed/GPU behavior needs its real adapter.'),
    "R11": ("partial", "loss_learning_rate_curves", "Versioned raw step curves bind loss numerator/denominator, committed supervised labels, clock and smoothing. CPU values are synthetic; old missing fields and actual model losses stay unavailable."),
    'R12': ('partial', 'compute_accounting', 'Typed requested/allocated/consumed units and scheduler timestamps separate actual local wall-time observations from synthetic scheduler fixtures; measured GPU allocation/utilization/cost remains unavailable.'),
    "R13": ("available", "per_item_evaluation", "Every retained fixture attempt preserves item/task/language/sample/retry/status, scalar score and private trace hashes."),
    "R14": ("partial", "protocol_panels", "Protocol v2 retains bounded source pins, item hashes and ordered few-shot rows; older protocols disclose missing capture and upstream producer authentication remains separate."),
    'R15': ("available", 'metric_reducers', 'Versioned micro and language-macro reducers retain class, corpus, pairwise, harness and likelihood denominators.'),
    'R16': ("available", 'uncertainty', 'Seeded item-cluster percentile intervals and paired deltas are available where at least two items have defined primary metrics; independent-run variation is separate.'),
    'R17': ("available", 'pairwise_judges', 'Opponent identities, answer order, ties/invalid outcomes, bias slices and connected-panel regularized Bradley–Terry fits retain explicit recipes.'),
    'R18': ("available", 'safety_confusion_matrices', 'Typed expected/observed classes retain confusion matrices, macro-F1 and class denominators; actual safety labels require an appropriate producing suite.'),
    "R19": ("partial", "tool_multi_turn_correctness", "Optional reference-tools-v1 captures actual isolated CPU invocations, per-turn validity and active constraints, timeouts, resource failures and side effects; real model tool-use quality is unmeasured."),
    'R20': ("available", 'translation_code_estimators', 'Corpus clipped n-gram/length statistics, explicit BLEU variant and retry-aware independent-sample pass@k are implemented.'),
    "R21": ("partial", "context_diagnostics", "Optional reference CPU token capture retains actual counts, explicit nominal units, generator/needle controls and BOS/EOS facts. Declared reference limits do not qualify upstream model capability."),
    "R22": ("partial", "mode_retention_effects", "Controlled comparisons remain separate and observed reasoning is explicit; cross-mode causal claims require a matched design."),
    "R23": ("available", "table_regeneration", "Exact evidence/exporter pins and granular deterministic JSON/CSV/LaTeX outputs support offline table regeneration."),
    'R24': ("available", 'likelihood_calibration', 'Complete candidate likelihood vectors retain sum/mean normalization, stable score normalization, explicit tie/prior policy, NLL, Brier and declared-bin calibration; missing vectors block cohort losses.'),
}


def _label(value: str | None) -> str | None:
    if value is None:
        return None
    public = {"nlp", "fluency", "translation", "drift", "fixture_match", "fraction", "accuracy", "exact_match", "nats", "unitless", "unknown", "ok", "failed", "error", "rejected", "judge-a", "judge-b", "dedup", "decontam", "lid",
              "reference-no-op@1", "synthetic-reference-curve@1", "synthetic-reference-curve@2", "safety", "code", "match", "mismatch", "answer", "refusal", "simulation_fixture", "fixture", "declared_language_excluded", "unused_model_token", "synthetic_marker",
              "malformed_reasoning", "reasoning_length", "reasoning_forbidden_pattern", "answer_forbidden_pattern", "reasoning_repetition",
              "judge_below_threshold", "duplicate", "benchmark_overlap", "outside_detected_language_cohort"}
    return value if value in public or re.fullmatch(r"[a-z]{2,3}(?:-[A-Z][a-z]{3})?(?:-[A-Z]{2})?", value) else digest(value)


def _join_codes(values: list[str]) -> str:
    return ";".join(sorted(_label(value) for value in values))


def _identifier(value: str) -> str:
    return value if re.fullmatch(r"sha256:[0-9a-f]{64}", value) else digest(value)


def _human_label(value: str) -> str:
    return value if isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:/ -]{0,100}", value) else digest(value)


def _gap(tables: dict, subject: str, measure: str, reason: str) -> None:
    tables["availability"].append({"subject": subject, "requirement_id": None, "measure": measure, "status": "unavailable", "reason": reason})


def _source_label(source_id: str, payload: dict) -> str | None:
    namespace, provenance = payload["namespace"], payload["provenance"]
    candidates = set()
    for value in (namespace, provenance, provenance.get("upstream_sample", {})):
        if (isinstance(value, dict) and isinstance(value.get("repo"), str)
                and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*", value["repo"])
                and isinstance(value.get("revision"), str) and re.fullmatch(r"[0-9a-f]{40}", value["revision"])):
            candidates.add(value["repo"])
    match = re.fullmatch(r"([A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*)@(?:[0-9a-f]{40}|sha256:[0-9a-f]{64})/[^/\s]+/[^/\s]+", namespace.get("declared", ""))
    if match:
        candidates.add(match[1])
    if len(candidates) > 1:
        return None
    return next(iter(candidates), "local-source-" + source_id[7:19])


def _evaluation_rows(evaluation_id: str, payload: dict, lock: dict, tables: dict) -> None:
    bundle = payload["bundle"]
    protocol = bundle["effective"]["protocol"]
    panel = digest({key: value for key, value in protocol.items() if key != "serving_replicas"})
    tables["evaluations"].append({
        "evaluation_id": evaluation_id, "panel_id": panel, "protocol_id": digest(protocol),
        "lock_id": bundle["lock_id"], "checkpoint_id": payload["checkpoint"], "arm": lock["arm"],
        "model_home": lock["model_home"], "base_model": lock["base_model"],
        **{key: protocol[key] for key in ("mode", "suite_role", "scored_channel", "samples_per_item", "retries_per_sample", "serving_replicas", "fewshot", "context_tokens", "max_input_tokens", "max_output_tokens")},
        "code_digest": lock["code_digest"], "dependency_digest": lock["dependency_digest"],
        "tokenizer_digest": digest(protocol["tokenizer"]), "template_digest": digest(protocol["template"]),
        "adapter_digest": digest(lock["adapters"]),
        "experiment_label": _human_label(lock["experiment_id"]),
        "subject_label": _human_label(lock["model_home"]) + "/" + lock["arm"],
        "evaluation_mode": payload.get("mode", "controlled_training"),
        "subject_complete": payload.get("subject_complete") if payload.get("mode") == "observational" else payload.get("planned_steps") is not None and payload.get("planned_steps") == payload.get("committed_steps"),
    })
    for attempt in bundle["attempts"]:
        tables["attempts"].append({
            "evaluation_id": evaluation_id, "panel_id": panel, "attempt_id": attempt["attempt_id"],
            "item_digest": digest(attempt["item_id"]), "task": _label(attempt["task"]), "language": _label(attempt["language"]),
            **{key: attempt[key] for key in ("sample", "retry", "seed", "status", "finish_reason", "score", "input_hash", "output_hash", "view_hash")},
            "verdict": attempt["verdict"]["value"] if attempt["verdict"] is not None else None,
            "score_contribution": attempt["score"] if attempt["score"] is not None else 0.0,
            **{key + "_tokens": attempt["token_counts"][key] for key in ("input", "input_untruncated", "output", "reasoning")},
            "observed_reasoning": bool(attempt["channels"]["reasoning"]), "observed_tools": bool(attempt["channels"]["tools"]),
            "final_present": bool(attempt["channels"]["final"]), "trace_digest": digest(attempt),
        })
    for task, metric in sorted(protocol["metrics"].items()):
        items = [item for item in protocol["items"] if item["task"] == task]
        groups = [None, *sorted({item["language"] for item in items})]
        for language in groups:
            expected = sum(language is None or item["language"] == language for item in items) * protocol["samples_per_item"] * (protocol["retries_per_sample"] + 1)
            attempts = [attempt for attempt in bundle["attempts"] if attempt["task"] == task and (language is None or attempt["language"] == language)]
            score_sum = sum(attempt["score"] if attempt["score"] is not None else 0.0 for attempt in attempts)
            tables["metrics"].append({"evaluation_id": evaluation_id, "panel_id": panel, "task": _label(task), "language": _label(language),
                "metric": _label(metric["name"]), "units": _label(metric["units"]), "aggregation": "micro_all_attempts",
                "expected": expected, "present": len(attempts), "scored": sum(attempt["score"] is not None for attempt in attempts),
                "failed": sum(attempt["status"] == "failed" for attempt in attempts), "rejected": sum(attempt["status"] == "rejected" for attempt in attempts),
                "truncated": sum(attempt["finish_reason"] == "length" for attempt in attempts), "score_sum": score_sum,
                "denominator": expected, "mean": score_sum / expected if expected else None, "missing": expected - len(attempts),
                "experiment_label": _human_label(lock["experiment_id"]), "arm": lock["arm"], "model_home": lock["model_home"], "mode": protocol["mode"]})
            if not expected:
                _gap(tables, evaluation_id, "metric:" + _label(task), "The declared task has no retained evaluation items; its mean is unavailable.")
    append_metric_evidence(evaluation_id, bundle, tables, label=_label, identifier=_identifier)
    append_population(evaluation_id, bundle, tables)
    append_context(evaluation_id, bundle, tables)
    _tool_rows(evaluation_id, bundle, tables)
    for measure, reason in {
        "model_token_lengths": ("Typed context evidence measures actual reference CPU BPE tokens; the upstream model tokenizer remains unqualified."
                                if "context_evidence" in bundle else "Evaluation counts are CPU fixture whitespace counts, not tokens from a model tokenizer."),
        "latency_throughput_energy": "No measured GPU timing, throughput, memory or energy telemetry is retained.",
        "confidence_intervals": "No qualified uncertainty estimator or independent-run design is retained.",
        "pairwise_judge_bias": "No typed opponent, answer-order, tie or judge-bias evidence is retained.",
        "pass_at_k": "A scalar metric and all-attempt denominator do not establish pass@k; no pass@k estimator is declared.",
        "corpus_and_ranking_estimators": "Scalar means cannot establish corpus BLEU, confusion-matrix F1, Elo or calibrated pairwise ranking; their sufficient statistics and estimators are unavailable.",
        "detected_trace_language": "Requested item language is retained; generated-language detection was not performed.",
    }.items():
        if "metric_evidence" not in bundle or measure in {"model_token_lengths", "latency_throughput_energy", "detected_trace_language"}:
            _gap(tables, evaluation_id, measure, reason)


def _tool_rows(evaluation_id, bundle, tables):
    if "tool_evidence" not in bundle:
        _gap(tables, evaluation_id, "tool_execution", "No optional tool profile was captured; tool text alone cannot establish successful invocation or side effects.")
        return
    from .tool_evidence import validate_capture
    capture = validate_capture(bundle["tool_evidence"], bundle)
    for record in capture["records"]:
        for row in record["turns"]:
            execution = row["execution"]
            tables["tool_turns"].append({"evaluation_id": evaluation_id, "attempt_id": record["attempt_id"],
                "conversation_id": record["conversation_id"], "turn": row["turn"], "call_digest": row["call_digest"],
                "constraints_digest": digest(row["active_constraints"]),
                **{key: row[key] for key in ("parse_valid", "schema_valid", "ast_valid", "status", "before_hash", "after_hash", "side_effect")},
                "execution_digest": digest(execution) if execution is not None else None,
                "wall_seconds": execution["wall_seconds"] if execution is not None else None,
                "isolation_digest": digest(row["isolation"]) if row["isolation"] is not None else None, "simulation": True})


def _data_rows(hub: Hub, data_build: str, tables: dict, sources: set[str]) -> None:
    build = hub.store.get(data_build)["payload"]
    canonical_id = build["population"]
    canonical = hub.store.get(canonical_id)["payload"]
    source_mapping = record_sources(hub, canonical)
    for source_id in canonical_sources(hub, canonical):
        if source_id not in sources:
            source = hub.store.get(source_id)
            tables["sources"].append({"source_id": source_id, "source_label": _source_label(source_id, source["payload"]), "namespace_digest": digest(source["payload"]["namespace"]),
                                     "bounded_rows": source["payload"]["selected_rows"],
                                     "retained_bytes": sum(item["size"] for item in source["files"].values()), "scope": "bounded_sample"})
            sources.add(source_id)
    cleaned = {record["record_id"]: record for record in canonical["records"]}
    rejected = {item["record_id"]: item for item in canonical["rejected"]}
    selected = {record["record_id"] for record in build["records"]}
    selection_reasons = {item["record_id"]: item["reasons"] for item in build["selection"].get("rejected", [])}
    original = {**cleaned, **{key: item["record"] for key, item in rejected.items()}}
    mixed = canonical.get("operation") == "mix"
    expected_counts = ((len(original), len(cleaned), build["selection"]["selected"]) if mixed else
                       (canonical["cleaning"]["input_count"], canonical["cleaning"]["selected_count"], build["selection"]["selected_count"]))
    if (len(original), len(cleaned), len(selected)) != expected_counts or not selected <= cleaned.keys():
        raise HubError("REPORT_DATA_ACCOUNTING", "Retained rows do not reproduce cleaning and selection counts.", data_build)
    grouped = Counter()
    for record_id, record in sorted(original.items()):
        source_id = source_mapping[record_id]
        language = _label(record["declared_language"])
        tables["data_records"].append({"data_build": data_build, "canonical_id": canonical_id, "source_id": source_id,
            "record_id": _identifier(record_id), "declared_language": language, "requested_language": _label(record["requested_language"]),
            "component": None, "task": None, "passed_cleaning": record_id in cleaned, "selected": record_id in selected,
            "cleaning_reasons": _join_codes(rejected.get(record_id, {}).get("reasons", [])),
            "selection_reasons": _join_codes(selection_reasons.get(record_id, []))})
        stages = (("mixed_selected_members", True), ("selected", record_id in selected)) if mixed else (
            ("canonical_before_cleaning", True), ("cleaned", record_id in cleaned), ("selected", record_id in selected))
        for stage, member in stages:
            if member:
                grouped[(source_id, stage, language)] += 1
    for (source_id, stage, language), count in sorted(grouped.items(), key=lambda item: (item[0][0], item[0][1], item[0][2] or "")):
        tables["data_counts"].append({"data_build": data_build, "source_id": source_id, "stage": stage,
            "language_basis": "declared", "language": language, "component": None, "task": None,
            "rows": count, "unit": "source_rows", "scope": "bounded_sample"})
    prepared = build["preparation"]
    receipt = prepared["receipt"]
    for example in prepared["examples"]:
        tables["preparation"].append({"data_build": data_build, "source_record_id": _identifier(example.get("source_record_id", example["record_id"])),
            "variant_id": _identifier(example.get("variant_id", example["record_id"])), "input_tokens": len(example["input_ids"]),
            "supervised_tokens": sum(label != -100 for label in example["labels"]),
            "tokenizer_digest": receipt["tokenizer_digest"], "template_digest": receipt["template_digest"], "policy_digest": digest(receipt["policy"])})
    append_data_evidence(hub, data_build, tables)
    for measure, reason in {
        "component_task_dimensions": "Some retained rows have no explicit typed source-component or training-task declaration; arbitrary metadata is not inferred.",
        "preselection_token_capacity": "Raw and rejected source rows have no retained prepared-token counts; selected preparation counts cannot stand in for them.",
        "original_corpus_totals": "Only the retained bounded sample was processed; sample counts are not original corpus sizes.",
        "detected_source_language": "Declared/requested language does not establish detected content language.",
    }.items():
        if measure != "component_task_dimensions" or not all({"component", "task"} <= set(record.get("dimensions", {})) for record in original.values()):
            _gap(tables, data_build, measure, reason)


def _training_rows(hub: Hub, checkpoint_id: str, tables: dict, run_ids: list[str]) -> None:
    checkpoint = hub.store.get(checkpoint_id)["payload"]
    if "checkpoint" not in checkpoint:
        if "merge_receipt" in checkpoint:
            from .merging import validate_merge
            validate_merge(hub, checkpoint)
            receipt = checkpoint["merge_receipt"]
            for parent, state, coefficient in zip(receipt["parents"], receipt["parent_states"], receipt["coefficients"]):
                tables["merges"].append({"checkpoint_id": checkpoint_id, "parent_id": parent, "parent_state": state,
                    "coefficient": coefficient, "method": receipt["method"], "model_state": receipt["state_id"],
                    "request_digest": receipt["request_digest"], "result_digest": receipt["result_digest"], "simulation": True})
            _execution_row(checkpoint_id, checkpoint_id, checkpoint["merge_execution"], tables, phase="merge")
        else:
            _gap(tables, checkpoint_id, "merge_parameters", "This retained legacy merge records ancestry only; no weighted model-state output exists.")
        return
    runtime = checkpoint["checkpoint"]
    lock_id = runtime["lock_id"]
    lock = hub.store.get(lock_id)["payload"]
    build = hub.store.get(lock["data_build"])["payload"]
    examples = build["preparation"]["examples"]
    capacity_input = sum(len(item["input_ids"]) for item in examples)
    capacity_supervised = sum(sum(label != -100 for label in item["labels"]) for item in examples)
    total = checkpoint["total_consumption"]
    tables["training"].append({"checkpoint_id": checkpoint_id, "lock_id": lock_id, "data_build": lock["data_build"],
        "optimizer_steps": total["committed_steps"], "scheduled_rows": total["committed_steps"],
        "selected_rows": len(build["records"]), "prepared_examples": len(examples), "input_tokens": total["input_tokens"], "supervised_tokens": total["supervised_tokens"],
        "prepared_input_capacity": capacity_input, "prepared_supervised_capacity": capacity_supervised,
        "prepared_example_passes": total["committed_steps"] / len(examples), "input_token_passes": total["input_tokens"] / capacity_input,
        "supervised_token_passes": total["supervised_tokens"] / capacity_supervised, "granularity": checkpoint["consumption"]["granularity"],
        "continuation": checkpoint["start"]["continuation"], "parent_count": len(checkpoint["parents"]), "simulation": True,
        "experiment_label": _human_label(lock["experiment_id"]), "arm": lock["arm"], "model_home": lock["model_home"]})
    matching = [run for run in run_ids if hub.store.get(run)["payload"]["checkpoint"] == checkpoint_id]
    for run_id in matching:
        run = hub.store.get(run_id)["payload"]
        for parent in checkpoint["parents"] or [None]:
            tables["lineage"].append({"checkpoint_id": checkpoint_id, "parent_id": parent, "run_id": run_id, "lock_id": lock_id,
                "state": run["state"], "continuation": checkpoint["start"]["continuation"], "committed_steps": checkpoint["consumption"]["committed_steps"],
                "total_committed_steps": total["committed_steps"]})
        consumption = run["training"]["consumption"]
        append_source_exposure(hub, lock["data_build"], checkpoint_id, run_id, consumption, tables, simulation=run["training"]["simulation"])
        _execution_row(run_id, checkpoint_id, run["training"]["execution"], tables)
        configuration = run["training"].get("configuration_receipt")
        if configuration is not None:
            if configuration["schema_version"] == 1:
                _gap(tables, run_id, "native_configuration_readback", "This historical configuration receipt validates translation only; it has no retained native file read-back.")
            for layer in ("submitted", "resolved", "effective", "native"):
                for field, value in _flat_values(configuration[layer]):
                    tables["training_configuration"].append({"checkpoint_id": checkpoint_id, "run_id": run_id, "lock_id": lock_id,
                        "layer": layer, "field": field, "value": value, "native_style": configuration["native_style"], "configuration_digest": digest(configuration)})
        telemetry = run["training"].get("telemetry")
        if telemetry is None:
            _gap(tables, run_id, "loss_learning_rate_telemetry", "This historical receipt has no per-step loss or effective learning-rate observations.")
        else:
            for point in telemetry["series"]:
                tables["training_curve"].append({"checkpoint_id": checkpoint_id, "run_id": run_id, "lock_id": lock_id,
                    **point, "optimizer": _label(telemetry["optimizer"]), "loss_definition": _label(telemetry["loss_definition"]),
                    "loss_units": _label(telemetry["units"]["loss"]), "learning_rate_units": _label(telemetry["units"]["learning_rate"]),
                    "telemetry_version": telemetry["schema_version"],
                    "loss_numerator": point.get("loss_numerator"), "loss_denominator": point.get("loss_denominator"),
                    "observed_at": point.get("observed_at"), "smoothing_method": telemetry.get("smoothing", {}).get("method"),
                    "observation_clock": telemetry.get("observation_clock"),
                    "simulation": telemetry["simulation"]})
        if consumption["committed_occurrences"] is None:
            _gap(tables, run_id, "committed_rows", "Checkpoint-granularity accounting cannot establish row-level commitment.")
        else:
            committed = {item["occurrence_id"] for item in consumption["committed_occurrences"]}
            for occurrence in consumption["delivered_occurrences"]:
                tables["consumption"].append({"checkpoint_id": checkpoint_id, "run_id": run_id,
                    **{key: _identifier(occurrence[key]) for key in ("occurrence_id", "record_id", "variant_id")},
                    "committed": occurrence["occurrence_id"] in committed})
    for measure, reason in {
        "measured_training_loss": "CPU telemetry is a synthetic reference curve without a model forward pass; actual model loss remains unavailable.",
        "optimizer_hyperparameters": "The CPU fixture recipe declares steps and sampler controls, not a qualified real optimizer configuration.",
        "original_pool_epochs": "Prepared-example and token passes use selected sample capacity; original cleaned-corpus epochs are unavailable.",
    }.items():
        if measure != "optimizer_hyperparameters" or "training_config" not in lock:
            _gap(tables, checkpoint_id, measure, reason)


def _flat_values(value, prefix=""):
    for key, item in sorted(value.items()):
        name = prefix + key
        if isinstance(item, dict):
            yield from _flat_values(item, name + ".")
        else:
            yield name, item


def _execution_row(run_id, checkpoint_id, execution, tables, *, phase="training"):
    job_id = _identifier(execution["job_id"])
    elapsed = (datetime.fromisoformat(execution["finished_at"]) - datetime.fromisoformat(execution["started_at"])).total_seconds()
    row = {"run_id": run_id, "checkpoint_id": checkpoint_id, "job_id": job_id, "phase": phase,
        **{key: execution[key] for key in ("site_id", "backend", "state", "exit_code", "started_at", "finished_at", "resource_enforcement")},
        "elapsed_seconds": elapsed, "allocation_digest": digest(execution["allocation"]) if "allocation" in execution else None, "requested_cpus": execution["resources"]["cpus"], "requested_gpus": execution["resources"]["gpus"],
        "requested_memory_mb": execution["resources"]["memory_mb"]}
    previous = next((entry for entry in tables["execution_attempts"] if entry["job_id"] == job_id and entry["site_id"] == row["site_id"]), None)
    if previous is not None:
        if any(previous[key] != value for key, value in row.items() if key != "run_id"):
            raise HubError("REPORT_EXECUTION_CONFLICT", "One job identity has conflicting execution claims.", job_id)
        return
    tables["execution_attempts"].append(row)
    allocation = execution.get("allocation")
    if allocation is None:
        _gap(tables, run_id, "scheduler_allocation", "This retained receipt lacks allocation observations; requested resources do not establish reservation or cost.")
        return
    from .execution_evidence import validate_allocation
    checked = validate_allocation(allocation, execution)
    tables["allocation_timeline"].append({"producer_id": run_id, "job_id": job_id, "site_id": execution["site_id"],
        "basis": allocation["basis"], "status": allocation["status"],
        **{key + "_at": value for key, value in allocation["timestamps"].items()},
        "retry_of": _identifier(allocation["retry_of"]) if allocation["retry_of"] is not None else None,
        "attempt_ordinal": allocation["attempt_ordinal"], "allocation_digest": checked["allocation_digest"], "simulation": allocation["simulation"]})
    for allocation_phase in ("requested", "allocated", "consumed"):
        if allocation[allocation_phase] is None:
            _gap(tables, run_id, "allocated_resource_units", "The local process reserved no known hardware allocation; scheduler reservation remains unknown.")
        else:
            for unit in allocation[allocation_phase]:
                tables["allocation_units"].append({"producer_id": run_id, "job_id": job_id, "basis": allocation["basis"], "phase": allocation_phase,
                    "unit": unit["unit"], "quantity": unit["quantity"], "hardware_model": _human_label(unit["hardware_model"]) if unit["hardware_model"] is not None else None,
                    "simulation": allocation["simulation"]})


def _observation_rows(annotation_id: str, payload: dict, tables: dict) -> None:
    sidecar = payload["sidecar"]
    for row in sidecar["rows"]:
        tables["observations"].append({"annotation_id": annotation_id, "canonical_id": sidecar["build_id"],
            "record_id": _identifier(row["record_id"]), "kind": _label(sidecar["kind"]), "recipe_digest": digest(sidecar["recipe_id"]),
            "input_view_hash": row["input_view_hash"], "status": _label(row["status"]), "score": row.get("score"),
            "family_id": _identifier(row["family_id"]) if row.get("family_id") is not None else None,
            "detected_language": _label(row.get("detected_language")), "matched_benchmarks": len(row["matches"]) if "matches" in row else None,
            "matches_digest": digest(row["matches"]) if "matches" in row else None})


def _report_roots(hub, references):
    roots, scopes = [], {}
    for reference in references:
        if reference.startswith("simulation/"):
            from .decisions import decision_root
            artifact = decision_root(hub, reference)
            if artifact is None:
                raise HubError("REPORT_SCOPE", "No retained team decision or local proposal exists in this scope.", reference)
            scopes[artifact] = reference
            from .decisions import read_team_decision
            document = read_team_decision(hub, reference)
            if document is not None:
                roots.extend(entry["id"] for entry in document["history"])
        else:
            artifact = hub.resolve(reference)
        if hub.store.get(artifact)["kind"] not in {"comparison", "evaluation", "checkpoint", "model", "lock", "decision", "data_generation", "data_transformation"}:
            raise HubError("REPORT_INPUT", "Report a comparison, evaluation, checkpoint, model, lock, decision, data capture or simulation scope.", reference)
        roots.append(artifact)
    return sorted(set(roots)), scopes


def _decision_row(hub, artifact, payload):
    previous = hub.store.get(payload["previous"])["payload"] if payload["previous"] else {}
    expected_target = payload["candidate"] if payload["action"] in {"promote", "supersede"} else previous.get("target")
    if (payload["target"] != expected_target or payload["inputs"] != [payload["candidate"], *payload["evidence"], *([payload["previous"]] if payload["previous"] else [])]
            or previous and previous["scope"] != payload["scope"]):
        raise HubError("REPORT_DECISION", "Decision history or selected target is inconsistent.", artifact)
    chosen = payload.get("selected_arm") or {}
    return {"root_id": artifact, "kind": "decision", "scope": payload["scope"], "action": payload["action"],
            "selected_target": payload["target"], "selected_lock": chosen.get("lock"), "selected_checkpoint": chosen.get("checkpoint"), "selected_arm": chosen.get("arm")}


@verification_operation
def build_report(hub: Hub, comparisons: str | list[str], *, packet: Path | list[Path] | None = None, evaluation_snapshot: list[str] | None = None, scope_snapshot: dict[str, str] | None = None) -> dict:
    references = [comparisons] if isinstance(comparisons, str) else comparisons
    if not isinstance(references, list) or not references or any(not isinstance(item, str) for item in references):
        raise HubError("REPORT_INPUT", "Supply retained evidence identities or a simulation scope.")
    root_ids, scopes = _report_roots(hub, references)
    resolved_scopes = {scope: artifact for artifact, scope in scopes.items()}
    if scope_snapshot is not None:
        if (not isinstance(scope_snapshot, dict) or any(not isinstance(scope, str) or not isinstance(artifact, str)
                or artifact not in root_ids or hub.store.get(artifact)["kind"] != "decision"
                or hub.store.get(artifact)["payload"]["scope"] != scope for scope, artifact in scope_snapshot.items())
                or any(scope_snapshot.get(scope) != artifact for scope, artifact in resolved_scopes.items())):
            raise HubError("REPORT_SCOPE_SNAPSHOT", "Scope snapshots must bind chosen immutable decision roots in their own scopes.")
        resolved_scopes = dict(scope_snapshot)
    objects = set(_closure(hub.store, root_ids))
    ids = sorted(artifact for artifact in objects if hub.store.get(artifact)["kind"] == "comparison")
    tables = {name: [] for name in COLUMNS}
    tables["availability"] = [{"subject": "report", "requirement_id": key, "measure": measure, "status": status, "reason": reason}
                              for key, (status, measure, reason) in CAPABILITIES.items()]
    evaluations, run_ids, summaries = set(), set(), []
    for comparison_id in ids:
        verified, roots, ordered, _ = _context(hub, comparison_id)
        objects.update(ordered)
        evaluations.update(verified["inputs"])
        run_ids.update(roots["runs"])
        summaries.append({"comparison_id": comparison_id, "model_home": verified["model_home"],
                          "experiment_digest": digest(verified["experiment_id"]), "experiment_label": _human_label(verified["experiment_id"]),
                          "spec_digest": verified["spec_digest"], "evaluations": verified["inputs"], "purpose": verified["purpose"]})
        append_paired_metrics(hub, comparison_id, verified, tables, label=_label)
    root_kinds = {hub.store.get(artifact)["kind"] for artifact in root_ids}
    evaluations.update(artifact for artifact in root_ids if hub.store.get(artifact)["kind"] == "evaluation")
    if evaluation_snapshot is None and root_kinds & {"checkpoint", "model", "lock", "decision"}:
        subjects = {artifact for artifact in objects if hub.store.get(artifact)["kind"] in {"checkpoint", "model"}}
        locks = {artifact for artifact in objects if hub.store.get(artifact)["kind"] == "lock"}
        for item in hub.store.list("evaluation"):
            payload = item["payload"]
            if payload.get("checkpoint") in subjects or payload.get("subject") in subjects or payload["bundle"]["lock_id"] in locks:
                evaluations.add(item["id"])
    if evaluation_snapshot is not None:
        if (not isinstance(evaluation_snapshot, list) or any(not isinstance(item, str) or hub.store.get(item)["kind"] != "evaluation" for item in evaluation_snapshot)
                or not evaluations <= set(evaluation_snapshot)):
            raise HubError("REPORT_SNAPSHOT", "The explicit evaluation snapshot must include all required comparison and evaluation roots.")
        evaluations = set(evaluation_snapshot)
    if evaluations:
        ordered, runs, _ = validate_evaluation_evidence(hub, sorted(evaluations))
        objects.update(ordered)
        run_ids.update(runs)
    from .review import _validate_run
    checkpoints = {artifact for artifact in objects if hub.store.get(artifact)["kind"] == "checkpoint"}
    for item in hub.store.list("run"):
        if item["payload"].get("checkpoint") in checkpoints:
            _validate_run(hub, item["id"])
            run_ids.add(item["id"])
            objects.update(_closure(hub.store, [item["id"]]))
    native = {artifact for artifact in checkpoints if "checkpoint" in hub.store.get(artifact)["payload"]}
    recorded = {hub.store.get(run)["payload"]["checkpoint"] for run in run_ids}
    if not native <= recorded:
        raise HubError("REPORT_RUN_MISSING", "Every trained stage needs its retained terminal run receipt.")
    packet_bindings = {}
    packets = packet if isinstance(packet, list) else [packet] if packet is not None else []
    for path in packets:
        verified_packet = verify_review(path)["report"]
        if verified_packet["comparison"] not in ids:
            raise HubError("REPORT_PACKET", "A private packet does not contain a requested comparison.")
        packet_bindings[verified_packet["packet_id"]] = {"packet_id": verified_packet["packet_id"], "comparison_id": verified_packet["comparison"]}
    packet_bindings = sorted(packet_bindings.values(), key=lambda item: (item["comparison_id"], item["packet_id"]))
    packet_binding = packet_bindings[0] if len(packet_bindings) == 1 else None
    data_builds = set()
    for evaluation_id in sorted(evaluations):
        payload = hub.store.get(evaluation_id)["payload"]
        if payload.get("mode") == "observational":
            spec = hub.store.get(payload["evaluation_spec"])["payload"]
            model = hub.store.get(spec["model_binding"]["base_model"])["payload"]
            lock = {"arm": "observation", "model_home": model["home"], "base_model": spec["model_binding"]["base_model"],
                    "experiment_id": "observation-" + payload["subject"][7:19], "code_digest": spec["code_digest"],
                    "dependency_digest": spec["dependency_digest"], "adapters": {"evaluation": spec["adapter"]}}
            _evaluation_rows(evaluation_id, {**payload, "checkpoint": payload["subject"]}, lock, tables)
        else:
            lock = hub.store.get(payload["bundle"]["lock_id"])["payload"]
            _evaluation_rows(evaluation_id, payload, lock, tables)
            data_builds.add(lock["data_build"])
    append_cross_rankings(hub, evaluations, tables, label=_label, identifier=_identifier)
    for artifact in objects:
        item = hub.store.get(artifact)
        if item["kind"] == "lock":
            data_builds.add(item["payload"]["data_build"])
    pending = list(data_builds)
    while pending:
        for member in hub.store.get(pending.pop())["payload"].get("mix_members", []):
            if member["selection"] not in data_builds:
                data_builds.add(member["selection"])
                pending.append(member["selection"])
    sources = set()
    for data_build in sorted(data_builds):
        _data_rows(hub, data_build, tables, sources)
    for artifact in sorted(objects):
        item = hub.store.get(artifact)
        if item["kind"] == "checkpoint":
            _training_rows(hub, artifact, tables, sorted(run_ids))
        if item["kind"] == "evaluation" and "execution" in item["payload"]["bundle"]:
            _execution_row(artifact, item["payload"].get("checkpoint"), item["payload"]["bundle"]["execution"], tables, phase="evaluation")
        if item["kind"] in {"data_generation", "data_transformation"}:
            append_capture_evidence(hub, artifact, tables)
            if "execution" in item["payload"]:
                _execution_row(artifact, None, item["payload"]["execution"], tables, phase="data_generation")
        if item["kind"] == "annotation":
            append_scan_evidence(hub, artifact, item["payload"], tables)
            _observation_rows(artifact, item["payload"], tables)
        if item["kind"] == "decision":
            tables["selections"].append(_decision_row(hub, artifact, item["payload"]))
    for root in root_ids:
        kind = hub.store.get(root)["kind"]
        if kind != "decision":
            tables["selections"].append({"root_id": root, "kind": kind, "scope": scopes.get(root), "action": None,
                "selected_target": root, "selected_lock": root if kind == "lock" else None,
                "selected_checkpoint": root if kind == "checkpoint" else None, "selected_arm": None})
    for rows in tables.values():
        rows.sort(key=canonical_json)
    return {"schema_version": 3, "kind": "technical_report_data", "simulation": True,
            "scientific_evidence": False, "claim": "CPU fixture plumbing and bounded-sample accounting; not model quality evidence.",
            "comparisons": summaries, "selections": root_ids, "evaluation_snapshot": sorted(evaluations), "scope_snapshot": resolved_scopes, "evidence_objects": sorted(objects), "private_packet": packet_binding, "packet_bindings": packet_bindings,
            "reporter": implementation_identity(), "tables": tables,
            "rules": {"null": "unavailable, never an invented zero", "score_contribution": "Explicit protocol all-attempt denominator: failed/rejected attempts contribute zero while score remains null.",
                      "pooling": "Never pool different evaluation_id, panel_id or metric. All-task rows and language rows overlap and must not be summed together.",
                      "passes": "Prepared-example and token passes are separate observed ratios, not claimed epochs of the original corpus.",
                      "ancestry": "Training rows contain cumulative checkpoint totals. Never sum them across a resume chain; use unique committed consumption occurrences for ancestry exposure.",
                      "csv": "Formula-leading strings receive an apostrophe; JSON preserves exact values.",
                      "raw_text": "Excluded. Trace hashes and evaluation IDs locate exact attempts in the retained private evidence.",
                      "observational": "Independent checkpoint/model evaluations have no controlled deltas. Only retained verified comparisons create paired metric differences.",
                      "decisions": "Local scope pointers are proposals. Report roots snapshot immutable decisions; reviewed Git decision records establish team acceptance."}}


def _render_v1(report: dict) -> dict[str, bytes]:
    COLUMNS = V1_COLUMNS
    files = {"report.json": canonical_json(report)}
    data_id = digest(report)
    for name, columns in COLUMNS.items():
        rows = [{"report_data_id": data_id, "simulation": True, **row} for row in report["tables"][name]]
        files[name + ".csv"] = _csv(("report_data_id", "simulation", *(column for column in columns if column != "simulation")), rows)
    metrics = ("evaluation_id", "task", "language", "metric", "denominator", "mean")
    training = ("checkpoint_id", "optimizer_steps", "input_tokens", "supervised_tokens", "prepared_example_passes")
    files["metrics.tex"] = ("% report_data_id: " + data_id + "\n").encode() + _latex(metrics, report["tables"]["metrics"])
    files["training.tex"] = ("% report_data_id: " + data_id + "\n").encode() + _latex(training, report["tables"]["training"])
    index = ["# Technical report data", "", "**SIMULATION — CPU plumbing only. These scores are not model quality evidence.**", "",
             "Start with `metrics.csv`, `training.csv` and `availability.csv`. `report.json` contains every exported table and the exact evidence and exporter pins.", "",
             "`attempts.csv` preserves each expected trial, its denominator contribution and trace hashes without prompts or outputs. `data_records.csv`, `data_counts.csv` and `preparation.csv` describe bounded sample cleaning, selection and actual prepared token lengths. `consumption.csv` separates delivered from optimizer-committed occurrences; `lineage.csv` retains checkpoint parents and terminal attempts.", "",
             "Training rows are cumulative within a same-lock resume chain and must not be summed together. Use unique committed occurrences or attempt-local lineage counters to account for ancestry exposure. `training_curve.csv` contains explicitly synthetic CPU curves where retained, never measured model loss. `observations.csv` retains per-row judge scores, exact-dedup families and fixture benchmark-overlap observations, separate from selection policy.", "",
             "Each evaluation belongs to its own exact scientific protocol panel. Replica counts remain configuration, never extra samples. Do not pool unrelated panels, metrics or model checkpoints; all-language and per-language summaries overlap. A null JSON value, empty CSV cell or `--` in LaTeX means unavailable. The availability table names the missing evidence.", "",
             "The `.tex` files are escaped table fragments. No TeX or scripts were executed. No raw text or private filesystem paths are included. Unrecognized free-form labels are hashed; the private review packet retains their originals and traces. Use its pinned comparison/evaluation IDs to inspect or repair them.", "",
             "Reproduce with the pinned reporter implementation: `hub report COMPARISON... --output NEW_DIRECTORY`. Supply the same optional private packet to retain its packet binding. Output paths and clocks do not affect these files.", "", "Structured data identity: `" + data_id + "`", ""]
    files["README.md"] = "\n".join(index).encode()
    return files


def _render(report: dict) -> dict[str, bytes]:
    if report["schema_version"] == 1:
        return _render_v1(report)
    columns_for_version = V2_COLUMNS if report["schema_version"] == 2 else COLUMNS
    files = {"report.json": canonical_json(report)}
    data_id = digest(report)
    for name, columns in columns_for_version.items():
        rows = [{"report_data_id": data_id, "simulation": True, **row} for row in report["tables"][name]]
        files[name + ".csv"] = _csv(("report_data_id", "simulation", *(column for column in columns if column != "simulation")), rows)
    for table, columns in (("metrics", ("model_home", "experiment_label", "arm", "mode", "task", "language", "metric", "denominator", "mean")),
                           ("training", ("model_home", "experiment_label", "arm", "optimizer_steps", "input_tokens", "supervised_tokens"))):
        rows = [{**row, **{key: ("all languages" if key == "language" else "unavailable") for key in columns if row[key] is None}} for row in report["tables"][table]]
        files[table + ".tex"] = ("% report_data_id: " + data_id + "\n").encode() + _latex(columns, rows)
    groups = {}
    for row in report["tables"]["availability"]:
        groups.setdefault(row["measure"], []).append(row)
    gaps = "\n".join("- **" + measure + "** (" + ", ".join(sorted({row["status"] for row in rows}))
        + "; " + str(len({row["subject"] for row in rows})) + " affected subjects): "
        + " ".join(sorted({row["reason"] for row in rows})) for measure, rows in sorted(groups.items()))
    files["README.md"] = ("# Technical report data\n\n**SIMULATION — CPU workflow evidence, not model quality.**\n\n"
        "Start with metrics.csv, training.csv and availability.csv. Human release, experiment and arm labels accompany immutable IDs. "
        "All-language and per-language rows overlap; do not sum them. Empty values mean unavailable, never zero.\n\n"
        "metric_observations.csv and the family-specific tables preserve classification, pairwise, translation, harness and likelihood facts. "
        "metric_aggregates.csv identifies recipes, cohorts, denominators and seeded item-cluster intervals; singleton cohorts have no interval. "
        "Language macros and pooled item means are separate. metric_differences.csv contains only verified controlled comparisons. "
        "Observational evaluations do not establish a treatment effect. Pairwise ratings identify their Bradley–Terry recipe; they are not Elo updates.\n\n"
        "source_dimensions.csv, mixture_capacity.csv, source_exposure.csv and preparation_spans.csv distinguish typed declarations, planned weighted schedules, "
        "committed occurrences and actual token spans. Synthetic loss curves and execution receipts are not measured GPU cost. "
        "Training totals are cumulative within a resume chain; count unique committed occurrences for ancestry exposure. "
        "merges.csv retains coefficients and simulated model-state identity separately from optimizer state.\n\n"
        "selections.csv records immutable root snapshots and decision histories. Local recommendations remain proposals; reviewed Git records establish team acceptance. "
        "No raw prompts, answers or private paths are exported. Reproduce using the pinned reporter and the exact selections in report.json.\n\n"
        "tool_turns.csv retains validity, constraints, invocation outcomes and side-effect hashes for the optional isolated CPU tool profile. "
        "allocation_timeline.csv and allocation_units.csv keep requested, allocated and consumed units separate. Unknown reservation remains unavailable.\n\n"
        + ("decontamination_*.csv, evaluation_sources.csv, evaluation_population.csv, evaluation_fewshot.csv and context_diagnostics.csv retain bounded exact-scan provenance, evaluation source/few-shot pins and reference CPU tokenization/context diagnostics where captured, without exporting raw text or claiming real model capability.\n\n" if report["schema_version"] == 3 else "")
        + "## Availability\n\n" + gaps + "\n\nFull per-artifact gap records remain in availability.csv.\n\n"
        "Structured data identity: `" + data_id + "`\n").encode()
    return files


def _validate_report_shape(report: dict) -> None:
    required = {"schema_version", "kind", "simulation", "scientific_evidence", "claim", "comparisons", "evidence_objects", "private_packet", "reporter", "tables", "rules"}
    version = report.get("schema_version") if isinstance(report, dict) else None
    columns = V1_COLUMNS if version == 1 else V2_COLUMNS if version == 2 else COLUMNS
    if version in (2, 3):
        required.update({"selections", "packet_bindings", "evaluation_snapshot", "scope_snapshot"})
    if (not isinstance(report, dict) or set(report) != required or type(report["schema_version"]) is not int
            or report["schema_version"] not in (1, 2, 3) or report["kind"] != "technical_report_data" or report["simulation"] is not True
            or report["scientific_evidence"] is not False or not isinstance(report["tables"], dict) or set(report["tables"]) != set(columns)
            or not isinstance(report["comparisons"], list) or (version == 1 and not report["comparisons"])
            or (version in (2, 3) and (not isinstance(report["selections"], list) or not report["selections"]))
            or any(not isinstance(item, dict) or "comparison_id" not in item for item in report["comparisons"])):
        raise HubError("REPORT_SCHEMA", "Unsupported or incomplete structured report schema.")
    for name, fields in columns.items():
        rows = report["tables"][name]
        if not isinstance(rows, list) or any(not isinstance(row, dict) or set(row) != set(fields) for row in rows):
            raise HubError("REPORT_SCHEMA", "Table rows must have exactly their versioned columns.", name)
    if version in (2, 3) and (not isinstance(report["scope_snapshot"], dict)
            or any(artifact not in report["selections"] or not any(row["root_id"] == artifact and row["kind"] == "decision" and row["scope"] == scope
                        for row in report["tables"]["selections"]) for scope, artifact in report["scope_snapshot"].items())):
        raise HubError("REPORT_SCOPE_SNAPSHOT", "Chosen scope decisions differ from the immutable report roots.")
    if version in (2, 3) and (report["evaluation_snapshot"] != sorted({row["evaluation_id"] for row in report["tables"]["evaluations"]})
                         or not set(report["evaluation_snapshot"]) <= set(report["evidence_objects"])):
        raise HubError("REPORT_SNAPSHOT", "Included evaluations must exactly match the retained immutable snapshot.")


def generate_report(hub: Hub, comparisons: str | list[str], output: Path, *, packet: Path | list[Path] | None = None, evaluation_snapshot: list[str] | None = None, scope_snapshot: dict[str, str] | None = None) -> dict:
    output = Path(output).absolute()
    if output.exists() or output.is_symlink():
        raise HubError("REPORT_EXISTS", "Choose a new output directory; existing reports are never overwritten.", str(output))
    report = build_report(hub, comparisons, packet=packet, evaluation_snapshot=evaluation_snapshot, scope_snapshot=scope_snapshot)
    files = _render(report)
    body = {"schema_version": report["schema_version"], "kind": "technical_report_manifest", "simulation": True,
            "reporter": report["reporter"], "comparisons": [item["comparison_id"] for item in report["comparisons"]],
            "private_packet": report["private_packet"], "packet_bindings": report["packet_bindings"], "evaluation_snapshot": report["evaluation_snapshot"], "scope_snapshot": report["scope_snapshot"],
            "tables": {name: {"columns": ["report_data_id", "simulation", *(column for column in columns if column != "simulation")], "rows": len(report["tables"][name])}
                       for name, columns in COLUMNS.items()},
            "files": {name: {"sha256": bytes_digest(raw), "size": len(raw)} for name, raw in sorted(files.items())}}
    manifest = {**body, "report_id": digest(body)}
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".pending-report-", dir=output.parent))
    try:
        for name, raw in {**files, "manifest.json": canonical_json(manifest)}.items():
            _write(stage / name, raw)
        _sync(stage)
        with _publication_lock(output.parent / ("." + output.name + ".report.lock")):
            if output.exists() or output.is_symlink():
                raise HubError("REPORT_EXISTS", "Another publisher created this report directory.", str(output))
            os.rename(stage, output)
            _sync(output.parent)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    return {"output": str(output), "report_id": manifest["report_id"], "simulation": True,
            "comparisons": manifest["comparisons"], "files": sorted([*files, "manifest.json"]),
            "panels": len({item["panel_id"] for item in report["tables"]["evaluations"]}),
            "evaluations": len(report["tables"]["evaluations"]), "attempts": len(report["tables"]["attempts"]),
            "gaps": len(report["tables"]["availability"])}


def verify_report(output: Path) -> dict:
    """Verify published table bytes; private execution evidence is a separate check."""
    output = Path(output)
    files, directories = _tree(output)
    try:
        manifest = json.loads(_read_regular(output / "manifest.json"))
        report = json.loads(_read_regular(output / "report.json"))
    except (OSError, ValueError) as exc:
        raise HubError("REPORT_READ", "Report manifest or structured data is missing or invalid JSON.") from exc
    required = {"schema_version", "kind", "simulation", "reporter", "comparisons", "private_packet", "tables", "files", "report_id"}
    if isinstance(manifest, dict) and manifest.get("schema_version") in (2, 3):
        required.update({"packet_bindings", "evaluation_snapshot", "scope_snapshot"})
    if (not isinstance(manifest, dict) or set(manifest) != required or type(manifest["schema_version"]) is not int
            or manifest["schema_version"] not in (1, 2, 3) or manifest["kind"] != "technical_report_manifest" or manifest["simulation"] is not True
            or manifest["report_id"] != digest({key: value for key, value in manifest.items() if key != "report_id"})
            or not isinstance(manifest["files"], dict) or files != {"manifest.json", *manifest["files"]} or directories):
        raise HubError("REPORT_MANIFEST", "Report identity, schema or retained file set is inconsistent.")
    _validate_report_shape(report)
    expected = _render(report)
    columns = V1_COLUMNS if report["schema_version"] == 1 else V2_COLUMNS if report["schema_version"] == 2 else COLUMNS
    if (manifest["schema_version"] != report["schema_version"] or set(expected) != set(manifest["files"]) or manifest["reporter"] != report["reporter"]
            or manifest["comparisons"] != [item["comparison_id"] for item in report["comparisons"]]
            or manifest["tables"] != {name: {"columns": ["report_data_id", "simulation", *(column for column in columns if column != "simulation")], "rows": len(report["tables"][name])}
                                      for name, columns in columns.items()}
            or manifest["private_packet"] != report["private_packet"]
            or manifest.get("packet_bindings") != report.get("packet_bindings")
            or manifest.get("evaluation_snapshot") != report.get("evaluation_snapshot")
            or manifest.get("scope_snapshot") != report.get("scope_snapshot")):
        raise HubError("REPORT_MANIFEST", "Manifest metadata differs from its structured report.")
    for name, raw in expected.items():
        retained = _read_regular(output / name)
        if raw != retained or manifest["files"][name] != {"sha256": bytes_digest(retained), "size": len(retained)}:
            raise HubError("REPORT_BYTES", "Published tables differ from retained structured data or byte identities.", name)
    return {"verified": True, "evidence_verified": False, "report_id": manifest["report_id"], "simulation": True}
