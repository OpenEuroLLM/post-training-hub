#!/usr/bin/env python3
"""Run explicit bounded sampling across the audited catalog; raw bytes stay ignored.

This acquisition script is an operator tool. It never promotes data or turns a
schema sample into a corpus build. Failed and unavailable strata remain visible.
"""

from __future__ import annotations

import argparse
import copy
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import json
import os
from pathlib import Path
import re
import tempfile

from prelude_hub.errors import HubError
from prelude_hub.data import annotate, canonicalize, clean, join_annotations, select
from prelude_hub.identity import canonical_json, digest
from prelude_hub.sampling import (
    RangeFile,
    existing_hf_token,
    pinned_url,
    sample_file,
    sample_parquet_pages,
    sample_jsonl_window,
)


def save_json(path, value):
    """Atomic metadata/sample publication preserves prior valid bytes on failure."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".sample-", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(canonical_json(value))
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


@contextmanager
def output_lock(output):
    """Separate output directories permit concurrent users; shared output fails clearly."""
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".catalog.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise HubError(
                "catalog.busy",
                "Another sampler is writing this output directory.",
                hint="Use your own --output directory or retry after the active acquisition finishes.",
            ) from None
        yield


def diagnostic_error(exc):
    """Unexpected parser errors may quote source bytes; keep public receipts terse."""
    if isinstance(exc, HubError):
        return exc.code + ": " + exc.message
    return type(exc).__name__ + "; inspect retained private source evidence."


def cached_sample(path):
    try:
        sample = json.loads(path.read_text())
        if (
            not isinstance(sample, dict)
            or not isinstance(sample.get("provenance"), dict)
            or not isinstance(sample.get("rows"), list)
            or sample["provenance"].get("sample_digest") != digest(sample["rows"])
        ):
            return None
        return sample
    except (OSError, ValueError, HubError):
        return None


# Reviewed source columns, not a wildcard keep/drop policy. Unknown columns still
# fail canonicalization. All retained metadata remains in ignored sample artifacts.
MAPPINGS = {
    "euromultisynth-instruct-v0.1": ("openai", {}, "domain judge_score persona"),
    "euromultisynth-parent": ("openai", {}, "domain judge_score persona"),
    "dolci-instruct-sft-en": ("dolci", {}, "domain source_dataset"),
    "silo-sft-v1-en": ("openai", {"prompt_id": "id"}, "difficulty domain source topics"),
    "silo-sft-v1-eu-bridge": ("openai", {"prompt_id": "id"}, "difficulty domain source topics"),
    "dolci-think-sft-en": ("openai", {}, "source"),
    "openeurollm-model-identity": (
        "openai",
        {},
        "category fact_ids generation_method identity_profile language_name license synthetic translation_model",
    ),
    "synth-long-context-sft": ("openai", {}, ""),
    "finepdfs-eu35-replay": (
        "text",
        {},
        "date dclm_scores dump duplicate_count extractor file_path full_doc_lid full_doc_lid_score fw_edu_scores fw_edu_v2_scores is_truncated minhash_cluster_size ocr_quality_scores offset page_average_lid page_average_lid_score page_ends per_page_languages token_count url",
    ),
    "smoltalk2-multiturn-if": ("openai", {}, "chat_template_kwargs source"),
    "propella-excellent-sft": ("openai", {}, "source"),
    "propella-decontaminated": ("openai", {}, "source"),
    "propella-langid": (
        "openai",
        {"lang": "language"},
        "source fasttext_lang_answer fasttext_lang_prompt fasttext_lang_trace fasttext_prob_answer fasttext_prob_prompt fasttext_prob_trace has_think lang_agree lang_answer lang_prompt lang_trace n_tokens_prelude_excl_think n_tokens_prelude_think",
    ),
    "dolci-think-sft-translated": (
        "openai",
        {},
        "filter_pass length_ratio reject_reasons src_tokens target_lang_frac trans_tokens",
    ),
    "dolci-instruct-sft-translated": (
        "openai",
        {},
        "filter_pass length_ratio reject_reasons src_tokens target_lang_frac trans_tokens",
    ),
    "agenttrove": (
        "openai",
        {"conversations": "messages"},
        "__index_level_0__ agent date episode ground_truth instruction judgment model model_provider original_source original_teacher path result run_id split task task_binary trace_source trial_name verifier_output",
    ),
    "nemotron-if-chat-v3": ("openai", {"uuid": "id"}, "metadata used_in"),
    "nemotron-cascade-2": ("openai", {}, "domain generator source"),
    "nemotron-specialized": ("text", {"uuid": "id"}, "license metadata"),
    "nemotron-terminal": (
        "openai",
        {"conversations": "messages"},
        "agent date enable_thinking episode model model_provider run_id task trial_name",
    ),
    "synthetic2": ("openai", {"problem_id": "id"}, "reward task_type"),
    "nemotron-math-proofs": (
        "openai",
        {"uuid": "id"},
        "formal_statement lean_header license problem sft_line_number source url used_in user_name user_url",
    ),
    "prelude-ratio-study": ("dolci", {"lang": "language"}, "n_tokens source"),
    "dclm-baseline": (
        "text",
        {},
        "bff_contained_ngram_count_before_dedupe fasttext_openhermes_reddit_eli5_vs_rw_v2_bigram_200k_train_prob language_id_whole_page_fasttext metadata previous_word_count url warcinfo",
    ),
    "ultradata-stack": (
        "text",
        {"content": "text", "uuid": "id"},
        "algo_rel_score category quality_score relative_path repo_name source_meta",
    ),
    "intellect-3-sft": ("openai", {}, "source original_prompt original_completion"),
    "dolci-instruct-dpo-en": ("openai", {}, "original_prompt chosen rejected"),
    "prelude-reward-modeling": (
        "openai",
        {},
        "author_type category complexity explicit_constraint_types locale_dependence preference request_summary response_a response_b safety_label source subject_domain task_type translated_from_language translation_model translation_status verifiable_instructions",
    ),
}
for phase in ("phase1", "phase2-safe", "phase2-short-think", "phase2-lc"):
    MAPPINGS[phase] = (
        "dolci",
        {"lang": "language"},
        "license n_tokens source upstream_dataset upstream_revision upstream_subset",
    )


def diagnostic_views(source, raw):
    row = copy.deepcopy(raw)
    if source == "intellect-3-sft":
        row["original_prompt"], row["original_completion"] = (
            row.pop("prompt"),
            row.pop("completion"),
        )
        row["messages"] = row["original_prompt"] + row["original_completion"]
    if source == "dolci-instruct-dpo-en":
        row["original_prompt"] = row.pop("prompt")
        prompt = (
            row["original_prompt"]
            if isinstance(row["original_prompt"], list)
            else [{"role": "user", "content": row["original_prompt"]}]
        )
        return [
            (
                choice,
                row
                | {
                    "messages": prompt
                    + (
                        row[choice]
                        if isinstance(row[choice], list)
                        else [{"role": "assistant", "content": row[choice]}]
                    )
                },
            )
            for choice in ("chosen", "rejected")
        ]
    if source == "prelude-reward-modeling":
        # Preserve both alternatives and all votes. These are named diagnostic
        # views, never an implicit preference-to-SFT winner conversion.
        return [
            (
                choice,
                row
                | {
                    "messages": row["messages"]
                    + [
                        {
                            "role": "assistant",
                            "content": row[choice]["content"],
                            "reasoning_content": row[choice].get("reasoning"),
                        }
                    ]
                },
            )
            for choice in ("response_a", "response_b")
        ]
    return [("conversation", row)]


def qualify_records(source, sample):
    from prelude_hub.preparation import prepare

    if source not in MAPPINGS:
        return {
            "status": "unsupported_contract",
            "reason": "No reviewed SFT/text diagnostic mapping exists for this RL/task schema; raw subset is retained.",
        }
    adapter, rename, retained = MAPPINGS[source]
    mapping = {"rename": rename, "retain": {key: key for key in retained.split()}}
    report = {
        "status": "sample_qualified",
        "mapping": {"adapter": adapter, **mapping},
        "rows": [],
        "qualification_scope": "diagnostic subset only; neither corpus-built nor training-approved",
    }
    for index, row in enumerate(sample["rows"]):
        for view, candidate in diagnostic_views(source, row):
            item = {"row": index, "view": view}
            try:
                kwargs = candidate.get("chat_template_kwargs") or {}
                if kwargs.get("python_tools") or kwargs.get("xml_tools"):
                    raise HubError(
                        "sample.tools",
                        "Source declares Python/XML tools requiring a reviewed tool adapter.",
                    )
                if kwargs.get("custom_instructions"):
                    raise HubError(
                        "sample.instructions",
                        "Source custom instructions require a reviewed system-message mapping before supervision qualification.",
                    )
                records = canonicalize(
                    [candidate],
                    adapter,
                    source_id=digest(
                        {
                            "revision": sample["provenance"]["revision"],
                            "file": sample["provenance"]["file"],
                            "locator": sample["provenance"]["row_locators"][index],
                            "view": view,
                        }
                    ),
                    file=sample["provenance"]["file"],
                    mapping=mapping,
                )
                cleaning_policy = {
                    "reject_unused_tokens": True,
                    "reject_synthetic_markers": True,
                    "validate_reasoning": True,
                }
                if source.startswith("euromultisynth"):
                    cleaning_policy["reject_languages"] = ["ka", "ga", "ru"]
                if source in {"dolci-think-sft-en", "smoltalk2-multiturn-if"}:
                    cleaning_policy |= {
                        "reasoning_repeat_ngram": 24,
                        "reasoning_repeat_count": 3,
                        "reasoning_max_chars": 48000,
                        "reasoning_forbidden_pattern": "[\\u4e00-\\u9fff]",
                    }
                cleaned = clean(records, cleaning_policy)
                if candidate.get("filter_pass") is False:
                    item["source_rejection"] = (
                        "upstream filter_pass=false; cannot be used as accepted training data"
                    )
                eligible = [] if item.get("source_rejection") else cleaned["records"]
                item.update(
                    canonical_records=len(records),
                    cleaning=cleaned["report"],
                    source_view_digest=digest(records),
                    declared_languages=sorted(
                        {r["declared_language"] for r in records if r["declared_language"]}
                    ),
                    eligible_records=len(eligible),
                )
                build = digest({"source_view": digest(records), "cleaning": cleaned["report"],
                                "source_rejected": bool(item.get("source_rejection")), "records": eligible})
                sidecars = [
                    annotate(
                        eligible,
                        build_id=build,
                        kind=kind,
                        benchmarks={"reference-fixture@1": ["protected fixture sentinel"]},
                    )
                    for kind in ("dedup", "decontam", "lid", "judge-a", "judge-b")
                ]
                for sidecar in sidecars:
                    join_annotations(eligible, sidecar, build_id=build)
                item["annotation_kinds"] = [s["kind"] for s in sidecars]
                item["annotation_recipes"] = {s["kind"]: s["recipe_id"] for s in sidecars}
                item["judge_a_selected"] = select(
                    eligible,
                    sidecars[:3] + [sidecars[3]],
                    build_id=build,
                    policy={"min_score": 3, "deduplicate": True, "decontaminate": True},
                )["report"]["selected_count"]
                item["judge_b_selected"] = select(
                    eligible,
                    sidecars[:3] + [sidecars[4]],
                    build_id=build,
                    policy={"min_score": 3, "deduplicate": True, "decontaminate": True},
                )["report"]["selected_count"]
                try:
                    prepared = prepare(
                        eligible, {"supervision": "prefix", "max_tokens": 32768}
                    )
                    item["preparation"] = prepared["receipt"]
                    item["preparation_scope"] = "cleaned_eligible_capacity_before_judge_selection"
                    item["status"] = ("source_rejected" if item.get("source_rejection") else
                                      "cleaning_rejected" if not eligible else "passed")
                except HubError as exc:
                    item.update(status="preparation_blocked", code=exc.code, reason=exc.message)
            except HubError as exc:
                item.update(
                    status="canonicalization_blocked",
                    code=exc.code,
                    reason=exc.message,
                    location=exc.location,
                )
            except Exception as exc:
                item.update(status="unsupported_contract", reason=diagnostic_error(exc))
            report["rows"].append(item)
    if any(r["status"] != "passed" for r in report["rows"]):
        report["status"] = "sample_findings"
    return report


def qualify_catalog(results):
    def retained_sample(metadata):
        sample = cached_sample(Path(metadata["path"]))
        if sample is None or any(
            key in metadata and metadata[key] != sample["provenance"].get(key)
            for key in ("repo", "revision", "file", "sample_digest")
        ):
            raise HubError(
                "catalog.sample_changed",
                "Retained sample does not match its acquisition manifest.",
                metadata["path"],
                "Reacquire this bounded sample; do not qualify edited or mismatched source bytes.",
            )
        return sample

    for dataset in results["datasets"]:
        for sample in dataset.get("samples", []):
            if sample["status"] == "sampled":
                sample["qualification"] = qualify_records(dataset["id"], retained_sample(sample))
        dataset["canonical_qualification"] = "see_per_file_results"
    for component in results.get("propella_subsources", []):
        if component["status"] == "sampled":
            component["qualification"] = qualify_records(
                "propella-excellent-sft", retained_sample(component)
            )
    return results


def coverage_report(results, path):
    """Publish metadata and outcomes only; sampled text never enters this report."""
    datasets, components = results["datasets"], results.get("propella_subsources", [])
    public_fields = {
        "id",
        "scope",
        "permission",
        "license",
        "status",
        "code",
        "reason",
        "sampled_file_count",
        "historical_revision_claim",
        "repo",
        "revision",
        "file",
        "max_bytes",
        "max_decoded_bytes",
        "max_rows",
        "reader",
        "source_size",
        "transferred_bytes",
        "sample_digest",
        "ranges",
        "row_locators",
        "where",
        "window_offset",
        "declared_language_filter",
        "claim",
        "qualification",
    }

    def public(item):
        return {key: value for key, value in item.items() if key in public_fields}

    manifest = {
        "schema_version": 1,
        "inventory_digest": results.get("inventory_digest"),
        "claim": "Metadata-only retained-subset audit; no full-source hash, corpus qualification or scientific judge claim.",
        "datasets": [
            public(item) | {"samples": [public(sample) for sample in item.get("samples", [])]}
            for item in datasets
        ],
        "propella_subsources": [public(item) for item in components],
    }
    save_json(path.with_name("SAMPLE_MANIFEST.json"), manifest)
    sampled = sum(any(s["status"] == "sampled" for s in r.get("samples", [])) for r in datasets)
    retained = sum(
        len(s.get("row_locators", []))
        for r in datasets
        for s in r.get("samples", [])
        if s["status"] == "sampled"
    ) + sum(len(c.get("row_locators", [])) for c in components if c["status"] == "sampled")
    lines = [
        "# Real Prelude dataset subset qualification",
        "",
        "Generated from the [retained metadata manifest](SAMPLE_MANIFEST.json), including exact revision/file pins, range hashes, row locators, sample digests and qualification receipts. Source revisions and historical caveats are in [UPSTREAM_AUDIT.md](UPSTREAM_AUDIT.md) and the [catalog inventory](../examples/catalog/dataset-inventory.json).",
        "",
        f"The run attempted all **{len(datasets)} catalog entries** and **{len(components)} named Propella components**. At least one pinned real subset was retained for **{sampled}/{len(datasets)} catalog entries** and **{sum(c['status'] == 'sampled' for c in components)}/{len(components)} Propella components**, totaling **{retained} retained rows** (some sources appear in multiple provenance layers). Inaccessible historical artifacts and bounded-reader failures remain explicit below.",
        "",
        "## Reproduce",
        "",
        "```sh",
        "uv run hub sample --output samples --mode acquire --workers 2",
        "uv run hub sample --output samples --mode components",
        "uv run hub sample --output samples --mode qualify",
        "uv run hub sample --output samples --mode report",
        "```",
        "",
        "Use a separate `--output` directory per concurrent sampling campaign. Raw samples and their exact manifests stay under ignored `samples/`; no restricted source text is checked in. Public sources use anonymous access; gated sources use existing credentials only. A saved credential that cannot access a gated source is reported as HTTP 401, never replaced with fabricated rows.",
        "",
        "## What the checks establish",
        "",
        "- Every URL uses a full immutable HF revision and named file. Network readers reject ignored ranges before reading response bodies. Each request records byte offsets and SHA-256; retained sample bytes have their own digest. No digest is claimed for unseen full source files.",
        "- A file sample normally transfers at most 32 MiB and retains at most three rows; component samples retain two. SWE-rebench has an explicit 64 MiB transfer/1 GiB decoder-memory cap and retains one trajectory at file row 65536 because its large Parquet pages exceed the standard cap. A midpoint JSONL window uses 1 MiB and records original byte offsets. The Propella inventory reads only bounded footers/source-name columns before targeted sampling, so rare components cannot borrow a parent sample's coverage.",
        "- PyArrow samples small row groups; DuckDB disables prefetch and uses the same bounded filesystem to read pages of huge row groups. The page reader normally has a 256 MiB engine memory limit; the explicitly recorded SWE-rebench exception uses 1 GiB. Neither reader falls back to a full dataset download.",
        "- Static, reviewed field dispositions feed strict canonicalization. Named preference views preserve both alternatives and votes; they are diagnostic views, not an automatic preference-to-SFT conversion. Dedicated RL/task schemas remain unsupported by the SFT adapter.",
        "- Qualified rows exercise deterministic cleaning, structural exact-dedup observations (`dedup@2`), fixture-only benchmark overlap, explicit unknown LID, both simulated judges, verified sidecar joins, selection, and real CPU reference tokenization/masks. Dedup hashes complete canonical messages and tool definitions, preserving case, whitespace, roles, reasoning and tool-call arguments; it ignores source IDs and metadata. The old content-only `dedup@1` is no longer produced. Upstream `filter_pass=false` remains an explicit source rejection. Cleaning tests preserve intentional answer repetitions.",
        "- Reference byte-tokenizer length limits can reject long-context examples; this is an actionable budget failure, not source corruption. The pinned Prelude consumer qualification is separate. Sample-qualified means only these sampled rows passed; it never means corpus-built, scientifically clean, license-approved or training-approved.",
        "",
        "## Catalog outcomes",
        "",
        "| Catalog entry | Acquisition | Diagnostic consumer outcomes |",
        "|---|---|---|",
    ]
    for row in datasets:
        outcomes = []
        for sample in row.get("samples", []):
            if sample["status"] != "sampled":
                outcomes.append(
                    sample.get("code", "acquisition") + ": " + sample.get("reason", "unknown")
                )
                continue
            qualification = sample.get("qualification", {})
            if qualification.get("status") == "sample_qualified":
                outcomes.append("sample checks passed")
            elif qualification.get("status") == "unsupported_contract":
                outcomes.append("distinct RL/task contract required")
            else:
                outcomes += sorted(
                    {
                        r.get("code", r["status"])
                        for r in qualification.get("rows", [])
                        if r["status"] != "passed"
                    }
                ) or ["qualification pending"]
        detail = "; ".join(dict.fromkeys(outcomes)) or row.get("reason", "No sample")
        lines.append(f"| `{row['id']}` | {row['status']} | {detail.replace('|', '/')} |")
    lines += [
        "",
        "## Every named Propella component",
        "",
        "All component samples retain their rejected/diagnostic-only catalog status. They are never added to a production recommendation by this qualification.",
        "",
        "| Component | Acquisition | Diagnostic consumer outcomes |",
        "|---|---|---|",
    ]
    for row in components:
        qualification = row.get("qualification", {})
        issues = sorted(
            {
                r.get("code", r["status"])
                for r in qualification.get("rows", [])
                if r["status"] != "passed"
            }
        )
        detail = "; ".join(issues) or qualification.get("status", row.get("reason", "pending"))
        lines.append(f"| `{row['id']}` | {row['status']} | {detail.replace('|', '/')} |")
    lines += [
        "",
        "## Remaining limits",
        "",
        "The sample population deliberately covers multiple formats and source schemas, first/late shards where feasible, tools, preference alternatives, code, text and representative languages. It does not establish full 35-language or all-config coverage for every corpus. A successful subset cannot prove absence of late-shard schema drift; local regression tests inject that drift and verify failure. Local historical RL/safety pools, inaccessible gated data, and readers that exceed their explicit budget need a supplied retained subset or a separately reviewed acquisition policy. No historical missing evidence has been reconstructed from current defaults.",
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))


def choose_files(entry):
    candidates = entry.get("live_metadata", {}).get("candidate_data_files", [])
    data = [p for p in candidates if p.endswith((".parquet", ".jsonl", ".jsonl.zst"))]
    source = entry["id"]
    if source == "smoltalk2-multiturn-if":
        return ["SFT/multi_turn_reasoning_if_think-00000-of-00001.parquet"]
    if source == "finepdfs-eu35-replay":
        return [
            f"data/{lang}/train/000_00000.parquet" for lang in ("eng_Latn", "fin_Latn", "ell_Grek")
        ]
    if source == "dolci-instruct-dpo-en":
        return ["en/shard00-of-25.parquet", "fi/translated_dpo.jsonl"]
    if source == "silo-sft-v1-eu-bridge":
        return ["data/train-00004-of-00032.jsonl"]
    if source == "nemotron-specialized":
        return [
            "Nemotron-Pretraining-InfiniByte-Reasoning/part_000000.parquet",
            "Nemotron-Pretraining-Scientific-Coding/part_000000.parquet",
        ]
    if source == "nemotron-terminal":
        return [
            "dataset_adapters/code.parquet",
            "synthetic_tasks/skill_based/easy/file_operations/data_filtered.parquet",
        ]
    if source.startswith("euromultisynth"):
        return [f"data/{lang}/train-00000-of-00001.parquet" for lang in ("fi", "el", "uk")]
    if source == "prelude-ratio-study":
        return [p for p in data if "/r03_" in p][:1]
    if not data:
        return []
    first = data[0]
    match = re.search(r"(\d{5})-of-(\d{5})", first)
    if match and int(match[2]) > 1:
        last = first[: match.start(1)] + f"{int(match[2]) - 1:05d}" + first[match.end(1) :]
        return [last, first] if source == "silo-sft-v1-eu-bridge" else [first, last]
    return [first]


def acquire(entry, output, token):
    source = entry["id"]
    directory = output / source.replace("/", "--")
    directory.mkdir(parents=True, exist_ok=True)
    metadata = entry.get("live_metadata", {})
    base = {
        "id": source,
        "scope": entry.get("scope"),
        "license": entry.get("license"),
        "permission": entry.get("sample_permission", "diagnostic_only"),
        "historical_revision_claim": entry.get("historical_revision_claim"),
        "canonical_qualification": "not_attempted",
        "samples": [],
    }
    revision = metadata.get("resolved_revision")
    if not revision:
        return base | {
            "status": "blocked",
            "reason": metadata.get(
                "error",
                "Local historical artifact has no accessible immutable source on this CPU host.",
            ),
        }
    files = choose_files(entry)
    if not files:
        return base | {
            "status": "blocked",
            "reason": "No supported data file found in bounded source metadata.",
        }
    repo = metadata.get("canonical_repo", entry.get("hf_repo"))
    for index, file in enumerate(files):
        where = ("language", "en") if source == "silo-sft-v1-en" else None
        limits = {"max_rows": 3}
        if source == "swe-rebench":
            where = ("file_row_number", "65536")
            limits = {
                "max_rows": 1,
                "max_bytes": 64 * 1024 * 1024,
                "max_decoded_bytes": 1024 * 1024 * 1024,
            }
        cached = directory / f"sample-{index}.json"
        if cached.exists():
            sample = cached_sample(cached)
            if (
                sample
                and sample["provenance"].get("repo") == repo
                and sample["provenance"].get("revision") == revision
                and sample["provenance"].get("file") == file
                and sample["provenance"].get("where") == (list(where) if where else None)
            ):
                base["samples"].append(
                    {"status": "sampled", "path": str(cached), **sample["provenance"]}
                )
                continue
        try:
            if source == "silo-sft-v1-eu-bridge":
                sample = sample_jsonl_window(
                    repo,
                    revision,
                    file,
                    languages="bg bs ca cs da de el es et eu fi fr ga gl hr hu is it lt lv mk mt nb nl nn no pl pt ro sk sl sq sr sv tr uk".split(),
                )
            else:
                reader = sample_parquet_pages if file.endswith(".parquet") else sample_file
                sample = reader(
                    repo,
                    revision,
                    file,
                    **limits,
                    where=where,
                    token=token if metadata.get("gated") or metadata.get("private") else None,
                )
            save_json(cached, sample)
            base["samples"].append(
                {"status": "sampled", "path": str(cached), **sample["provenance"]}
            )
        except HubError as exc:
            base["samples"].append(
                {
                    "status": "blocked",
                    "file": file,
                    "revision": revision,
                    "code": exc.code,
                    "reason": exc.message,
                }
            )
        except Exception as exc:
            base["samples"].append(
                {
                    "status": "parse_failed",
                    "file": file,
                    "revision": revision,
                    "reason": type(exc).__name__
                    + "; source parsing failed without accepting a sample.",
                }
            )
    count = sum(s["status"] == "sampled" for s in base["samples"])
    return base | {
        "status": "sampled" if count == len(files) else "partial" if count else "blocked",
        "sampled_file_count": count,
    }


def component_index(file):
    """Inspect metadata and only source-name columns, never conversation text."""
    import pyarrow.parquet as pq

    repo, revision = (
        "openeurollm/Propella-Excellent-SFT",
        "5c507a8543efcba07fd63be47730316b66613453",
    )
    candidates = []
    with RangeFile(pinned_url(repo, revision, file), 2 * 1024 * 1024) as remote:
        parquet = pq.ParquetFile(remote, pre_buffer=False)
        for group in range(parquet.num_row_groups):
            metadata = parquet.metadata.row_group(group)
            source = next(
                metadata.column(i)
                for i in range(metadata.num_columns)
                if metadata.column(i).path_in_schema == "source"
            )
            stats = source.statistics
            if stats and stats.has_min_max and stats.min == stats.max:
                sources = [stats.min]
            else:
                sources = sorted(
                    set(
                        parquet.read_row_group(group, columns=["source"], use_threads=False)[
                            "source"
                        ].to_pylist()
                    )
                )
            for name in sources:
                candidates.append(
                    {
                        "source": name,
                        "file": file,
                        "row_group": group,
                        "decoded_bytes": metadata.total_byte_size,
                    }
                )
        return {
            "file": file,
            "metadata_transferred_bytes": remote.transferred,
            "candidates": candidates,
            "ranges": remote.requests,
        }


def acquire_components(inventory, output, workers, progress=None):
    index_path = output / "propella-component-index.json"
    if index_path.exists():
        index = json.loads(index_path.read_text())
    else:
        index = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(component_index, f"data/train-{i:05d}-of-00062.parquet"): i
                for i in range(62)
            }
            for future in as_completed(futures):
                try:
                    index.append(future.result())
                except Exception as exc:
                    index.append(
                        {
                            "file": f"data/train-{futures[future]:05d}-of-00062.parquet",
                            "error": diagnostic_error(exc),
                            "candidates": [],
                        }
                    )
        index.sort(key=lambda x: x["file"])
        save_json(index_path, index)
    by_source = {}
    for shard in index:
        for candidate in shard["candidates"]:
            name = candidate["source"]
            if (
                name not in by_source
                or candidate["decoded_bytes"] < by_source[name]["decoded_bytes"]
            ):
                by_source[name] = candidate
    results = []
    for component in inventory["propella_subsources"]:
        name = component["sample_value"]
        base = {
            "id": component["id"],
            "permission": "diagnostic_only",
            "license": component.get("declared_license"),
            "canonical_qualification": "not_attempted",
        }
        candidate = by_source.get(name)
        if candidate is None:
            results.append(
                base
                | {
                    "status": "blocked",
                    "reason": "Named component absent from bounded pinned Parquet metadata/source-column inventory.",
                }
            )
            continue
        file = output / "propella-components" / (name.replace("/", "--") + ".json")
        file.parent.mkdir(parents=True, exist_ok=True)
        try:
            if file.exists():
                sample = json.loads(file.read_text())
                if sample["provenance"]["sample_digest"] != digest(sample["rows"]):
                    raise HubError("sample.cache", "Retained sample digest does not match.")
            else:
                sample = sample_parquet_pages(
                    "openeurollm/Propella-Excellent-SFT",
                    "5c507a8543efcba07fd63be47730316b66613453",
                    candidate["file"],
                    where=("source", name),
                    max_rows=2,
                )
                save_json(file, sample)
            if (
                sample["provenance"].get("repo") != "openeurollm/Propella-Excellent-SFT"
                or sample["provenance"]["revision"] != "5c507a8543efcba07fd63be47730316b66613453"
                or sample["provenance"]["file"] != candidate["file"]
                or any(row.get("source") != name for row in sample["rows"])
            ):
                raise HubError(
                    "sample.component",
                    "Component cache does not match the pinned parent and exact source value.",
                )
            results.append(base | {"status": "sampled", "path": str(file), **sample["provenance"]})
        except Exception as exc:
            results.append(
                base
                | {"status": "blocked", "reason": diagnostic_error(exc), "candidate": candidate}
            )
        if progress:
            progress({"component": name, "status": results[-1]["status"]})
    return results


def run_catalog(
    inventory: Path,
    output: Path,
    *,
    mode="acquire",
    workers=2,
    only=None,
    report_path=None,
    progress=None,
):
    """Acquire or qualify an explicit catalog, with one terminal outcome per source."""
    if (
        mode not in {"acquire", "components", "qualify", "report"}
        or type(workers) is not int
        or not 1 <= workers <= 16
    ):
        raise HubError(
            "catalog.options", "Choose an acquisition/qualification mode and 1–16 workers."
        )
    if only and mode != "acquire":
        raise HubError("catalog.options", "Source selection applies only to acquisition mode.")
    try:
        inventory = json.loads(Path(inventory).read_text())
    except (OSError, ValueError):
        raise HubError("catalog.inventory", "Cannot read the catalog JSON.") from None
    if (
        not isinstance(inventory, dict)
        or type(inventory.get("schema_version")) is not int
        or inventory["schema_version"] != 1
        or not isinstance(inventory.get("datasets"), list)
        or not isinstance(inventory.get("propella_subsources"), list)
    ):
        raise HubError(
            "catalog.inventory",
            "Catalog requires schema_version: 1, datasets and propella_subsources lists.",
        )
    if any(
        not isinstance(entry, dict) or not isinstance(entry.get("id"), str)
        for entry in inventory["datasets"]
    ):
        raise HubError("catalog.inventory", "Every catalog entry requires a string identifier.")
    names = [entry["id"] for entry in inventory["datasets"]]
    if len(set(names)) != len(names) or any(
        not isinstance(name, str) or any(part in {"", ".", ".."} for part in name.split("/"))
        for name in names
    ):
        raise HubError("catalog.inventory", "Catalog identifiers must be unique safe names.")
    if only and set(only) - set(names):
        raise HubError(
            "catalog.source",
            "Unknown source selection: " + ", ".join(sorted(set(only) - set(names))),
        )
    output = Path(output)
    with output_lock(output):
        results_path = output / "catalog-results.json"
        previous = (
            json.loads(results_path.read_text()) if results_path.exists() else {"datasets": []}
        )
        if mode == "report":
            coverage_report(previous, Path(report_path or "docs/SAMPLE_COVERAGE.md"))
            return previous
        if mode == "qualify":
            result = qualify_catalog(previous)
            save_json(results_path, result)
            return result
        if mode == "components":
            previous["propella_subsources"] = acquire_components(
                inventory, output, workers, progress
            )
            save_json(results_path, previous)
            return previous
        previous_by_id = {r["id"]: r for r in previous["datasets"]}
        entries = [entry for entry in inventory["datasets"] if not only or entry["id"] in only]
        token = existing_hf_token()
        result = previous | {"schema_version": 1, "inventory_digest": digest(inventory)}
        with ThreadPoolExecutor(max_workers=workers) as pool:
            tasks = {pool.submit(acquire, entry, output, token): entry["id"] for entry in entries}
            for future in as_completed(tasks):
                item = future.result()
                previous_by_id[item["id"]] = item
                if progress:
                    progress(
                        {
                            "id": item["id"],
                            "status": item["status"],
                            "sampled_file_count": item.get("sampled_file_count", 0),
                        }
                    )
                result["datasets"] = sorted(previous_by_id.values(), key=lambda x: x["id"])
                save_json(results_path, result)
        return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inventory", type=Path, default=Path("examples/catalog/dataset-inventory.json")
    )
    parser.add_argument("--output", type=Path, default=Path("samples"))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--only", nargs="*")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--components",
        action="store_true",
        help="Target every Propella component from bounded Parquet metadata and source columns.",
    )
    modes.add_argument(
        "--qualify",
        action="store_true",
        help="Exercise reviewed diagnostic mappings, cleaning, joins, judges and masks on retained samples.",
    )
    modes.add_argument(
        "--report", action="store_true", help="Render the metadata-only checked-in coverage matrix."
    )
    args = parser.parse_args(argv)
    mode = (
        "report"
        if args.report
        else "qualify"
        if args.qualify
        else "components"
        if args.components
        else "acquire"
    )
    run_catalog(
        args.inventory,
        args.output,
        mode=mode,
        workers=args.workers,
        only=args.only,
        progress=lambda item: print(json.dumps(item), flush=True),
    )
    return 0
