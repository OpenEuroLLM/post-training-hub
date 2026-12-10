#!/usr/bin/env python3
"""Lightweight multi-shard audit of `LumiOpen/synth-long-context-SFT`.

Inspects `--num-shards` evenly spaced JSONL shards (default: 10 of 112 shards) from Hugging Face
and writes `synth_long_context_audit.json` detailing:
  1. Repo card & license tag status (flags missing/unspecified license explicitly).
  2. Exact task distribution by `id` prefix (counts, %, char length stats).
  3. `asst_chars > 8,000` breakdown (overall & per-task, specifically `untie_knots-reco`
     verbatim document echo rate and assistant/user character ratios).
  4. `idk` unanswerable rate & verbatim answer style analysis (generic "I don't know" vs
     grounded "not mentioned in the document / context / provided text").
  5. Verbatim overlap check against canonical NVIDIA RULER & OneRULER prompt templates.
  6. Structural health checks (turn counts, `<think>` presence, `<unused\\d+>`, >256k-tok estimate).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, hf_hub_download

RE_UNUSED = re.compile(r"<unused\d+>")
RE_THINK = re.compile(r"</?think>")

# Canonical NVIDIA RULER & OneRULER prompt template signatures
RULER_TEMPLATE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("ruler_niah_magic_plural", re.compile(r"some special magic numbers? (?:are|is) hidden within the following text", re.I)),
    ("ruler_niah_magic_single", re.compile(r"a special magic (?:number|uuid) is hidden within the following text", re.I)),
    ("ruler_niah_question", re.compile(r"what (?:is|are) (?:all )?the special magic (?:number|uuid)s? for", re.I)),
    ("ruler_vt_chain", re.compile(r"memorize and track the chain\(s\) of variable assignment", re.I)),
    ("ruler_vt_find_all", re.compile(r"find all variables that are assigned the value", re.I)),
    ("ruler_cwe_words", re.compile(r"below is a numbered list of words", re.I)),
    ("ruler_cwe_question", re.compile(r"what are the \d+ most common words in the above list", re.I)),
    ("ruler_fwe_coded", re.compile(r"read the following coded text and track the frequency of each coded word", re.I)),
    ("ruler_qa_squad_hotpot", re.compile(r"answer the question based on the given documents\. only give me the answer", re.I)),
    ("oneruler_none_instruction", re.compile(r"if the answer is not in the (?:text|context|documents?), (?:answer|say|reply) ['\"]?none", re.I)),
]

# Patterns classifying `idk` answer styles
RE_IDK_GROUNDED = re.compile(
    r"(?:not\s+(?:mentioned|stated|provided|found|specified|included|present|available|given|contained)|"
    r"does\s+not\s+(?:mention|state|provide|contain|specify|include|say)|"
    r"no\s+(?:information|mention|evidence|details?)\s+(?:in|about|regarding)|"
    r"(?:in|from)\s+the\s+(?:given|provided)?\s*(?:document|text|context|passage|excerpt|article|source)s?)",
    re.I,
)
RE_IDK_GENERIC = re.compile(
    r"^\s*(?:i\s+don['’]t\s+know|i\s+do\s+not\s+know|unknown|n/?a|cannot\s+answer|i\s+can['’]t\s+answer|none)\b",
    re.I,
)


def extract_task_prefix(row_id: str) -> str:
    """Derive a clean task prefix from a row's `id` field."""
    if not row_id:
        return "missing_id"
    # Common patterns: `untie_knots-reco_12345`, `mrcr_001`, `graph_bfs-001`, `idk_mh_123`, etc.
    # Strip trailing numeric/hex hash suffixes while preserving task & subtask descriptors.
    parts = re.split(r"([_-])", row_id)
    cleaned: list[str] = []
    i = 0
    while i < len(parts):
        tok = parts[i]
        if tok in ("_", "-"):
            i += 1
            continue
        # Stop when hitting a pure number, uuid-like hex (>=6 hex chars with digits), or `0001`
        if re.fullmatch(r"\d+", tok) or (len(tok) >= 6 and re.fullmatch(r"[0-9a-f]+", tok, re.I) and any(c.isdigit() for c in tok)):
            break
        cleaned.append(tok)
        i += 1
    return "-".join(cleaned) if cleaned else row_id[:24]


def percentiles(vals: list[int]) -> dict[str, float | int]:
    if not vals:
        return {"count": 0, "min": 0, "median": 0, "p90": 0, "p99": 0, "max": 0, "mean": 0.0}
    s = sorted(vals)
    n = len(s)
    return {
        "count": n,
        "min": s[0],
        "median": s[n // 2],
        "p90": s[min(n - 1, int(0.90 * n))],
        "p99": s[min(n - 1, int(0.99 * n))],
        "max": s[-1],
        "mean": round(sum(s) / n, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit 10 representative shards of LumiOpen/synth-long-context-SFT.")
    parser.add_argument("--repo-id", default="LumiOpen/synth-long-context-SFT")
    parser.add_argument("--num-shards", type=int, default=10)
    parser.add_argument("--asst-char-cap", type=int, default=8000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("/shared_silo/scratch/jonathan.burdge/oellm-posttrain/data/clean_pilots/synth_long_context_audit.json"),
    )
    args = parser.parse_args()

    t0 = time.time()
    api = HfApi()
    info = api.dataset_info(args.repo_id)
    card_data = info.card_data.to_dict() if info.card_data else {}
    license_tag = card_data.get("license")
    all_files = sorted(
        f for f in api.list_repo_files(args.repo_id, repo_type="dataset")
        if f.endswith(".jsonl") or f.endswith(".parquet")
    )

    n_total_shards = len(all_files)
    if args.num_shards >= n_total_shards:
        chosen_shards = all_files
    else:
        idxs = sorted({round(i * (n_total_shards - 1) / (args.num_shards - 1)) for i in range(args.num_shards)})
        chosen_shards = [all_files[i] for i in idxs]

    print(f"[lc-audit] Repo: {args.repo_id} | license_tag={license_tag} | total_shards={n_total_shards}", flush=True)
    print(f"[lc-audit] Auditing {len(chosen_shards)} shards: {chosen_shards}", flush=True)

    # Download chosen shards in parallel (cached in HF_HOME)
    with ThreadPoolExecutor(max_workers=min(4, len(chosen_shards))) as ex:
        local_paths = list(
            ex.map(lambda fn: Path(hf_hub_download(args.repo_id, fn, repo_type="dataset")), chosen_shards)
        )

    total_rows = 0
    turn_counts: Counter[int] = Counter()
    unused_rows = 0
    think_rows = 0
    over_256k_est_rows = 0  # chars > 1_024_000 (~256k tokens at 4 chars/tok)

    task_rows: Counter[str] = Counter()
    task_asst_gt_cap: Counter[str] = Counter()
    task_user_chars: dict[str, list[int]] = defaultdict(list)
    task_asst_chars: dict[str, list[int]] = defaultdict(list)
    task_asst_user_ratios_gt_cap: dict[str, list[float]] = defaultdict(list)
    task_id_examples: dict[str, list[str]] = defaultdict(list)

    asst_gt_cap_total = 0
    asst_gt_cap_examples: list[dict[str, Any]] = []

    idk_rows_total = 0
    idk_by_task: Counter[str] = Counter()
    idk_style_counts: Counter[str] = Counter()
    idk_verbatim_answers: Counter[str] = Counter()
    idk_style_examples: dict[str, list[dict[str, Any]]] = defaultdict(list)

    ruler_hits_by_pattern: Counter[str] = Counter()
    ruler_hits_by_task: dict[str, Counter[str]] = defaultdict(Counter)
    ruler_hit_examples: dict[str, list[dict[str, Any]]] = defaultdict(list)

    all_user_chars: list[int] = []
    all_asst_chars: list[int] = []

    for shard_name, lpath in zip(chosen_shards, local_paths):
        shard_rows = 0
        with lpath.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                d = json.loads(line)
                total_rows += 1
                shard_rows += 1

                rid = str(d.get("id") or d.get("prompt_id") or "")
                task = extract_task_prefix(rid)
                msgs = d.get("messages") or []
                turn_counts[len(msgs)] += 1

                user_txt = "\n".join(m.get("content", "") for m in msgs if m.get("role") == "user")
                asst_txt = "\n".join(m.get("content", "") for m in msgs if m.get("role") == "assistant")
                u_len = len(user_txt)
                a_len = len(asst_txt)
                tot_len = u_len + a_len

                all_user_chars.append(u_len)
                all_asst_chars.append(a_len)
                task_rows[task] += 1
                task_user_chars[task].append(u_len)
                task_asst_chars[task].append(a_len)
                if len(task_id_examples[task]) < 3:
                    task_id_examples[task].append(rid)

                if tot_len > 1_024_000:
                    over_256k_est_rows += 1
                if RE_UNUSED.search(user_txt) or RE_UNUSED.search(asst_txt):
                    unused_rows += 1
                if RE_THINK.search(asst_txt):
                    think_rows += 1

                # Check asst_chars > 8,000 (verbatim doc echo detector)
                if a_len > args.asst_char_cap:
                    asst_gt_cap_total += 1
                    task_asst_gt_cap[task] += 1
                    ratio = round(a_len / max(1, u_len), 4)
                    task_asst_user_ratios_gt_cap[task].append(ratio)
                    if len(asst_gt_cap_examples) < 15:
                        asst_gt_cap_examples.append({
                            "id": rid,
                            "task": task,
                            "shard": shard_name,
                            "user_chars": u_len,
                            "asst_chars": a_len,
                            "asst_to_user_ratio": ratio,
                            "asst_preview": asst_txt[:240],
                        })

                # Check `idk` rows (by id containing `idk` or unanswerable task)
                is_idk = ("idk" in rid.lower()) or ("unanswerable" in rid.lower())
                if is_idk:
                    idk_rows_total += 1
                    idk_by_task[task] += 1
                    norm_a = re.sub(r"\s+", " ", asst_txt.strip())
                    idk_verbatim_answers[norm_a[:220]] += 1
                    has_grounded = bool(RE_IDK_GROUNDED.search(norm_a))
                    has_generic = bool(RE_IDK_GENERIC.search(norm_a))
                    if has_grounded and not has_generic:
                        style = "grounded_not_in_doc"
                    elif has_generic and has_grounded:
                        style = "hybrid_idk_plus_grounded"
                    elif has_generic:
                        style = "generic_i_dont_know"
                    else:
                        style = "other"
                    idk_style_counts[style] += 1
                    if len(idk_style_examples[style]) < 5:
                        idk_style_examples[style].append({
                            "id": rid,
                            "task": task,
                            "asst_answer": norm_a[:300],
                        })

                # Check RULER / OneRULER prompt template overlap on head & tail of user prompt
                # (RULER instructions appear near the start or end of the prompt)
                probe = user_txt[:4000] + "\n" + user_txt[-4000:] if u_len > 8000 else user_txt
                for pat_name, pat in RULER_TEMPLATE_PATTERNS:
                    if pat.search(probe):
                        ruler_hits_by_pattern[pat_name] += 1
                        ruler_hits_by_task[task][pat_name] += 1
                        if len(ruler_hit_examples[pat_name]) < 3:
                            m = pat.search(probe)
                            snippet = probe[max(0, m.start() - 80) : min(len(probe), m.end() + 140)] if m else ""
                            ruler_hit_examples[pat_name].append({
                                "id": rid,
                                "task": task,
                                "snippet": snippet.replace("\n", " "),
                            })
        print(f"[lc-audit]   {shard_name}: {shard_rows:,} rows scanned", flush=True)

    task_summary = {}
    for task, cnt in task_rows.most_common():
        gt_cap = task_asst_gt_cap[task]
        ratios = task_asst_user_ratios_gt_cap.get(task, [])
        task_summary[task] = {
            "rows": cnt,
            "share_pct": round(100.0 * cnt / total_rows, 3) if total_rows else 0.0,
            "example_ids": task_id_examples[task],
            "user_chars": percentiles(task_user_chars[task]),
            "asst_chars": percentiles(task_asst_chars[task]),
            f"asst_gt_{args.asst_char_cap}_rows": gt_cap,
            f"asst_gt_{args.asst_char_cap}_pct": round(100.0 * gt_cap / cnt, 3) if cnt else 0.0,
            "gt_cap_median_asst_to_user_ratio": round(statistics.median(ratios), 4) if ratios else None,
        }

    audit = {
        "dataset": args.repo_id,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "seed": args.seed,
        "repo_metadata": {
            "license_tag": license_tag,
            "license_missing_or_unspecified": not bool(license_tag),
            "card_tags": card_data.get("tags", []),
            "total_shards_in_repo": n_total_shards,
            "audited_shards_count": len(chosen_shards),
            "audited_shards": chosen_shards,
        },
        "global_summary": {
            "total_rows_audited": total_rows,
            "turn_count_distribution": dict(sorted(turn_counts.items())),
            "unused_token_rows": unused_rows,
            "think_tag_rows": think_rows,
            "over_256k_est_rows_gt_1024k_chars": over_256k_est_rows,
            "user_chars": percentiles(all_user_chars),
            "asst_chars": percentiles(all_asst_chars),
        },
        "asst_char_cap_analysis": {
            "threshold_chars": args.asst_char_cap,
            "rows_exceeding_cap": asst_gt_cap_total,
            "rate_pct": round(100.0 * asst_gt_cap_total / total_rows, 3) if total_rows else 0.0,
            "by_task": dict(task_asst_gt_cap.most_common()),
            "examples": asst_gt_cap_examples,
        },
        "idk_analysis": {
            "idk_rows": idk_rows_total,
            "idk_rate_pct": round(100.0 * idk_rows_total / total_rows, 3) if total_rows else 0.0,
            "idk_by_task": dict(idk_by_task.most_common()),
            "style_breakdown": dict(idk_style_counts.most_common()),
            "style_share_pct": {
                k: round(100.0 * v / idk_rows_total, 2) for k, v in idk_style_counts.most_common()
            } if idk_rows_total else {},
            "top_25_verbatim_answers": [
                {"answer": ans, "count": cnt} for ans, cnt in idk_verbatim_answers.most_common(25)
            ],
            "style_examples": dict(idk_style_examples),
        },
        "ruler_template_overlap": {
            "total_pattern_hits": dict(ruler_hits_by_pattern.most_common()),
            "hits_by_task": {t: dict(c) for t, c in ruler_hits_by_task.items()},
            "examples": dict(ruler_hit_examples),
        },
        "task_distribution": task_summary,
        "elapsed_seconds": round(time.time() - t0, 2),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[lc-audit] COMPLETE in {time.time() - t0:.1f}s! Output: {args.output}", flush=True)
    print(
        f"[lc-audit] Summary: rows={total_rows:,}, asst>{args.asst_char_cap}={asst_gt_cap_total:,} "
        f"({audit['asst_char_cap_analysis']['rate_pct']}%), idk={idk_rows_total:,} "
        f"({audit['idk_analysis']['idk_rate_pct']}%), ruler_hits={dict(ruler_hits_by_pattern)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
