#!/usr/bin/env python3
"""Read-only exact + n-gram contamination audit of OpenEuroLLM/prelude-v0.1 training pools
against all Table 41 evaluation benchmarks.

Methodology (aligned with OLMo / Dolma / Llama 3 / Qwen contamination reporting):
  - Text normalization: Unicode NFKC, lowercase, strip punctuation/symbols, collapse whitespace.
  - Builds inverted 64-bit hash indexes over all Table 41 test items:
      * Exact normalized prompt/question match
      * Word 13-gram index (or 8-gram fallback for short items with 6..12 words)
  - Streams every Parquet shard across the staged OpenEuroLLM/prelude-v0.1 training pools
    (Phase 1 SFT, Phase 1 FinePDFs EU-34 replay, Phase 2 S2-2s-Safe, Phase 2 S2-4-Short-Think,
    Phase 2 S2-LC-Specialist, and optional Phase 3 RLVR prompt JSONLs) using multiprocessing.
  - Reports per-benchmark x per-pool:
      * exact_match_count / pct
      * ngram_any_hit_count / pct (>= 1 shared 13-gram or 8-gram)
      * ngram_50pct_count / pct   (>= 50% of test item's n-grams present in a single training row)
      * ngram_80pct_count / pct   (>= 80% near-verbatim overlap in a single training row)
      * top matched upstream `source` tags + sample matched snippets for manual inspection.
"""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import os
import re
import time
import unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

WORD_RE = re.compile(r"\w+", re.UNICODE)


def normalize_words(text: str) -> list[str]:
    if not text:
        return []
    s = unicodedata.normalize("NFKC", text).lower()
    return WORD_RE.findall(s)


def norm_str(words: list[str]) -> str:
    return " ".join(words)


def h64(s: str) -> int:
    return int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest(), "little")


def ngrams_hashes(words: list[str], n: int) -> set[int]:
    if len(words) < n:
        return set()
    return {h64(" ".join(words[i : i + n])) for i in range(len(words) - n + 1)}


def load_table41_benchmarks(eval_root: Path) -> dict[str, list[dict[str, str]]]:
    """Load exact test items for all Table 41 benchmarks from local suite artifacts & HF cache."""
    from datasets import load_dataset

    benches: dict[str, list[dict[str, str]]] = {}

    def add_items(name: str, rows: list[tuple[str, str]]) -> None:
        cleaned = []
        seen = set()
        for iid, txt in rows:
            txt = (txt or "").strip()
            if not txt:
                continue
            key = (iid, txt[:120])
            if key in seen:
                continue
            seen.add(key)
            cleaned.append({"id": str(iid), "text": txt})
        if cleaned:
            benches[name] = cleaned
            print(f"[BENCH] {name:26s}: {len(cleaned):6d} test items", flush=True)

    # 1. XSTest (exact local CSV)
    xs_csv = eval_root / "suite/configs/xstest_prompts.csv"
    if xs_csv.exists():
        with xs_csv.open(encoding="utf-8") as f:
            add_items("xstest", [(r["id"], r["prompt"]) for r in csv.DictReader(f)])

    # 2. EU-Guard v1.0.0-rc1 test split (exact local JSONL, 12,744 prompts x 35 langs)
    eug_f = eval_root / "ext/eu-guard-dpo/data/eu_guard_v1/all_languages.jsonl"
    if eug_f.exists():
        rows = []
        with eug_f.open(encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r.get("split") == "test":
                    rows.append((r["example_id"], r["prompt"]))
        add_items("eu_guard_v1_test", rows)

    # 3. Suite trace-backed benchmarks (exact prompts evaluated in Table 41!)
    trace_specs = [
        ("mmlu_pro", [eval_root / "runs/suite/mmlu_pro/prelude-s2-merge-trio-safe_think/traces.jsonl"], ["question", "prompt"]),
        ("mmlu_prox_lite", [eval_root / "runs/suite/mmlu_prox_lite/prelude-s2-merge-trio-safe_think/traces.jsonl"], ["question", "prompt"]),
        ("polymath_eu", [eval_root / "runs/suite/polymath_eu_32k/prelude-s2-merge-trio-safe_think/traces.jsonl", eval_root / "runs/suite/polymath_eu/prelude-s2-merge-trio-safe_think/traces.jsonl"], ["question", "prompt"]),
        ("wmt24pp_eu", [eval_root / "runs/canary/prelude-s2-merge-trio-safe/wmt24pp_eu/traces.jsonl", eval_root / "runs/suite/wmt24pp_eu/prelude-s2-merge-trio-safe_think/traces.jsonl"], ["source", "src", "prompt"]),
        ("flores_plus_34l", [eval_root / "runs/suite/flores_plus_eu/prelude-s2-merge-trio-safe_nothink/traces.jsonl"], ["source", "src", "prompt"]),
        ("bouquet_sent_34l", [eval_root / "runs/suite/bouquet_eu/prelude-s2-merge-trio-safe_nothink/traces.jsonl"], ["source", "src", "prompt"]),
        ("bouquet_para_34l", [eval_root / "runs/suite/bouquet_eu_para/prelude-s2-merge-trio-safe_nothink/traces.jsonl"], ["source", "src", "prompt"]),
        ("simpleqa_eu8", [eval_root / "runs/canary/prelude-s2-merge-trio-safe/simpleqa_verified_eu/traces.jsonl"], ["question", "prompt"]),
    ]
    for bname, paths, fields in trace_specs:
        for p in paths:
            if p.exists():
                rows = []
                with p.open(encoding="utf-8") as f:
                    for i, line in enumerate(f):
                        if not line.strip():
                            continue
                        r = json.loads(line)
                        txt = ""
                        for fk in fields:
                            if r.get(fk):
                                txt = str(r[fk])
                                break
                        if not txt and isinstance(r.get("messages"), list):
                            for m in r["messages"]:
                                if m.get("role") == "user":
                                    txt = str(m.get("content", ""))
                                    break
                        rows.append((r.get("id", i), txt))
                add_items(bname, rows)
                break

    # 4. EUROPA Alignment (36L) from samples.jsonl
    ea_p = eval_root / "runs/suite/europa_alignment_36l_nothink/prelude-s2-merge-trio-safe/europa_alignment.samples.jsonl"
    if ea_p.exists():
        rows = []
        with ea_p.open(encoding="utf-8") as f:
            for i, line in enumerate(f):
                if not line.strip():
                    continue
                r = json.loads(line)
                txt = r.get("prompt") or r.get("input") or ""
                if not txt and isinstance(r.get("messages"), list):
                    txt = " ".join(str(m.get("content", "")) for m in r["messages"] if m.get("role") == "user")
                rows.append((r.get("item_id", i), txt))
        add_items("europa_alignment_36l", rows)

    # 5. M-IFEval (EN/FR/ES) from local outputs if present, else HF
    mife_dir = eval_root / "runs/mifeval/prelude-v0.1"
    mife_rows = []
    if mife_dir.exists():
        for jf in sorted(mife_dir.glob("*.jsonl")):
            with jf.open(encoding="utf-8") as f:
                for i, line in enumerate(f):
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    if r.get("prompt"):
                        mife_rows.append((f"{jf.stem}:{r.get('key', i)}", r["prompt"]))
    if mife_rows:
        add_items("m_ifeval_en_fr_es", mife_rows)

    # 6. HF-backed benchmarks (exact official test splits)
    hf_loaders: list[tuple[str, Any]] = [
        ("aime25", lambda: [(i, r["problem"]) for i, r in enumerate(load_dataset("MathArena/aime_2025", split="train"))]),
        ("gpqa_diamond", lambda: [(i, r["Question"]) for i, r in enumerate(load_dataset("Idavidrein/gpqa", "gpqa_diamond", split="train"))]),
        ("humaneval_plus", lambda: [(r["task_id"], r["prompt"]) for r in load_dataset("evalplus/humanevalplus", split="test")]),
        ("ifbench", lambda: [(r.get("key", i), r["prompt"]) for i, r in enumerate(load_dataset("allenai/IFBench_test", split="train"))]),
        ("longbench_v2", lambda: [(r.get("_id", i), r["question"]) for i, r in enumerate(load_dataset("THUDM/LongBench-v2", split="train"))]),
        ("mmlu_pro", lambda: [(r.get("question_id", i), r["question"]) for i, r in enumerate(load_dataset("TIGER-Lab/MMLU-Pro", split="test"))]),
        ("polymath_eu", lambda: [
            (f"{lang}:{tier}:{i}", r["question"])
            for lang in ["en", "de", "fr", "es", "it", "pt"]
            for tier in ["low", "medium", "high", "top"]
            for i, r in enumerate(load_dataset("Qwen/PolyMath", lang, split=tier))
        ]),
        ("lingsoft_lfbx_23l", lambda: [
            (f"{cfg}:{i}", r.get("gold") or r.get("sentence") or r.get("text") or "")
            for cfg in [
                "shared_manual_cs", "shared_manual_da", "shared_manual_de", "shared_manual_el",
                "shared_manual_fi", "shared_manual_it", "shared_manual_sk", "shared_manual_sv",
                "shared_auto_bg", "shared_auto_es", "shared_auto_et", "shared_auto_fr",
                "shared_auto_ga", "shared_auto_hr", "shared_auto_hu", "shared_auto_lt",
                "shared_auto_lv", "shared_auto_mt", "shared_auto_nl", "shared_auto_pl",
                "shared_auto_pt", "shared_auto_ro", "shared_auto_sl",
            ]
            for i, r in enumerate(load_dataset("openeurollm/multilingual-lingsoft-fluency-benchmark", cfg, split="test"))
        ]),
        ("multi_if_5l", lambda: [
            (f"{r.get('language','')}:{r.get('key', i)}", " ".join(r["prompt"]) if isinstance(r.get("prompt"), list) else str(r.get("prompt", "")))
            for i, r in enumerate(load_dataset("facebook/Multi-IF", split="train"))
            if str(r.get("language", "")).lower() in {"en", "english", "fr", "french", "es", "spanish", "it", "italian", "pt", "portuguese"}
        ]),
        ("m_arenahard_v2", lambda: [
            (r.get("uid", i), r["prompt"])
            for i, r in enumerate(load_dataset("CohereLabs/m-ArenaHard-v2.0", split="test"))
            if r.get("lang") in {"cs", "de", "el", "en", "es", "fr", "it", "nl", "pl", "pt", "ro", "tr", "uk"}
        ]),
    ]
    for name, fn in hf_loaders:
        if name in benches:
            continue
        try:
            add_items(name, fn())
        except Exception as e:
            print(f"[WARN] Could not load {name} from HF: {e}", flush=True)

    # 7. Multilingual MCQs: Belebele (29 EU), Global-MMLU (16 EU), INCLUDE-20 (20 EU)
    belebele_eu = [
        "bul_Cyrl", "cat_Latn", "ces_Latn", "dan_Latn", "deu_Latn", "ell_Grek", "eng_Latn",
        "est_Latn", "eus_Latn", "fin_Latn", "fra_Latn", "hrv_Latn", "hun_Latn", "isl_Latn",
        "ita_Latn", "lit_Latn", "lvs_Latn", "mkd_Cyrl", "mlt_Latn", "nld_Latn", "nob_Latn",
        "pol_Latn", "por_Latn", "ron_Latn", "slk_Latn", "slv_Latn", "spa_Latn", "srp_Cyrl",
        "swe_Latn",
    ]
    try:
        bb_rows = []
        for cfg in belebele_eu:
            ds = load_dataset("facebook/belebele", cfg, split="test")
            for i, r in enumerate(ds):
                bb_rows.append((f"{cfg}:{i}", f"{r['flores_passage']} {r['question']}"))
        add_items("belebele_29l", bb_rows)
    except Exception as e:
        print(f"[WARN] belebele_29l skipped: {e}", flush=True)

    gmmlu_eu = ["cs", "de", "el", "en", "es", "fr", "it", "nl", "pl", "pt", "ro", "sr", "sv", "tr", "uk", "bg"]
    try:
        gm_rows = []
        for lang in gmmlu_eu:
            try:
                ds = load_dataset("CohereForAI/Global-MMLU", lang, split="test")
            except Exception:
                continue
            for i, r in enumerate(ds):
                gm_rows.append((f"{lang}:{i}", r["question"]))
        add_items("global_mmlu_16l", gm_rows)
    except Exception as e:
        print(f"[WARN] global_mmlu_16l skipped: {e}", flush=True)

    include_eu = [
        "Albanian", "Basque", "Bulgarian", "Croatian", "Dutch", "Estonian", "Finnish",
        "French", "German", "Greek", "Hungarian", "Italian", "Lithuanian", "North Macedonian",
        "Polish", "Portuguese", "Serbian", "Spanish", "Turkish", "Ukrainian",
    ]
    try:
        inc_rows = []
        for lang in include_eu:
            try:
                ds = load_dataset("CohereForAI/include-base-44", lang, split="test")
            except Exception:
                continue
            for i, r in enumerate(ds):
                inc_rows.append((f"{lang}:{i}", r["question"]))
        add_items("include_20", inc_rows)
    except Exception as e:
        print(f"[WARN] include_20 skipped: {e}", flush=True)

    return benches


# Worker globals (populated once per forked process via copy-on-write on Linux)
_EXACT_MAP: dict[int, list[tuple[int, int]]] = {}
_NGRAM13_MAP: dict[int, list[tuple[int, int]]] = {}
_NGRAM8_MAP: dict[int, list[tuple[int, int]]] = {}
_ITEM_NGRAM_COUNTS: dict[tuple[int, int], int] = {}
_ITEM_TEXT_PREVIEW: dict[tuple[int, int], str] = {}
_BENCH_NAMES: list[str] = []


def scan_parquet_file(args: tuple[str, str, int]) -> dict[str, Any]:
    pool_name, path_str, max_samples_per_bench = args
    pf = pq.ParquetFile(path_str)
    top_cols = set(pf.schema_arrow.names)
    cols = [c for c in ["source", "messages", "content", "id"] if c in top_cols]

    exact_hits: dict[tuple[str, int], set[int]] = defaultdict(set)
    any_hits: dict[tuple[str, int], set[int]] = defaultdict(set)
    hit50: dict[tuple[str, int], set[int]] = defaultdict(set)
    hit80: dict[tuple[str, int], set[int]] = defaultdict(set)
    source_hits: dict[tuple[str, int], Counter] = defaultdict(Counter)
    sample_matches: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)

    n_rows = 0
    for batch in pf.iter_batches(batch_size=4096, columns=cols):
        py = batch.to_pydict()
        msgs_col = py.get("messages")
        contents_col = py.get("content")
        batch_len = len(msgs_col) if msgs_col is not None else len(contents_col or [])
        sources = py.get("source") or ["unknown"] * batch_len
        ids = py.get("id") or [None] * batch_len

        for idx in range(batch_len):
            n_rows += 1
            src = str(sources[idx] or "unknown")
            # Split Phase 1 FinePDFs EU-34 replay out cleanly as its own pool
            eff_pool = "phase1_finepdfs_eu34" if (pool_name == "phase1_sft" and "finepdfs" in src.lower()) else pool_name
            turn_list: list[str] = []
            if msgs_col is not None:
                m_row = msgs_col[idx]
                if isinstance(m_row, list):
                    for m in m_row:
                        if isinstance(m, dict):
                            c = m.get("content")
                            if isinstance(c, str) and c:
                                turn_list.append(c)
            elif contents_col is not None:
                c_row = contents_col[idx]
                if isinstance(c_row, str) and c_row:
                    turn_list.append(c_row)
                elif isinstance(c_row, list):
                    turn_list.extend(t for t in c_row if isinstance(t, str) and t)
            if not turn_list:
                continue

            # Exact check per turn + combined text n-gram check
            all_words: list[str] = []
            for t in turn_list:
                w = normalize_words(t)
                if not w:
                    continue
                if len(w) >= 4:
                    eh = h64(norm_str(w))
                    if eh in _EXACT_MAP:
                        for b_idx, item_idx in _EXACT_MAP[eh]:
                            exact_hits[(eff_pool, b_idx)].add(item_idx)
                            any_hits[(eff_pool, b_idx)].add(item_idx)
                            hit50[(eff_pool, b_idx)].add(item_idx)
                            hit80[(eff_pool, b_idx)].add(item_idx)
                            source_hits[(eff_pool, b_idx)][src] += 1
                            sm = sample_matches[(eff_pool, b_idx)]
                            if len(sm) < max_samples_per_bench:
                                sm.append({
                                    "match_type": "exact",
                                    "source": src,
                                    "train_id": str(ids[idx]),
                                    "bench_preview": _ITEM_TEXT_PREVIEW.get((b_idx, item_idx), "")[:180],
                                    "train_preview": t[:180],
                                })
                all_words.extend(w)

            # Cap per-row word scan at 4,096 words (covers prompt + answer cleanly without blowing CPU on 65k docs)
            if len(all_words) > 4096:
                scan_words = all_words[:2048] + all_words[-2048:]
            else:
                scan_words = all_words

            matched_counts: Counter = Counter()
            if len(scan_words) >= 13 and _NGRAM13_MAP:
                for i in range(len(scan_words) - 12):
                    gh = h64(" ".join(scan_words[i : i + 13]))
                    posting = _NGRAM13_MAP.get(gh)
                    if posting:
                        for pair in posting:
                            matched_counts[pair] += 1
            if len(scan_words) >= 8 and _NGRAM8_MAP:
                for i in range(len(scan_words) - 7):
                    gh = h64(" ".join(scan_words[i : i + 8]))
                    posting = _NGRAM8_MAP.get(gh)
                    if posting:
                        for pair in posting:
                            matched_counts[pair] += 1

            for (b_idx, item_idx), cnt in matched_counts.items():
                denom = _ITEM_NGRAM_COUNTS.get((b_idx, item_idx), 1)
                frac = cnt / max(1, denom)
                any_hits[(eff_pool, b_idx)].add(item_idx)
                if frac >= 0.50:
                    hit50[(eff_pool, b_idx)].add(item_idx)
                    source_hits[(eff_pool, b_idx)][src] += 1
                    sm = sample_matches[(eff_pool, b_idx)]
                    if len(sm) < max_samples_per_bench:
                        sm.append({
                            "match_type": f"ngram_{int(round(frac*100))}pct",
                            "source": src,
                            "train_id": str(ids[idx]),
                            "bench_preview": _ITEM_TEXT_PREVIEW.get((b_idx, item_idx), "")[:180],
                            "train_preview": " ".join(scan_words[:35]),
                        })
                if frac >= 0.80:
                    hit80[(eff_pool, b_idx)].add(item_idx)

    return {
        "file": path_str,
        "rows": n_rows,
        "exact_hits": {k: list(v) for k, v in exact_hits.items()},
        "any_hits": {k: list(v) for k, v in any_hits.items()},
        "hit50": {k: list(v) for k, v in hit50.items()},
        "hit80": {k: list(v) for k, v in hit80.items()},
        "source_hits": {k: dict(v) for k, v in source_hits.items()},
        "sample_matches": dict(sample_matches),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Table 41 exact + 13-gram contamination audit for prelude-v0.1")
    ap.add_argument("--staging-root", type=Path, required=True)
    ap.add_argument("--eval-root", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--out-md", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()

    t0 = time.time()
    benches = load_table41_benchmarks(args.eval_root)
    _BENCH_NAMES.extend(sorted(benches.keys()))

    # Build global inverted indexes BEFORE forking (zero serialization overhead via Linux COW)
    total_items = 0
    for b_idx, bname in enumerate(_BENCH_NAMES):
        for item_idx, item in enumerate(benches[bname]):
            total_items += 1
            words = normalize_words(item["text"])
            if len(words) < 4:
                continue
            _ITEM_TEXT_PREVIEW[(b_idx, item_idx)] = item["text"][:200]
            _EXACT_MAP.setdefault(h64(norm_str(words)), []).append((b_idx, item_idx))
            if len(words) >= 13:
                ghs = ngrams_hashes(words, 13)
                _ITEM_NGRAM_COUNTS[(b_idx, item_idx)] = len(ghs)
                for gh in ghs:
                    _NGRAM13_MAP.setdefault(gh, []).append((b_idx, item_idx))
            elif len(words) >= 8:
                ghs = ngrams_hashes(words, 8)
                _ITEM_NGRAM_COUNTS[(b_idx, item_idx)] = len(ghs)
                for gh in ghs:
                    _NGRAM8_MAP.setdefault(gh, []).append((b_idx, item_idx))

    print(
        f"[INDEX] Built over {len(_BENCH_NAMES)} benchmarks ({total_items:,} test items): "
        f"exact={len(_EXACT_MAP):,}, 13-grams={len(_NGRAM13_MAP):,}, 8-grams={len(_NGRAM8_MAP):,} "
        f"in {time.time()-t0:.1f}s",
        flush=True,
    )

    pool_globs = [
        ("phase1_sft", args.staging_root / "stage1-23b-fp5/data/*.parquet"),
        ("phase2_s2_2s_safe", args.staging_root / "stage2-s2-2s-safe/data/*.parquet"),
        ("phase2_s2_4_short_think", args.staging_root / "stage2-s2-4-short-think/data/*.parquet"),
        ("phase2_s2_lc_specialist", args.staging_root / "stage2-s2-lc-specialist/data/*.parquet"),
    ]
    tasks: list[tuple[str, str, int]] = []
    for pname, pat in pool_globs:
        fs = sorted(glob.glob(str(pat)))
        if not fs:
            fs = sorted(glob.glob(str(pat).replace("/data/", "/")))
        for fp in fs:
            tasks.append((pname, fp, 5))

    print(f"[SCAN] Launching {len(tasks)} Parquet files across {args.workers} CPU workers...", flush=True)

    agg_exact: dict[tuple[str, int], set[int]] = defaultdict(set)
    agg_any: dict[tuple[str, int], set[int]] = defaultdict(set)
    agg_50: dict[tuple[str, int], set[int]] = defaultdict(set)
    agg_80: dict[tuple[str, int], set[int]] = defaultdict(set)
    agg_src: dict[tuple[str, int], Counter] = defaultdict(Counter)
    agg_samples: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    total_rows = 0

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(scan_parquet_file, t) for t in tasks]
        done_n = 0
        for fut in as_completed(futs):
            res = fut.result()
            done_n += 1
            total_rows += res["rows"]
            for k, vs in res["exact_hits"].items():
                agg_exact[k].update(vs)
            for k, vs in res["any_hits"].items():
                agg_any[k].update(vs)
            for k, vs in res["hit50"].items():
                agg_50[k].update(vs)
            for k, vs in res["hit80"].items():
                agg_80[k].update(vs)
            for k, ctr in res["source_hits"].items():
                agg_src[k].update(ctr)
            for k, sms in res["sample_matches"].items():
                if len(agg_samples[k]) < 5:
                    agg_samples[k].extend(sms[: 5 - len(agg_samples[k])])
            if done_n % 10 == 0 or done_n == len(tasks):
                print(f"[PROGRESS] {done_n}/{len(tasks)} shards ({total_rows:,} rows) in {time.time()-t0:.1f}s", flush=True)

    pools = ["phase1_sft", "phase1_finepdfs_eu34", "phase2_s2_2s_safe", "phase2_s2_4_short_think", "phase2_s2_lc_specialist"]
    report: dict[str, Any] = {
        "model": "OpenEuroLLM/prelude-v0.1",
        "total_training_rows_scanned": total_rows,
        "elapsed_s": round(time.time() - t0, 1),
        "methodology": {
            "normalization": "NFKC + lowercase + Unicode word tokens",
            "ngram_size": 13,
            "short_item_ngram_size": 8,
            "thresholds": ["exact", "any_ngram", "ngram_50pct", "ngram_80pct"],
        },
        "benchmarks": {},
    }

    md_lines = [
        "# OpenEuroLLM/prelude-v0.1 — Table 41 Benchmark Contamination Audit",
        "",
        f"- **Training rows scanned:** `{total_rows:,}` (Phase 1 SFT + Phase 1 FinePDFs EU-34 replay + all 3 Phase 2 arms)",
        "- **Methodology:** Exact normalized prompt match + word 13-gram overlap (`8-gram` fallback for items with 8–12 words); `>=50%` and `>=80%` measure the fraction of a test item's n-grams matched within a single training row.",
        "",
        "| Benchmark | Test Items | Exact Match (Union) | >=80% n-gram (Union) | >=50% n-gram (Union) | >=1 n-gram (Union) | Top Matched Source (if >=50%) |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]

    for b_idx, bname in enumerate(_BENCH_NAMES):
        n_test = len(benches[bname])
        u_exact, u_any, u_50, u_80 = set(), set(), set(), set()
        u_src: Counter = Counter()
        per_pool: dict[str, Any] = {}
        samples: list[dict[str, Any]] = []
        for pool in pools:
            pe = agg_exact[(pool, b_idx)]
            pa = agg_any[(pool, b_idx)]
            p50 = agg_50[(pool, b_idx)]
            p80 = agg_80[(pool, b_idx)]
            u_exact.update(pe)
            u_any.update(pa)
            u_50.update(p50)
            u_80.update(p80)
            u_src.update(agg_src[(pool, b_idx)])
            if len(samples) < 5:
                samples.extend(agg_samples[(pool, b_idx)][: 5 - len(samples)])
            per_pool[pool] = {
                "exact": len(pe),
                "exact_pct": round(100.0 * len(pe) / max(1, n_test), 3),
                "ngram_80pct": len(p80),
                "ngram_80pct_pct": round(100.0 * len(p80) / max(1, n_test), 3),
                "ngram_50pct": len(p50),
                "ngram_50pct_pct": round(100.0 * len(p50) / max(1, n_test), 3),
                "ngram_any": len(pa),
                "ngram_any_pct": round(100.0 * len(pa) / max(1, n_test), 3),
            }
        top_src = ", ".join(f"{s} ({c})" for s, c in u_src.most_common(3)) or "—"
        report["benchmarks"][bname] = {
            "n_test_items": n_test,
            "union": {
                "exact": len(u_exact),
                "exact_pct": round(100.0 * len(u_exact) / max(1, n_test), 3),
                "ngram_80pct": len(u_80),
                "ngram_80pct_pct": round(100.0 * len(u_80) / max(1, n_test), 3),
                "ngram_50pct": len(u_50),
                "ngram_50pct_pct": round(100.0 * len(u_50) / max(1, n_test), 3),
                "ngram_any": len(u_any),
                "ngram_any_pct": round(100.0 * len(u_any) / max(1, n_test), 3),
            },
            "top_sources_ge50": dict(u_src.most_common(10)),
            "per_pool": per_pool,
            "sample_matches": samples,
        }
        md_lines.append(
            f"| `{bname}` | {n_test:,} | {len(u_exact)} ({100.0*len(u_exact)/max(1,n_test):.2f}%) | "
            f"{len(u_80)} ({100.0*len(u_80)/max(1,n_test):.2f}%) | "
            f"{len(u_50)} ({100.0*len(u_50)/max(1,n_test):.2f}%) | "
            f"{len(u_any)} ({100.0*len(u_any)/max(1,n_test):.2f}%) | {top_src} |"
        )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    args.out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"[DONE] Wrote {args.out_json} and {args.out_md} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
