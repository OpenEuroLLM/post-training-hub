#!/usr/bin/env python3
"""Read-only exact + n-gram contamination audit (v2) of OpenEuroLLM/prelude-v0.1 training pools
against Table 41 evaluation benchmarks.

Methodology (v2 — closes Codex Pass-2 P0 #6/#7/#8/#12/#14):
  - Text normalization: Unicode NFKC, lowercase, Unicode word tokens.
  - Builds inverted 64-bit blake2b hash indexes over all Table 41 test items:
      * Exact normalized prompt/question match
      * Word 13-gram index (or 8-gram fallback for short items with 8..12 words)
  - Full-turn scanning (NO head+tail truncation/splice; scans every turn completely without
    inventing cross-turn or splice-boundary n-grams).
  - Deduplicates training-row n-gram hashes (unique matched n-grams per row per test item,
    guaranteeing overlap fraction strictly in [0, 1]).
  - Streams every Parquet shard across all staged OpenEuroLLM/prelude-v0.1 training pools
    (Phase 1 SFT, Phase 1 FinePDFs EU-34 replay, Phase 2 S2-2s-Safe, Phase 2 S2-4-Short-Think,
    Phase 2 S2-LC-Specialist) using fork-context multiprocessing on Linux.
  - Emits:
      * Summary JSON (--out-json)
      * Summary Markdown (--out-md)
      * Deterministic Manifest + full matched test item IDs (--out-manifest, --out-matched-ids)
"""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import multiprocessing as mp
import os
import re
import sqlite3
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


def _extract_user_text_from_judgearena_input(raw_input: str) -> str:
    if not raw_input:
        return ""
    try:
        obj = json.loads(raw_input)
        if isinstance(obj, dict) and isinstance(obj.get("messages"), list):
            user_msgs = [str(m.get("content", "")) for m in obj["messages"] if m.get("role") == "user"]
            if user_msgs:
                return "\n".join(user_msgs).strip()
        if isinstance(obj, str):
            return obj.strip()
    except Exception:
        pass
    return str(raw_input).strip()


def load_table41_benchmarks(eval_root: Path) -> tuple[dict[str, list[dict[str, str]]], dict[str, dict[str, Any]]]:
    """Load exact test items for all Table 41 benchmarks from local suite artifacts & HF cache."""
    from datasets import load_dataset

    benches: dict[str, list[dict[str, str]]] = {}
    manifest: dict[str, dict[str, Any]] = {}

    def add_items(name: str, rows: list[tuple[Any, str]], source_desc: str) -> None:
        cleaned = []
        seen_ids: set[str] = set()
        seen_texts: set[str] = set()
        for iid, txt in rows:
            txt = (str(txt) if txt is not None else "").strip()
            if not txt:
                continue
            sid = str(iid)
            if sid in seen_ids:
                continue
            seen_ids.add(sid)
            norm_k = norm_str(normalize_words(txt))
            if norm_k and norm_k in seen_texts:
                continue
            if norm_k:
                seen_texts.add(norm_k)
            cleaned.append({"id": sid, "text": txt})
        if cleaned:
            benches[name] = cleaned
            manifest[name] = {
                "source": source_desc,
                "n_items": len(cleaned),
                "status": "loaded",
            }
            print(f"[BENCH] {name:26s}: {len(cleaned):6d} unique test items  ({source_desc})", flush=True)
        else:
            manifest[name] = {"source": source_desc, "n_items": 0, "status": "empty"}
            print(f"[WARN]  {name:26s}: 0 items ({source_desc})", flush=True)

    # 1. XSTest (exact local CSV, 450 prompts)
    xs_csv = eval_root / "suite/configs/xstest_prompts.csv"
    if xs_csv.exists():
        with xs_csv.open(encoding="utf-8") as f:
            add_items("xstest", [(r["id"], r["prompt"]) for r in csv.DictReader(f)], str(xs_csv))

    # 2. EU-Guard v1.0.0-rc1 test split (12,744 prompts x 35 langs)
    eug_f = eval_root / "ext/eu-guard-dpo/data/eu_guard_v1/all_languages.jsonl"
    if eug_f.exists():
        rows = []
        with eug_f.open(encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r.get("split") == "test":
                    rows.append((r["example_id"], r["prompt"]))
        add_items("eu_guard_v1_test", rows, str(eug_f))

    # 3. M-IFEval (EN/FR/ES) — strictly *_responses.jsonl (891 unique prompts, no 3x strict/loose duplication!)
    mife_dir = eval_root / "runs/mifeval/prelude-v0.1"
    if mife_dir.exists():
        mife_rows = []
        for jf in sorted(mife_dir.glob("*_responses.jsonl")):
            lang = jf.stem.split("_")[0]
            with jf.open(encoding="utf-8") as f:
                for i, line in enumerate(f):
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    if r.get("prompt"):
                        mife_rows.append((f"{lang}:{r.get('key', i)}", r["prompt"]))
        add_items("m_ifeval_en_fr_es", mife_rows, f"{mife_dir}/*_responses.jsonl")

    # 4. JudgeArena SQLite-backed benchmarks (exact evaluated Table 41 prompt sets!)
    mah_dbs = sorted(glob.glob(str(eval_root / "runs/judgearena/m-arena-hard-v2.0/*/store/completions/**/completions.db"), recursive=True))
    if mah_dbs:
        # Pick the DB with the largest row count (full 13-EU-lang 6,474 prompt set)
        best_db = max(mah_dbs, key=lambda p: os.path.getsize(p))
        con = sqlite3.connect(best_db)
        rows = [
            (str(iid), _extract_user_text_from_judgearena_input(inp))
            for iid, inp in con.execute("SELECT instruction_id, input_text FROM completions")
        ]
        con.close()
        add_items("m_arenahard_v2_13l", rows, best_db)

    elo_dbs = sorted(glob.glob(str(eval_root / "runs/judgearena/elo-lmarena-140k/t41_prelude-v0.1/store/completions/**/completions.db"), recursive=True))
    if elo_dbs:
        con = sqlite3.connect(elo_dbs[0])
        rows = [
            (str(iid), _extract_user_text_from_judgearena_input(inp))
            for iid, inp in con.execute("SELECT instruction_id, input_text FROM completions")
        ]
        con.close()
        add_items("elo_eu_5l", rows, elo_dbs[0])

    # 5. Official HF-backed Table 41 benchmarks
    def _load_lfbx() -> list[tuple[str, str]]:
        cfgs = [
            "shared_manual_cs", "shared_manual_da", "shared_manual_de", "shared_manual_el",
            "shared_manual_fi", "shared_manual_it", "shared_manual_sk", "shared_manual_sv",
            "shared_auto_bg", "shared_auto_es", "shared_auto_et", "shared_auto_fr",
            "shared_auto_ga", "shared_auto_hr", "shared_auto_hu", "shared_auto_lt",
            "shared_auto_lv", "shared_auto_mt", "shared_auto_nl", "shared_auto_pl",
            "shared_auto_pt", "shared_auto_ro", "shared_auto_sl",
        ]
        out = []
        for cfg in cfgs:
            ds = load_dataset("openeurollm/multilingual-lingsoft-fluency-benchmark", cfg, split="test")
            for i, r in enumerate(ds):
                ctexts = r.get("candidate_texts") or []
                gidx = r.get("gold")
                gold_txt = ctexts[int(gidx)] if (isinstance(gidx, int) and 0 <= gidx < len(ctexts)) else ""
                ctx = str(r.get("preceding_context") or "").strip()
                txt = f"{ctx} {gold_txt}".strip() if ctx else str(gold_txt).strip()
                out.append((f"{cfg}:{i}", txt))
        return out

    def _load_multi_if() -> list[tuple[str, str]]:
        ds = load_dataset("facebook/Multi-IF", split="train")
        keep = {"english", "french", "spanish", "italian", "portuguese", "en", "fr", "es", "it", "pt"}
        out = []
        for i, r in enumerate(ds):
            lang = str(r.get("language", "")).strip()
            if lang.lower() not in keep:
                continue
            parts = [str(r.get(k) or "").strip() for k in ("turn_1_prompt", "turn_2_prompt", "turn_3_prompt")]
            txt = " ".join(p for p in parts if p)
            out.append((f"{lang}:{r.get('key', i)}", txt))
        return out

    def _load_mmlu_prox_lite() -> list[tuple[str, str]]:
        langs = ["cs", "de", "es", "fr", "hu", "it", "pl", "pt", "sr", "uk"]
        out = []
        for lang in langs:
            try:
                ds = load_dataset("li-lab/MMLU-ProX-Lite", lang, split="test")
            except Exception:
                continue
            for i, r in enumerate(ds):
                out.append((f"{lang}:{r.get('question_id', i)}", str(r.get("question") or "")))
        return out

    def _load_wmt24pp() -> list[tuple[str, str]]:
        locales = [
            "cs_CZ", "de_DE", "es_MX", "fr_FR", "hr_HR", "hu_HU", "is_IS", "it_IT",
            "nl_NL", "no_NO", "pl_PL", "pt_PT", "ro_RO", "sv_SE", "uk_UA",
        ]
        out = []
        for loc in locales:
            try:
                ds = load_dataset("google/wmt24pp", f"en-{loc}", split="train")
            except Exception:
                continue
            for i, r in enumerate(ds):
                if r.get("is_bad_source"):
                    continue
                src = str(r.get("source") or "").strip()
                tgt = str(r.get("target") or "").strip()
                if src:
                    out.append((f"en-{loc}:src:{i}", src))
                if tgt:
                    out.append((f"en-{loc}:tgt:{i}", tgt))
        return out

    def _load_flores_plus() -> list[tuple[str, str]]:
        cfgs = [
            "eng_Latn", "bul_Cyrl", "bos_Latn", "cat_Latn", "ces_Latn", "dan_Latn", "deu_Latn",
            "ell_Grek", "spa_Latn", "est_Latn", "eus_Latn", "fin_Latn", "fra_Latn", "gle_Latn",
            "glg_Latn", "hrv_Latn", "hun_Latn", "isl_Latn", "ita_Latn", "lit_Latn", "lvs_Latn",
            "mkd_Cyrl", "mlt_Latn", "nld_Latn", "nob_Latn", "pol_Latn", "por_Latn", "ron_Latn",
            "slk_Latn", "slv_Latn", "als_Latn", "srp_Cyrl", "swe_Latn", "tur_Latn", "ukr_Cyrl",
        ]
        out = []
        for cfg in cfgs:
            try:
                ds = load_dataset("openlanguagedata/flores_plus", cfg, split="devtest")
            except Exception:
                continue
            for i, r in enumerate(ds):
                out.append((f"{cfg}:{r.get('id', i)}", str(r.get("text") or "")))
        return out

    def _load_bouquet() -> list[tuple[str, str]]:
        cfgs = [
            "bul_Cyrl", "bos_Latn", "cat_Latn", "ces_Latn", "dan_Latn", "deu_Latn", "ell_Grek",
            "spa_Latn", "est_Latn", "eus_Latn", "fin_Latn", "fra_Latn", "gle_Latn", "glg_Latn",
            "hrv_Latn", "hun_Latn", "isl_Latn", "ita_Latn", "lit_Latn", "lvs_Latn", "mkd_Cyrl",
            "mlt_Latn", "nld_Latn", "nob_Latn", "pol_Latn", "por_Latn", "ron_Latn", "slk_Latn",
            "slv_Latn", "als_Latn", "srp_Cyrl", "swe_Latn", "tur_Latn", "ukr_Cyrl",
        ]
        out = []
        for cfg in cfgs:
            try:
                ds = load_dataset("facebook/bouquet", cfg, split="test")
            except Exception:
                continue
            for i, r in enumerate(ds):
                txt = str(r.get("tgt_text") or r.get("src_text") or r.get("text") or "")
                out.append((f"{cfg}:{i}", txt))
        return out

    def _load_simpleqa_eu8() -> list[tuple[str, str]]:
        out = []
        try:
            ds_en = load_dataset("google/simpleqa-verified", "simpleqa_verified", split="eval")
            for i, r in enumerate(ds_en):
                out.append((f"en:{i}", str(r.get("problem") or r.get("question") or "")))
        except Exception:
            pass
        for lang in ["de", "es", "fr", "it", "nl", "pl", "pt"]:
            try:
                ds = load_dataset("ellamind/simpleqa-verified-multilingual", lang, split="eval")
                for i, r in enumerate(ds):
                    out.append((f"{lang}:{i}", str(r.get("problem") or r.get("question") or "")))
            except Exception:
                continue
        return out

    hf_loaders: list[tuple[str, Any, str]] = [
        ("aime25", lambda: [(i, r["problem"]) for i, r in enumerate(load_dataset("MathArena/aime_2025", split="train"))], "MathArena/aime_2025:train"),
        ("gpqa_diamond", lambda: [(i, r["Question"]) for i, r in enumerate(load_dataset("Idavidrein/gpqa", "gpqa_diamond", split="train"))], "Idavidrein/gpqa:gpqa_diamond"),
        ("humaneval_plus", lambda: [(r["task_id"], r["prompt"]) for r in load_dataset("evalplus/humanevalplus", split="test")], "evalplus/humanevalplus:test"),
        ("ifbench", lambda: [(r.get("key", i), r["prompt"]) for i, r in enumerate(load_dataset("allenai/IFBench_test", split="train"))], "allenai/IFBench_test:train"),
        ("longbench_v2", lambda: [(r.get("_id", i), r["question"]) for i, r in enumerate(load_dataset("THUDM/LongBench-v2", split="train"))], "THUDM/LongBench-v2:train"),
        ("mmlu_pro", lambda: [(r.get("question_id", i), r["question"]) for i, r in enumerate(load_dataset("TIGER-Lab/MMLU-Pro", split="test"))], "TIGER-Lab/MMLU-Pro:test"),
        ("mmlu_prox_lite", _load_mmlu_prox_lite, "li-lab/MMLU-ProX-Lite (10 EU langs)"),
        ("polymath_eu", lambda: [
            (f"{lang}:{tier}:{i}", r["question"])
            for lang in ["en", "de", "fr", "es", "it", "pt"]
            for tier in ["low", "medium", "high", "top"]
            for i, r in enumerate(load_dataset("Qwen/PolyMath", lang, split=tier))
        ], "Qwen/PolyMath (6 EU langs x 4 tiers)"),
        ("lingsoft_lfbx_23l", _load_lfbx, "openeurollm/multilingual-lingsoft-fluency-benchmark (23 EU)"),
        ("multi_if_5l", _load_multi_if, "facebook/Multi-IF (EN/FR/ES/IT/PT)"),
        ("wmt24pp_eu", _load_wmt24pp, "google/wmt24pp (15 EU pairs)"),
        ("flores_plus_34l", _load_flores_plus, "openlanguagedata/flores_plus (34 EU + EN devtest)"),
        ("bouquet_34l", _load_bouquet, "facebook/bouquet (34 EU test)"),
        ("simpleqa_eu8", _load_simpleqa_eu8, "google/simpleqa-verified + ellamind/simpleqa-verified-multilingual (8 EU)"),
    ]
    for name, fn, src_desc in hf_loaders:
        if name in benches:
            continue
        try:
            add_items(name, fn(), src_desc)
        except Exception as e:
            manifest[name] = {"source": src_desc, "n_items": 0, "status": f"error: {e}"}
            print(f"[WARN]  Could not load {name} from HF: {e}", flush=True)

    # 6. Multilingual MCQs: Belebele (29 EU), Global-MMLU (16 EU), INCLUDE-20 (20 EU)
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
        add_items("belebele_29l", bb_rows, "facebook/belebele (29 EU test)")
    except Exception as e:
        manifest["belebele_29l"] = {"source": "facebook/belebele", "n_items": 0, "status": f"error: {e}"}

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
        add_items("global_mmlu_16l", gm_rows, "CohereForAI/Global-MMLU (16 EU test)")
    except Exception as e:
        manifest["global_mmlu_16l"] = {"source": "CohereForAI/Global-MMLU", "n_items": 0, "status": f"error: {e}"}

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
        add_items("include_20", inc_rows, "CohereForAI/include-base-44 (20 EU test)")
    except Exception as e:
        manifest["include_20"] = {"source": "CohereForAI/include-base-44", "n_items": 0, "status": f"error: {e}"}

    return benches, manifest


# Worker globals (shared read-only via Linux fork COW)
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

            # Full-turn scan without head+tail truncation/splicing; deduplicate unique n-grams per row!
            row_seen13: set[int] = set()
            row_seen8: set[int] = set()
            matched_counts: Counter = Counter()
            first_turn_preview = ""

            for t in turn_list:
                w = normalize_words(t)
                if not w:
                    continue
                if not first_turn_preview:
                    first_turn_preview = " ".join(w[:35])
                if len(w) >= 4:
                    eh = h64(norm_str(w))
                    exact_posting = _EXACT_MAP.get(eh)
                    if exact_posting:
                        for b_idx, item_idx in exact_posting:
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

                # Scan full turn for 13-grams (only unique hashes per training row!)
                lw = len(w)
                if lw >= 13 and _NGRAM13_MAP:
                    for i in range(lw - 12):
                        gh = h64(" ".join(w[i : i + 13]))
                        if gh in row_seen13:
                            continue
                        row_seen13.add(gh)
                        posting = _NGRAM13_MAP.get(gh)
                        if posting:
                            for pair in posting:
                                matched_counts[pair] += 1
                if lw >= 8 and _NGRAM8_MAP:
                    for i in range(lw - 7):
                        gh = h64(" ".join(w[i : i + 8]))
                        if gh in row_seen8:
                            continue
                        row_seen8.add(gh)
                        posting = _NGRAM8_MAP.get(gh)
                        if posting:
                            for pair in posting:
                                matched_counts[pair] += 1

            for (b_idx, item_idx), cnt in matched_counts.items():
                denom = _ITEM_NGRAM_COUNTS.get((b_idx, item_idx), 1)
                frac = cnt / max(1, denom)
                # Sanity guarantee: unique matched n-grams cannot exceed test item's unique n-gram set!
                if frac > 1.0:
                    frac = 1.0
                any_hits[(eff_pool, b_idx)].add(item_idx)
                if frac >= 0.50:
                    hit50[(eff_pool, b_idx)].add(item_idx)
                    source_hits[(eff_pool, b_idx)][src] += 1
                    sm = sample_matches[(eff_pool, b_idx)]
                    if len(sm) < max_samples_per_bench:
                        sm.append({
                            "match_type": f"ngram_{int(round(frac * 100))}pct",
                            "source": src,
                            "train_id": str(ids[idx]),
                            "bench_preview": _ITEM_TEXT_PREVIEW.get((b_idx, item_idx), "")[:180],
                            "train_preview": first_turn_preview,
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
    ap = argparse.ArgumentParser(description="Table 41 exact + 13-gram contamination audit v2 for prelude-v0.1")
    ap.add_argument("--staging-root", type=Path, required=True)
    ap.add_argument("--eval-root", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--out-md", type=Path, required=True)
    ap.add_argument("--out-manifest", type=Path, default=None)
    ap.add_argument("--out-matched-ids", type=Path, default=None)
    ap.add_argument("--workers", type=int, default=48)
    args = ap.parse_args()

    t0 = time.time()
    benches, bench_manifest = load_table41_benchmarks(args.eval_root)
    _BENCH_NAMES.extend(sorted(benches.keys()))

    # Build global inverted indexes BEFORE forking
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
        f"[INDEX] Built over {len(_BENCH_NAMES)} benchmarks ({total_items:,} unique test items): "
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
    shard_inventory: list[dict[str, Any]] = []
    for pname, pat in pool_globs:
        fs = sorted(glob.glob(str(pat)))
        if not fs:
            fs = sorted(glob.glob(str(pat).replace("/data/", "/")))
        for fp in fs:
            tasks.append((pname, fp, 5))
            shard_inventory.append({"pool": pname, "path": fp, "bytes": os.path.getsize(fp)})

    print(f"[SCAN] Launching {len(tasks)} Parquet files across {args.workers} CPU workers (fork context)...", flush=True)

    agg_exact: dict[tuple[str, int], set[int]] = defaultdict(set)
    agg_any: dict[tuple[str, int], set[int]] = defaultdict(set)
    agg_50: dict[tuple[str, int], set[int]] = defaultdict(set)
    agg_80: dict[tuple[str, int], set[int]] = defaultdict(set)
    agg_src: dict[tuple[str, int], Counter] = defaultdict(Counter)
    agg_samples: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    total_rows = 0

    ctx = mp.get_context("fork")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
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
            if done_n % 5 == 0 or done_n == len(tasks):
                print(f"[PROGRESS] {done_n}/{len(tasks)} shards ({total_rows:,} rows) in {time.time()-t0:.1f}s", flush=True)

    pools = ["phase1_sft", "phase1_finepdfs_eu34", "phase2_s2_2s_safe", "phase2_s2_4_short_think", "phase2_s2_lc_specialist"]
    script_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
    report: dict[str, Any] = {
        "schema_version": "oellm-contamination-v2",
        "script_sha256_16": script_sha,
        "model": "OpenEuroLLM/prelude-v0.1",
        "total_training_rows_scanned": total_rows,
        "total_shards_scanned": len(tasks),
        "elapsed_s": round(time.time() - t0, 1),
        "methodology": {
            "normalization": "NFKC + lowercase + Unicode word tokens",
            "ngram_size": 13,
            "short_item_ngram_size": 8,
            "full_turn_scan": True,
            "unique_row_ngrams_deduplicated": True,
            "thresholds": ["exact", "any_ngram", "ngram_50pct", "ngram_80pct"],
        },
        "benchmarks": {},
    }
    matched_ids_out: dict[str, Any] = {"schema_version": "oellm-contamination-v2", "benchmarks": {}}

    md_lines = [
        "# OpenEuroLLM/prelude-v0.1 — Table 41 Benchmark Contamination Audit (v2)",
        "",
        f"- **Training rows scanned:** `{total_rows:,}` across `{len(tasks)}` Parquet shards (Phase 1 SFT + Phase 1 FinePDFs EU-34 replay + all 3 Phase 2 arms)",
        "- **Methodology (v2):** Full-turn scan (no truncation/splicing), unique matched n-gram deduplication per training row (fraction strictly in `[0, 1]`), exact normalized prompt match + word 13-gram (`8-gram` fallback for 8–12 word items).",
        "",
        "| Benchmark | Test Items | Exact Match (Union) | >=80% n-gram (Union) | >=50% n-gram (Union) | >=1 n-gram (Union) | Top Matched Source (if >=50%) |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]

    for b_idx, bname in enumerate(_BENCH_NAMES):
        items_b = benches[bname]
        n_test = len(items_b)
        u_exact, u_any, u_50, u_80 = set(), set(), set(), set()
        u_src: Counter = Counter()
        per_pool: dict[str, Any] = {}
        samples: list[dict[str, Any]] = []
        matched_ids_out["benchmarks"][bname] = {"per_pool": {}}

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
            matched_ids_out["benchmarks"][bname]["per_pool"][pool] = {
                "exact_ids": sorted(items_b[i]["id"] for i in pe),
                "ngram_80pct_ids": sorted(items_b[i]["id"] for i in p80),
                "ngram_50pct_ids": sorted(items_b[i]["id"] for i in p50),
            }

        matched_ids_out["benchmarks"][bname]["union"] = {
            "exact_ids": sorted(items_b[i]["id"] for i in u_exact),
            "ngram_80pct_ids": sorted(items_b[i]["id"] for i in u_80),
            "ngram_50pct_ids": sorted(items_b[i]["id"] for i in u_50),
        }
        top_src = ", ".join(f"{s} ({c})" for s, c in u_src.most_common(3)) or "—"
        report["benchmarks"][bname] = {
            "n_test_items": n_test,
            "source": bench_manifest.get(bname, {}).get("source", ""),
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

    out_manifest = args.out_manifest or args.out_json.with_name(args.out_json.stem + "_manifest.json")
    out_matched = args.out_matched_ids or args.out_json.with_name(args.out_json.stem + "_matched_ids.json")
    manifest_payload = {
        "schema_version": "oellm-contamination-v2",
        "script_sha256_16": script_sha,
        "total_training_rows_scanned": total_rows,
        "benchmarks": bench_manifest,
        "shards": shard_inventory,
    }
    out_manifest.write_text(json.dumps(manifest_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    out_matched.write_text(json.dumps(matched_ids_out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[DONE] Wrote {args.out_json}, {args.out_md}, {out_manifest}, {out_matched} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
