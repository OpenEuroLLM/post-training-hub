#!/usr/bin/env python3
r"""Deterministic zero-GPU CPU cleaner for r03 (Dolci-EN 75% + EuroMultiSynth 25%).

Produces:
  1. `r03_raw_500m.parquet`   - Exact shuffled 500M-token slice of unmodified r03
                                preserving exact per-language token proportions (Exp 1A).
  2. `r03_clean_full.parquet` - Full CPU-cleaned r03 dataset (Exp 1B full pool).
  3. `r03_clean_500m.parquet` - Exact 500M-token slice of r03_clean_full preserving
                                75% dolci_en / 25% eu_synthetic across 33 clean EU
                                release languages (Exp 1B).
  4. `r03_clean_report.json`  - Full statistics, per-language breakdown, rule counts.
  5. `r03_clean_spotcheck_50.md` - 25 random dropped rows + 25 random kept EU rows
                                   across affected languages for human verification.
  6. Versioned HF-shareable release under `--release-dir` with `train.parquet`,
     `train_500m.parquet`, `manifest.json` (input/output SHA-256), `changelog.jsonl`,
     and `spotcheck_50.md`.

Deterministic CPU filter rules applied to `r03_clean_full`:
  R1. Drop non-release languages: Georgian (`ka` / `kat_Geor`) and Russian (`ru` / `rus_Cyrl`).
  R2. Quarantine Irish (`ga` / `gle_Latn`) due to Grade 1/5 gibberish & 66.5% prompt collapse.
  R3. Drop any row (EN or EU) containing `<unused\d+>` placeholder tokens.
  R4. Deterministic per-language Unicode script whitelist on non-code text of all non-EN EU rows:
      - Strip fenced code blocks (```...```), inline code spans (`...`), and URLs before checking.
      - Always-alien scripts (CJK, Kana, Hangul, Arabic, Hebrew, Devanagari & Indic, Thai,
        Lao, Tibetan, Myanmar, Georgian, Ethiopic, Armenian, Khmer, etc.) -> drop.
      - Cyrillic -> allowed ONLY for Cyrillic/bi-script EU languages (`bg`, `mk`, `sr`, `uk`).
        Any Cyrillic inside Latin-script EU languages -> drop.
      - Greek -> allowed ONLY for Greek (`el` / `ell_Grek`), EXCEPT isolated math/science
        Greek symbols (`αβγδεθλμπσωΔΣΩ` + common math letters `ηφψρτΓΘΛΦΨ` when appearing
        as single isolated symbols, NOT in 2+ Greek-letter runs and NOT flanked on both
        sides by Latin letters).
  R5. Preserve 75% `dolci_en` / 25% `eu_synthetic` balance without oversampling EU rows:
      downsample `dolci_en` smoothly (pinned seed) if its share exceeds 75% after EU drops.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import shutil
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

try:
    _HUB_ROOT = Path(__file__).resolve().parent.parent.parent
    if str(_HUB_ROOT) not in sys.path:
        sys.path.insert(0, str(_HUB_ROOT))
    from oellm_hub.languages import is_supported_language, load_target_languages, validate_languages
except Exception:
    is_supported_language = None  # type: ignore
    load_target_languages = None  # type: ignore
    validate_languages = None  # type: ignore

# ---------------------------------------------------------------------------
# Language sets & deterministic Unicode script whitelist
# (derived from canonical OpenEuroLLM `configs/target-languages.yaml` when available)
# ---------------------------------------------------------------------------

EXCLUDED_NON_RELEASE_LANGS = {"ka", "kat_Geor", "ru", "rus_Cyrl"}
QUARANTINED_LANGS = {"ga", "gle_Latn"}
if load_target_languages is not None:
    _CAT = load_target_languages()
    CYRILLIC_ALLOWED_LANGS = {
        code
        for e in _CAT.entries
        if "Cyrl" in e.scripts
        for code in (e.iso_639_1, e.iso_639_3, *e.script_codes)
        if code
    }
    GREEK_ALLOWED_LANGS = {
        code
        for e in _CAT.entries
        if "Grek" in e.scripts
        for code in (e.iso_639_1, e.iso_639_3, *e.script_codes)
        if code
    }
else:
    CYRILLIC_ALLOWED_LANGS = {
        "bg", "bul_Cyrl",
        "mk", "mkd_Cyrl",
        "sr", "srp_Cyrl", "srp_Latn",
        "uk", "ukr_Cyrl",
    }
    GREEK_ALLOWED_LANGS = {"el", "ell_Grek"}
SPOTCHECK_AFFECTED_LANGS = ("el", "sl", "mt", "sk", "hu", "lt", "cs", "lv")

# Allowed isolated math Greek characters outside `el` (non-accented single math symbols).
# Matches the prompt whitelist αβγδεθλμπσωΔΣΩ plus standard physics/math letters
# (never accented vowels like άέήίόύώ and never Greek omicron ο which causes intra-word glitches).
ALLOWED_ISOLATED_MATH_GREEK = frozenset("αβγδεθλμπσωΔΣΩηφψρτΓΘΛΦΨµ")

RE_UNUSED_TOKEN = re.compile(r"<unused\d+>")
RE_FENCED_CODE = re.compile(r"```[\s\S]*?```")
RE_INLINE_CODE = re.compile(r"`[^`\n]+`")
RE_URL = re.compile(r"https?://\S+")

# Script regexes (applied ONLY after stripping code blocks & URLs)
RE_SCRIPT_BUCKETS: list[tuple[str, re.Pattern[str]]] = [
    ("cjk", re.compile(r"[\u3400-\u4DBF\u4E00-\u9FFF\uF900-\uFAFF\U00020000-\U0002A6DF]")),
    ("kana", re.compile(r"[\u3040-\u309F\u30A0-\u30FF\uFF65-\uFF9F]")),
    ("hangul", re.compile(r"[\uAC00-\uD7AF\u1100-\u11FF\u3130-\u318F]")),
    ("arabic", re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF]")),
    ("hebrew", re.compile(r"[\u0590-\u05FF]")),
    ("devanagari_indic", re.compile(r"[\u0900-\u0DFF]")),
    ("thai_lao_tib_mya", re.compile(r"[\u0E00-\u109F]")),
    ("georgian", re.compile(r"[\u10A0-\u10FF\u1C90-\u1CBF\u2D00-\u2D2F]")),
    ("ethiopic", re.compile(r"[\u1200-\u137F\u1380-\u139F\u2D80-\u2DDF]")),
    ("armenian", re.compile(r"[\u0530-\u058F]")),
    ("khmer", re.compile(r"[\u1780-\u17FF]")),
]
RE_CYRILLIC = re.compile(r"[\u0400-\u04FF\u0500-\u052F]")
RE_GREEK_RUN = re.compile(r"[\u0370-\u03FF\u1F00-\u1FFF]+")
RE_LATIN_CHAR = re.compile(r"[A-Za-z\u00C0-\u024F\u1E00-\u1EFF]")


def strip_code_and_urls(text: str) -> str:
    """Remove fenced code blocks, inline code spans, and URLs before script checks."""
    text = RE_FENCED_CODE.sub(" ", text)
    text = RE_INLINE_CODE.sub(" ", text)
    text = RE_URL.sub(" ", text)
    return text


def detect_alien_scripts(text: str, lang: str) -> list[str]:
    """Return sorted list of alien script tags detected in non-code text for `lang`."""
    cleaned = strip_code_and_urls(text)
    hits: list[str] = []

    for name, pat in RE_SCRIPT_BUCKETS:
        if pat.search(cleaned):
            hits.append(f"alien_script:{name}")

    if lang not in CYRILLIC_ALLOWED_LANGS:
        if RE_CYRILLIC.search(cleaned):
            hits.append("alien_script:cyrillic")

    if lang not in GREEK_ALLOWED_LANGS:
        for m in RE_GREEK_RUN.finditer(cleaned):
            span = m.group(0)
            # Any multi-character Greek run is a Greek word/corruption, not an isolated math symbol.
            if len(span) >= 2:
                hits.append("alien_script:greek")
                break
            ch = span[0]
            if ch not in ALLOWED_ISOLATED_MATH_GREEK:
                hits.append("alien_script:greek")
                break
            # Check for intra-word Latin-flanked glitch (e.g. `lαng`).
            start, end = m.start(), m.end()
            left_latin = start > 0 and bool(RE_LATIN_CHAR.match(cleaned[start - 1]))
            right_latin = end < len(cleaned) and bool(RE_LATIN_CHAR.match(cleaned[end]))
            if left_latin and right_latin:
                hits.append("alien_script:greek_intraword")
                break

    return hits


def evaluate_row_group(args: tuple[str, int]) -> dict[str, Any]:
    """Worker: evaluate a single Parquet row group and return keep mask + drop reasons."""
    parquet_path, rg_idx = args
    pf = pq.ParquetFile(parquet_path)
    table = pf.read_row_group(rg_idx, columns=["id", "source", "lang", "n_tokens", "messages"])

    ids = table["id"].to_pylist()
    sources = table["source"].to_pylist()
    langs = table["lang"].to_pylist()
    n_tokens_col = table["n_tokens"].to_pylist()
    messages_col = table["messages"].to_pylist()

    n = len(ids)
    keep_indices: list[int] = []
    dropped_records: list[dict[str, Any]] = []
    reason_counts: Counter[str] = Counter()
    lang_raw_rows: Counter[str] = Counter()
    lang_raw_toks: Counter[str] = Counter()
    lang_kept_rows: Counter[str] = Counter()
    lang_kept_toks: Counter[str] = Counter()
    lang_drop_reasons: dict[str, Counter[str]] = defaultdict(Counter)

    for i in range(n):
        rid = ids[i]
        src = sources[i] or ""
        lang = langs[i] or ""
        ntok = int(n_tokens_col[i] or 0)
        msgs = messages_col[i] or []

        lang_raw_rows[lang] += 1
        lang_raw_toks[lang] += ntok

        reasons: list[str] = []

        if lang in EXCLUDED_NON_RELEASE_LANGS:
            reasons.append(f"excluded_non_release_lang:{lang}")
        elif lang in QUARANTINED_LANGS:
            reasons.append(f"quarantined_lang:{lang}")

        # Concatenate all message contents for <unused> and script checks
        full_text = "\n".join(
            m["content"] for m in msgs if isinstance(m, dict) and isinstance(m.get("content"), str)
        )

        if RE_UNUSED_TOKEN.search(full_text):
            reasons.append("unused_token")

        # Apply Unicode script whitelist to non-EN EU rows
        if not reasons and lang != "en":
            script_hits = detect_alien_scripts(full_text, lang)
            reasons.extend(script_hits)

        if reasons:
            for r in reasons:
                reason_counts[r] += 1
                lang_drop_reasons[lang][r] += 1
            dropped_records.append(
                {
                    "rg": rg_idx,
                    "row_in_rg": i,
                    "id": rid,
                    "source": src,
                    "lang": lang,
                    "n_tokens": ntok,
                    "reasons": reasons,
                }
            )
        else:
            keep_indices.append(i)
            lang_kept_rows[lang] += 1
            lang_kept_toks[lang] += ntok

    return {
        "rg": rg_idx,
        "num_rows": n,
        "keep_indices": keep_indices,
        "dropped_records": dropped_records,
        "reason_counts": dict(reason_counts),
        "lang_raw_rows": dict(lang_raw_rows),
        "lang_raw_toks": dict(lang_raw_toks),
        "lang_kept_rows": dict(lang_kept_rows),
        "lang_kept_toks": dict(lang_kept_toks),
        "lang_drop_reasons": {k: dict(v) for k, v in lang_drop_reasons.items()},
    }


def stable_seed(base_seed: int, key: str) -> int:
    h = hashlib.sha256(f"{base_seed}:{key}".encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big")


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def select_stratified_token_slice(
    global_indices_by_lang: dict[str, list[tuple[int, int]]],
    target_tokens_by_lang: dict[str, int],
    seed: int,
) -> tuple[list[int], dict[str, dict[str, int]]]:
    """Deterministically shuffle each language stratum and take rows up to its token budget.

    `global_indices_by_lang[lang]` holds `(global_row_idx, n_tokens)` tuples.
    Returns `(selected_global_indices_shuffled, per_lang_stats)`.
    """
    selected: list[int] = []
    stats: dict[str, dict[str, int]] = {}
    for lang in sorted(target_tokens_by_lang.keys()):
        target = target_tokens_by_lang[lang]
        pool = list(global_indices_by_lang.get(lang, []))
        rng = random.Random(stable_seed(seed, f"slice:{lang}"))
        rng.shuffle(pool)
        acc_tok = 0
        acc_rows = 0
        for gidx, ntok in pool:
            if acc_tok >= target:
                break
            selected.append(gidx)
            acc_tok += ntok
            acc_rows += 1
        stats[lang] = {"rows": acc_rows, "tokens": acc_tok, "target_tokens": target}

    rng_all = random.Random(stable_seed(seed, "final_shuffle"))
    rng_all.shuffle(selected)
    return selected, stats


def write_selected_parquet(
    src_parquet: Path,
    selected_global_indices: list[int],
    out_parquet: Path,
    batch_rows: int = 50_000,
) -> tuple[int, int]:
    """Stream selected global row indices from `src_parquet` into `out_parquet` in shuffled order."""
    pf = pq.ParquetFile(src_parquet)
    schema = pf.schema_arrow
    # Map global index -> (rg_idx, local_idx) using row-group offsets
    rg_offsets: list[int] = []
    acc = 0
    for rg in range(pf.metadata.num_row_groups):
        rg_offsets.append(acc)
        acc += pf.metadata.row_group(rg).num_rows

    # Read full table once (2.7 GB compressed -> fits cleanly in 128G RAM on Slurm node)
    # and take in chunks to preserve exact shuffled order without massive temporary copies.
    table = pf.read()
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_parquet.with_suffix(".parquet.tmp")
    total_rows = len(selected_global_indices)
    total_toks = 0

    with pq.ParquetWriter(tmp_path, schema, compression="zstd") as writer:
        for start in range(0, total_rows, batch_rows):
            chunk_idx = pa.array(selected_global_indices[start : start + batch_rows], type=pa.int64())
            sub = table.take(chunk_idx)
            total_toks += sum(int(x or 0) for x in sub["n_tokens"].to_pylist())
            writer.write_table(sub)

    tmp_path.replace(out_parquet)
    return total_rows, total_toks


def format_spotcheck_entry(idx: int, row: dict[str, Any], label: str, reasons: list[str] | None = None) -> str:
    msgs = row.get("messages") or []
    user_preview = ""
    asst_preview = ""
    for m in msgs:
        if m.get("role") == "user" and not user_preview:
            user_preview = (m.get("content") or "").replace("\n", " ")[:320]
        if m.get("role") == "assistant":
            asst_preview = (m.get("content") or "").replace("\n", " ")[:480]
    lines = [
        f"### {label} #{idx}: `{row.get('id')}` (`lang={row.get('lang')}`, `source={row.get('source')}`, `n_tokens={row.get('n_tokens')}`)"
    ]
    if reasons:
        lines.append(f"- **Drop reasons:** `{', '.join(reasons)}`")
    lines.append(f"- **User:** {user_preview}")
    lines.append(f"- **Assistant:** {asst_preview}")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Deterministic CPU cleaner for r03 EuroMultiSynth mix.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path(
            "/shared_silo/scratch/jonathan.burdge/oellm-posttrain/data/"
            "Prelude-SFT-ratio-study-mixes/"
            "r03_prelude20m-sft_en-dolci-75pct_eu-synthetic-35lang.parquet"
        ),
        help="Input r03 parquet file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/shared_silo/scratch/jonathan.burdge/oellm-posttrain/data/clean_pilots"),
        help="Output directory for pilot parquets, report, and spotcheck.",
    )
    parser.add_argument(
        "--release-dir",
        type=Path,
        default=Path(
            "/shared_silo/scratch/jonathan.burdge/oellm-posttrain/data/"
            "clean_releases/r03-euromultisynth-clean-v0.1"
        ),
        help="Versioned HF-shareable release directory.",
    )
    parser.add_argument("--target-tokens", type=int, default=500_000_000, help="Target tokens for 500M slices.")
    parser.add_argument("--en-share", type=float, default=0.75, help="Target EN (dolci_en) token share in clean mixes.")
    parser.add_argument("--seed", type=int, default=42, help="Pinned random seed.")
    parser.add_argument("--workers", type=int, default=min(32, os.cpu_count() or 8), help="CPU worker count.")
    parser.add_argument("--skip-input-sha", action="store_true", help="Skip computing SHA-256 of input parquet.")
    args = parser.parse_args()

    t0 = time.time()
    print(f"[r03] Input: {args.input}", flush=True)
    print(f"[r03] Workers: {args.workers}, Seed: {args.seed}, Target slice tokens: {args.target_tokens:,}", flush=True)

    pf = pq.ParquetFile(args.input)
    num_rgs = pf.metadata.num_row_groups
    total_input_rows = pf.metadata.num_rows
    print(f"[r03] Row groups: {num_rgs}, Total rows: {total_input_rows:,}", flush=True)

    # Compute row-group global offsets
    rg_offsets: list[int] = []
    acc = 0
    for rg in range(num_rgs):
        rg_offsets.append(acc)
        acc += pf.metadata.row_group(rg).num_rows

    # Step 1: Parallel row-group evaluation
    print("[r03] Step 1/5: Scanning all row groups with deterministic CPU filters...", flush=True)
    work = [(str(args.input), rg) for rg in range(num_rgs)]
    rg_results: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for res in ex.map(evaluate_row_group, work):
            rg_results.append(res)
    rg_results.sort(key=lambda x: x["rg"])

    # Aggregate statistics & global indices
    reason_counts: Counter[str] = Counter()
    lang_raw_rows: Counter[str] = Counter()
    lang_raw_toks: Counter[str] = Counter()
    lang_kept_rows: Counter[str] = Counter()
    lang_kept_toks: Counter[str] = Counter()
    lang_drop_reasons: dict[str, Counter[str]] = defaultdict(Counter)
    all_dropped: list[dict[str, Any]] = []

    kept_global_set: set[int] = set()
    for res in rg_results:
        offset = rg_offsets[res["rg"]]
        for local_i in res["keep_indices"]:
            kept_global_set.add(offset + local_i)
        for rec in res["dropped_records"]:
            rec["global_idx"] = offset + rec["row_in_rg"]
            all_dropped.append(rec)
        reason_counts.update(res["reason_counts"])
        lang_raw_rows.update(res["lang_raw_rows"])
        lang_raw_toks.update(res["lang_raw_toks"])
        lang_kept_rows.update(res["lang_kept_rows"])
        lang_kept_toks.update(res["lang_kept_toks"])
        for lg, cnts in res["lang_drop_reasons"].items():
            lang_drop_reasons[lg].update(cnts)

    total_raw_toks = sum(lang_raw_toks.values())
    total_kept_rows_pre_balance = len(kept_global_set)
    total_kept_toks_pre_balance = sum(lang_kept_toks.values())
    print(
        f"[r03] Scan done in {time.time() - t0:.1f}s: "
        f"raw={total_input_rows:,} rows ({total_raw_toks:,} tok), "
        f"kept_pre_balance={total_kept_rows_pre_balance:,} rows ({total_kept_toks_pre_balance:,} tok), "
        f"dropped={len(all_dropped):,} rows",
        flush=True,
    )

    # Read lightweight (lang, n_tokens) columns once to construct stratified slices
    meta_table = pf.read(columns=["lang", "n_tokens"])
    all_langs = meta_table["lang"].to_pylist()
    all_ntoks = meta_table["n_tokens"].to_pylist()

    raw_by_lang: dict[str, list[tuple[int, int]]] = defaultdict(list)
    clean_by_lang: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for gidx in range(total_input_rows):
        lg = all_langs[gidx] or ""
        nt = int(all_ntoks[gidx] or 0)
        raw_by_lang[lg].append((gidx, nt))
        if gidx in kept_global_set:
            clean_by_lang[lg].append((gidx, nt))

    # -----------------------------------------------------------------------
    # Step 2: Build r03_raw_500m.parquet (unmodified, exact lang token proportions)
    # -----------------------------------------------------------------------
    print("[r03] Step 2/5: Building r03_raw_500m.parquet (exact source/lang token proportions)...", flush=True)
    raw_targets = {
        lg: max(1, round(args.target_tokens * (tok / total_raw_toks)))
        for lg, tok in lang_raw_toks.items()
    }
    raw_500m_indices, raw_500m_lang_stats = select_stratified_token_slice(
        raw_by_lang, raw_targets, seed=args.seed
    )

    # -----------------------------------------------------------------------
    # Step 3: Build r03_clean_full.parquet (preserve 75% dolci_en / 25% EU without oversampling EU)
    # -----------------------------------------------------------------------
    print("[r03] Step 3/5: Building r03_clean_full.parquet (75% EN / 25% EU token-balanced)...", flush=True)
    clean_eu_langs = sorted(lg for lg in clean_by_lang.keys() if lg != "en")
    eu_clean_total_toks = sum(lang_kept_toks[lg] for lg in clean_eu_langs)
    en_clean_avail_toks = lang_kept_toks.get("en", 0)
    # Target EN tokens = (en_share / (1 - en_share)) * eu_clean_total_toks = 3.0 * eu_clean_total_toks
    en_target_full = min(en_clean_avail_toks, round((args.en_share / (1.0 - args.en_share)) * eu_clean_total_toks))

    clean_full_targets = {lg: lang_kept_toks[lg] for lg in clean_eu_langs}
    clean_full_targets["en"] = en_target_full
    clean_full_indices, clean_full_lang_stats = select_stratified_token_slice(
        clean_by_lang, clean_full_targets, seed=args.seed + 100
    )

    # -----------------------------------------------------------------------
    # Step 4: Build r03_clean_500m.parquet (75% EN / 25% EU uniform across 33 clean EU langs)
    # -----------------------------------------------------------------------
    print("[r03] Step 4/5: Building r03_clean_500m.parquet (75% EN / 25% EU across 33 clean EU langs)...", flush=True)
    en_target_500m = round(args.target_tokens * args.en_share)
    eu_target_500m = args.target_tokens - en_target_500m
    # Water-filling across clean EU languages so any slightly smaller lang never gets oversampled
    remaining_langs = set(clean_eu_langs)
    eu_targets_500m: dict[str, int] = {}
    remaining_budget = eu_target_500m
    while remaining_langs:
        even_share = remaining_budget / len(remaining_langs)
        capped = [lg for lg in sorted(remaining_langs) if lang_kept_toks[lg] < even_share]
        if not capped:
            for lg in sorted(remaining_langs):
                eu_targets_500m[lg] = round(even_share)
            break
        for lg in capped:
            eu_targets_500m[lg] = lang_kept_toks[lg]
            remaining_budget -= lang_kept_toks[lg]
            remaining_langs.remove(lg)

    clean_500m_targets = {"en": en_target_500m, **eu_targets_500m}
    # Sample r03_clean_500m strictly from clean_full_indices pool (subset guarantee)
    clean_full_set = set(clean_full_indices)
    clean_full_by_lang: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for gidx in clean_full_indices:
        clean_full_by_lang[all_langs[gidx] or ""].append((gidx, int(all_ntoks[gidx] or 0)))

    clean_500m_indices, clean_500m_lang_stats = select_stratified_token_slice(
        clean_full_by_lang, clean_500m_targets, seed=args.seed
    )

    # Write all three parquets from the loaded full table (single pass read into RAM)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.release_dir.mkdir(parents=True, exist_ok=True)

    p_raw_500m = args.output_dir / "r03_raw_500m.parquet"
    p_clean_full = args.output_dir / "r03_clean_full.parquet"
    p_clean_500m = args.output_dir / "r03_clean_500m.parquet"

    print("[r03] Loading full Arrow table once to materialize 3 output parquets...", flush=True)
    full_table = pf.read()
    schema = pf.schema_arrow

    def _write_from_table(indices: list[int], out_path: Path, batch_rows: int = 50_000) -> tuple[int, int]:
        tmp_path = out_path.with_suffix(".parquet.tmp")
        tot_toks = 0
        with pq.ParquetWriter(tmp_path, schema, compression="zstd") as writer:
            for start in range(0, len(indices), batch_rows):
                chunk = pa.array(indices[start : start + batch_rows], type=pa.int64())
                sub = full_table.take(chunk)
                tot_toks += sum(int(x or 0) for x in sub["n_tokens"].to_pylist())
                writer.write_table(sub)
        tmp_path.replace(out_path)
        return len(indices), tot_toks

    r_raw_500m, t_raw_500m = _write_from_table(raw_500m_indices, p_raw_500m)
    print(f"[r03] Wrote {p_raw_500m}: {r_raw_500m:,} rows, {t_raw_500m:,} tok", flush=True)

    r_clean_full, t_clean_full = _write_from_table(clean_full_indices, p_clean_full)
    print(f"[r03] Wrote {p_clean_full}: {r_clean_full:,} rows, {t_clean_full:,} tok", flush=True)

    r_clean_500m, t_clean_500m = _write_from_table(clean_500m_indices, p_clean_500m)
    print(f"[r03] Wrote {p_clean_500m}: {r_clean_500m:,} rows, {t_clean_500m:,} tok", flush=True)

    # -----------------------------------------------------------------------
    # Step 5: Generate 50-row spot-check, changelog, report, and HF release manifest
    # -----------------------------------------------------------------------
    print("[r03] Step 5/5: Generating 50-row spot-check, changelog, and SHA-256 manifests...", flush=True)
    rng_sc = random.Random(stable_seed(args.seed, "spotcheck"))

    # 25 dropped rows prioritizing affected langs (script/unused drops) + a couple ka/ga examples
    dropped_script_affected = [
        rec for rec in all_dropped
        if rec["lang"] in SPOTCHECK_AFFECTED_LANGS
        and any(r.startswith("alien_script:") or r == "unused_token" for r in rec["reasons"])
    ]
    dropped_other = [rec for rec in all_dropped if rec not in dropped_script_affected]
    rng_sc.shuffle(dropped_script_affected)
    rng_sc.shuffle(dropped_other)
    sample_dropped = dropped_script_affected[:20] + dropped_other[:5]
    if len(sample_dropped) < 25:
        sample_dropped = (dropped_script_affected + dropped_other)[:25]

    # 25 kept EU rows across affected languages el, sl, mt, sk, hu, lt, cs, lv
    kept_affected_by_lang: dict[str, list[int]] = defaultdict(list)
    for gidx in clean_full_indices:
        lg = all_langs[gidx] or ""
        if lg in SPOTCHECK_AFFECTED_LANGS:
            kept_affected_by_lang[lg].append(gidx)
    sample_kept_gidxs: list[int] = []
    for lg in SPOTCHECK_AFFECTED_LANGS:
        pool = kept_affected_by_lang[lg]
        rng_sc.shuffle(pool)
        sample_kept_gidxs.extend(pool[:4])
    rng_sc.shuffle(sample_kept_gidxs)
    sample_kept_gidxs = sample_kept_gidxs[:25]

    spot_lines = [
        "# r03 EuroMultiSynth CPU Cleaning — 50-Row Human Spot-Check",
        "",
        f"- Generated: `{datetime.now(timezone.utc).isoformat()}`",
        f"- Input: `{args.input}` (`{total_input_rows:,}` rows, `{total_raw_toks:,}` tokens)",
        f"- Affected languages prioritized: `{', '.join(SPOTCHECK_AFFECTED_LANGS)}`",
        "",
        "## Part A — 25 Random Dropped Rows (Verify Zero Over-Filtering)",
        "",
    ]
    dropped_gidxs = [rec["global_idx"] for rec in sample_dropped]
    dropped_rows_py = full_table.take(pa.array(dropped_gidxs, type=pa.int64())).to_pylist()
    for i, (rec, row_py) in enumerate(zip(sample_dropped, dropped_rows_py), 1):
        spot_lines.append(format_spotcheck_entry(i, row_py, "DROPPED", rec["reasons"]))

    spot_lines.extend([
        "## Part B — 25 Random Kept EU Rows Across Affected Languages (Verify Clean Output)",
        "",
    ])
    kept_rows_py = full_table.take(pa.array(sample_kept_gidxs, type=pa.int64())).to_pylist()
    for i, row_py in enumerate(kept_rows_py, 1):
        spot_lines.append(format_spotcheck_entry(i, row_py, "KEPT"))

    p_spotcheck = args.output_dir / "r03_clean_spotcheck_50.md"
    p_spotcheck.write_text("\n".join(spot_lines), encoding="utf-8")

    # Changelog JSONL (every dropped row recorded with id, lang, source, n_tokens, reasons)
    p_changelog = args.release_dir / "changelog.jsonl"
    with p_changelog.open("w", encoding="utf-8") as cf:
        for rec in all_dropped:
            cf.write(
                json.dumps(
                    {
                        "action": "drop",
                        "id": rec["id"],
                        "lang": rec["lang"],
                        "source": rec["source"],
                        "n_tokens": rec["n_tokens"],
                        "reasons": rec["reasons"],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    # Compute SHA-256 checksums
    input_sha = None if args.skip_input_sha else sha256_file(args.input)
    sha_raw_500m = sha256_file(p_raw_500m)
    sha_clean_full = sha256_file(p_clean_full)
    sha_clean_500m = sha256_file(p_clean_500m)

    # Link into versioned HF release dir
    link_or_copy(p_clean_full, args.release_dir / "train.parquet")
    link_or_copy(p_clean_500m, args.release_dir / "train_500m.parquet")
    shutil.copy2(p_spotcheck, args.release_dir / "spotcheck_50.md")

    # Build per-language summary table
    per_lang_summary: dict[str, Any] = {}
    for lg in sorted(lang_raw_rows.keys()):
        raw_r = lang_raw_rows[lg]
        raw_t = lang_raw_toks[lg]
        kept_pre_r = lang_kept_rows.get(lg, 0)
        kept_pre_t = lang_kept_toks.get(lg, 0)
        final_full = clean_full_lang_stats.get(lg, {"rows": 0, "tokens": 0})
        final_500m = clean_500m_lang_stats.get(lg, {"rows": 0, "tokens": 0})
        per_lang_summary[lg] = {
            "raw_rows": raw_r,
            "raw_tokens": raw_t,
            "kept_pre_balance_rows": kept_pre_r,
            "kept_pre_balance_tokens": kept_pre_t,
            "dropped_rows": raw_r - kept_pre_r,
            "drop_rate_pct": round(100.0 * (raw_r - kept_pre_r) / raw_r, 3) if raw_r else 0.0,
            "drop_reasons": dict(lang_drop_reasons.get(lg, {})),
            "clean_full_rows": final_full["rows"],
            "clean_full_tokens": final_full["tokens"],
            "clean_500m_rows": final_500m["rows"],
            "clean_500m_tokens": final_500m["tokens"],
        }

    en_full_toks = clean_full_lang_stats.get("en", {}).get("tokens", 0)
    en_500m_toks = clean_500m_lang_stats.get("en", {}).get("tokens", 0)
    en_raw500m_toks = raw_500m_lang_stats.get("en", {}).get("tokens", 0)

    report = {
        "dataset": "r03-euromultisynth-clean-v0.1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "seed": args.seed,
        "input": {
            "path": str(args.input),
            "sha256": input_sha,
            "rows": total_input_rows,
            "tokens": total_raw_toks,
        },
        "rules": {
            "excluded_non_release_langs": sorted(EXCLUDED_NON_RELEASE_LANGS),
            "quarantined_langs": sorted(QUARANTINED_LANGS),
            "cyrillic_allowed_langs": sorted(CYRILLIC_ALLOWED_LANGS),
            "greek_allowed_langs": sorted(GREEK_ALLOWED_LANGS),
            "allowed_isolated_math_greek": "".join(sorted(ALLOWED_ISOLATED_MATH_GREEK)),
            "drop_unused_tokens": True,
            "target_en_token_share": args.en_share,
            "target_slice_tokens": args.target_tokens,
        },
        "filtering_summary": {
            "total_dropped_rows": len(all_dropped),
            "total_kept_pre_balance_rows": total_kept_rows_pre_balance,
            "total_kept_pre_balance_tokens": total_kept_toks_pre_balance,
            "drop_reason_counts": dict(reason_counts.most_common()),
            "retained_eu_languages_count": len(clean_eu_langs),
            "retained_eu_languages": clean_eu_langs,
        },
        "outputs": {
            "r03_raw_500m": {
                "path": str(p_raw_500m),
                "sha256": sha_raw_500m,
                "rows": r_raw_500m,
                "tokens": t_raw_500m,
                "en_token_share": round(en_raw500m_toks / t_raw_500m, 5) if t_raw_500m else 0.0,
            },
            "r03_clean_full": {
                "path": str(p_clean_full),
                "release_path": str(args.release_dir / "train.parquet"),
                "sha256": sha_clean_full,
                "rows": r_clean_full,
                "tokens": t_clean_full,
                "en_token_share": round(en_full_toks / t_clean_full, 5) if t_clean_full else 0.0,
            },
            "r03_clean_500m": {
                "path": str(p_clean_500m),
                "release_path": str(args.release_dir / "train_500m.parquet"),
                "sha256": sha_clean_500m,
                "rows": r_clean_500m,
                "tokens": t_clean_500m,
                "en_token_share": round(en_500m_toks / t_clean_500m, 5) if t_clean_500m else 0.0,
            },
            "spotcheck_50": str(p_spotcheck),
            "changelog": str(p_changelog),
        },
        "per_language": per_lang_summary,
        "elapsed_seconds": round(time.time() - t0, 2),
    }

    p_report = args.output_dir / "r03_clean_report.json"
    p_report.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    (args.release_dir / "manifest.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(f"[r03] COMPLETE in {time.time() - t0:.1f}s! Report: {p_report}", flush=True)


if __name__ == "__main__":
    main()
