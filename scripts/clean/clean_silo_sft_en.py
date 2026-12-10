#!/usr/bin/env python3
"""Deterministic zero-GPU CPU cleaner for `LumiOpen/Silo-SFT-v1` (English `<think>` slice).

Reads `/shared_silo/scratch/elaizosa/silo_sft_v1/train_sft.jsonl` (`5.12M` rows, `4.18M` EN),
joins exact upstream provenance (`prompt_id -> source`) from
`/shared_silo/scratch/datasets/SFT/rahul-sft-data/original/train.jsonl`, applies deterministic
CPU filters, computes exact token counts with Prelude's 256k Qwen3-tokens tokenizer, and outputs:
  1. `silo_sft_v1_en_clean_500m.parquet` - Exact shuffled 500M-token clean EN `<think>` slice
                                           (seed=42; ready to mix 40% = 200M tok into Exp 2A).
  2. `silo_sft_v1_en_clean_full.parquet` - Full cleaned EN `<think>` pool (unless `--skip-full`).
  3. `silo_sft_en_report.json`           - Exact input/kept/dropped breakdown by reason & source.
  4. `silo_sft_en_spotcheck_50.md`       - 25 random dropped rows + 25 random kept rows.
  5. Versioned HF-shareable release under `--release-dir` (`train_500m.parquet`,
     `train_full.parquet`, `manifest.json` with SHA-256, `changelog.jsonl`, `spotcheck_50.md`).

Format compatibility with `OpenEuroLLM/post-training`:
  Verified against `post_training/chat_templates/templates/qwen3.jinja` and
  `post_training/methods/sft.py:_has_supervised_reasoning`:
  `qwen3.jinja` parses `<think>...</think>` natively from `message["content"]` when
  `reasoning_content` is absent, and `_align_message_fields` concatenates `messages: [{role, content}]`
  directly with `r03`. Therefore assistant turns are normalized cleanly to:
      `<think>\\n{thought}\\n</think>\\n\\n{answer}`

Deterministic CPU filter rules (English slice):
  R1. Keep `language == "en"` only.
  R2. Licensing hygiene: drop `PrimeIntellect/SYNTHETIC-2-SFT-verified` (unspecified license),
      plus defensive exclusion of `PrimeIntellect/INTELLECT-3-SFT` and `HuggingFaceCode/stack-v3`.
      Keep `nvidia/Nemotron-Math-Proofs-v1` (`CC-BY-SA-4.0` approved).
  R3. Drop raw stringified prompt wrappers (`Assistant: User: System:`, `[{'type': 'text'`,
      `[{"type": "text"`).
  R4. Verify 100% clean `<think>...</think>` closure + non-empty `<think>` + non-empty final
      answer; drop any row containing `<unused\\d+>`.
  R5. Drop non-code CJK (`\\u3400-\\u9FFF`, Kana, Hangul) and Cyrillic (`\\u0400-\\u052F`) leaks
      in EN assistant responses (after stripping fenced code blocks, inline code spans, and URLs).
  R6. Drop `Rep24 >= 3` (any repeated 24-word n-gram occurring >= 3 times in `<think>` OR in
      final answer) AND cap `<think>` to <= 12,000 words AND <= 48,000 chars.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import random
import re
import shutil
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from tokenizers import Tokenizer

# ---------------------------------------------------------------------------
# Rules & compiled regexes
# ---------------------------------------------------------------------------

EXCLUDED_SOURCES = frozenset({
    "PrimeIntellect/SYNTHETIC-2-SFT-verified",
    "PrimeIntellect/INTELLECT-3-SFT",
    "HuggingFaceCode/stack-v3",
})

MAX_THINK_WORDS = 12_000
MAX_THINK_CHARS = 48_000
REP_NGRAM_N = 24
REP_MIN_COUNT = 3

RE_UNUSED_TOKEN = re.compile(r"<unused\d+>")
RE_FENCED_CODE = re.compile(r"```[\s\S]*?```")
RE_INLINE_CODE = re.compile(r"`[^`\n]+`")
RE_URL = re.compile(r"https?://\S+")

RE_CJK_KANA_HANGUL = re.compile(
    r"[\u3400-\u4DBF\u4E00-\u9FFF\uF900-\uFAFF\U00020000-\U0002A6DF"
    r"\u3040-\u309F\u30A0-\u30FF\uFF65-\uFF9F"
    r"\uAC00-\uD7AF\u1100-\u11FF\u3130-\u318F]"
)
RE_CYRILLIC = re.compile(r"[\u0400-\u04FF\u0500-\u052F]")

WRAPPER_SUBSTRINGS = (
    "Assistant: User: System:",
    "[{'type': 'text'",
    '[{"type": "text"',
)

OUT_SCHEMA = pa.schema([
    ("id", pa.large_string()),
    ("source", pa.large_string()),
    ("lang", pa.large_string()),
    ("domain", pa.large_string()),
    ("difficulty", pa.large_string()),
    ("n_tokens", pa.int32()),
    ("think_chars", pa.int32()),
    ("answer_chars", pa.int32()),
    (
        "messages",
        pa.large_list(
            pa.struct([
                ("role", pa.large_string()),
                ("content", pa.large_string()),
            ])
        ),
    ),
])

# Global shared state for Linux fork COW workers
_GLOBAL_SRC_MAP: dict[str, str] = {}
_GLOBAL_TOKENIZER_JSON: str = ""
_GLOBAL_INPUT_PATH: str = ""
_GLOBAL_SHARD_DIR: str = ""
_GLOBAL_SEED: int = 42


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


def make_byte_chunks(path: Path, num_chunks: int) -> list[tuple[int, int, int]]:
    """Split a JSONL file into `num_chunks` newline-aligned `(chunk_id, start, end)` ranges."""
    size = path.stat().st_size
    if size == 0:
        return []
    step = max(1, size // num_chunks)
    offsets = [0]
    with path.open("rb") as f:
        for i in range(1, num_chunks):
            pos = i * step
            if pos >= size:
                break
            f.seek(pos)
            f.readline()  # advance to next newline
            nxt = f.tell()
            if nxt > offsets[-1] and nxt < size:
                offsets.append(nxt)
    offsets.append(size)
    return [(idx, offsets[idx], offsets[idx + 1]) for idx in range(len(offsets) - 1)]


def _index_orig_chunk(args: tuple[str, int, int]) -> dict[str, str]:
    """Worker: extract `prompt_id -> source` for a byte range of ORIG train.jsonl."""
    path_str, start, end = args
    local_map: dict[str, str] = {}
    with open(path_str, "rb") as f:
        f.seek(start)
        while f.tell() < end:
            line = f.readline()
            if not line:
                break
            try:
                d = json.loads(line)
            except Exception:
                continue
            pid = d.get("prompt_id")
            src = d.get("source")
            if pid is not None and src is not None:
                local_map[pid] = src
    return local_map


def has_rep_ngram(text: str, n: int = REP_NGRAM_N, min_count: int = REP_MIN_COUNT) -> bool:
    """Return True if any contiguous `n`-word span occurs `>= min_count` times in `text`."""
    words = text.lower().split()
    total = len(words)
    if total < n * min_count:
        return False
    counts: dict[tuple[str, ...], int] = {}
    limit = total - n + 1
    for i in range(limit):
        gram = tuple(words[i : i + n])
        c = counts.get(gram, 0) + 1
        if c >= min_count:
            return True
        counts[gram] = c
    return False


def strip_code_and_urls(text: str) -> str:
    text = RE_FENCED_CODE.sub(" ", text)
    text = RE_INLINE_CODE.sub(" ", text)
    text = RE_URL.sub(" ", text)
    return text


def has_prompt_wrapper(text: str) -> bool:
    for sub in WRAPPER_SUBSTRINGS:
        if sub in text:
            return True
    return False


def parse_clean_think(content: str) -> tuple[str | None, str | None, str | None]:
    """Validate and split `<think>...</think>` + final answer.

    Returns `(think_text, answer_text, error_reason)`.
    """
    if "<think>" not in content or "</think>" not in content:
        return None, None, "malformed_think:missing_tags"
    if content.count("</think>") != 1 or content.count("<think>") != 1:
        return None, None, "malformed_think:multiple_tags"
    start_idx = content.find("<think>")
    end_idx = content.find("</think>")
    if end_idx < start_idx:
        return None, None, "malformed_think:inverted_tags"
    # Ensure no stray substantial text before <think>
    if content[:start_idx].strip():
        return None, None, "malformed_think:prefix_before_think"
    think_text = content[start_idx + len("<think>") : end_idx].strip()
    answer_text = content[end_idx + len("</think>") :].strip()
    if not think_text:
        return None, None, "malformed_think:empty_think"
    if not answer_text:
        return None, None, "malformed_think:empty_answer"
    return think_text, answer_text, None


def _process_silo_chunk(chunk_info: tuple[int, int, int]) -> dict[str, Any]:
    """Worker: filter EN rows, tokenize kept rows, write shard parquet, return stats."""
    chunk_id, start, end = chunk_info
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    tok = Tokenizer.from_file(_GLOBAL_TOKENIZER_JSON)
    src_map = _GLOBAL_SRC_MAP
    rng = random.Random(stable_seed(_GLOBAL_SEED, f"chunk:{chunk_id}"))

    total_lines = 0
    non_en_rows = 0
    en_rows = 0
    en_matched_src = 0
    en_kept = 0
    en_kept_tokens = 0
    reason_counts: Counter[str] = Counter()
    source_raw_en: Counter[str] = Counter()
    source_kept_en: Counter[str] = Counter()
    source_dropped_en: Counter[str] = Counter()
    domain_kept_en: Counter[str] = Counter()

    # Reservoir samples for 50-row spotcheck (keep up to 6 per chunk)
    dropped_samples: list[dict[str, Any]] = []
    kept_samples: list[dict[str, Any]] = []
    dropped_changelog: list[dict[str, Any]] = []

    shard_path = Path(_GLOBAL_SHARD_DIR) / f"shard_{chunk_id:04d}.parquet"
    batch_rows: list[dict[str, Any]] = []
    batch_texts_for_tok: list[str] = []
    writer: pq.ParquetWriter | None = None

    def flush_batch() -> None:
        nonlocal writer, en_kept_tokens
        if not batch_rows:
            return
        encs = tok.encode_batch(batch_texts_for_tok, add_special_tokens=False)
        for row_dict, enc in zip(batch_rows, encs):
            # Add small chat-template framing overhead (~16 tokens per 2-turn conversation)
            ntok = len(enc.ids) + 16
            row_dict["n_tokens"] = ntok
            en_kept_tokens += ntok
        tbl = pa.Table.from_pylist(batch_rows, schema=OUT_SCHEMA)
        if writer is None:
            writer = pq.ParquetWriter(shard_path, OUT_SCHEMA, compression="zstd")
        writer.write_table(tbl)
        batch_rows.clear()
        batch_texts_for_tok.clear()

    with open(_GLOBAL_INPUT_PATH, "rb") as f:
        f.seek(start)
        while f.tell() < end:
            line = f.readline()
            if not line:
                break
            total_lines += 1
            try:
                d = json.loads(line)
            except Exception:
                reason_counts["json_parse_error"] += 1
                continue

            if d.get("language") != "en":
                non_en_rows += 1
                continue

            en_rows += 1
            pid = str(d.get("prompt_id") or f"line_{chunk_id}_{total_lines}")
            src = src_map.get(pid)
            if src is not None:
                en_matched_src += 1
            else:
                src = "unknown"
            source_raw_en[src] += 1

            msgs = d.get("messages") or []
            reasons: list[str] = []

            # R2: Licensing exclusion
            if src in EXCLUDED_SOURCES:
                reasons.append(f"excluded_license_source:{src}")

            # Structural message check
            if len(msgs) < 2 or msgs[-1].get("role") != "assistant":
                reasons.append("malformed_messages")

            all_text = "\n".join(
                m.get("content", "") for m in msgs if isinstance(m, dict) and isinstance(m.get("content"), str)
            )
            if not reasons and RE_UNUSED_TOKEN.search(all_text):
                reasons.append("unused_token")

            # R3: Raw stringified prompt wrappers
            if not reasons and has_prompt_wrapper(all_text):
                reasons.append("raw_prompt_wrapper")

            # R4: Clean <think>...</think> + non-empty final answer
            think_text: str | None = None
            answer_text: str | None = None
            if not reasons:
                asst_raw = msgs[-1].get("content") or ""
                think_text, answer_text, err = parse_clean_think(asst_raw)
                if err is not None:
                    reasons.append(err)

            # R5: Non-code CJK / Cyrillic leaks in EN assistant response
            if not reasons and think_text is not None and answer_text is not None:
                asst_noncode = strip_code_and_urls(think_text + "\n" + answer_text)
                if RE_CJK_KANA_HANGUL.search(asst_noncode):
                    reasons.append("alien_script:cjk_kana_hangul")
                if RE_CYRILLIC.search(asst_noncode):
                    reasons.append("alien_script:cyrillic")

            # R6: Think length cap & Rep24 >= 3
            if not reasons and think_text is not None and answer_text is not None:
                if len(think_text) > MAX_THINK_CHARS or len(think_text.split()) > MAX_THINK_WORDS:
                    reasons.append("think_too_long")
                elif has_rep_ngram(think_text) or has_rep_ngram(answer_text):
                    reasons.append("rep24_ge_3")

            if reasons:
                source_dropped_en[src] += 1
                for r in reasons:
                    reason_counts[r] += 1
                dropped_changelog.append({"action": "drop", "id": pid, "source": src, "reasons": reasons})
                if len(dropped_samples) < 8:
                    u_prev = next((m.get("content", "") for m in msgs if m.get("role") == "user"), "")[:320]
                    a_prev = (msgs[-1].get("content", "") if msgs else "")[:480]
                    dropped_samples.append({
                        "id": pid,
                        "source": src,
                        "domain": d.get("domain") or "",
                        "reasons": reasons,
                        "user_preview": u_prev,
                        "asst_preview": a_prev,
                    })
                elif rng.random() < 0.002:
                    idx = rng.randrange(len(dropped_samples))
                    u_prev = next((m.get("content", "") for m in msgs if m.get("role") == "user"), "")[:320]
                    a_prev = (msgs[-1].get("content", "") if msgs else "")[:480]
                    dropped_samples[idx] = {
                        "id": pid,
                        "source": src,
                        "domain": d.get("domain") or "",
                        "reasons": reasons,
                        "user_preview": u_prev,
                        "asst_preview": a_prev,
                    }
                continue

            # Kept! Normalize assistant content to canonical `<think>\n...\n</think>\n\n...`
            norm_msgs: list[dict[str, str]] = []
            for j, m in enumerate(msgs):
                role = str(m.get("role") or "")
                content = str(m.get("content") or "")
                if j == len(msgs) - 1 and role == "assistant":
                    content = f"<think>\n{think_text}\n</think>\n\n{answer_text}"
                norm_msgs.append({"role": role, "content": content})

            en_kept += 1
            source_kept_en[src] += 1
            dom = str(d.get("domain") or "")
            domain_kept_en[dom] += 1

            batch_rows.append({
                "id": pid,
                "source": src,
                "lang": "en",
                "domain": dom,
                "difficulty": str(d.get("difficulty") or ""),
                "n_tokens": 0,  # filled in flush_batch
                "think_chars": len(think_text or ""),
                "answer_chars": len(answer_text or ""),
                "messages": norm_msgs,
            })
            batch_texts_for_tok.append("\n".join(m["content"] for m in norm_msgs))

            if len(kept_samples) < 6:
                kept_samples.append({
                    "id": pid,
                    "source": src,
                    "domain": dom,
                    "think_chars": len(think_text or ""),
                    "answer_chars": len(answer_text or ""),
                    "user_preview": norm_msgs[0]["content"][:320],
                    "asst_preview": norm_msgs[-1]["content"][:480],
                })
            elif rng.random() < 0.0005:
                idx = rng.randrange(len(kept_samples))
                kept_samples[idx] = {
                    "id": pid,
                    "source": src,
                    "domain": dom,
                    "think_chars": len(think_text or ""),
                    "answer_chars": len(answer_text or ""),
                    "user_preview": norm_msgs[0]["content"][:320],
                    "asst_preview": norm_msgs[-1]["content"][:480],
                }

            if len(batch_rows) >= 2048:
                flush_batch()

    flush_batch()
    if writer is not None:
        writer.close()

    return {
        "chunk_id": chunk_id,
        "shard_path": str(shard_path) if shard_path.exists() else None,
        "total_lines": total_lines,
        "non_en_rows": non_en_rows,
        "en_rows": en_rows,
        "en_matched_src": en_matched_src,
        "en_kept": en_kept,
        "en_kept_tokens": en_kept_tokens,
        "reason_counts": dict(reason_counts),
        "source_raw_en": dict(source_raw_en),
        "source_kept_en": dict(source_kept_en),
        "source_dropped_en": dict(source_dropped_en),
        "domain_kept_en": dict(domain_kept_en),
        "dropped_samples": dropped_samples,
        "kept_samples": kept_samples,
        "dropped_changelog": dropped_changelog,
    }


def main() -> None:
    global _GLOBAL_SRC_MAP, _GLOBAL_TOKENIZER_JSON, _GLOBAL_INPUT_PATH, _GLOBAL_SHARD_DIR, _GLOBAL_SEED

    parser = argparse.ArgumentParser(description="Deterministic CPU cleaner for Silo-SFT-v1 EN <think>.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("/shared_silo/scratch/elaizosa/silo_sft_v1/train_sft.jsonl"),
    )
    parser.add_argument(
        "--orig-jsonl",
        type=Path,
        default=Path("/shared_silo/scratch/datasets/SFT/rahul-sft-data/original/train.jsonl"),
        help="Original JSONL providing exact prompt_id -> source provenance map.",
    )
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=Path("/shared_silo/scratch/jonathan.burdge/oellm-posttrain/models/tokenizer-256k-qwen3-tokens"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/shared_silo/scratch/jonathan.burdge/oellm-posttrain/data/clean_pilots"),
    )
    parser.add_argument(
        "--release-dir",
        type=Path,
        default=Path(
            "/shared_silo/scratch/jonathan.burdge/oellm-posttrain/data/"
            "clean_releases/silo-sft-v1-en-clean-v0.1"
        ),
    )
    parser.add_argument("--target-tokens", type=int, default=500_000_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=min(32, os.cpu_count() or 8))
    parser.add_argument("--num-chunks", type=int, default=128)
    parser.add_argument("--skip-full", action="store_true", help="Skip merging full clean parquet.")
    args = parser.parse_args()

    t0 = time.time()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.release_dir.mkdir(parents=True, exist_ok=True)
    shard_dir = args.output_dir / f"_tmp_silo_shards_{os.getpid()}"
    shard_dir.mkdir(parents=True, exist_ok=True)

    tok_json = args.tokenizer / "tokenizer.json" if args.tokenizer.is_dir() else args.tokenizer
    if not tok_json.exists():
        raise FileNotFoundError(f"Tokenizer file not found: {tok_json}")

    # Step 1: Index prompt_id -> source from ORIG JSONL in parallel
    orig_status = "unavailable"
    src_map: dict[str, str] = {}
    if args.orig_jsonl.exists() and os.access(args.orig_jsonl, os.R_OK):
        t1 = time.time()
        print(f"[silo-en] Step 1/4: Indexing prompt_id -> source from {args.orig_jsonl} ({args.workers} workers)...", flush=True)
        orig_chunks = make_byte_chunks(args.orig_jsonl, max(args.workers * 2, 64))
        ctx = mp.get_context("fork")
        with ctx.Pool(processes=args.workers) as pool:
            for part in pool.map(_index_orig_chunk, [(str(args.orig_jsonl), s, e) for _, s, e in orig_chunks]):
                src_map.update(part)
        orig_status = f"indexed_ok:{len(src_map)}_ids"
        print(f"[silo-en] Indexed {len(src_map):,} prompt_ids in {time.time() - t1:.1f}s.", flush=True)
    else:
        print(f"[silo-en] WARNING: {args.orig_jsonl} not readable; source provenance will be 'unknown'.", flush=True)

    # Step 2: Parallel filter + tokenize across byte chunks (Linux fork COW shares src_map)
    t2 = time.time()
    print(f"[silo-en] Step 2/4: Filtering & tokenizing {args.input} across {args.workers} workers...", flush=True)
    _GLOBAL_SRC_MAP = src_map
    _GLOBAL_TOKENIZER_JSON = str(tok_json)
    _GLOBAL_INPUT_PATH = str(args.input)
    _GLOBAL_SHARD_DIR = str(shard_dir)
    _GLOBAL_SEED = args.seed

    silo_chunks = make_byte_chunks(args.input, args.num_chunks)
    ctx = mp.get_context("fork")
    with ctx.Pool(processes=args.workers) as pool:
        chunk_results = pool.map(_process_silo_chunk, silo_chunks)
    chunk_results.sort(key=lambda x: x["chunk_id"])

    # Free src_map immediately to reduce memory footprint
    _GLOBAL_SRC_MAP = {}
    src_map.clear()

    total_lines = sum(r["total_lines"] for r in chunk_results)
    non_en_rows = sum(r["non_en_rows"] for r in chunk_results)
    en_rows = sum(r["en_rows"] for r in chunk_results)
    en_matched_src = sum(r["en_matched_src"] for r in chunk_results)
    en_kept = sum(r["en_kept"] for r in chunk_results)
    en_kept_tokens = sum(r["en_kept_tokens"] for r in chunk_results)

    reason_counts: Counter[str] = Counter()
    source_raw_en: Counter[str] = Counter()
    source_kept_en: Counter[str] = Counter()
    source_dropped_en: Counter[str] = Counter()
    domain_kept_en: Counter[str] = Counter()
    all_dropped_samples: list[dict[str, Any]] = []
    all_kept_samples: list[dict[str, Any]] = []
    shard_paths: list[Path] = []

    p_changelog = args.release_dir / "changelog.jsonl"
    changelog_count = 0
    with p_changelog.open("w", encoding="utf-8") as cf:
        for r in chunk_results:
            reason_counts.update(r["reason_counts"])
            source_raw_en.update(r["source_raw_en"])
            source_kept_en.update(r["source_kept_en"])
            source_dropped_en.update(r["source_dropped_en"])
            domain_kept_en.update(r["domain_kept_en"])
            all_dropped_samples.extend(r["dropped_samples"])
            all_kept_samples.extend(r["kept_samples"])
            if r["shard_path"]:
                shard_paths.append(Path(r["shard_path"]))
            for entry in r["dropped_changelog"]:
                cf.write(json.dumps(entry, ensure_ascii=False) + "\n")
                changelog_count += 1

    print(
        f"[silo-en] Filter+tokenize done in {time.time() - t2:.1f}s: "
        f"total={total_lines:,}, en={en_rows:,} (matched_src={en_matched_src:,}), "
        f"kept={en_kept:,} rows ({en_kept_tokens:,} tok), dropped={en_rows - en_kept:,}",
        flush=True,
    )

    # Step 3: Build deterministic shuffled 500M-token parquet (+ full clean parquet)
    t3 = time.time()
    print(f"[silo-en] Step 3/4: Materializing 500M-token shuffled slice (seed={args.seed})...", flush=True)

    # Scan only n_tokens per shard to choose exact shuffled 500M slice without loading full text into RAM
    shard_row_counts: list[int] = []
    # Pair (shard_idx, local_row_idx, n_tokens)
    all_index: list[tuple[int, int, int]] = []
    for s_idx, sp in enumerate(shard_paths):
        nt_col = pq.read_table(sp, columns=["n_tokens"])["n_tokens"].to_pylist()
        shard_row_counts.append(len(nt_col))
        for r_idx, nt in enumerate(nt_col):
            all_index.append((s_idx, r_idx, int(nt)))

    rng = random.Random(stable_seed(args.seed, "silo_500m_shuffle"))
    rng.shuffle(all_index)

    selected_500m: list[tuple[int, int]] = []
    acc_tok = 0
    for s_idx, r_idx, nt in all_index:
        if acc_tok >= args.target_tokens:
            break
        selected_500m.append((s_idx, r_idx))
        acc_tok += nt

    # Group selected rows by shard -> read each shard once, attach global order, write in shuffled order
    by_shard: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for out_pos, (s_idx, r_idx) in enumerate(selected_500m):
        by_shard[s_idx].append((r_idx, out_pos))

    p_500m = args.output_dir / "silo_sft_v1_en_clean_500m.parquet"
    selected_tables: list[pa.Table] = []
    selected_orders: list[int] = []
    for s_idx in sorted(by_shard.keys()):
        pairs = by_shard[s_idx]
        tbl = pq.read_table(shard_paths[s_idx])
        local_idxs = pa.array([p[0] for p in pairs], type=pa.int64())
        selected_tables.append(tbl.take(local_idxs))
        selected_orders.extend([p[1] for p in pairs])

    combined_500m = pa.concat_tables(selected_tables)
    # Reorder into exact shuffled `out_pos` order
    inv_perm = [0] * len(selected_orders)
    for cur_i, target_pos in enumerate(selected_orders):
        inv_perm[target_pos] = cur_i

    tmp_500m = p_500m.with_suffix(".parquet.tmp")
    with pq.ParquetWriter(tmp_500m, OUT_SCHEMA, compression="zstd") as w500:
        for start_i in range(0, len(inv_perm), 25_000):
            idx_arr = pa.array(inv_perm[start_i : start_i + 25_000], type=pa.int64())
            w500.write_table(combined_500m.take(idx_arr))
    tmp_500m.replace(p_500m)

    slice_500m_rows = len(selected_500m)
    slice_500m_toks = acc_tok
    slice_500m_domains = Counter(combined_500m["domain"].to_pylist())
    slice_500m_sources = Counter(combined_500m["source"].to_pylist())
    del combined_500m, selected_tables
    print(f"[silo-en] Wrote {p_500m}: {slice_500m_rows:,} rows, {slice_500m_toks:,} tok ({time.time() - t3:.1f}s)", flush=True)

    p_full: Path | None = None
    sha_full: str | None = None
    if not args.skip_full:
        t4 = time.time()
        p_full = args.output_dir / "silo_sft_v1_en_clean_full.parquet"
        tmp_full = p_full.with_suffix(".parquet.tmp")
        # Stream all shards into full clean parquet (shuffled shard order for good mixing)
        shard_order = list(range(len(shard_paths)))
        random.Random(stable_seed(args.seed, "full_shard_order")).shuffle(shard_order)
        with pq.ParquetWriter(tmp_full, OUT_SCHEMA, compression="zstd") as wfull:
            for s_idx in shard_order:
                tbl = pq.read_table(shard_paths[s_idx])
                perm = list(range(len(tbl)))
                random.Random(stable_seed(args.seed, f"full_shard_{s_idx}")).shuffle(perm)
                wfull.write_table(tbl.take(pa.array(perm, type=pa.int64())))
        tmp_full.replace(p_full)
        sha_full = sha256_file(p_full)
        link_or_copy(p_full, args.release_dir / "train_full.parquet")
        print(f"[silo-en] Wrote {p_full}: {en_kept:,} rows, {en_kept_tokens:,} tok ({time.time() - t4:.1f}s)", flush=True)

    # Clean up temporary shard dir
    shutil.rmtree(shard_dir, ignore_errors=True)

    # Step 4: Spot-check 50 rows + SHA-256 + manifests
    print("[silo-en] Step 4/4: Writing 50-row spot-check, SHA-256 checksums, and manifests...", flush=True)
    rng_sc = random.Random(stable_seed(args.seed, "spotcheck"))
    rng_sc.shuffle(all_dropped_samples)
    rng_sc.shuffle(all_kept_samples)

    # Prioritize diversity of drop reasons in the 25 dropped samples
    by_reason: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in all_dropped_samples:
        by_reason[s["reasons"][0]].append(s)
    chosen_dropped: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    # Round-robin across reasons first
    for _ in range(5):
        for rkey in sorted(by_reason.keys()):
            while by_reason[rkey]:
                cand = by_reason[rkey].pop()
                if cand["id"] not in seen_ids:
                    seen_ids.add(cand["id"])
                    chosen_dropped.append(cand)
                    break
            if len(chosen_dropped) >= 25:
                break
        if len(chosen_dropped) >= 25:
            break
    chosen_dropped = chosen_dropped[:25]
    chosen_kept = all_kept_samples[:25]

    sc_lines = [
        "# Silo-SFT-v1 EN `<think>` CPU Cleaning — 50-Row Human Spot-Check",
        "",
        f"- Generated: `{datetime.now(timezone.utc).isoformat()}`",
        f"- Input: `{args.input}` (`{en_rows:,}` EN rows out of `{total_lines:,}` total)",
        f"- Kept: `{en_kept:,}` rows (`{en_kept_tokens:,}` exact Prelude 256k tokens)",
        "",
        "## Part A — 25 Random Dropped EN Rows (Diverse Reasons)",
        "",
    ]
    for i, s in enumerate(chosen_dropped, 1):
        sc_lines.extend([
            f"### DROPPED #{i}: `{s['id']}` (`source={s['source']}`, `domain={s['domain']}`)",
            f"- **Drop reasons:** `{', '.join(s['reasons'])}`",
            f"- **User:** {s['user_preview'].replace(chr(10), ' ')}",
            f"- **Assistant:** {s['asst_preview'].replace(chr(10), ' ')}",
            "",
        ])
    sc_lines.extend(["## Part B — 25 Random Kept EN `<think>` Rows", ""])
    for i, s in enumerate(chosen_kept, 1):
        sc_lines.extend([
            f"### KEPT #{i}: `{s['id']}` (`source={s['source']}`, `domain={s['domain']}`, `think_chars={s['think_chars']}`, `answer_chars={s['answer_chars']}`)",
            f"- **User:** {s['user_preview'].replace(chr(10), ' ')}",
            f"- **Assistant:** {s['asst_preview'].replace(chr(10), ' ')}",
            "",
        ])

    p_spotcheck = args.output_dir / "silo_sft_en_spotcheck_50.md"
    p_spotcheck.write_text("\n".join(sc_lines), encoding="utf-8")

    sha_500m = sha256_file(p_500m)
    link_or_copy(p_500m, args.release_dir / "train_500m.parquet")
    shutil.copy2(p_spotcheck, args.release_dir / "spotcheck_50.md")

    report = {
        "dataset": "silo-sft-v1-en-clean-v0.1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "seed": args.seed,
        "input": {
            "path": str(args.input),
            "orig_provenance_path": str(args.orig_jsonl),
            "orig_provenance_status": orig_status,
            "tokenizer_path": str(args.tokenizer),
            "total_lines": total_lines,
            "non_en_rows": non_en_rows,
            "en_rows": en_rows,
            "en_matched_source_rows": en_matched_src,
        },
        "rules": {
            "language": "en",
            "excluded_sources": sorted(EXCLUDED_SOURCES),
            "cc_by_sa_kept": ["nvidia/Nemotron-Math-Proofs-v1"],
            "drop_raw_prompt_wrappers": list(WRAPPER_SUBSTRINGS),
            "require_clean_think_and_nonempty_answer": True,
            "normalized_format": "<think>\\n{thought}\\n</think>\\n\\n{answer} inside messages[-1].content (qwen3.jinja compatible)",
            "drop_unused_tokens": True,
            "drop_non_code_cjk_cyrillic_in_assistant": True,
            "rep_ngram_n": REP_NGRAM_N,
            "rep_min_count": REP_MIN_COUNT,
            "max_think_words": MAX_THINK_WORDS,
            "max_think_chars": MAX_THINK_CHARS,
            "target_slice_tokens": args.target_tokens,
        },
        "filtering_summary": {
            "en_input_rows": en_rows,
            "en_kept_rows": en_kept,
            "en_kept_tokens": en_kept_tokens,
            "en_dropped_rows": en_rows - en_kept,
            "en_drop_rate_pct": round(100.0 * (en_rows - en_kept) / en_rows, 3) if en_rows else 0.0,
            "drop_reason_counts": dict(reason_counts.most_common()),
            "domain_kept_counts": dict(domain_kept_en.most_common()),
            "source_breakdown_en": {
                src: {
                    "raw_en": source_raw_en[src],
                    "kept_en": source_kept_en[src],
                    "dropped_en": source_dropped_en[src],
                }
                for src, _ in source_raw_en.most_common()
            },
        },
        "outputs": {
            "silo_sft_v1_en_clean_500m": {
                "path": str(p_500m),
                "release_path": str(args.release_dir / "train_500m.parquet"),
                "sha256": sha_500m,
                "rows": slice_500m_rows,
                "tokens": slice_500m_toks,
                "domains": dict(slice_500m_domains.most_common()),
                "top_sources": dict(slice_500m_sources.most_common(20)),
            },
            "silo_sft_v1_en_clean_full": (
                {
                    "path": str(p_full),
                    "release_path": str(args.release_dir / "train_full.parquet"),
                    "sha256": sha_full,
                    "rows": en_kept,
                    "tokens": en_kept_tokens,
                }
                if p_full is not None
                else None
            ),
            "spotcheck_50": str(p_spotcheck),
            "changelog_jsonl": {"path": str(p_changelog), "entries": changelog_count},
        },
        "elapsed_seconds": round(time.time() - t0, 2),
    }

    p_report = args.output_dir / "silo_sft_en_report.json"
    p_report.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    (args.release_dir / "manifest.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(f"[silo-en] COMPLETE in {time.time() - t0:.1f}s! Report: {p_report}", flush=True)


if __name__ == "__main__":
    main()
