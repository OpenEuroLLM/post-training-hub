#!/usr/bin/env python3
r"""Deterministic zero-GPU CPU cleaner for `allenai/Dolci-Think-SFT` (strict-EN `<think>` slice).

Pure ODC-BY 1.0 English `<think>` alternative to `LumiOpen/Silo-SFT-v1 EN` for **Exp 2B**.
Streams/downloads evenly spaced parquet shards from `allenai/Dolci-Think-SFT` into node-local
`/tmp` (immediately deleting each shard after processing -> ZERO `/shared_silo` cache bloat!),
applies deterministic CPU cleaning rules, computes exact token counts with Prelude's 256k
Qwen3-tokens tokenizer, and outputs:
  1. `/shared_silo/scratch/jonathan.burdge/oellm-posttrain/data/clean_pilots/dolci_think_en_clean_500m.parquet`
  2. `/shared_silo/scratch/jonathan.burdge/oellm-posttrain/data/clean_pilots/dolci_think_en_report.json`
  3. `/shared_silo/scratch/jonathan.burdge/oellm-posttrain/data/clean_pilots/dolci_think_en_spotcheck_50.md`
  4. HF-shareable versioned release under `clean_releases/dolci-think-en-clean-v0.1/`:
     `train_500m.parquet`, `manifest.json` (SHA-256), `changelog.jsonl`, `spotcheck_50.md`.

Format compatibility with `OpenEuroLLM/post-training`:
  Assistant turns are normalized cleanly to `<think>\n{thought}\n</think>\n\n{answer}` inside
  `messages[-1]["content"]`, directly compatible with `qwen3.jinja` + `thinking_conditioning=true`
  and `loader.py:_align_message_fields`.

Deterministic CPU filter rules:
  R1. Strict English filter:
      - Drop multilingual/non-EN sources (e.g. `Aya` or any source/id containing `aya`).
      - Drop rows containing non-Latin alien scripts (CJK/Kana/Hangul, Cyrillic, Arabic, Hebrew,
        Devanagari/Indic, Thai/Lao/Tib/Mya, Georgian, Ethiopic, Armenian, Khmer, or non-math
        Greek runs) in non-code user OR assistant text.
      - Drop non-English Latin-script rows using a deterministic European stopword & diacritic
        density classifier on non-code text (verified on 50-row spot-check).
  R2. Drop raw stringified prompt wrappers (`Assistant: User: System:`, `[{'type': 'text'`,
      `[{"type": "text"`).
  R3. Verify 100% clean `<think>...</think>` closure + non-empty `<think>` + non-empty final
      answer; drop any row containing `<unused\d+>`.
  R4. Drop `Rep24 >= 3` (any repeated 24-word n-gram occurring >= 3 times in `<think>` OR
      final answer) AND cap `<think>` to <= 12,000 words AND <= 48,000 chars.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import shutil
import tempfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download
from tokenizers import Tokenizer

MAX_THINK_WORDS = 12_000
MAX_THINK_CHARS = 48_000
REP_NGRAM_N = 24
REP_MIN_COUNT = 3

ALLOWED_ISOLATED_MATH_GREEK = frozenset("αβγδεθλμπσωΔΣΩηφψρτΓΘΛΦΨµ")

RE_UNUSED = re.compile(r"<unused\d+>")
RE_FENCED_CODE = re.compile(r"```[\s\S]*?```")
RE_INLINE_CODE = re.compile(r"`[^`\n]+`")
RE_URL = re.compile(r"https?://\S+")
RE_LATIN_WORD = re.compile(r"[A-Za-z\u00C0-\u024F\u1E00-\u1EFF]+")
RE_DIACRITIC = re.compile(r"[\u00C0-\u024F\u1E00-\u1EFF]")
RE_LATIN_CHAR = re.compile(r"[A-Za-z\u00C0-\u024F\u1E00-\u1EFF]")

RE_SCRIPT_BUCKETS: list[tuple[str, re.Pattern[str]]] = [
    ("cjk_kana_hangul", re.compile(
        r"[\u3400-\u4DBF\u4E00-\u9FFF\uF900-\uFAFF\U00020000-\U0002A6DF"
        r"\u3040-\u309F\u30A0-\u30FF\uFF65-\uFF9F"
        r"\uAC00-\uD7AF\u1100-\u11FF\u3130-\u318F]"
    )),
    ("cyrillic", re.compile(r"[\u0400-\u04FF\u0500-\u052F]")),
    ("arabic", re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF]")),
    ("hebrew", re.compile(r"[\u0590-\u05FF]")),
    ("devanagari_indic", re.compile(r"[\u0900-\u0DFF]")),
    ("thai_lao_tib_mya", re.compile(r"[\u0E00-\u109F]")),
    ("georgian", re.compile(r"[\u10A0-\u10FF\u1C90-\u1CBF\u2D00-\u2D2F]")),
    ("ethiopic", re.compile(r"[\u1200-\u137F\u1380-\u139F\u2D80-\u2DDF]")),
    ("armenian", re.compile(r"[\u0530-\u058F]")),
    ("khmer", re.compile(r"[\u1780-\u17FF]")),
]
RE_GREEK_PROSE = re.compile(r"[άέήίόύώΐΰΆΈΉΊΌΎΏ]|[\u0370-\u03FF\u1F00-\u1FFF]{3,}")

EXCLUDED_SOURCE_SUBSTRINGS = (
    ("excluded_license_source:synthetic-2", "synthetic-2"),
    ("excluded_license_source:intellect-3", "intellect-3"),
    ("excluded_license_source:stack-v3", "stack-v3"),
    ("excluded_identity_source:olmo-identity", "olmo identity"),
)

WRAPPER_SUBSTRINGS = (
    "Assistant: User: System:",
    "[{'type': 'text'",
    '[{"type": "text"',
)

EN_STOPWORDS = frozenset({
    "the", "and", "of", "to", "is", "in", "that", "for", "with", "are", "this", "be",
    "as", "on", "by", "from", "at", "or", "an", "not", "can", "we", "you", "it",
    "have", "will", "which", "has", "also", "using", "their", "they", "would", "there",
    "been", "were", "when", "what", "if", "then", "than", "so", "into", "about",
})

NON_EN_LATIN_STOPWORDS = frozenset({
    # German
    "der", "die", "das", "und", "ist", "ein", "eine", "einen", "einem", "mit", "für", "auf", "nicht", "sich", "sind", "wird", "auch", "oder", "aber", "nach", "über",
    # French
    "les", "des", "une", "est", "pour", "dans", "avec", "sur", "pas", "que", "qui", "sont", "mais", "cette", "nous", "vous", "plus", "comme", "être", "aussi",
    # Spanish
    "los", "las", "una", "por", "para", "con", "del", "pero", "como", "más", "este", "esta", "son", "entre", "sobre", "también", "puede", "cuando", "donde",
    # Italian
    "gli", "della", "delle", "sono", "anche", "questo", "questa", "che", "non", "per", "con", "degli", "nella", "essere", "come", "più",
    # Portuguese
    "uma", "não", "com", "são", "dos", "das", "pelo", "pela", "como", "mais", "também", "pode", "sobre", "entre", "você", "isso",
    # Dutch
    "een", "het", "van", "met", "voor", "zijn", "niet", "ook", "maar", "deze", "wordt", "door", "naar",
    # Nordic (sv/da/no/fi)
    "och", "att", "det", "som", "med", "för", "inte", "är", "ett", "eller", "fra", "til", "ikke", "jeg", "detta", "että", "olla", "mutta", "sekä",
    # Polish / Czech / Slovak / Hungarian / Romanian / Turkish
    "jest", "się", "nie", "jak", "przez", "ale", "oraz", "tylko", "można", "który", "nebo", "jsou", "které", "jako", "hogy", "nem", "egy", "vagy", "amely", "este", "sunt", "pentru", "care", "bir", "için", "olarak", "daha",
})

OUT_SCHEMA = pa.schema([
    ("id", pa.large_string()),
    ("source", pa.large_string()),
    ("lang", pa.large_string()),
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


def strip_code_and_urls(text: str) -> str:
    text = RE_FENCED_CODE.sub(" ", text)
    text = RE_INLINE_CODE.sub(" ", text)
    text = RE_URL.sub(" ", text)
    return text


def detect_non_en_scripts(noncode_text: str) -> list[str]:
    hits: list[str] = []
    for name, pat in RE_SCRIPT_BUCKETS:
        if pat.search(noncode_text):
            hits.append(f"alien_script:{name}")
    # Flag Greek prose words (accented Greek vowels or 3+ consecutive Greek letters),
    # preserving legitimate English math/physics Greek symbols (e.g. sinϕ, cosθ, Δx, αβ).
    if RE_GREEK_PROSE.search(noncode_text):
        hits.append("alien_script:greek_prose")
    return hits


def is_non_english_latin(noncode_text: str) -> bool:
    """Fast deterministic Latin non-EN check using stopwords & diacritic density."""
    words = [w.lower() for w in RE_LATIN_WORD.findall(noncode_text)]
    if len(words) < 12:
        return False
    en_sw = sum(1 for w in words if w in EN_STOPWORDS)
    non_en_sw = sum(1 for w in words if w in NON_EN_LATIN_STOPWORDS)
    if non_en_sw >= 4 and non_en_sw > en_sw * 0.65:
        return True
    alpha_chars = sum(len(w) for w in words)
    if alpha_chars >= 100:
        diac = len(RE_DIACRITIC.findall(noncode_text))
        diac_ratio = diac / alpha_chars
        if diac_ratio > 0.045:
            return True
        if diac_ratio > 0.02 and en_sw == 0:
            return True
    return False


def has_rep_ngram(text: str, n: int = REP_NGRAM_N, min_count: int = REP_MIN_COUNT) -> bool:
    words = text.lower().split()
    total = len(words)
    if total < n * min_count:
        return False
    counts: dict[tuple[str, ...], int] = {}
    for i in range(total - n + 1):
        gram = tuple(words[i : i + n])
        c = counts.get(gram, 0) + 1
        if c >= min_count:
            return True
        counts[gram] = c
    return False


def parse_clean_think(content: str) -> tuple[str | None, str | None, str | None]:
    if "<think>" not in content or "</think>" not in content:
        return None, None, "malformed_think:missing_tags"
    if content.count("</think>") != 1 or content.count("<think>") != 1:
        return None, None, "malformed_think:multiple_tags"
    s_idx = content.find("<think>")
    e_idx = content.find("</think>")
    if e_idx < s_idx:
        return None, None, "malformed_think:inverted_tags"
    if content[:s_idx].strip():
        return None, None, "malformed_think:prefix_before_think"
    think_txt = content[s_idx + len("<think>") : e_idx].strip()
    ans_txt = content[e_idx + len("</think>") :].strip()
    if not think_txt:
        return None, None, "malformed_think:empty_think"
    if not ans_txt:
        return None, None, "malformed_think:empty_answer"
    return think_txt, ans_txt, None


def _process_dolci_shard(
    repo_id: str,
    shard_relpath: str,
    shard_idx: int,
    tmp_dir: Path,
    tok_json: str,
    seed: int,
    out_clean_dir: Path,
) -> dict[str, Any]:
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    dl_dir = tmp_dir / f"dl_{shard_idx:03d}"
    dl_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(stable_seed(seed, f"dolci_shard:{shard_idx}"))

    try:
        local_file = Path(
            hf_hub_download(
                repo_id=repo_id,
                filename=shard_relpath,
                repo_type="dataset",
                local_dir=str(dl_dir),
            )
        )
        tbl = pq.read_table(local_file)
        ids = tbl["id"].to_pylist()
        sources = tbl["source"].to_pylist()
        msgs_col = tbl["messages"].to_pylist()
        del tbl

        tok = Tokenizer.from_file(tok_json)
        kept_rows: list[dict[str, Any]] = []
        texts_to_tok: list[str] = []

        reason_counts: Counter[str] = Counter()
        source_raw: Counter[str] = Counter()
        source_kept: Counter[str] = Counter()
        source_dropped: Counter[str] = Counter()
        dropped_changelog: list[dict[str, Any]] = []
        dropped_samples: list[dict[str, Any]] = []
        kept_samples: list[dict[str, Any]] = []

        for rid, src, msgs in zip(ids, sources, msgs_col):
            rid_s = str(rid or "")
            src_s = str(src or "unknown")
            source_raw[src_s] += 1
            reasons: list[str] = []

            # R0: Licensing & third-party identity exclusions (SYNTHETIC-2, OLMo Identity, etc.)
            src_low = src_s.lower()
            rid_low = rid_s.lower()
            for tag, sub_str in EXCLUDED_SOURCE_SUBSTRINGS:
                if sub_str in src_low or sub_str in rid_low:
                    reasons.append(tag)

            # R1a: Drop multilingual / Aya sources
            if not reasons and ("aya" in src_low or rid_low.startswith("aya")):
                reasons.append(f"non_en_source:{src_s}")

            # Structural message check
            if not reasons and (not msgs or len(msgs) < 2 or msgs[-1].get("role") != "assistant"):
                reasons.append("malformed_messages")

            all_text = "\n".join(
                m.get("content", "") for m in (msgs or [])
                if isinstance(m, dict) and isinstance(m.get("content"), str)
            )

            # R3a: <unused\d+>
            if not reasons and RE_UNUSED.search(all_text):
                reasons.append("unused_token")

            # R2: Raw prompt wrappers
            if not reasons and any(w in all_text for w in WRAPPER_SUBSTRINGS):
                reasons.append("raw_prompt_wrapper")

            # R3b: Clean <think>...</think> + non-empty final answer
            think_txt: str | None = None
            ans_txt: str | None = None
            if not reasons:
                asst_raw = msgs[-1].get("content") or ""
                think_txt, ans_txt, err = parse_clean_think(asst_raw)
                if err is not None:
                    reasons.append(err)

            # R1b + R1c: Strict EN script check & Latin non-EN detector (on non-code user + assistant)
            if not reasons and think_txt is not None and ans_txt is not None:
                user_text = "\n".join(m.get("content", "") for m in msgs if m.get("role") == "user")
                user_nc = strip_code_and_urls(user_text)
                asst_nc = strip_code_and_urls(think_txt + "\n" + ans_txt)
                ans_nc = strip_code_and_urls(ans_txt)

                script_hits = detect_non_en_scripts(asst_nc)
                if not script_hits:
                    script_hits = detect_non_en_scripts(user_nc)
                if script_hits:
                    reasons.extend(script_hits)
                elif is_non_english_latin(ans_nc) or is_non_english_latin(user_nc):
                    reasons.append("non_en_latin")

            # R4: Think length cap & Rep24 >= 3
            if not reasons and think_txt is not None and ans_txt is not None:
                if len(think_txt) > MAX_THINK_CHARS or len(think_txt.split()) > MAX_THINK_WORDS:
                    reasons.append("think_too_long")
                elif has_rep_ngram(think_txt) or has_rep_ngram(ans_txt):
                    reasons.append("rep24_ge_3")

            if reasons:
                source_dropped[src_s] += 1
                for r in reasons:
                    reason_counts[r] += 1
                dropped_changelog.append({"action": "drop", "id": rid_s, "source": src_s, "reasons": reasons})
                if len(dropped_samples) < 10 or rng.random() < 0.004:
                    u_prev = next((m.get("content", "") for m in (msgs or []) if m.get("role") == "user"), "")[:320]
                    a_prev = (msgs[-1].get("content", "") if msgs else "")[:480]
                    sample_obj = {
                        "id": rid_s,
                        "source": src_s,
                        "reasons": reasons,
                        "user_preview": u_prev,
                        "asst_preview": a_prev,
                    }
                    if len(dropped_samples) < 10:
                        dropped_samples.append(sample_obj)
                    else:
                        dropped_samples[rng.randrange(len(dropped_samples))] = sample_obj
                continue

            # Kept! Normalize last assistant turn cleanly for qwen3.jinja
            norm_msgs: list[dict[str, str]] = []
            for j, m in enumerate(msgs):
                role = str(m.get("role") or "")
                content = str(m.get("content") or "")
                if j == len(msgs) - 1 and role == "assistant":
                    content = f"<think>\n{think_txt}\n</think>\n\n{ans_txt}"
                norm_msgs.append({"role": role, "content": content})

            source_kept[src_s] += 1
            kept_rows.append({
                "id": rid_s,
                "source": src_s,
                "lang": "en",
                "n_tokens": 0,
                "think_chars": len(think_txt or ""),
                "answer_chars": len(ans_txt or ""),
                "messages": norm_msgs,
            })
            texts_to_tok.append("\n".join(m["content"] for m in norm_msgs))

            if len(kept_samples) < 8 or rng.random() < 0.002:
                sample_obj = {
                    "id": rid_s,
                    "source": src_s,
                    "think_chars": len(think_txt or ""),
                    "answer_chars": len(ans_txt or ""),
                    "user_preview": norm_msgs[0]["content"][:320],
                    "asst_preview": norm_msgs[-1]["content"][:480],
                }
                if len(kept_samples) < 8:
                    kept_samples.append(sample_obj)
                else:
                    kept_samples[rng.randrange(len(kept_samples))] = sample_obj

        # Batch tokenize kept rows
        total_kept_toks = 0
        bs = 1024
        for start in range(0, len(texts_to_tok), bs):
            encs = tok.encode_batch(texts_to_tok[start : start + bs], add_special_tokens=False)
            for j, enc in enumerate(encs):
                row_d = kept_rows[start + j]
                ntok = len(enc.ids) + 8 * max(2, len(row_d["messages"]))
                row_d["n_tokens"] = ntok
                total_kept_toks += ntok

        shard_out = out_clean_dir / f"clean_{shard_idx:03d}.parquet"
        if kept_rows:
            pq.write_table(pa.Table.from_pylist(kept_rows, schema=OUT_SCHEMA), shard_out, compression="zstd")

        return {
            "shard_idx": shard_idx,
            "shard_relpath": shard_relpath,
            "clean_path": str(shard_out) if kept_rows else None,
            "input_rows": len(ids),
            "kept_rows": len(kept_rows),
            "kept_tokens": total_kept_toks,
            "reason_counts": dict(reason_counts),
            "source_raw": dict(source_raw),
            "source_kept": dict(source_kept),
            "source_dropped": dict(source_dropped),
            "dropped_changelog": dropped_changelog,
            "dropped_samples": dropped_samples,
            "kept_samples": kept_samples,
        }
    finally:
        shutil.rmtree(dl_dir, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Deterministic CPU cleaner for allenai/Dolci-Think-SFT EN <think>.")
    parser.add_argument("--repo-id", default="allenai/Dolci-Think-SFT")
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
            "clean_releases/dolci-think-en-clean-v0.1"
        ),
    )
    parser.add_argument("--target-tokens", type=int, default=500_000_000)
    parser.add_argument("--num-shards", type=int, default=20, help="Evenly spaced shards across the 156 pre-shuffled shards.")
    parser.add_argument("--download-workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.time()
    tok_json = args.tokenizer / "tokenizer.json" if args.tokenizer.is_dir() else args.tokenizer
    if not tok_json.exists():
        raise FileNotFoundError(f"Tokenizer file not found: {tok_json}")

    api = HfApi()
    info = api.dataset_info(args.repo_id)
    repo_sha = info.sha
    all_shards = sorted(f for f in api.list_repo_files(args.repo_id, repo_type="dataset") if f.endswith(".parquet"))
    n_total = len(all_shards)
    if args.num_shards >= n_total:
        chosen_shards = [(i, all_shards[i]) for i in range(n_total)]
    else:
        idxs = sorted({round(i * (n_total - 1) / (args.num_shards - 1)) for i in range(args.num_shards)})
        chosen_shards = [(i, all_shards[i]) for i in idxs]

    print(
        f"[dolci-think] Repo: {args.repo_id} (sha={repo_sha[:12]}) | "
        f"processing {len(chosen_shards)}/{n_total} evenly spaced shards | target={args.target_tokens:,} tok",
        flush=True,
    )

    tmp_root = Path(tempfile.mkdtemp(prefix="dolci_think_en_", dir=os.environ.get("TMPDIR", "/tmp")))
    clean_dir = tmp_root / "clean_shards"
    clean_dir.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.release_dir.mkdir(parents=True, exist_ok=True)

    try:
        results: list[dict[str, Any]] = []
        with ProcessPoolExecutor(max_workers=args.download_workers) as ex:
            futs = [
                ex.submit(
                    _process_dolci_shard,
                    args.repo_id,
                    relp,
                    idx,
                    tmp_root,
                    str(tok_json),
                    args.seed,
                    clean_dir,
                )
                for idx, relp in chosen_shards
            ]
            done = 0
            for fut in as_completed(futs):
                res = fut.result()
                results.append(res)
                done += 1
                print(
                    f"[dolci-think]   shard {done}/{len(chosen_shards)} ({res['shard_relpath']}): "
                    f"kept {res['kept_rows']:,}/{res['input_rows']:,} ({res['kept_tokens']/1e6:.1f}M tok)",
                    flush=True,
                )
        results.sort(key=lambda x: x["shard_idx"])

        total_in = sum(r["input_rows"] for r in results)
        total_kept = sum(r["kept_rows"] for r in results)
        total_kept_toks = sum(r["kept_tokens"] for r in results)

        reason_counts: Counter[str] = Counter()
        source_raw: Counter[str] = Counter()
        source_kept: Counter[str] = Counter()
        source_dropped: Counter[str] = Counter()
        all_dropped_samples: list[dict[str, Any]] = []
        all_kept_samples: list[dict[str, Any]] = []
        clean_shard_paths: list[Path] = []

        p_changelog = args.release_dir / "changelog.jsonl"
        changelog_count = 0
        with p_changelog.open("w", encoding="utf-8") as cf:
            for r in results:
                reason_counts.update(r["reason_counts"])
                source_raw.update(r["source_raw"])
                source_kept.update(r["source_kept"])
                source_dropped.update(r["source_dropped"])
                all_dropped_samples.extend(r["dropped_samples"])
                all_kept_samples.extend(r["kept_samples"])
                if r["clean_path"]:
                    clean_shard_paths.append(Path(r["clean_path"]))
                for entry in r["dropped_changelog"]:
                    cf.write(json.dumps(entry, ensure_ascii=False) + "\n")
                    changelog_count += 1

        print(
            f"[dolci-think] Filtered {total_in:,} rows across {len(chosen_shards)} shards -> "
            f"kept {total_kept:,} rows ({total_kept_toks/1e6:.1f}M tok, "
            f"dropped {total_in - total_kept:,} = {100.0*(total_in - total_kept)/max(1,total_in):.2f}%)",
            flush=True,
        )
        if total_kept_toks < args.target_tokens:
            raise RuntimeError(
                f"Collected only {total_kept_toks:,} clean tokens (< target {args.target_tokens:,}); increase --num-shards."
            )

        # Concatenate clean shards, deterministically shuffle (seed=42), and slice to exact 500M tokens
        tbl_all = pa.concat_tables([pq.read_table(p) for p in clean_shard_paths])
        ntoks_all = tbl_all["n_tokens"].to_pylist()
        perm = list(range(len(ntoks_all)))
        random.Random(stable_seed(args.seed, "dolci_500m_shuffle")).shuffle(perm)

        selected_idxs: list[int] = []
        acc_tok = 0
        for idx in perm:
            if acc_tok >= args.target_tokens:
                break
            selected_idxs.append(idx)
            acc_tok += int(ntoks_all[idx])

        tbl_500m = tbl_all.take(pa.array(selected_idxs, type=pa.int64()))
        del tbl_all

        p_500m = args.output_dir / "dolci_think_en_clean_500m.parquet"
        tmp_500m = p_500m.with_suffix(".parquet.tmp")
        pq.write_table(tbl_500m, tmp_500m, compression="zstd")
        tmp_500m.replace(p_500m)

        slice_rows = len(tbl_500m)
        slice_sources = Counter(tbl_500m["source"].to_pylist())
        slice_think_chars = sorted(tbl_500m["think_chars"].to_pylist())
        slice_ans_chars = sorted(tbl_500m["answer_chars"].to_pylist())
        del tbl_500m

        # Write 50-row spotcheck (25 diverse dropped + 25 kept)
        rng_sc = random.Random(stable_seed(args.seed, "spotcheck"))
        rng_sc.shuffle(all_dropped_samples)
        rng_sc.shuffle(all_kept_samples)
        by_reason: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for s in all_dropped_samples:
            by_reason[s["reasons"][0]].append(s)
        chosen_dropped: list[dict[str, Any]] = []
        seen: set[str] = set()
        for _ in range(8):
            for rkey in sorted(by_reason.keys()):
                while by_reason[rkey]:
                    cand = by_reason[rkey].pop()
                    if cand["id"] not in seen:
                        seen.add(cand["id"])
                        chosen_dropped.append(cand)
                        break
                if len(chosen_dropped) >= 25:
                    break
            if len(chosen_dropped) >= 25:
                break
        chosen_dropped = chosen_dropped[:25]
        chosen_kept = all_kept_samples[:25]

        sc_lines = [
            "# allenai/Dolci-Think-SFT EN `<think>` CPU Cleaning — 50-Row Human Spot-Check",
            "",
            f"- Generated: `{datetime.now(timezone.utc).isoformat()}`",
            f"- Input: `{args.repo_id}` (`{len(chosen_shards)}/{n_total}` evenly spaced shards, `{total_in:,}` rows)",
            f"- Kept pool: `{total_kept:,}` rows (`{total_kept_toks:,}` tok) -> 500M slice: `{slice_rows:,}` rows (`{acc_tok:,}` tok)",
            "",
            "## Part A — 25 Random Dropped Rows (Diverse Reasons)",
            "",
        ]
        for i, s in enumerate(chosen_dropped, 1):
            sc_lines.extend([
                f"### DROPPED #{i}: `{s['id']}` (`source={s['source']}`)",
                f"- **Drop reasons:** `{', '.join(s['reasons'])}`",
                f"- **User:** {s['user_preview'].replace(chr(10), ' ')}",
                f"- **Assistant:** {s['asst_preview'].replace(chr(10), ' ')}",
                "",
            ])
        sc_lines.extend(["## Part B — 25 Random Kept Strict-EN `<think>` Rows", ""])
        for i, s in enumerate(chosen_kept, 1):
            sc_lines.extend([
                f"### KEPT #{i}: `{s['id']}` (`source={s['source']}`, `think_chars={s['think_chars']}`, `answer_chars={s['answer_chars']}`)",
                f"- **User:** {s['user_preview'].replace(chr(10), ' ')}",
                f"- **Assistant:** {s['asst_preview'].replace(chr(10), ' ')}",
                "",
            ])

        p_spotcheck = args.output_dir / "dolci_think_en_spotcheck_50.md"
        p_spotcheck.write_text("\n".join(sc_lines), encoding="utf-8")

        sha_500m = sha256_file(p_500m)
        link_or_copy(p_500m, args.release_dir / "train_500m.parquet")
        shutil.copy2(p_spotcheck, args.release_dir / "spotcheck_50.md")

        def _pcts(arr: list[int]) -> dict[str, int | float]:
            n = len(arr)
            if not n:
                return {"min": 0, "median": 0, "p90": 0, "max": 0, "mean": 0.0}
            return {
                "min": arr[0],
                "median": arr[n // 2],
                "p90": arr[min(n - 1, int(0.90 * n))],
                "max": arr[-1],
                "mean": round(sum(arr) / n, 1),
            }

        report = {
            "dataset": "dolci-think-en-clean-v0.1",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "seed": args.seed,
            "license": "ODC-BY-1.0",
            "input": {
                "repo_id": args.repo_id,
                "repo_sha": repo_sha,
                "total_repo_shards": n_total,
                "processed_shards_count": len(chosen_shards),
                "processed_shards": [relp for _, relp in chosen_shards],
                "tokenizer_path": str(args.tokenizer),
                "input_rows": total_in,
            },
            "rules": {
                "excluded_source_substrings": [tag for tag, _ in EXCLUDED_SOURCE_SUBSTRINGS],
                "strict_english_filter": True,
                "drop_aya_and_multilingual_sources": True,
                "drop_non_en_scripts_and_latin_non_en": True,
                "drop_raw_prompt_wrappers": list(WRAPPER_SUBSTRINGS),
                "require_clean_think_and_nonempty_answer": True,
                "normalized_format": "<think>\\n{thought}\\n</think>\\n\\n{answer} inside messages[-1].content (qwen3.jinja compatible)",
                "drop_unused_tokens": True,
                "rep_ngram_n": REP_NGRAM_N,
                "rep_min_count": REP_MIN_COUNT,
                "max_think_words": MAX_THINK_WORDS,
                "max_think_chars": MAX_THINK_CHARS,
                "target_slice_tokens": args.target_tokens,
            },
            "filtering_summary": {
                "input_rows": total_in,
                "kept_rows_pool": total_kept,
                "kept_tokens_pool": total_kept_toks,
                "dropped_rows": total_in - total_kept,
                "drop_rate_pct": round(100.0 * (total_in - total_kept) / max(1, total_in), 3),
                "drop_reason_counts": dict(reason_counts.most_common()),
                "source_breakdown": {
                    src: {
                        "raw": source_raw[src],
                        "kept": source_kept[src],
                        "dropped": source_dropped[src],
                    }
                    for src, _ in source_raw.most_common()
                },
            },
            "outputs": {
                "dolci_think_en_clean_500m": {
                    "path": str(p_500m),
                    "release_path": str(args.release_dir / "train_500m.parquet"),
                    "sha256": sha_500m,
                    "rows": slice_rows,
                    "tokens": acc_tok,
                    "mean_tokens_per_row": round(acc_tok / max(1, slice_rows), 1),
                    "think_chars": _pcts(slice_think_chars),
                    "answer_chars": _pcts(slice_ans_chars),
                    "sources": dict(slice_sources.most_common()),
                },
                "spotcheck_50": str(p_spotcheck),
                "changelog_jsonl": {"path": str(p_changelog), "entries": changelog_count},
            },
            "elapsed_seconds": round(time.time() - t0, 2),
        }

        p_report = args.output_dir / "dolci_think_en_report.json"
        p_report.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        (args.release_dir / "manifest.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(
            f"[dolci-think] COMPLETE in {time.time() - t0:.1f}s! "
            f"{p_500m} ({slice_rows:,} rows, {acc_tok:,} tok, sha256={sha_500m[:12]}...)",
            flush=True,
        )
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    main()
