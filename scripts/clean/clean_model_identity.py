#!/usr/bin/env python3
r"""Deterministic zero-GPU CPU cleaner for `openeurollm/openeurollm-model-identity`.

Pulls `openeurollm/openeurollm-model-identity` at `--revision v3.1.0-prelude`,
applies deterministic quality & factual-integrity rules, logs every exact
drop/edit in `changelog.jsonl`, and writes a versioned, HF-shareable release:
  - `train.parquet` (and `validation.parquet` if present)
  - `manifest.json` (input metadata, rule thresholds, counts, SHA-256 checksums)
  - `changelog.jsonl` (row-level audit trail of every dropped or patched row)
  - `model_identity_report.json`

Deterministic cleaning rules:
  R1. Drop non-release languages if present (`ka`/`kat_Geor`, `ru`/`rus_Cyrl`).
  R2. Drop any row containing `<unused\d+>` tokens.
  R3. Deterministic per-language Unicode script whitelist on non-EN rows (outside code/URLs):
      catches all ~93 Gemma-4 foreign-script injections across the 16 affected non-EN languages
      (CJK, Kana, Hangul, Arabic, Hebrew, Devanagari/Indic, Thai, Georgian, Ethiopic, Armenian,
      Cyrillic inside Latin-script EU languages, and Greek outside `el` except isolated math symbols).
  R4. Drop verified factual inversions & severe low-resource mistranslations found in audit:
      - Hungarian (`hu`): `leggyeng` ("weakest" inversion of "strongest" in `languages`).
      - Maltese (`mt`): `fl-aħħar ta' 2026` / `fl-aħħar setback tal-2026` ("end of 2026"
        inversion of "first half of 2026" in `knowledge_cutoff`) & `riparazzjoni tal-biki`
        ("repair shop of crying" mistranslation of Velofix bike repairs).
      - Basque (`eu`): `2026ko lehen zazpi hilabeteetan` ("first seven months of 2026"
        inversion of "first half of 2026") & `txikleta konpondoen` ("chewing-gum repair shop").
      - Icelandic (`is`): `Kynnslóðu þig` ("reproduce yourself" mistranslation of "introduce yourself").
  R5. Drop `"No, I'm not ChatGPT"` pairing mismatches (`operator_persona` or any row where the
      assistant mentions `ChatGPT` when no user turn mentions `ChatGPT`, `OpenAI`, or `GPT`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

EXCLUDED_NON_RELEASE_LANGS = {"ka", "kat_Geor", "ru", "rus_Cyrl"}
CYRILLIC_ALLOWED_LANGS = {"bg", "mk", "sr", "uk", "bul_Cyrl", "mkd_Cyrl", "srp_Cyrl", "srp_Latn", "ukr_Cyrl"}
GREEK_ALLOWED_LANGS = {"el", "ell_Grek"}
ALLOWED_ISOLATED_MATH_GREEK = frozenset("αβγδεθλμπσωΔΣΩηφψρτΓΘΛΦΨµ")

RE_UNUSED_TOKEN = re.compile(r"<unused\d+>")
RE_FENCED_CODE = re.compile(r"```[\s\S]*?```")
RE_INLINE_CODE = re.compile(r"`[^`\n]+`")
RE_URL = re.compile(r"https?://\S+")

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

# Verified factual inversions & severe mistranslations per language
FACTUAL_INVERSION_PATTERNS: list[tuple[str, str, re.Pattern[str]]] = [
    ("hu", "factual_inversion:hu_weakest", re.compile(r"leggyeng", re.IGNORECASE)),
    ("mt", "factual_inversion:mt_end_of_2026", re.compile(r"fl-aħħar\s+(?:setback\s+)?(?:ta'|tal-)2026", re.IGNORECASE)),
    ("mt", "mistranslation:mt_crying_repair", re.compile(r"riparazzjoni\s+tal-biki", re.IGNORECASE)),
    ("eu", "factual_inversion:eu_seven_months_2026", re.compile(r"2026ko\s+lehen\s+zazpi\s+hilabete", re.IGNORECASE)),
    ("eu", "mistranslation:eu_chewing_gum_repair", re.compile(r"txikleta\s+konpondoen", re.IGNORECASE)),
    ("is", "mistranslation:is_reproduce_yourself", re.compile(r"kynnslóðu\s+þig", re.IGNORECASE)),
]


def strip_code_and_urls(text: str) -> str:
    text = RE_FENCED_CODE.sub(" ", text)
    text = RE_INLINE_CODE.sub(" ", text)
    text = RE_URL.sub(" ", text)
    return text


def detect_alien_scripts(text: str, lang: str) -> list[str]:
    cleaned = strip_code_and_urls(text)
    hits: list[str] = []
    for name, pat in RE_SCRIPT_BUCKETS:
        if pat.search(cleaned):
            hits.append(f"alien_script:{name}")
    if lang not in CYRILLIC_ALLOWED_LANGS and RE_CYRILLIC.search(cleaned):
        hits.append("alien_script:cyrillic")
    if lang not in GREEK_ALLOWED_LANGS:
        for m in RE_GREEK_RUN.finditer(cleaned):
            span = m.group(0)
            if len(span) >= 2:
                hits.append("alien_script:greek")
                break
            ch = span[0]
            if ch not in ALLOWED_ISOLATED_MATH_GREEK:
                hits.append("alien_script:greek")
                break
            start, end = m.start(), m.end()
            left_l = start > 0 and bool(RE_LATIN_CHAR.match(cleaned[start - 1]))
            right_l = end < len(cleaned) and bool(RE_LATIN_CHAR.match(cleaned[end]))
            if left_l and right_l:
                hits.append("alien_script:greek_intraword")
                break
    return hits


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def check_row(row: dict[str, Any]) -> list[str]:
    """Evaluate all deterministic rules on a single identity row and return drop reasons."""
    lang = row.get("language") or row.get("lang") or ""
    msgs = row.get("messages") or []
    reasons: list[str] = []

    if lang in EXCLUDED_NON_RELEASE_LANGS:
        reasons.append(f"excluded_non_release_lang:{lang}")

    all_text = "\n".join(m.get("content", "") for m in msgs if isinstance(m.get("content"), str))
    user_text = "\n".join(m.get("content", "") for m in msgs if m.get("role") == "user" and isinstance(m.get("content"), str))
    asst_text = "\n".join(m.get("content", "") for m in msgs if m.get("role") == "assistant" and isinstance(m.get("content"), str))

    if RE_UNUSED_TOKEN.search(all_text):
        reasons.append("unused_token")

    # Alien scripts on non-EN rows
    if lang != "en":
        reasons.extend(detect_alien_scripts(all_text, lang))

    # Verified factual inversions & severe low-resource mistranslations
    for target_lang, tag, pat in FACTUAL_INVERSION_PATTERNS:
        if lang == target_lang and pat.search(all_text):
            reasons.append(tag)

    # "No, I'm not ChatGPT" pairing mismatch (assistant mentions ChatGPT when user did not mention ChatGPT/OpenAI/GPT)
    if "chatgpt" in asst_text.lower():
        u_low = user_text.lower()
        if not any(k in u_low for k in ("chatgpt", "openai", "gpt", "chat gpt")):
            reasons.append("pairing_mismatch:unprompted_chatgpt_denial")

    return reasons


def clean_split(
    jsonl_path: Path,
    split_name: str,
    changelog_entries: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows_raw = [json.loads(line) for line in jsonl_path.open("r", encoding="utf-8") if line.strip()]
    kept: list[dict[str, Any]] = []
    reason_counts: Counter[str] = Counter()
    per_lang_raw: Counter[str] = Counter()
    per_lang_kept: Counter[str] = Counter()
    per_lang_drop_reasons: dict[str, Counter[str]] = defaultdict(Counter)

    for row in rows_raw:
        lang = row.get("language") or row.get("lang") or ""
        per_lang_raw[lang] += 1
        reasons = check_row(row)
        if reasons:
            for r in reasons:
                reason_counts[r] += 1
                per_lang_drop_reasons[lang][r] += 1
            msgs = row.get("messages") or []
            u_prev = " ".join(m.get("content", "") for m in msgs if m.get("role") == "user")[:200]
            a_prev = " ".join(m.get("content", "") for m in msgs if m.get("role") == "assistant")[:240]
            changelog_entries.append(
                {
                    "split": split_name,
                    "action": "drop",
                    "id": row.get("id"),
                    "language": lang,
                    "category": row.get("category"),
                    "reasons": reasons,
                    "user_preview": u_prev,
                    "assistant_preview": a_prev,
                }
            )
        else:
            # Normalize messages strictly to role/content for seamless post-training concat
            clean_row = dict(row)
            clean_row["messages"] = [
                {"role": str(m["role"]), "content": str(m["content"])}
                for m in (row.get("messages") or [])
            ]
            kept.append(clean_row)
            per_lang_kept[lang] += 1

    stats = {
        "split": split_name,
        "input_rows": len(rows_raw),
        "kept_rows": len(kept),
        "dropped_rows": len(rows_raw) - len(kept),
        "drop_rate_pct": round(100.0 * (len(rows_raw) - len(kept)) / len(rows_raw), 3) if rows_raw else 0.0,
        "drop_reason_counts": dict(reason_counts.most_common()),
        "per_language": {
            lg: {
                "raw_rows": per_lang_raw[lg],
                "kept_rows": per_lang_kept[lg],
                "dropped_rows": per_lang_raw[lg] - per_lang_kept[lg],
                "drop_reasons": dict(per_lang_drop_reasons[lg]),
            }
            for lg in sorted(per_lang_raw.keys())
        },
    }
    return kept, stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Deterministic CPU cleaner for openeurollm-model-identity.")
    parser.add_argument("--repo-id", default="openeurollm/openeurollm-model-identity")
    parser.add_argument("--revision", default="v3.1.0-prelude")
    parser.add_argument(
        "--release-dir",
        type=Path,
        default=Path(
            "/shared_silo/scratch/jonathan.burdge/oellm-posttrain/data/"
            "clean_releases/openeurollm-model-identity-clean-v0.1"
        ),
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.time()
    args.release_dir.mkdir(parents=True, exist_ok=True)
    print(f"[identity] Downloading {args.repo_id}@{args.revision}...", flush=True)

    train_src = Path(hf_hub_download(args.repo_id, "data/train.jsonl", repo_type="dataset", revision=args.revision))
    val_src = Path(hf_hub_download(args.repo_id, "data/validation.jsonl", repo_type="dataset", revision=args.revision))

    changelog: list[dict[str, Any]] = []
    train_kept, train_stats = clean_split(train_src, "train", changelog)
    val_kept, val_stats = clean_split(val_src, "validation", changelog)

    train_out = args.release_dir / "train.parquet"
    val_out = args.release_dir / "validation.parquet"

    pq.write_table(pa.Table.from_pylist(train_kept), train_out, compression="zstd")
    pq.write_table(pa.Table.from_pylist(val_kept), val_out, compression="zstd")

    changelog_out = args.release_dir / "changelog.jsonl"
    with changelog_out.open("w", encoding="utf-8") as cf:
        for entry in changelog:
            cf.write(json.dumps(entry, ensure_ascii=False) + "\n")

    manifest = {
        "dataset": "openeurollm-model-identity-clean-v0.1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "seed": args.seed,
        "source": {
            "repo_id": args.repo_id,
            "revision": args.revision,
            "train_sha256": sha256_file(train_src),
            "validation_sha256": sha256_file(val_src),
        },
        "rules": {
            "excluded_non_release_langs": sorted(EXCLUDED_NON_RELEASE_LANGS),
            "alien_script_whitelist_non_en": True,
            "drop_unused_tokens": True,
            "factual_inversions_and_mistranslations": [tag for _, tag, _ in FACTUAL_INVERSION_PATTERNS],
            "drop_unprompted_chatgpt_denial": True,
        },
        "splits": {
            "train": train_stats,
            "validation": val_stats,
        },
        "outputs": {
            "train_parquet": {"path": str(train_out), "sha256": sha256_file(train_out), "rows": len(train_kept)},
            "validation_parquet": {"path": str(val_out), "sha256": sha256_file(val_out), "rows": len(val_kept)},
            "changelog_jsonl": {"path": str(changelog_out), "entries": len(changelog)},
        },
        "elapsed_seconds": round(time.time() - t0, 2),
    }

    manifest_out = args.release_dir / "manifest.json"
    manifest_out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"[identity] DONE in {time.time() - t0:.1f}s: "
        f"train {train_stats['kept_rows']}/{train_stats['input_rows']} kept "
        f"({train_stats['dropped_rows']} dropped), "
        f"val {val_stats['kept_rows']}/{val_stats['input_rows']} kept "
        f"({val_stats['dropped_rows']} dropped).",
        flush=True,
    )
    print(f"[identity] Train drop reasons: {train_stats['drop_reason_counts']}", flush=True)


if __name__ == "__main__":
    main()
