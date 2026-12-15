#!/usr/bin/env python3
r"""Deterministic zero-GPU CPU cleaner & prefix-splitter for `HuggingFaceTB/smoltalk2` (`multi_turn_reasoning_if_think`).

Prepares a clean, Apache-2.0 (zero Llama, Qwen3-32B on ODC-BY Tulu-3 prompts) dedicated
multi-turn instruction-following `<think>` slice for Wave 3 **Exp 3D**!

Streams `SFT/multi_turn_reasoning_if_think-00000-of-00001.parquet` (`28,217` 6-message / 3-turn
dialogues) via node-local `/tmp` and unlinks immediately (`0 GB` added to `/shared_silo` `hf_cache`).

Deterministic cleaning & prefix-splitting rules:
  R1. Check `Rep24 >= 3` **ONLY inside `<think>`** (NOT on final answers, so intentional Multi-IF
      repeat-phrase/repeat-sentence constraints are NEVER falsely dropped!).
  R2. Verify clean single `<think>...</think>` closure + non-empty `<think>` + non-empty answer
      on each turn; cap `<think>` <= 12,000 words / <= 48,000 chars; drop `<unused\d+>`.
  R3. Drop non-code CJK/Kana/Hangul & Cyrillic leaks inside `<think>` (Qwen3-32B occasionally
      leaks Chinese inside `<think>`).
  R4. **Prefix-split** every clean 3-turn dialogue `(U1, A1, U2, A2, U3, A3)` into `[T1]`,
      `[T1, T2]`, and `[T1, T2, T3]` (stripping prior assistant turns' `<think>` blocks cleanly
      to final answers so `n_tokens` matches exact `qwen3.jinja` rendering and EVERY turn receives
      full `<think>` + IF-compliance supervision!).

Outputs (exact `r03` `UNIFIED_SCHEMA`):
  1. `clean_pilots/smoltalk2_mt_if_clean_40m.parquet` (`40M` exact Prelude 256k tok, `--seed 42`)
  2. HF-shareable release under `clean_releases/smoltalk2-mt-if-clean-v0.1/`:
     `train_40m.parquet` (hardlinked), `manifest.json` (SHA-256 + turn distribution), `changelog.jsonl`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import shutil
import sys
import tempfile
import time
from collections import Counter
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

RE_UNUSED = re.compile(r"<unused\d+>")
RE_FENCED_CODE = re.compile(r"```[\s\S]*?```")
RE_INLINE_CODE = re.compile(r"`[^`\n]+`")
RE_URL = re.compile(r"https?://\S+")
RE_CJK_KANA_HANGUL = re.compile(
    r"[\u3400-\u4DBF\u4E00-\u9FFF\uF900-\uFAFF\U00020000-\U0002A6DF"
    r"\u3040-\u309F\u30A0-\u30FF\uFF65-\uFF9F\uAC00-\uD7AF\u1100-\u11FF\u3130-\u318F]"
)
RE_CYRILLIC = re.compile(r"[\u0400-\u04FF\u0500-\u052F]")

UNIFIED_SCHEMA = pa.schema([
    ("id", pa.large_string()),
    ("source", pa.large_string()),
    ("lang", pa.large_string()),
    ("n_tokens", pa.int32()),
    ("tools", pa.large_string()),
    (
        "messages",
        pa.large_list(
            pa.struct([
                ("role", pa.large_string()),
                ("content", pa.large_string()),
                ("function_calls", pa.large_string()),
                ("functions", pa.large_string()),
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
    return RE_URL.sub(" ", RE_INLINE_CODE.sub(" ", RE_FENCED_CODE.sub(" ", text)))


def has_rep24(text: str) -> bool:
    words = text.lower().split()
    total = len(words)
    if total < REP_NGRAM_N * REP_MIN_COUNT:
        return False
    counts: dict[tuple[str, ...], int] = {}
    for i in range(total - REP_NGRAM_N + 1):
        g = tuple(words[i : i + REP_NGRAM_N])
        c = counts.get(g, 0) + 1
        if c >= REP_MIN_COUNT:
            return True
        counts[g] = c
    return False


def parse_clean_think(content: str) -> tuple[str | None, str | None, str | None]:
    if "<think>" not in content or "</think>" not in content:
        return None, None, "malformed_think:missing_tags"
    if content.count("<think>") != 1 or content.count("</think>") != 1:
        return None, None, "malformed_think:multiple_tags"
    s = content.find("<think>")
    e = content.find("</think>")
    if e < s or content[:s].strip():
        return None, None, "malformed_think:inverted_or_prefix"
    thk = content[s + len("<think>") : e].strip()
    ans = content[e + len("</think>") :].strip()
    if not thk:
        return None, None, "malformed_think:empty_think"
    if not ans:
        return None, None, "malformed_think:empty_answer"
    return thk, ans, None


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean & prefix-split smoltalk2 multi_turn_reasoning_if_think (40M tok).")
    parser.add_argument("--repo-id", default="HuggingFaceTB/smoltalk2")
    parser.add_argument("--revision", default=None, help="Optional pinned HF dataset commit SHA/tag")
    parser.add_argument("--filename", default="SFT/multi_turn_reasoning_if_think-00000-of-00001.parquet")
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=Path("/shared_silo/scratch/jonathan.burdge/oellm-posttrain/models/tokenizer-256k-qwen3-tokens"),
    )
    parser.add_argument(
        "--post-training-src",
        type=Path,
        default=Path("/shared_silo/scratch/jonathan.burdge/oellm-posttrain/post-training/src"),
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
            "clean_releases/smoltalk2-mt-if-clean-v0.1"
        ),
    )
    parser.add_argument("--target-tokens", type=int, default=40_000_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.time()
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    tok_json = args.tokenizer / "tokenizer.json" if args.tokenizer.is_dir() else args.tokenizer
    tok = Tokenizer.from_file(str(tok_json))

    api = HfApi()
    repo_sha = api.dataset_info(args.repo_id, revision=args.revision).sha
    tmp_root = Path(tempfile.mkdtemp(prefix="smoltalk2_mtif_", dir=os.environ.get("TMPDIR", "/tmp")))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.release_dir.mkdir(parents=True, exist_ok=True)

    try:
        print(f"[smoltalk2-mtif] Downloading {args.repo_id}@{repo_sha}/{args.filename} to /tmp...", flush=True)
        local_pq = Path(
            hf_hub_download(
                repo_id=args.repo_id,
                filename=args.filename,
                repo_type="dataset",
                revision=repo_sha,
                local_dir=str(tmp_root),
            )
        )
        tbl = pq.read_table(local_pq)
        msgs_col = tbl["messages"].to_pylist()
        del tbl

        raw_dialogues = len(msgs_col)
        kept_dialogues = 0
        dropped_dialogues = 0
        reason_counts: Counter[str] = Counter()
        changelog: list[dict[str, Any]] = []
        prefix_rows: list[dict[str, Any]] = []
        texts_to_tok: list[str] = []

        for d_idx, msgs in enumerate(msgs_col):
            did = f"smoltalk2_mt_if_{d_idx:06d}"
            if not msgs or len(msgs) < 2:
                dropped_dialogues += 1
                reason_counts["malformed_messages"] += 1
                changelog.append({"action": "drop", "id": did, "reasons": ["malformed_messages"]})
                continue

            # Validate dialogue turns & collect parsed `(think, answer)` for every assistant turn
            all_txt = "\n".join(str(m.get("content") or "") for m in msgs)
            if RE_UNUSED.search(all_txt):
                dropped_dialogues += 1
                reason_counts["unused_token"] += 1
                changelog.append({"action": "drop", "id": did, "reasons": ["unused_token"]})
                continue

            # Parse every assistant turn; drop dialogue if ANY turn is corrupted so multi-turn context stays 100% clean
            parsed_asst: dict[int, tuple[str, str]] = {}
            bad_reasons: list[str] = []
            for j, m in enumerate(msgs):
                if m.get("role") != "assistant":
                    continue
                thk, ans, err = parse_clean_think(str(m.get("content") or ""))
                if err is not None or thk is None or ans is None:
                    bad_reasons.append(err or "malformed_think")
                    break
                if len(thk) > MAX_THINK_CHARS or len(thk.split()) > MAX_THINK_WORDS:
                    bad_reasons.append("think_too_long")
                    break
                thk_nc = strip_code_and_urls(thk)
                if RE_CJK_KANA_HANGUL.search(thk_nc):
                    bad_reasons.append("think_alien_script:cjk_kana_hangul")
                    break
                if RE_CYRILLIC.search(thk_nc):
                    bad_reasons.append("think_alien_script:cyrillic")
                    break
                # Rep24 check on `<think>` ONLY (never on answer, preserving intentional Multi-IF repeat constraints!)
                if has_rep24(thk):
                    bad_reasons.append("think_rep24_ge_3")
                    break
                parsed_asst[j] = (thk, ans)

            if bad_reasons or not parsed_asst:
                dropped_dialogues += 1
                for r in bad_reasons or ["no_assistant_turns"]:
                    reason_counts[r] += 1
                changelog.append({"action": "drop", "id": did, "reasons": bad_reasons or ["no_assistant_turns"]})
                continue

            kept_dialogues += 1
            # Prefix-split into [T1], [T1, T2], [T1, T2, T3] (prior assistant turns stripped to final answer)
            turn_num = 0
            for j in sorted(parsed_asst.keys()):
                turn_num += 1
                p_msgs: list[dict[str, Any]] = []
                for k in range(j + 1):
                    mk = msgs[k]
                    rk = str(mk.get("role") or "")
                    if rk == "assistant":
                        thk_k, ans_k = parsed_asst[k]
                        ck = f"<think>\n{thk_k}\n</think>\n\n{ans_k}" if k == j else ans_k
                    else:
                        ck = str(mk.get("content") or "")
                    p_msgs.append({
                        "role": rk,
                        "content": ck,
                        "function_calls": None,
                        "functions": None,
                    })
                prefix_rows.append({
                    "id": f"{did}_t{turn_num}",
                    "source": f"smoltalk2_mt_if:turn{turn_num}",
                    "lang": "en",
                    "n_tokens": 0,
                    "tools": None,
                    "messages": p_msgs,
                })
                texts_to_tok.append("\n".join(pm["content"] for pm in p_msgs))

        print(
            f"[smoltalk2-mtif] Cleaned {raw_dialogues:,} dialogues -> kept {kept_dialogues:,} "
            f"({len(prefix_rows):,} prefix-split rows); tokenizing...",
            flush=True,
        )
        for s in range(0, len(texts_to_tok), 1024):
            encs = tok.encode_batch(texts_to_tok[s : s + 1024], add_special_tokens=False)
            for j, enc in enumerate(encs):
                row_d = prefix_rows[s + j]
                row_d["n_tokens"] = len(enc.ids) + 8 * max(2, len(row_d["messages"]))

        # Shuffle deterministically and slice to exact 40M tokens (balanced across T1/T2/T3 naturally!)
        pool_toks = sum(r["n_tokens"] for r in prefix_rows)
        random.Random(stable_seed(args.seed, "smoltalk2_mtif_40m")).shuffle(prefix_rows)
        chosen: list[dict[str, Any]] = []
        acc_tok = 0
        turn_dist: Counter[str] = Counter()
        for r in prefix_rows:
            if acc_tok >= args.target_tokens:
                break
            chosen.append(r)
            acc_tok += r["n_tokens"]
            turn_dist[r["source"]] += 1

        out_pilot = args.output_dir / "smoltalk2_mt_if_clean_40m.parquet"
        tmp_out = out_pilot.with_suffix(".parquet.tmp")
        pq.write_table(pa.Table.from_pylist(chosen, schema=UNIFIED_SCHEMA), tmp_out, compression="zstd")
        tmp_out.replace(out_pilot)
        out_rel = args.release_dir / "train_40m.parquet"
        link_or_copy(out_pilot, out_rel)
        sha_out = sha256_file(out_pilot)

        p_changelog = args.release_dir / "changelog.jsonl"
        with p_changelog.open("w", encoding="utf-8") as cf:
            for entry in changelog:
                cf.write(json.dumps(entry, ensure_ascii=False) + "\n")

        # Verify through dolci_tool_use + _has_supervised_reasoning + qwen3.jinja
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from build_exp2_mixes import verify_mix_with_post_training

        ver = verify_mix_with_post_training(out_pilot, args.post_training_src, args.tokenizer, sample_size=100)

        manifest = {
            "dataset": "smoltalk2-mt-if-clean-v0.1",
            "license": "Apache-2.0 (Qwen3-32B on ODC-BY Tulu-3 prompts; zero Llama)",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "seed": args.seed,
            "input": {
                "repo_id": args.repo_id,
                "repo_sha": repo_sha,
                "filename": args.filename,
                "raw_dialogues": raw_dialogues,
                "tokenizer_path": str(args.tokenizer),
            },
            "rules": {
                "rep24_check_scope": "think_only (answers exempt to preserve intentional Multi-IF repeat constraints)",
                "prefix_split": "T1, T1+T2, T1+T2+T3 with prior assistant <think> stripped for qwen3.jinja",
                "drop_think_cjk_cyrillic": True,
                "drop_unused_tokens": True,
                "max_think_words": MAX_THINK_WORDS,
                "max_think_chars": MAX_THINK_CHARS,
                "target_tokens": args.target_tokens,
            },
            "filtering_summary": {
                "kept_dialogues": kept_dialogues,
                "dropped_dialogues": dropped_dialogues,
                "keep_rate_pct": round(100.0 * kept_dialogues / max(1, raw_dialogues), 2),
                "drop_reason_counts": dict(reason_counts.most_common()),
                "prefix_pool_rows": len(prefix_rows),
                "prefix_pool_tokens": pool_toks,
            },
            "output": {
                "pilot_parquet": str(out_pilot),
                "release_parquet": str(out_rel),
                "sha256": sha_out,
                "rows": len(chosen),
                "tokens": acc_tok,
                "turn_distribution": dict(sorted(turn_dist.items())),
                "changelog_jsonl": {"path": str(p_changelog), "entries": len(changelog)},
            },
            "verification_qwen3": ver,
            "elapsed_seconds": round(time.time() - t0, 2),
        }

        (args.output_dir / "smoltalk2_mt_if_clean_manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        (args.release_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(
            f"[smoltalk2-mtif] COMPLETE in {time.time() - t0:.1f}s! "
            f"{out_pilot} ({len(chosen):,} rows, {acc_tok/1e6:.2f}M tok, turns={dict(sorted(turn_dist.items()))}, ver={ver})",
            flush=True,
        )
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    main()
