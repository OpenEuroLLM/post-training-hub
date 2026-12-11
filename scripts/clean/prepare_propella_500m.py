#!/usr/bin/env python3
r"""Deterministic zero-GPU CPU sampler for `openeurollm/Propella-Excellent-SFT` (500M-token control arm).

Builds an unmodified, source- and language-proportional 500M-token slice of
`openeurollm/Propella-Excellent-SFT` (`Exp 1C`: controls for LR 2e-5 vs. Propella mix
confounder) with ZERO permanent HF cache bloat on `/shared_silo`:
  - Streams/downloads each of the 62 parquet shards into a temporary node-local directory
    (`/tmp` by default), counts exact full-corpus row totals per `source`, deterministically
    stratified-samples `--sample-frac` (default 4.0%) per `(shard, source)` with pinned
    `--seed 42`, tokenizes ONLY the sampled rows using Prelude's 256k Qwen3-tokens tokenizer,
    and immediately unlinks each temporary shard before proceeding.
  - Estimates exact full-corpus token share per `source` (`full_rows[src] * sample_mean_tok[src]`)
    and trims the sampled pool proportionally to **exact `500,000,000` Prelude 256k tokens**,
    shuffled deterministically with `--seed 42`.
  - Preserves Propella's exact unmodified `messages` (`[{role, content}]`), `id`, `source`,
    and `tools` columns (plus `n_tokens`, `has_think`, `inferred_lang`) for seamless
    compatibility with `OpenEuroLLM/post-training`'s `qwen3` template + `thinking_conditioning=true`.

Outputs:
  1. `/shared_silo/scratch/jonathan.burdge/oellm-posttrain/data/clean_pilots/propella_raw_500m.parquet`
  2. `/shared_silo/scratch/jonathan.burdge/oellm-posttrain/data/clean_pilots/propella_raw_500m_manifest.json`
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
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download
from tokenizers import Tokenizer

RE_UNUSED = re.compile(r"<unused\d+>")
RE_CJK = re.compile(r"[\u3400-\u4DBF\u4E00-\u9FFF\u3040-\u30FF\uAC00-\uD7AF]")
RE_CYRILLIC = re.compile(r"[\u0400-\u04FF]")
RE_MULTILINGUAL_SRC = re.compile(r"multilingual[_-]([a-z]{2,3})\b", re.I)
RE_THINK_BLOCK = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


def strip_think_from_messages(messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], bool]:
    """Strip <think>...</think> from all assistant turns. Returns (cleaned_msgs, valid)."""
    cleaned: list[dict[str, Any]] = []
    last_asst_nonempty = False
    for m in messages:
        role = m["role"]
        content = m["content"]
        if role == "assistant":
            if "<think>" in content and "</think>" not in content:
                content = ""
            else:
                content = RE_THINK_BLOCK.sub("", content).strip()
            last_asst_nonempty = bool(content)
        cleaned.append({"role": role, "content": content})
    return cleaned, last_asst_nonempty

OUT_SCHEMA = pa.schema([
    ("id", pa.large_string()),
    ("source", pa.large_string()),
    ("inferred_lang", pa.large_string()),
    ("tools", pa.large_string()),
    ("n_tokens", pa.int32()),
    ("has_think", pa.bool_()),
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


def infer_lang_from_source(source: str) -> str:
    """Infer coarse language bucket from Propella `source` string (e.g. nemotron/multilingual_de -> de)."""
    s = (source or "").lower()
    m = RE_MULTILINGUAL_SRC.search(s)
    if m:
        return m.group(1).lower()
    if s.endswith("_ja") or "/ja" in s or "japanese" in s:
        return "ja"
    if s.endswith("_de") or "/de" in s:
        return "de"
    if s.endswith("_fr") or "/fr" in s:
        return "fr"
    if s.endswith("_es") or "/es" in s:
        return "es"
    if s.endswith("_it") or "/it" in s:
        return "it"
    return "en_or_other"


def analyze_think(messages: list[dict[str, Any]]) -> tuple[bool, bool, int, int]:
    """Return `(has_think, has_clean_close, think_chars, answer_chars)` for last assistant turn."""
    asst = ""
    for m in reversed(messages):
        if isinstance(m, dict) and m.get("role") == "assistant":
            asst = m.get("content") or ""
            break
    if "<think>" not in asst and "</think>" not in asst:
        return False, True, 0, len(asst)
    if "</think>" in asst:
        pre, post = asst.split("</think>", 1)
        thought = pre.rsplit("<think>", 1)[-1]
        return bool(thought.strip()), True, len(thought.strip()), len(post.strip())
    return True, False, len(asst), 0


def _process_one_shard(
    repo_id: str,
    shard_relpath: str,
    shard_idx: int,
    tmp_dir: Path,
    sample_frac: float,
    seed: int,
    tok_json: str,
    out_mini_dir: Path,
    strip_think: bool = False,
) -> dict[str, Any]:
    """Download one parquet shard to node-local /tmp, stratified-sample, tokenize, unlink immediately."""
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    dl_dir = tmp_dir / f"dl_{shard_idx:03d}"
    dl_dir.mkdir(parents=True, exist_ok=True)
    local_file: Path | None = None
    try:
        local_file = Path(
            hf_hub_download(
                repo_id=repo_id,
                filename=shard_relpath,
                repo_type="dataset",
                local_dir=str(dl_dir),
            )
        )
        pf = pq.ParquetFile(local_file)
        # Iterate row-group by row-group to avoid PyArrow's 2 GB nested-list overflow on large shards
        num_rgs = pf.metadata.num_row_groups
        rg_offsets: list[int] = []
        full_src_counts: Counter[str] = Counter()
        by_src: dict[str, list[int]] = defaultdict(list)
        full_rows = 0
        for rg in range(num_rgs):
            rg_offsets.append(full_rows)
            src_rg = pf.read_row_group(rg, columns=["source"])["source"].to_pylist()
            for local_i, s in enumerate(src_rg):
                key = s or "unknown"
                by_src[key].append(full_rows + local_i)
                full_src_counts[key] += 1
            full_rows += len(src_rg)

        chosen_indices: list[int] = []
        for s, idxs in sorted(by_src.items()):
            n = len(idxs)
            k = max(1, round(n * sample_frac))
            if k >= n:
                chosen_indices.extend(idxs)
            else:
                rng = random.Random(stable_seed(seed, f"propella:{shard_idx}:{s}"))
                chosen_indices.extend(rng.sample(idxs, k))
        chosen_indices.sort()

        # Group chosen global indices by row group and read only needed row groups
        chosen_by_rg: dict[int, list[int]] = defaultdict(list)
        rg_ptr = 0
        for gidx in chosen_indices:
            while rg_ptr + 1 < num_rgs and gidx >= rg_offsets[rg_ptr + 1]:
                rg_ptr += 1
            chosen_by_rg[rg_ptr].append(gidx - rg_offsets[rg_ptr])

        ids: list[Any] = []
        sources: list[Any] = []
        tools_col: list[Any] = []
        msgs_col: list[Any] = []
        has_tools_col = "tools" in pf.schema_arrow.names
        read_cols = ["id", "source", "messages"] + (["tools"] if has_tools_col else [])
        for rg, local_idxs in sorted(chosen_by_rg.items()):
            rg_tbl = pf.read_row_group(rg, columns=read_cols)
            sub = rg_tbl.take(pa.array(local_idxs, type=pa.int64()))
            ids.extend(sub["id"].to_pylist())
            sources.extend(sub["source"].to_pylist())
            msgs_col.extend(sub["messages"].to_pylist())
            if has_tools_col:
                tools_col.extend(sub["tools"].to_pylist())
            else:
                tools_col.extend([None] * len(local_idxs))
            del rg_tbl, sub

        full_src_counts = dict(full_src_counts)

        # Tokenize sampled rows with fast Rust tokenizer
        tok = Tokenizer.from_file(tok_json)
        rows_out: list[dict[str, Any]] = []
        texts_to_tok: list[str] = []

        src_sample_rows: Counter[str] = Counter()
        src_sample_toks: Counter[str] = Counter()
        think_rows = 0
        unclosed_think_rows = 0
        empty_answer_rows = 0
        unused_rows = 0
        think_chars_list: list[int] = []

        for rid, src, tls, msgs in zip(ids, sources, tools_col, msgs_col):
            src_s = str(src or "unknown")
            norm_msgs = [
                {"role": str(m.get("role") or ""), "content": str(m.get("content") or "")}
                for m in (msgs or [])
                if isinstance(m, dict)
            ]
            if strip_think:
                norm_msgs, valid_ans = strip_think_from_messages(norm_msgs)
                if not valid_ans:
                    empty_answer_rows += 1
                    continue
            has_thk, clean_close, t_chars, a_chars = analyze_think(norm_msgs)
            if has_thk:
                think_rows += 1
                think_chars_list.append(t_chars)
                if not clean_close:
                    unclosed_think_rows += 1
            if a_chars == 0:
                empty_answer_rows += 1
            full_txt = "\n".join(m["content"] for m in norm_msgs)
            if RE_UNUSED.search(full_txt):
                unused_rows += 1

            rows_out.append({
                "id": str(rid or ""),
                "source": src_s,
                "inferred_lang": infer_lang_from_source(src_s),
                "tools": None if tls is None else str(tls),
                "n_tokens": 0,
                "has_think": bool(has_thk),
                "messages": norm_msgs,
            })
            texts_to_tok.append(full_txt)

        # Batch tokenize
        bs = 1024
        for start in range(0, len(texts_to_tok), bs):
            encs = tok.encode_batch(texts_to_tok[start : start + bs], add_special_tokens=False)
            for j, enc in enumerate(encs):
                row_d = rows_out[start + j]
                # ~8 tokens framing per turn
                ntok = len(enc.ids) + 8 * max(2, len(row_d["messages"]))
                row_d["n_tokens"] = ntok
                src_sample_rows[row_d["source"]] += 1
                src_sample_toks[row_d["source"]] += ntok

        mini_path = out_mini_dir / f"mini_{shard_idx:03d}.parquet"
        pq.write_table(pa.Table.from_pylist(rows_out, schema=OUT_SCHEMA), mini_path, compression="zstd")

        return {
            "shard_idx": shard_idx,
            "shard_relpath": shard_relpath,
            "mini_path": str(mini_path),
            "full_rows": full_rows,
            "sampled_rows": len(rows_out),
            "sampled_tokens": sum(src_sample_toks.values()),
            "full_src_counts": full_src_counts,
            "src_sample_rows": dict(src_sample_rows),
            "src_sample_toks": dict(src_sample_toks),
            "think_rows": think_rows,
            "unclosed_think_rows": unclosed_think_rows,
            "empty_answer_rows": empty_answer_rows,
            "unused_rows": unused_rows,
            "think_chars_list": think_chars_list,
        }
    finally:
        # Immediately remove downloaded raw shard from /tmp so disk usage stays tiny!
        shutil.rmtree(dl_dir, ignore_errors=True)


def percentiles(vals: list[int]) -> dict[str, int | float]:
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
    parser = argparse.ArgumentParser(description="Build exact 500M-token proportional Propella-Excellent-SFT control slice.")
    parser.add_argument("--repo-id", default="openeurollm/Propella-Excellent-SFT")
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
    parser.add_argument("--target-tokens", type=int, default=500_000_000)
    parser.add_argument("--sample-frac", type=float, default=0.04, help="Stratified buffer fraction sampled per (shard, source).")
    parser.add_argument("--download-workers", type=int, default=6, help="Concurrent shard download+process workers.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--strip-think", action="store_true", help="Strip <think>...</think> blocks from assistant turns to isolate surface/answer language quality.")
    parser.add_argument("--output-name", default="propella_raw_500m", help="Output stem (writes <name>.parquet and <name>_manifest.json).")
    args = parser.parse_args()

    t0 = time.time()
    tok_json = args.tokenizer / "tokenizer.json" if args.tokenizer.is_dir() else args.tokenizer
    if not tok_json.exists():
        raise FileNotFoundError(f"Tokenizer file not found: {tok_json}")

    api = HfApi()
    info = api.dataset_info(args.repo_id)
    repo_sha = info.sha
    shard_files = sorted(f for f in api.list_repo_files(args.repo_id, repo_type="dataset") if f.endswith(".parquet"))
    print(
        f"[propella] Repo: {args.repo_id} (sha={repo_sha[:12]}) | shards={len(shard_files)} | "
        f"sample_frac={args.sample_frac} | target_tokens={args.target_tokens:,} | seed={args.seed}",
        flush=True,
    )

    tmp_root = Path(tempfile.mkdtemp(prefix="propella_500m_", dir=os.environ.get("TMPDIR", "/tmp")))
    mini_dir = tmp_root / "mini_shards"
    mini_dir.mkdir(parents=True, exist_ok=True)

    try:
        results: list[dict[str, Any]] = []
        with ProcessPoolExecutor(max_workers=args.download_workers) as ex:
            futs = [
                ex.submit(
                    _process_one_shard,
                    args.repo_id,
                    relp,
                    idx,
                    tmp_root,
                    args.sample_frac,
                    args.seed,
                    str(tok_json),
                    mini_dir,
                    args.strip_think,
                )
                for idx, relp in enumerate(shard_files)
            ]
            done = 0
            for fut in as_completed(futs):
                res = fut.result()
                results.append(res)
                done += 1
                if done % 10 == 0 or done == len(shard_files):
                    print(
                        f"[propella]   processed {done}/{len(shard_files)} shards "
                        f"({time.time() - t0:.1f}s elapsed)",
                        flush=True,
                    )

        results.sort(key=lambda x: x["shard_idx"])

        # Aggregate exact full-corpus source row counts & unbiased mean tokens per source
        full_src_rows: Counter[str] = Counter()
        sample_src_rows: Counter[str] = Counter()
        sample_src_toks: Counter[str] = Counter()
        total_full_rows = 0
        total_sampled_rows = 0
        total_sampled_toks = 0

        for r in results:
            total_full_rows += r["full_rows"]
            total_sampled_rows += r["sampled_rows"]
            total_sampled_toks += r["sampled_tokens"]
            full_src_rows.update(r["full_src_counts"])
            sample_src_rows.update(r["src_sample_rows"])
            sample_src_toks.update(r["src_sample_toks"])

        # Estimate exact full-corpus token count per source -> exact token budget per source
        est_full_src_toks: dict[str, float] = {}
        for src, f_rows in full_src_rows.items():
            mean_tok = sample_src_toks[src] / max(1, sample_src_rows[src])
            est_full_src_toks[src] = f_rows * mean_tok
        est_total_full_toks = sum(est_full_src_toks.values())

        print(
            f"[propella] All {len(shard_files)} shards scanned in {time.time() - t0:.1f}s: "
            f"full_rows={total_full_rows:,}, est_full_tokens={est_total_full_toks/1e9:.2f}B, "
            f"sampled_buffer={total_sampled_rows:,} rows ({total_sampled_toks/1e6:.1f}M tok)",
            flush=True,
        )

        # Load mini-shards (~1.1B tok buffer, ~1 GB compressed -> easily fits in RAM)
        mini_tables = [pq.read_table(r["mini_path"]) for r in results]
        buf_table = pa.concat_tables(mini_tables)
        del mini_tables

        buf_sources = buf_table["source"].to_pylist()
        buf_ntoks = buf_table["n_tokens"].to_pylist()

        pool_by_src: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for idx, (s, nt) in enumerate(zip(buf_sources, buf_ntoks)):
            pool_by_src[s].append((idx, int(nt)))

        selected_idxs: list[int] = []
        selected_src_stats: dict[str, dict[str, Any]] = {}
        for src in sorted(full_src_rows.keys()):
            target_t = round(args.target_tokens * (est_full_src_toks[src] / est_total_full_toks))
            pool = list(pool_by_src.get(src, []))
            rng = random.Random(stable_seed(args.seed, f"trim:{src}"))
            rng.shuffle(pool)
            acc_t = 0
            acc_r = 0
            for idx, nt in pool:
                if acc_t >= target_t:
                    break
                selected_idxs.append(idx)
                acc_t += nt
                acc_r += 1
            selected_src_stats[src] = {
                "full_corpus_rows": full_src_rows[src],
                "est_full_corpus_token_share_pct": round(100.0 * est_full_src_toks[src] / est_total_full_toks, 4),
                "mean_tok_per_row": round(sample_src_toks[src] / max(1, sample_src_rows[src]), 1),
                "target_500m_tokens": target_t,
                "actual_500m_rows": acc_r,
                "actual_500m_tokens": acc_t,
            }

        # Final deterministic global shuffle
        random.Random(stable_seed(args.seed, "propella_global_shuffle")).shuffle(selected_idxs)

        args.output_dir.mkdir(parents=True, exist_ok=True)
        out_parquet = args.output_dir / f"{args.output_name}.parquet"
        tmp_out = out_parquet.with_suffix(".parquet.tmp")

        final_table = buf_table.take(pa.array(selected_idxs, type=pa.int64()))
        del buf_table
        pq.write_table(final_table, tmp_out, compression="zstd")
        tmp_out.replace(out_parquet)

        # Compute final slice stats (including exact <think> & language breakdown)
        f_ntoks = final_table["n_tokens"].to_pylist()
        f_has_think = final_table["has_think"].to_pylist()
        f_langs = final_table["inferred_lang"].to_pylist()
        f_msgs = final_table["messages"].to_pylist()

        final_rows = len(f_ntoks)
        final_toks = sum(f_ntoks)
        lang_rows: Counter[str] = Counter()
        lang_toks: Counter[str] = Counter()
        think_count = 0
        unclosed_think = 0
        empty_ans = 0
        unused_cnt = 0
        think_chars_final: list[int] = []
        ans_chars_final: list[int] = []

        for lg, nt, ht, msgs in zip(f_langs, f_ntoks, f_has_think, f_msgs):
            lang_rows[lg] += 1
            lang_toks[lg] += nt
            has_t, clean_c, tc, ac = analyze_think(msgs)
            if has_t:
                think_count += 1
                think_chars_final.append(tc)
                if not clean_c:
                    unclosed_think += 1
            if ac == 0:
                empty_ans += 1
            ans_chars_final.append(ac)
            if RE_UNUSED.search("\n".join(m["content"] for m in msgs)):
                unused_cnt += 1

        out_sha = sha256_file(out_parquet)
        manifest = {
            "dataset": args.output_name,
            "strip_think": args.strip_think,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "seed": args.seed,
            "purpose": (
                "Exp 1C-strip <think>-stripped 500M-token Propella diagnostic arm at LR 2e-5 to isolate visible answer language quality from reasoning-token dilution."
                if args.strip_think
                else "Exp 1C unmodified 500M-token control arm at LR 2e-5 to decouple LR 8e-5 vs Propella mix confounder."
            ),
            "source": {
                "repo_id": args.repo_id,
                "repo_sha": repo_sha,
                "total_shards": len(shard_files),
                "full_corpus_rows": total_full_rows,
                "estimated_full_corpus_tokens": round(est_total_full_toks),
                "sample_buffer_fraction": args.sample_frac,
                "tokenizer_path": str(args.tokenizer),
            },
            "output": {
                "path": str(out_parquet),
                "sha256": out_sha,
                "rows": final_rows,
                "tokens": final_toks,
                "mean_tokens_per_row": round(final_toks / max(1, final_rows), 1),
            },
            "think_and_quality_stats": {
                "has_think_rows": think_count,
                "has_think_pct": round(100.0 * think_count / max(1, final_rows), 2),
                "no_think_rows": final_rows - think_count,
                "unclosed_think_rows": unclosed_think,
                "empty_answer_rows": empty_ans,
                "unused_token_rows": unused_cnt,
                "think_chars": percentiles(think_chars_final),
                "answer_chars": percentiles(ans_chars_final),
            },
            "inferred_language_breakdown": {
                lg: {
                    "rows": lang_rows[lg],
                    "tokens": lang_toks[lg],
                    "token_share_pct": round(100.0 * lang_toks[lg] / max(1, final_toks), 3),
                }
                for lg, _ in lang_toks.most_common()
            },
            "source_breakdown": dict(
                sorted(selected_src_stats.items(), key=lambda kv: kv[1]["actual_500m_tokens"], reverse=True)
            ),
            "elapsed_seconds": round(time.time() - t0, 2),
        }

        out_manifest = args.output_dir / f"{args.output_name}_manifest.json"
        out_manifest.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        print(
            f"[propella] COMPLETE in {time.time() - t0:.1f}s! "
            f"{out_parquet} ({final_rows:,} rows, {final_toks:,} tok, sha256={out_sha[:12]}...)",
            flush=True,
        )
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    main()
