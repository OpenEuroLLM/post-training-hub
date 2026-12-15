#!/usr/bin/env python3
r"""Deterministic zero-GPU CPU cleaner & 4-arm ablation builder for `LumiOpen/synth-long-context-SFT`.

Streams evenly spaced JSONL shards of `LumiOpen/synth-long-context-SFT` via node-local `/tmp`
and unlinks each shard immediately after processing (ZERO `/shared_silo` `hf_cache` bloat!).

Produces **four paired 50M-token slices** (`--seed 42`, `n_tokens <= 65,536`, zero `<unused\d+>`,
exact `r03` UNIFIED_SCHEMA) to cleanly ablate Flag #1 (RULER prompt overlap), Flag #2
(`asst_chars > 8,000` verbatim doc echoes), and `idk` MCQ rows individually in **Exp 4**:

  - **Exp 4A (`synth_lc_clean_no_idk_50m.parquet`):**
      Clean baseline — Flag #1 OFF (0 RULER overlap), Flag #2 OFF (`asst_chars <= 8,000`), `idk` OFF.
  - **Exp 4B (`synth_lc_plus_flag1_ruler_50m.parquet`):**
      Flag #1 ON — keeps `asst_chars <= 8,000` and `idk` OFF, **ADDS BACK** the 5 RULER-overlapping
      task families (`variable-tracking`, `common-words`, `top-k`, `count-occurrences`, `count-distinct`)
      at their natural proportion -> tests whether Flag #1 transfers to non-overlapping long-context
      tasks or merely inflates RULER CWE/VT!
  - **Exp 4C (`synth_lc_plus_flag2_echoes_50m.parquet`):**
      Flag #2 ON — keeps 0 RULER overlap and `idk` OFF, **ADDS BACK** `asst_chars > 8,000` verbatim
      doc/node dumps (`untie-knots-reco`, `graph-ancestors`, `graph-descendants`, `set-ops`, `graph-bfs`)
      at their natural proportion (still `<= 65,536` total tok) -> tests whether Flag #2 damages
      short-output tasks (`WMT24++`, `EUROPA`, `IFBench`, `SimpleQA`, `FLORES+ bpb`)!
  - **Exp 4D (`synth_lc_clean_with_idk_50m.parquet`):**
      `idk` MCQ ON — Flag #1 OFF, Flag #2 OFF, **ADDS BACK** `idk` 4-option MCQ rows at natural share.

Also writes versioned HF-shareable release under `clean_releases/synth-long-context-clean-v0.1/`
with hardlinked parquets, `manifest.json` (SHA-256s + exact flag composition), and `changelog.jsonl`.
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
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download
from tokenizers import Tokenizer

EXCLUDED_RULER_TASKS = frozenset({
    "variable-tracking",
    "common-words",
    "top-k",
    "count-occurrences",
    "count-distinct",
})

RE_UNUSED = re.compile(r"<unused\d+>")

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

# Internal shard schema carries lightweight boolean ablation flags (stripped before writing final parquets)
INTERNAL_SCHEMA = pa.schema(
    list(UNIFIED_SCHEMA)
    + [
        ("is_flag1_ruler", pa.bool_()),
        ("is_flag2_echo", pa.bool_()),
        ("is_idk", pa.bool_()),
        ("asst_chars", pa.int32()),
    ]
)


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


def extract_task_prefix(row_id: str) -> str:
    if not row_id:
        return "missing_id"
    parts = re.split(r"([_-])", row_id)
    cleaned: list[str] = []
    for tok in parts:
        if tok in ("_", "-"):
            continue
        if re.fullmatch(r"\d+", tok) or (len(tok) >= 6 and re.fullmatch(r"[0-9a-f]+", tok, re.I) and any(c.isdigit() for c in tok)):
            break
        cleaned.append(tok)
    return "-".join(cleaned).lower() if cleaned else row_id[:24].lower()


def _process_lc_shard(
    repo_id: str,
    shard_relpath: str,
    shard_idx: int,
    tmp_dir: Path,
    tok_json: str,
    max_asst_chars: int,
    max_seq_tokens: int,
    sample_frac: float,
    seed: int,
    out_clean_dir: Path,
    revision: str | None = None,
) -> dict[str, Any]:
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    dl_dir = tmp_dir / f"dl_{shard_idx:03d}"
    dl_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(stable_seed(seed, f"lc_shard:{shard_idx}"))
    tok = Tokenizer.from_file(tok_json)

    try:
        local_file = Path(
            hf_hub_download(
                repo_id=repo_id,
                filename=shard_relpath,
                repo_type="dataset",
                revision=revision,
                local_dir=str(dl_dir),
            )
        )

        input_rows = 0
        kept_rows: list[dict[str, Any]] = []
        reason_counts: Counter[str] = Counter()
        changelog: list[dict[str, Any]] = []
        cand_batch: list[tuple[dict[str, Any], str, str]] = []

        def flush_batch() -> None:
            if not cand_batch:
                return
            encs = tok.encode_batch([x[1] for x in cand_batch], add_special_tokens=False)
            for (row_d, _, task), enc in zip(cand_batch, encs):
                ntok = len(enc.ids) + 16
                if ntok > max_seq_tokens:
                    reason_counts["over_max_seq_tokens"] += 1
                    changelog.append({"action": "drop", "id": row_d["id"], "task": task, "reasons": [f"over_max_seq_tokens:{ntok}"]})
                else:
                    row_d["n_tokens"] = ntok
                    kept_rows.append(row_d)
                    # Record flag-based drops for the clean baseline changelog
                    f_reasons = []
                    if row_d["is_flag1_ruler"]:
                        f_reasons.append(f"flag1_ruler_overlap:{task}")
                    if row_d["is_flag2_echo"]:
                        f_reasons.append(f"flag2_asst_gt_{max_asst_chars}:{row_d['asst_chars']}")
                    if f_reasons:
                        for r in f_reasons:
                            reason_counts[r.split(":")[0]] += 1
                        changelog.append({"action": "drop_from_clean_4a", "id": row_d["id"], "task": task, "reasons": f_reasons})
            cand_batch.clear()

        with local_file.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                input_rows += 1
                if sample_frac < 1.0 and rng.random() >= sample_frac:
                    continue
                d = json.loads(line)
                rid = str(d.get("id") or d.get("prompt_id") or "")
                task = extract_task_prefix(rid)
                msgs = d.get("messages") or []

                if len(msgs) < 2 or msgs[-1].get("role") != "assistant":
                    reason_counts["malformed_messages"] += 1
                    continue
                u_txt = "\n".join(str(m.get("content") or "") for m in msgs if m.get("role") == "user")
                a_txt = "\n".join(str(m.get("content") or "") for m in msgs if m.get("role") == "assistant")
                if not u_txt.strip() or not a_txt.strip():
                    reason_counts["empty_turn"] += 1
                    continue
                if RE_UNUSED.search(u_txt) or RE_UNUSED.search(a_txt):
                    reason_counts["unused_token"] += 1
                    changelog.append({"action": "drop", "id": rid, "task": task, "reasons": ["unused_token"]})
                    continue
                # Fast char pre-filter before Rust tokenization
                if len(u_txt) + len(a_txt) > max_seq_tokens * 6:
                    reason_counts["over_max_seq_chars_prefilter"] += 1
                    changelog.append({"action": "drop", "id": rid, "task": task, "reasons": ["over_max_seq_chars_prefilter"]})
                    continue

                is_f1 = task in EXCLUDED_RULER_TASKS
                is_f2 = len(a_txt) > max_asst_chars
                is_idk = (task == "idk") or ("idk" in rid.lower())

                # Drop rows with BOTH Flag 1 and Flag 2 (should be 0 since RULER tasks have short answers)
                norm_msgs = [
                    {
                        "role": str(m.get("role") or ""),
                        "content": str(m.get("content") or ""),
                        "function_calls": None,
                        "functions": None,
                    }
                    for m in msgs
                ]
                row_d = {
                    "id": rid,
                    "source": f"synth_lc:{task}",
                    "lang": "en",
                    "n_tokens": 0,
                    "tools": None,
                    "messages": norm_msgs,
                    "is_flag1_ruler": is_f1,
                    "is_flag2_echo": is_f2,
                    "is_idk": is_idk,
                    "asst_chars": len(a_txt),
                }
                cand_batch.append((row_d, "\n".join(m["content"] for m in norm_msgs), task))
                if len(cand_batch) >= 128:
                    flush_batch()

        flush_batch()
        out_path = out_clean_dir / f"lc_{shard_idx:03d}.parquet"
        if kept_rows:
            pq.write_table(pa.Table.from_pylist(kept_rows, schema=INTERNAL_SCHEMA), out_path, compression="zstd")

        return {
            "shard_idx": shard_idx,
            "shard_relpath": shard_relpath,
            "clean_path": str(out_path) if kept_rows else None,
            "input_rows": input_rows,
            "kept_rows": len(kept_rows),
            "kept_tokens": sum(r["n_tokens"] for r in kept_rows),
            "reason_counts": dict(reason_counts),
            "changelog": changelog,
        }
    finally:
        shutil.rmtree(dl_dir, ignore_errors=True)


def write_arm_slice(
    pool_tbl: pa.Table,
    target_tokens: int,
    out_path: Path,
    seed: int,
    tag: str,
) -> dict[str, Any]:
    ntoks = pool_tbl["n_tokens"].to_pylist()
    perm = list(range(len(ntoks)))
    random.Random(stable_seed(seed, f"lc_arm:{tag}")).shuffle(perm)
    chosen: list[int] = []
    acc = 0
    for idx in perm:
        if acc >= target_tokens:
            break
        chosen.append(idx)
        acc += int(ntoks[idx])

    sub_int = pool_tbl.take(pa.array(chosen, type=pa.int64()))
    f1_rows = sum(1 for x in sub_int["is_flag1_ruler"].to_pylist() if x)
    f2_rows = sum(1 for x in sub_int["is_flag2_echo"].to_pylist() if x)
    idk_rows = sum(1 for x in sub_int["is_idk"].to_pylist() if x)
    f1_toks = sum(nt for nt, f in zip(sub_int["n_tokens"].to_pylist(), sub_int["is_flag1_ruler"].to_pylist()) if f)
    f2_toks = sum(nt for nt, f in zip(sub_int["n_tokens"].to_pylist(), sub_int["is_flag2_echo"].to_pylist()) if f)
    idk_toks = sum(nt for nt, f in zip(sub_int["n_tokens"].to_pylist(), sub_int["is_idk"].to_pylist()) if f)
    asst_lens = sorted(sub_int["asst_chars"].to_pylist())
    src_counts = dict(Counter(sub_int["source"].to_pylist()).most_common())

    # Drop internal columns -> exact UNIFIED_SCHEMA
    sub_out = sub_int.select(UNIFIED_SCHEMA.names).cast(UNIFIED_SCHEMA)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".parquet.tmp")
    pq.write_table(sub_out, tmp_path, compression="zstd")
    tmp_path.replace(out_path)

    n = len(chosen)
    return {
        "path": str(out_path),
        "sha256": sha256_file(out_path),
        "rows": n,
        "tokens": acc,
        "flag1_ruler_rows": f1_rows,
        "flag1_ruler_token_share_pct": round(100.0 * f1_toks / max(1, acc), 2),
        "flag2_echo_rows": f2_rows,
        "flag2_echo_token_share_pct": round(100.0 * f2_toks / max(1, acc), 2),
        "idk_rows": idk_rows,
        "idk_row_share_pct": round(100.0 * idk_rows / max(1, n), 2),
        "idk_token_share_pct": round(100.0 * idk_toks / max(1, acc), 2),
        "asst_chars_median": asst_lens[n // 2] if n else 0,
        "asst_chars_p90": asst_lens[min(n - 1, int(0.90 * n))] if n else 0,
        "asst_chars_max": asst_lens[-1] if n else 0,
        "sources": src_counts,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 4-arm Exp 4 ablation slices for LumiOpen/synth-long-context-SFT.")
    parser.add_argument("--repo-id", default="LumiOpen/synth-long-context-SFT")
    parser.add_argument("--revision", default=None, help="Optional pinned HF dataset commit SHA/tag")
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
            "clean_releases/synth-long-context-clean-v0.1"
        ),
    )
    parser.add_argument("--num-shards", type=int, default=12)
    parser.add_argument("--sample-frac", type=float, default=0.14)
    parser.add_argument("--max-asst-chars", type=int, default=8000)
    parser.add_argument("--max-seq-tokens", type=int, default=65536)
    parser.add_argument("--target-tokens", type=int, default=50_000_000)
    parser.add_argument("--download-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.time()
    tok_json = args.tokenizer / "tokenizer.json" if args.tokenizer.is_dir() else args.tokenizer
    api = HfApi()
    info = api.dataset_info(args.repo_id, revision=args.revision)
    repo_sha = info.sha
    all_shards = sorted(
        f for f in api.list_repo_files(args.repo_id, repo_type="dataset", revision=repo_sha)
        if f.endswith(".jsonl")
    )
    n_total = len(all_shards)
    idxs = sorted({round(i * (n_total - 1) / max(1, args.num_shards - 1)) for i in range(min(args.num_shards, n_total))})
    chosen_shards = [(i, all_shards[i]) for i in idxs]

    print(
        f"[synth-lc-4arm] Repo: {args.repo_id} (sha={repo_sha[:12]}) | shards={len(chosen_shards)}/{n_total} | "
        f"sample_frac={args.sample_frac} | max_asst_chars={args.max_asst_chars} | max_seq_tokens={args.max_seq_tokens}",
        flush=True,
    )

    tmp_root = Path(tempfile.mkdtemp(prefix="synth_lc_4arm_", dir=os.environ.get("TMPDIR", "/tmp")))
    clean_dir = tmp_root / "shards"
    clean_dir.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.release_dir.mkdir(parents=True, exist_ok=True)

    try:
        results: list[dict[str, Any]] = []
        with ProcessPoolExecutor(max_workers=args.download_workers) as ex:
            futs = [
                ex.submit(
                    _process_lc_shard,
                    args.repo_id,
                    relp,
                    idx,
                    tmp_root,
                    str(tok_json),
                    args.max_asst_chars,
                    args.max_seq_tokens,
                    args.sample_frac,
                    args.seed,
                    clean_dir,
                    repo_sha,
                )
                for idx, relp in chosen_shards
            ]
            done = 0
            for fut in as_completed(futs):
                res = fut.result()
                results.append(res)
                done += 1
                print(
                    f"[synth-lc-4arm]   shard {done}/{len(chosen_shards)} ({res['shard_relpath']}): "
                    f"{res['kept_rows']:,} valid rows ({res['kept_tokens']/1e6:.1f}M tok)",
                    flush=True,
                )
        results.sort(key=lambda x: x["shard_idx"])

        reason_counts: Counter[str] = Counter()
        p_changelog = args.release_dir / "changelog.jsonl"
        changelog_n = 0
        shard_paths: list[Path] = []
        with p_changelog.open("w", encoding="utf-8") as cf:
            for r in results:
                reason_counts.update(r["reason_counts"])
                if r["clean_path"]:
                    shard_paths.append(Path(r["clean_path"]))
                for entry in r["changelog"]:
                    cf.write(json.dumps(entry, ensure_ascii=False) + "\n")
                    changelog_n += 1

        all_tbl = pa.concat_tables([pq.read_table(p) for p in shard_paths])
        f1_col = all_tbl["is_flag1_ruler"].to_pylist()
        f2_col = all_tbl["is_flag2_echo"].to_pylist()
        idk_col = all_tbl["is_idk"].to_pylist()

        # Partition into the 4 clean ablation pools (all <= 65,536 tokens, zero <unused>):
        #   4A: !f1 & !f2 & !idk
        #   4B: !f2 & !idk          (adds back Flag #1 RULER-overlap at natural share!)
        #   4C: !f1 & !idk          (adds back Flag #2 asst>8k echoes at natural share!)
        #   4D: !f1 & !f2           (adds back idk MCQ rows at natural share!)
        idx_4a = [i for i in range(len(f1_col)) if (not f1_col[i]) and (not f2_col[i]) and (not idk_col[i])]
        idx_4b = [i for i in range(len(f1_col)) if (not f2_col[i]) and (not idk_col[i])]
        idx_4c = [i for i in range(len(f1_col)) if (not f1_col[i]) and (not idk_col[i])]
        idx_4d = [i for i in range(len(f1_col)) if (not f1_col[i]) and (not f2_col[i])]

        arms_spec = [
            ("exp4a_no_ruler_no_echo_no_idk", "synth_lc_clean_no_idk_50m.parquet", "train_no_idk_50m.parquet", idx_4a),
            ("exp4b_plus_flag1_ruler_overlap", "synth_lc_plus_flag1_ruler_50m.parquet", "train_plus_flag1_ruler_50m.parquet", idx_4b),
            ("exp4c_plus_flag2_long_echoes", "synth_lc_plus_flag2_echoes_50m.parquet", "train_plus_flag2_echoes_50m.parquet", idx_4c),
            ("exp4d_plus_idk_mcq", "synth_lc_clean_with_idk_50m.parquet", "train_with_idk_50m.parquet", idx_4d),
        ]

        arm_outputs: dict[str, Any] = {}
        for arm_key, fname, rel_fname, idxs_arm in arms_spec:
            pool = all_tbl.take(pa.array(idxs_arm, type=pa.int64()))
            out_p = args.output_dir / fname
            stats = write_arm_slice(pool, args.target_tokens, out_p, args.seed, arm_key)
            rel_p = args.release_dir / rel_fname
            link_or_copy(out_p, rel_p)
            stats["release_path"] = str(rel_p)
            stats["pool_available_rows"] = len(pool)
            stats["pool_available_tokens"] = sum(pool["n_tokens"].to_pylist())
            arm_outputs[arm_key] = stats
            print(
                f"[synth-lc-4arm]   {arm_key}: {stats['rows']:,} rows, {stats['tokens']/1e6:.2f}M tok "
                f"(flag1_ruler={stats['flag1_ruler_rows']} [{stats['flag1_ruler_token_share_pct']}% tok], "
                f"flag2_echo={stats['flag2_echo_rows']} [{stats['flag2_echo_token_share_pct']}% tok], "
                f"idk={stats['idk_rows']} [{stats['idk_row_share_pct']}% rows], max_asst={stats['asst_chars_max']:,})",
                flush=True,
            )

        manifest = {
            "dataset": "synth-long-context-clean-v0.1",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "seed": args.seed,
            "license_warning": "Upstream HF card lacks explicit license tag — confirm with LumiOpen before release!",
            "input": {
                "repo_id": args.repo_id,
                "repo_sha": repo_sha,
                "processed_shards": [relp for _, relp in chosen_shards],
                "sample_frac_per_shard": args.sample_frac,
                "tokenizer_path": str(args.tokenizer),
            },
            "rules": {
                "flag1_ruler_overlap_tasks": sorted(EXCLUDED_RULER_TASKS),
                "flag2_asst_chars_threshold": args.max_asst_chars,
                "max_seq_tokens": args.max_seq_tokens,
                "drop_unused_tokens": True,
                "target_tokens_per_slice": args.target_tokens,
            },
            "filtering_summary": {
                "drop_and_flag_counts": dict(reason_counts.most_common()),
                "total_valid_le_65k_rows": len(all_tbl),
            },
            "outputs": arm_outputs,
            "changelog_jsonl": {"path": str(p_changelog), "entries": changelog_n},
            "elapsed_seconds": round(time.time() - t0, 2),
        }

        (args.output_dir / "synth_lc_clean_manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        (args.release_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"[synth-lc-4arm] COMPLETE in {time.time() - t0:.1f}s!", flush=True)
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    main()
