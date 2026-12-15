#!/usr/bin/env python3
"""Build S2-4 Short-Think (1.10B, 32k) apples-to-apples vs S2-2 EU-Dense.
Identical EU/IF/instruct/identity slices; silo-sft-v1-en (473M) and dolci-think-sft-en (288M)
strictly filtered to n_tokens <= 6144 (unused first, then seen-once <=2x cap) to eliminate
long-trace cap-hits on GPQA / PolyMath during cooldown.
"""
import json, random, time, zlib
from datetime import datetime, timezone
from pathlib import Path
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path("/shared_silo/scratch/jonathan.burdge/oellm-posttrain")
REM_DIR = ROOT / "data/full_scale/stage1_unused_remainder"
S2_DIR = ROOT / "data/full_scale/stage2_mixes"
MAX_THINK_TOK = 6144

def sample_tokens(
    parquet_paths: list[Path],
    target_tokens: int,
    seed: int,
    max_tok: int | None = None,
    allow_shortfall: bool = False,
) -> tuple[pa.Table, dict]:
    """Sample sequentially by priority (unused parquet first, then seen_once) up to target_tokens."""
    rng = random.Random(seed)
    parts = []
    acc = 0
    total_rows = 0
    per_file = []
    for p in parquet_paths:
        if not p.exists() or acc >= target_tokens:
            continue
        tbl = pq.read_table(p)
        if max_tok is not None:
            mask = pc.less_equal(tbl["n_tokens"], max_tok)
            tbl = tbl.filter(mask)
        ntoks = tbl["n_tokens"].to_pylist()
        idx = list(range(len(ntoks)))
        rng.shuffle(idx)
        chosen = []
        f_acc = 0
        for i in idx:
            chosen.append(i)
            t = int(ntoks[i])
            f_acc += t
            acc += t
            if acc >= target_tokens:
                break
        if chosen:
            parts.append(tbl.take(chosen))
            total_rows += len(chosen)
            per_file.append({"file": p.name, "pool_rows": len(ntoks), "taken_rows": len(chosen), "taken_tok_M": round(f_acc / 1e6, 2)})
    if acc < target_tokens and not allow_shortfall:
        raise ValueError(
            f"Capacity shortfall sampling {parquet_paths}: obtained {acc:,} tokens < requested {target_tokens:,} "
            f"(max_tok={max_tok}). Adjust target budget or pass allow_shortfall=True."
        )
    out = pa.concat_tables(parts) if len(parts) > 1 else parts[0]
    return out, {"rows": total_rows, "actual_tokens": acc, "target_tokens": target_tokens, "max_tok_filter": max_tok, "sources": per_file}

def main() -> None:
    S2_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    recipe = [
        ("silo-sft-v1-en-short6k",      [REM_DIR / "silo-sft-v1-en_unused.parquet", REM_DIR / "silo-sft-v1-en_seen_once.parquet"], 473_000_000, MAX_THINK_TOK),
        ("dolci-think-sft-en-short6k",  [REM_DIR / "dolci-think-sft-en_unused.parquet", REM_DIR / "dolci-think-sft-en_seen_once.parquet"], 288_000_000, MAX_THINK_TOK),
        ("dolci-instruct-sft-en",       [REM_DIR / "dolci-instruct-sft-en_seen_once.parquet"], 150_000_000, None),
        ("silo-sft-v1-eu-bridge",       [REM_DIR / "silo-sft-v1-eu-bridge_seen_once.parquet"], 100_000_000, None),
        ("euromultisynth-instruct-v0.1",[REM_DIR / "euromultisynth-instruct-v0.1_seen_once.parquet"], 65_000_000, None),
        ("smoltalk2-multiturn-if",      [REM_DIR / "smoltalk2-multiturn-if_seen_once.parquet"], 25_000_000, None),
        # Feasible strict-<=2x identity budget (515,106 seen-once tok); historical frozen mix requested 640k (R7)
        ("openeurollm-model-identity",  [REM_DIR / "openeurollm-model-identity_seen_once.parquet"], 500_000, None),
    ]
    parts, stats = [], []
    for cname, paths, tgt, mtok in recipe:
        comp_seed = 204 + (zlib.crc32(cname.encode('utf-8')) % 10000)
        part, st = sample_tokens(paths, tgt, seed=comp_seed, max_tok=mtok)
        parts.append(part)
        stats.append({"component": cname, "effective_seed": comp_seed, **st})
        r_cnt, t_cnt, s_info = st["rows"], st["actual_tokens"], st["sources"]
        r_cnt, t_cnt, s_info = st["rows"], st["actual_tokens"], st["sources"]; print(f"  [{cname:30s}] {r_cnt:7,d} rows, {t_cnt/1e6:6.1f}M tok ({s_info})", flush=True)

    full = pa.concat_tables(parts)
    rng = random.Random(204)
    perm = list(range(len(full)))
    rng.shuffle(perm)
    full = full.take(perm)
    out_p = S2_DIR / "s2_4_short_think_1p1b.parquet"
    pq.write_table(full, out_p, compression="zstd")
    tot_tok = int(pc.sum(full["n_tokens"]).as_py())
    manifest = {
        "name": "s2_4_short_think_1p1b",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "path": str(out_p),
        "rows": len(full),
        "tokens": tot_tok,
        "max_think_tokens": MAX_THINK_TOK,
        "components": stats,
    }
    (S2_DIR / "s2_4_short_think_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"DONE S2-4 Short-Think: {len(full):,d} rows, {tot_tok/1e6:.2f}M tok -> {out_p} ({time.time()-t0:.1f}s)", flush=True)

if __name__ == "__main__":
    main()
