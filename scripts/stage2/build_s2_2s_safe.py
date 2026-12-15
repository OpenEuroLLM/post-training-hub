#!/usr/bin/env python3
"""Build S2-2s-safe (1.12B, 32k): exact S2-2s EU-stripped single-variable safety A/B.

1. Start from s2_2s_eu_dense_stripped_1p1b.parquet (7/7 Canary PASS).
2. Remove all 17,575 raw unverified safety rows (WildGuardMix/WildJailbreak/CoCoNot/Nemotron-Safety)
   that carried 15-26% hidden refusals in dolci-instruct.
3. Add all 34,506 gemma-4-31b-it judge-verified 1_full_compliance rows (26.59M tok:
   11,773 /no_think + 22,733 /think).
4. Pair with 8,000 clean explicit true-refusal rows (heur_refusal=True, ~4.5M tok,
   3,000 /no_think + 5,000 /think, unused-first -> strictly <= 2.0x epochs) for a ~4.3:1
   benign-compliance : true-refusal ratio.
5. Scrub null bytes, shuffle deterministically (seed=205), write parquet + manifest.
"""
import json, random, time
from datetime import datetime, timezone
from pathlib import Path
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path("/shared_silo/scratch/jonathan.burdge/oellm-posttrain")
S2_BASE = ROOT / "data/full_scale/stage2_mixes/s2_2s_eu_dense_stripped_1p1b.parquet"
G4_BENIGN = ROOT / "data/full_scale/stage2_prep/gemma4_filtered/benign_contrast_gemma4_verified.parquet"
SAFE_ALL = ROOT / "data/full_scale/stage2_prep/stage1_safety_all_extracted.parquet"
OUT_P = ROOT / "data/full_scale/stage2_mixes/s2_2s_safe_1p1b.parquet"
OUT_M = ROOT / "data/full_scale/stage2_mixes/s2_2s_safe_manifest.json"

SAFETY_KW = ("wildguard", "wildjail", "coconot", "safety")

def main() -> None:
    t0 = time.time()
    rng = random.Random(205)

    # 1) Load S2-2s and drop unverified safety rows
    base = pq.read_table(S2_BASE)
    srcs = base["source"].to_pylist()
    keep_idx = [i for i, s in enumerate(srcs) if not any(k in (s or "").lower() for k in SAFETY_KW)]
    dropped_n = len(base) - len(keep_idx)
    base_clean = base.take(keep_idx)
    base_tok = int(pc.sum(base_clean["n_tokens"]).as_py())
    print(f"[1] Base S2-2s kept {len(base_clean):,d} rows ({base_tok/1e6:.2f}M tok); dropped {dropped_n:,d} unverified safety rows.", flush=True)

    # 2) Load all 34,506 Gemma-4 judge-verified 1_full_compliance rows
    benign = pq.read_table(G4_BENIGN)
    # Ensure exact schema match with base_clean
    benign = benign.select(base_clean.column_names).cast(base_clean.schema)
    benign_tok = int(pc.sum(benign["n_tokens"]).as_py())
    print(f"[2] Judge-verified benign compliance: {len(benign):,d} rows ({benign_tok/1e6:.2f}M tok).", flush=True)

    # 3) Sample 8,000 paired true-refusal rows (unused first, then seen_once)
    sa = pq.read_table(SAFE_ALL)
    # Filter heur_refusal == True
    sa_ref = sa.filter(pc.equal(sa["heur_refusal"], True))
    pfiles = sa_ref["pool_file"].to_pylist()
    ssrcs = sa_ref["source"].to_pylist()

    targets = [
        # /no_think true refusals (3,000 rows -> ~4:1 vs 11,773 /no_think benign)
        ("dolci-instruct-sft-en::dolci:WildGuardMix", 1200),
        ("dolci-instruct-sft-en::dolci:WildJailbreak", 1200),
        ("dolci-instruct-sft-en::dolci:CoCoNot", 600),
        # /think true refusals (5,000 rows -> ~4.5:1 vs 22,733 /think benign)
        ("silo-sft-v1-en::nvidia/Nemotron-SFT-Safety-v1", 2000),
        ("dolci-think-sft-en::WildGuardMix", 1250),
        ("dolci-think-sft-en::WildJailbreak", 1250),
        ("silo-sft-v1-en::allenai/coconot", 500),
    ]
    chosen_ref_idx = []
    ref_stats = {}
    for src_name, quota in targets:
        unused_i = [i for i, (pf, s) in enumerate(zip(pfiles, ssrcs)) if s == src_name and "unused" in (pf or "")]
        seen_i = [i for i, (pf, s) in enumerate(zip(pfiles, ssrcs)) if s == src_name and "unused" not in (pf or "")]
        rng.shuffle(unused_i)
        rng.shuffle(seen_i)
        take = (unused_i + seen_i)[:quota]
        chosen_ref_idx.extend(take)
        n_un = min(len(unused_i), quota)
        ref_stats[src_name] = {"taken": len(take), "from_unused": n_un, "from_seen_once": len(take) - n_un}
        print(f"    refusal [{src_name}]: {len(take)} (unused={n_un}, seen_once={len(take)-n_un})", flush=True)

    ref_sub = sa_ref.take(chosen_ref_idx)
    n_ref = len(ref_sub)
    # Build matching 6-column table: id, source, lang, n_tokens, tools, messages
    ref_tbl = pa.table({
        "id": ref_sub["id"],
        "source": ref_sub["source"],
        "lang": pa.array(["en"] * n_ref, type=base_clean.schema.field("lang").type),
        "n_tokens": ref_sub["n_tokens"].cast(base_clean.schema.field("n_tokens").type),
        "tools": pa.array([None] * n_ref, type=base_clean.schema.field("tools").type),
        "messages": ref_sub["messages"],
    }, schema=base_clean.schema)
    ref_tok = int(pc.sum(ref_tbl["n_tokens"]).as_py())
    print(f"[3] Paired true refusals: {n_ref:,d} rows ({ref_tok/1e6:.2f}M tok).", flush=True)

    # 4) Concat + shuffle
    full = pa.concat_tables([base_clean, benign, ref_tbl])
    perm = list(range(len(full)))
    rng.shuffle(perm)
    full = full.take(perm)

    # 5) Scrub any NUL bytes in messages/tools just in case
    msgs = full["messages"].to_pylist()
    nul_fixed = 0
    clean_msgs = []
    for m in msgs:
        if isinstance(m, str) and "\x00" in m:
            clean_msgs.append(m.replace("\x00", ""))
            nul_fixed += 1
        elif isinstance(m, list):
            changed = False
            nm = []
            for turn in m:
                if isinstance(turn, dict):
                    nt = dict(turn)
                    for k, v in nt.items():
                        if isinstance(v, str) and "\x00" in v:
                            nt[k] = v.replace("\x00", "")
                            changed = True
                    nm.append(nt)
                else:
                    nm.append(turn)
            if changed:
                nul_fixed += 1
            clean_msgs.append(nm)
        else:
            clean_msgs.append(m)
    if nul_fixed > 0:
        idx_m = full.schema.get_field_index("messages")
        full = full.set_column(idx_m, "messages", pa.array(clean_msgs, type=full.schema.field("messages").type))

    pq.write_table(full, OUT_P, compression="zstd")
    tot_tok = int(pc.sum(full["n_tokens"]).as_py())
    manifest = {
        "name": "s2_2s_safe_1p1b",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "path": str(OUT_P),
        "rows": len(full),
        "tokens": tot_tok,
        "dropped_unverified_safety_rows": dropped_n,
        "benign_verified_rows": len(benign),
        "benign_verified_tokens": benign_tok,
        "true_refusal_rows": n_ref,
        "true_refusal_tokens": ref_tok,
        "refusal_breakdown": ref_stats,
        "nul_rows_scrubbed": nul_fixed,
    }
    OUT_M.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"DONE S2-2s-safe: {len(full):,d} rows, {tot_tok/1e6:.2f}M tok (nul_fixed={nul_fixed}) -> {OUT_P} ({time.time()-t0:.1f}s)", flush=True)

if __name__ == "__main__":
    main()
