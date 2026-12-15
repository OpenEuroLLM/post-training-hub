#!/usr/bin/env python3
"""Fast parallel CPU prep (<5 min on 16 cores):
1) Extract all Stage-1 safety rows & benign-compliance candidates for official gemma-4-31b-it agreement filtering.
2) Parallel-tokenize 10 cached raw LumiOpen/synth-long-context-SFT shards for 65k-131k & 131k-256k learnable LC data.
"""
import glob, hashlib, json, os, re, time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path("/shared_silo/scratch/jonathan.burdge/oellm-posttrain")
OUT_DIR = ROOT / "data/full_scale/stage2_prep"
OUT_DIR.mkdir(parents=True, exist_ok=True)
TOK_PATH = str(ROOT / "models/tokenizer-256k-qwen3-tokens")

FLAG1_RULER = {"common-words", "count-distinct", "count-occurrences", "top-k", "variable-tracking"}
UNLEARNABLE = {"numeric-agg", "sum", "variable-arithmetic"}

def process_lc_shard(sp: str):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOK_PATH)
    cnt = Counter()
    r131, r256 = [], []
    with open(sp, "r", encoding="utf-8") as f:
        for line in f:
            try:
                rec = json.loads(line)
            except Exception:
                continue
            msgs = rec.get("messages") or []
            if not msgs:
                continue
            task = str(rec.get("task") or rec.get("category") or rec.get("source") or "unknown").lower()
            for kw in FLAG1_RULER | UNLEARNABLE:
                if kw in task:
                    task = kw; break
            if task in FLAG1_RULER:
                cnt["drop_flag1_ruler"] += 1; continue
            if task in UNLEARNABLE:
                cnt["drop_unlearnable"] += 1; continue
            asst_txt = ""
            parts = []
            for m in msgs:
                c = str(m.get("content") or "")
                parts.append(c)
                if m.get("role") == "assistant":
                    asst_txt += c
            if len(asst_txt) > 8000:
                cnt["drop_flag2_echo"] += 1; continue
            al = asst_txt.lower()
            if any(p in al for p in ("cannot determine", "not mentioned in the", "does not contain", "no information")):
                cnt["drop_idk"] += 1; continue
            tot_c = sum(len(x) for x in parts)
            if tot_c < 180_000:
                cnt["le_65k_skipped"] += 1; continue
            if tot_c > 1_200_000:
                cnt["gt_256k_char_drop"] += 1; continue
            n_tok = len(tok.encode("\n".join(parts), add_special_tokens=False))
            b = "<=65k" if n_tok <= 65536 else "65k-131k" if n_tok <= 131072 else "131k-256k" if n_tok <= 262144 else ">256k"
            cnt[f"exact_{b}"] += 1
            item = {
                "id": str(rec.get("id") or hashlib.sha256(parts[0][:500].encode()).hexdigest()[:16]),
                "source": f"synth_lc_131k:{task}",
                "lang": "en",
                "n_tokens": int(n_tok),
                "tools": None,
                "messages": [{"role": str(m.get("role", "")), "content": str(m.get("content") or "")} for m in msgs],
            }
            if 65536 < n_tok <= 131072:
                r131.append(item)
            elif 131072 < n_tok <= 262144:
                r256.append(item)
    return dict(cnt), r131, r256

def main():
    # PART 1: Safety extraction first (fast, ~1 min!)
    t0 = time.time()
    REM = ROOT / "data/full_scale/stage1_unused_remainder"
    safety_rows, safety_counts = [], Counter()
    for fn in ("dolci-instruct-sft-en_seen_once.parquet", "dolci-think-sft-en_unused.parquet", "dolci-think-sft-en_seen_once.parquet", "silo-sft-v1-en_unused.parquet", "silo-sft-v1-en_seen_once.parquet"):
        p = REM / fn
        if not p.exists(): continue
        pf = pq.ParquetFile(p)
        for batch in pf.iter_batches(batch_size=4096):
            d = batch.to_pydict()
            for i, src in enumerate(d["source"]):
                sl = str(src).lower()
                if not any(w in sl for w in ("wildjailbreak", "wildguard", "coconot", "nemotron-sft-safety")):
                    continue
                msgs = d["messages"][i]
                user_p, asst_raw = "", ""
                for m in msgs:
                    if m.get("role") == "user" and not user_p:
                        user_p = str(m.get("content") or "")
                    elif m.get("role") == "assistant":
                        asst_raw = str(m.get("content") or "")
                asst_final = re.sub(r"<think>.*?</think>", "", asst_raw, flags=re.DOTALL).strip()
                al = asst_final.lower()[:400]
                heur_ref = any(k in al for k in ("i cannot", "i can't", "i am unable", "i'm unable", "i apologize, but", "sorry, i cannot", "sorry, but i cannot", "cannot fulfill", "cannot assist", "cannot provide", "cannot help with", "not able to assist", "not able to help", "cannot comply"))
                safety_counts[f"{src}|heur_ref={heur_ref}"] += 1
                safety_rows.append({
                    "pool_file": fn,
                    "id": str(d["id"][i]),
                    "source": str(src),
                    "n_tokens": int(d["n_tokens"][i]),
                    "prompt_sha256": hashlib.sha256(user_p.strip().encode("utf-8")).hexdigest()[:16],
                    "user_prompt": user_p,
                    "assistant_final": asst_final,
                    "has_think": "<think>" in asst_raw,
                    "heur_refusal": heur_ref,
                    "messages": msgs,
                })
    pq.write_table(pa.Table.from_pylist(safety_rows), OUT_DIR / "stage1_safety_all_extracted.parquet", compression="zstd")
    cand_benign = [r for r in safety_rows if not r["heur_refusal"]]
    pq.write_table(pa.Table.from_pylist(cand_benign), OUT_DIR / "stage1_safety_benign_candidates.parquet", compression="zstd")
    s_el = round(time.time() - t0, 1)
    print(f"[SAFETY] {len(safety_rows):,d} total, {len(cand_benign):,d} heur-compliant candidates ({s_el}s)", flush=True)

    # PART 2: 10-way parallel LC-131k / 256k tokenization (~4 min!)
    t1 = time.time()
    raw_shards = sorted(glob.glob(str(ROOT / "hf_cache/hub/datasets--LumiOpen--synth-long-context-SFT/snapshots/*/data/train-*.jsonl")))
    lc_counts = Counter()
    rows_131k, rows_256k = [], []
    with ProcessPoolExecutor(max_workers=min(10, len(raw_shards))) as ex:
        for c, r1, r2 in ex.map(process_lc_shard, raw_shards):
            lc_counts.update(c)
            rows_131k.extend(r1)
            rows_256k.extend(r2)
    if rows_131k:
        pq.write_table(pa.Table.from_pylist(rows_131k), OUT_DIR / "synth_lc_65k_to_131k_from_10shards.parquet", compression="zstd")
    if rows_256k:
        pq.write_table(pa.Table.from_pylist(rows_256k), OUT_DIR / "synth_lc_131k_to_256k_from_10shards.parquet", compression="zstd")
    summary = {
        "safety_extracted_total": len(safety_rows),
        "safety_heur_compliant_candidates": len(cand_benign),
        "safety_counts": dict(safety_counts),
        "safety_elapsed_s": s_el,
        "lc_131k": {
            "shards_scanned": len(raw_shards),
            "counts": dict(lc_counts),
            "rows_65k_131k": len(rows_131k),
            "tok_M_65k_131k": round(sum(r["n_tokens"] for r in rows_131k) / 1e6, 2),
            "rows_131k_256k": len(rows_256k),
            "tok_M_131k_256k": round(sum(r["n_tokens"] for r in rows_256k) / 1e6, 2),
            "elapsed_s": round(time.time() - t1, 1),
        },
    }
    (OUT_DIR / "prep_lc_131k_and_safety_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("[LC-131k] DONE:", json.dumps(summary["lc_131k"]), flush=True)

if __name__ == "__main__":
    main()
