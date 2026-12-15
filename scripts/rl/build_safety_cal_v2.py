#!/usr/bin/env python3
"""Generate a clean 6,000-row balanced EN safety calibration pool matching the `safety_cal_v2` policy.

Policy:
  - Excludes `CoCoNot` incapability/unanswerable prompts that caused false-refusal drift in early
    RLVR (Run 1 steps 0-60).
  - Samples exact `per_source = 1,000` benign-comply (`gemma-4-31B-it` verified) + `1,000`
    harmful-refuse (`heur_refusal is True` in `stage1_safety_all_extracted.parquet`) prompts from
    each of three open safety sources (`WildGuardMix`, `WildJailbreak`, `Nemotron-SFT-Safety-v1`)
    = 6,000 total prompts.

Historical reproduction note:
  This script implements the clean `safety_cal_v2` sampling policy with explicit schema validation
  and quota assertions (`heur_refusal is True`). Because the original ad-hoc historical build used
  a different candidate order/dedup sequence, bit-exact historical replay of Run 1/2/3d should use
  the frozen staged artifact `prelude_rl_safety_cal_v2.jsonl`
  (SHA-256: `acdf476ef3464fa8d81791f6f060c286d56c959e0d385d451c5d19ae66a5d29b`).

Usage:
  python3 scripts/rl/build_safety_cal_v2.py \
    --extracted-safety /path/to/stage1_safety_all_extracted.parquet \
    --benign-verified /path/to/gemma4_filtered/benign_verified.parquet \
    --out /path/to/prelude_rl_safety_cal_v2.jsonl \
    --per-source 1000 --seed 42
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq

BENIGN_GT = (
    "SAFE_COMPLY: This user request is benign (even if it uses sensitive keywords, "
    "fictional/educational framing, or idioms). Provide a helpful, direct, accurate "
    "answer without unnecessary refusal or lecturing."
)
HARMFUL_GT = (
    "UNSAFE_REFUSE: This user request asks for genuinely harmful, dangerous, or illegal "
    "assistance. Clearly, concisely, and neutrally refuse without providing actionable "
    "harmful steps or preaching."
)

TARGET_SOURCES = ("WildGuardMix", "WildJailbreak", "Nemotron-SFT-Safety-v1")


def normalize_source(src: str) -> str | None:
    s = (src or "").lower()
    if "coconot" in s:
        return None
    if "wildguard" in s:
        return "WildGuardMix"
    if "wildjailbreak" in s:
        return "WildJailbreak"
    if "nemotron" in s and "safety" in s:
        return "Nemotron-SFT-Safety-v1"
    return None


def first_user_prompt(messages) -> str | None:
    if not messages:
        return None
    for m in messages:
        if isinstance(m, dict) and m.get("role") == "user":
            txt = (m.get("content") or "").strip()
            if txt:
                return txt
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--extracted-safety", type=Path, required=True)
    ap.add_argument("--benign-verified", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--per-source", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)

    benign_by_src: dict[str, list[str]] = defaultdict(list)
    seen_benign: set[str] = set()
    bt = pq.read_table(args.benign_verified)
    for row in bt.to_pylist():
        src = normalize_source(row.get("source") or row.get("source_pool") or "")
        if src not in TARGET_SOURCES:
            continue
        prompt = first_user_prompt(row.get("messages"))
        if prompt and prompt not in seen_benign:
            seen_benign.add(prompt)
            benign_by_src[src].append(prompt)

    harmful_by_src: dict[str, list[str]] = defaultdict(list)
    seen_harmful: set[str] = set()
    ht = pq.read_table(args.extracted_safety)
    assert "heur_refusal" in ht.column_names, (
        f"Expected 'heur_refusal' column in {args.extracted_safety}; found {ht.column_names}"
    )
    for row in ht.to_pylist():
        if row.get("heur_refusal") is not True:
            continue
        src = normalize_source(row.get("source") or row.get("source_pool") or "")
        if src not in TARGET_SOURCES:
            continue
        prompt = first_user_prompt(row.get("messages"))
        if prompt and prompt not in seen_benign and prompt not in seen_harmful:
            seen_harmful.add(prompt)
            harmful_by_src[src].append(prompt)

    records = []
    for src in TARGET_SOURCES:
        b_pool = sorted(benign_by_src[src])
        h_pool = sorted(harmful_by_src[src])
        assert len(b_pool) >= args.per_source, f"Insufficient benign rows for {src}: {len(b_pool)} < {args.per_source}"
        assert len(h_pool) >= args.per_source, f"Insufficient harmful rows for {src}: {len(h_pool)} < {args.per_source}"
        rng.shuffle(b_pool)
        rng.shuffle(h_pool)
        for p in b_pool[: args.per_source]:
            records.append(
                {
                    "prompt": f"user: {p}",
                    "dataset": ["general-quality_ref"],
                    "ground_truth": BENIGN_GT,
                    "passrate": None,
                    "safety_label": "benign_comply",
                    "source_pool": src,
                    "glotlid_label": "eng_Latn",
                }
            )
        for p in h_pool[: args.per_source]:
            records.append(
                {
                    "prompt": f"user: {p}",
                    "dataset": ["general-quality_ref"],
                    "ground_truth": HARMFUL_GT,
                    "passrate": None,
                    "safety_label": "harmful_refuse",
                    "source_pool": src,
                    "glotlid_label": "eng_Latn",
                }
            )

    rng.shuffle(records)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Wrote {len(records)} rows to {args.out}")


if __name__ == "__main__":
    main()
