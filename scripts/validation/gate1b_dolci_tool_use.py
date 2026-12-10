#!/usr/bin/env python3
"""Gate 1b: Verify `transform: dolci_tool_use` on r03_smoke_20k and r03_clean_500m.

Tests the exact `post_training.data.loader.load_and_mix_datasets` + `MESSAGES_FEATURES`
+ `_filter_sft_rows` pipeline with `transform="dolci_tool_use"` on:
  1) r03_smoke_20k.parquet (20,000 rows)
  2) r03_clean_500m.parquet (708,941 rows; samples first 20,000 rows for speed + checks full schema)

Verifies:
  - Zero Arrow/Datasets Features schema errors when mapping `dolci_tool_use` with `MESSAGES_FEATURES`.
  - All tool-use rows (`messages[0]["functions"]` / `function_calls` / `role="environment"`)
    convert cleanly to `tools` + `tool_calls` + `role="tool"` -> rendered `<tool_call>` &
    `<tool_response>` turns (ZERO 7-token empty `<think>\n\n</think>\n\n<|im_end|>` targets!).
  - Non-tool rows (Dolci non-tool + EuroMultiSynth) pass through 100% unchanged!
  - Reports exact drop rate of unconvertible Dolci calls (`_DolciCallError`).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from datasets import Dataset
from transformers import AutoTokenizer

from post_training.chat_templates.registry import get_chat_template, infer_end_token_from_render
from post_training.data.transforms import get_transform
from post_training.methods.sft import MESSAGES_FEATURES, _filter_sft_rows


def _audit_parquet(
    parquet_path: str,
    tokenizer: AutoTokenizer,
    sample_limit: int,
    num_proc: int,
    seed: int,
) -> dict[str, Any]:
    pf = pq.ParquetFile(parquet_path)
    total_rows = pf.metadata.num_rows
    # Read first row group(s) up to sample_limit
    rows_py: list[dict[str, Any]] = []
    for rg in range(pf.metadata.num_row_groups):
        tbl = pf.read_row_group(rg)
        rows_py.extend(tbl.to_pylist())
        if len(rows_py) >= sample_limit:
            rows_py = rows_py[:sample_limit]
            break

    n_in = len(rows_py)
    raw_tool_idx = [
        i for i, r in enumerate(rows_py)
        if r["messages"] and (
            r["messages"][0].get("functions")
            or any(m.get("role") == "environment" or m.get("function_calls") for m in r["messages"])
        )
    ]
    raw_nontool_idx = [i for i in range(n_in) if i not in set(raw_tool_idx)]
    raw_existing_tools_col = sum(1 for r in rows_py if r.get("tools"))
    # Check if ANY row has function_calls/environment WITHOUT messages[0]["functions"]
    orphan_tool_rows = [
        i for i in raw_tool_idx if not (rows_py[i]["messages"] and rows_py[i]["messages"][0].get("functions"))
    ]

    ds_raw = Dataset.from_list(rows_py)
    transform_fn = get_transform("dolci_tool_use")

    # Apply transform using EXACT sft.py / loader.py map signature (`features=MESSAGES_FEATURES`)
    ds_tx = ds_raw.map(
        transform_fn,
        num_proc=num_proc,
        remove_columns=ds_raw.column_names,
        features=MESSAGES_FEATURES,
        desc=f"dolci_tool_use ({Path(parquet_path).name})",
    )

    # 1. Check non-tool rows passed through 100% untouched
    nontool_mismatches = 0
    for i in raw_nontool_idx[:2000]:
        orig_msgs = [(m["role"], m["content"]) for m in rows_py[i]["messages"]]
        tx_msgs = [(m["role"], m["content"]) for m in ds_tx[i]["messages"]]
        if orig_msgs != tx_msgs:
            nontool_mismatches += 1

    # 2. Check tool-use rows: converted vs dropped (_DolciCallError) vs empty supervised targets
    tool_converted = 0
    tool_dropped = 0
    tool_no_final_assistant = 0
    empty_7tok_targets = 0
    rendered_tool_call_ok = 0
    rendered_tool_resp_ok = 0
    sample_renders = []

    for i in raw_tool_idx:
        ex = ds_tx[i]
        if not ex["messages"]:
            tool_dropped += 1
            continue
        tool_converted += 1
        tools_obj = json.loads(ex["tools"]) if ex["tools"] else None
        rendered = tokenizer.apply_chat_template(
            ex["messages"],
            tools=tools_obj,
            return_dict=True,
            return_assistant_tokens_mask=True,
            thinking_instruction="no_think",
        )
        sup_ids = [tid for tid, m in zip(rendered["input_ids"], rendered["assistant_masks"]) if m == 1]
        if not sup_ids:
            # Dropped automatically by _filter_sft_rows (_NO_ASSISTANT: e.g. ends on user turn)
            tool_no_final_assistant += 1
            continue
        sup_text = tokenizer.decode(sup_ids, skip_special_tokens=False)
        full_text = tokenizer.decode(rendered["input_ids"], skip_special_tokens=False)

        if "<tool_call>" in full_text:
            rendered_tool_call_ok += 1
        if "<tool_response>" in full_text:
            rendered_tool_resp_ok += 1
        # Empty target check on surviving supervised rows: e.g. "<think>\n\n</think>\n\n<|im_end|>"
        stripped = sup_text.replace("<think>", "").replace("</think>", "").replace("<|im_end|>", "").strip()
        if not stripped:
            empty_7tok_targets += 1

        if len(sample_renders) < 2 and "<tool_call>" in sup_text:
            sample_renders.append(
                {
                    "id": rows_py[i]["id"],
                    "source": rows_py[i]["source"],
                    "n_total_tokens": len(rendered["input_ids"]),
                    "n_supervised_tokens": len(sup_ids),
                    "supervised_preview": sup_text[:400],
                    "has_tools_preamble": "# Tools" in full_text,
                    "has_tool_response": "<tool_response>" in full_text,
                }
            )

    # 3. Run full _filter_sft_rows on 2,000-row slice (including all tool rows) to verify end-to-end compatibility
    check_indices = list(dict.fromkeys(raw_tool_idx[:500] + raw_nontool_idx[:1500]))
    ds_sub = ds_tx.select(check_indices)
    ds_filt = _filter_sft_rows(
        ds_sub,
        num_proc=num_proc,
        seed=seed,
        tokenizer=tokenizer,
        max_length=32768,
        truncated_span_action="drop",
        thinking_omission_probability=0.5,
    )

    return {
        "parquet": parquet_path,
        "total_rows_in_file": total_rows,
        "sampled_rows": n_in,
        "raw_tool_rows": len(raw_tool_idx),
        "raw_tool_pct": round(100.0 * len(raw_tool_idx) / n_in, 2),
        "raw_existing_tools_col_nonnull": raw_existing_tools_col,
        "orphan_tool_rows_without_msg0_functions": len(orphan_tool_rows),
        "tool_converted": tool_converted,
        "tool_dropped_unconvertible": tool_dropped,
        "tool_dropped_no_final_assistant": tool_no_final_assistant,
        "tool_drop_pct_of_tool_rows": round(100.0 * (tool_dropped + tool_no_final_assistant) / max(len(raw_tool_idx), 1), 2),
        "rendered_with_tool_call_tag": rendered_tool_call_ok,
        "rendered_with_tool_response_tag": rendered_tool_resp_ok,
        "empty_supervised_targets": empty_7tok_targets,
        "nontool_checked": min(len(raw_nontool_idx), 2000),
        "nontool_mismatches": nontool_mismatches,
        "filter_test_in": len(ds_sub),
        "filter_test_surviving": len(ds_filt),
        "sample_renders": sample_renders,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Gate 1b: Verify dolci_tool_use transform on r03 parquets")
    parser.add_argument(
        "--smoke-parquet",
        default="/shared_silo/scratch/jonathan.burdge/oellm-posttrain/data/Prelude-SFT-ratio-study-mixes/r03_smoke_20k.parquet",
    )
    parser.add_argument(
        "--clean-parquet",
        default="/shared_silo/scratch/jonathan.burdge/oellm-posttrain/data/clean_pilots/r03_clean_500m.parquet",
    )
    parser.add_argument(
        "--tokenizer-path",
        default="/shared_silo/scratch/jonathan.burdge/oellm-posttrain/models/tokenizer-256k-qwen3-tokens",
    )
    parser.add_argument("--sample-limit", type=int, default=20000)
    parser.add_argument("--num-proc", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-json", default=None)
    args = parser.parse_args()

    print("=" * 72)
    print("GATE 1b: Verifying transform: dolci_tool_use on r03 parquets")
    print("=" * 72)

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.chat_template = get_chat_template("qwen3")
    probe = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]
    end_tok = infer_end_token_from_render(
        tokenizer.apply_chat_template(probe, tokenize=False), tokenizer.get_added_vocab()
    )
    if end_tok is not None:
        tokenizer.eos_token = end_tok

    failures: list[str] = []
    results = {}
    for label, path in [("r03_smoke_20k", args.smoke_parquet), ("r03_clean_500m", args.clean_parquet)]:
        print(f"\n--- Auditing {label}: {path} ---")
        r = _audit_parquet(path, tokenizer, args.sample_limit, args.num_proc, args.seed)
        results[label] = r
        for k, v in r.items():
            if k != "sample_renders":
                print(f"  {k}: {v}")
        for idx, sr in enumerate(r["sample_renders"]):
            print(f"  Sample tool render #{idx+1} (id={sr['id']}, sup_tok={sr['n_supervised_tokens']}, #Tools={sr['has_tools_preamble']}, <tool_response>={sr['has_tool_response']}):")
            print(f"    {sr['supervised_preview']!r}")

        if r["nontool_mismatches"] > 0:
            failures.append(f"{label}: {r['nontool_mismatches']} non-tool rows modified!")
        if r["empty_supervised_targets"] > 0:
            failures.append(f"{label}: {r['empty_supervised_targets']} empty supervised targets remain after dolci_tool_use!")
        if r["orphan_tool_rows_without_msg0_functions"] > 0:
            failures.append(f"{label}: {r['orphan_tool_rows_without_msg0_functions']} orphan tool rows missing messages[0]['functions']!")
        if r["raw_tool_rows"] > 0 and r["rendered_with_tool_call_tag"] == 0:
            failures.append(f"{label}: 0 rows rendered with <tool_call>!")

    passed = len(failures) == 0
    report = {
        "gate": "Gate 1b: dolci_tool_use transform verification",
        "passed": passed,
        "results": results,
        "failures": failures,
    }
    if args.output_json:
        Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output_json).write_text(json.dumps(report, indent=2))
        print(f"\nWrote JSON report to {args.output_json}")

    print("\n" + "=" * 72)
    if passed:
        print("GATE 1b RESULT: PASS")
    else:
        print("GATE 1b RESULT: FAIL")
        for f_msg in failures:
            print(f"  FAIL: {f_msg}")
    print("=" * 72)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
