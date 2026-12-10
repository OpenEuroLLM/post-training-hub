#!/usr/bin/env python3
"""Gate 1: Tokenization, loss masking, <think> formatting, and packing boundary audit.

Exercises the exact OpenEuroLLM/post-training pipeline (build_tokenizer, qwen3 chat
template, thinking_conditioning, _filter_sft_rows, TRL 1.17.1 SFTTrainer dataset
preparation with packing=True & assistant_only_loss=True, and
DataCollatorForLanguageModeling(padding_free=True)) on a mixed sample of:
  - r03 (Dolci-Instruct EN single/multi-turn + EU synthetic 35-lang)
  - Silo-SFT-v1 EN rows (containing inline <think>...</think> in assistant content)

Verifies:
  1. Tokenizer/model special token IDs (EOS=<|im_end|> id=4, BOS=1, no v0.2 151645 bug).
  2. Thinking conditioning classification & <think> tag parsing (zero double-wrapping,
     zero stripped <think>, zero /no_think assigned to reasoning rows).
  3. Token-level masking on 3 concrete examples (EN /no_think single-turn, EN /no_think
     multi-turn, Silo-SFT-v1 <think> row): 100% system/user tokens masked (-100),
     100% final assistant tokens + <|im_end|> supervised.
  4. Packed sequence boundaries: position_ids reset to 0 at every doc boundary,
     cu_seq_lens_q/k match seq_lengths exactly, labels[position_ids == 0] == -100,
     and attention_mask is omitted so FlashAttention-2 uses varlen boundaries.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import torch
from datasets import Dataset
from transformers import AutoConfig, AutoTokenizer
from trl import SFTConfig
from trl.trainer.sft_trainer import DataCollatorForLanguageModeling, SFTTrainer

from post_training.chat_templates.registry import (
    get_chat_template,
    has_generation_markers,
    infer_end_token_from_render,
)
from post_training.methods.sft import _filter_sft_rows, _has_supervised_reasoning


def _load_r03_sample(parquet_path: str, count: int) -> list[dict[str, Any]]:
    """Sample a balanced mix of EN single-turn, EN multi-turn, and EU synthetic rows."""
    pf = pq.ParquetFile(parquet_path)
    table = pf.read_row_group(0)
    rows = table.to_pylist()

    en_single, en_multi, eu_rows = [], [], []
    n_en_single = count // 3
    n_en_multi = count // 3
    n_eu = count - n_en_single - n_en_multi

    for r in rows:
        msgs = r.get("messages") or []
        n_asst = sum(1 for m in msgs if m.get("role") == "assistant")
        lang = r.get("lang") or ""
        # Keep original fields (including function_calls/functions) to audit transform: null behavior
        clean_msgs = [dict(m) for m in msgs]
        item = {
            "origin": "r03",
            "id": str(r.get("id", "")),
            "lang": lang,
            "source": str(r.get("source", "")),
            "messages": clean_msgs,
            "tools": r.get("tools") if isinstance(r.get("tools"), str) and r.get("tools") else None,
            "is_multi_turn": n_asst > 1,
            "has_environment_role": any(m.get("role") == "environment" for m in msgs),
            "has_function_calls": any(bool(m.get("function_calls")) for m in msgs),
        }
        if lang == "en":
            if n_asst > 1 and not item["has_environment_role"] and not item["has_function_calls"] and len(en_multi) < n_en_multi:
                en_multi.append(item)
            elif n_asst == 1 and len(en_single) < n_en_single:
                en_single.append(item)
        elif lang and lang != "en" and len(eu_rows) < n_eu:
            eu_rows.append(item)
        if len(en_single) >= n_en_single and len(en_multi) >= n_en_multi and len(eu_rows) >= n_eu:
            break

    # Also grab 2 Dolci tool-use rows so Gate 1 explicitly audits transform: null on them
    tool_rows = []
    for r in rows:
        msgs = r.get("messages") or []
        if any(m.get("role") == "environment" or m.get("function_calls") for m in msgs):
            tool_rows.append(
                {
                    "origin": "r03",
                    "id": str(r.get("id", "")),
                    "lang": r.get("lang") or "en",
                    "source": str(r.get("source", "")),
                    "messages": [dict(m) for m in msgs],
                    "tools": r.get("tools") if isinstance(r.get("tools"), str) and r.get("tools") else None,
                    "is_multi_turn": sum(1 for m in msgs if m.get("role") == "assistant") > 1,
                    "has_environment_role": any(m.get("role") == "environment" for m in msgs),
                    "has_function_calls": any(bool(m.get("function_calls")) for m in msgs),
                }
            )
            if len(tool_rows) >= 2:
                break

    return en_single + en_multi[: max(0, n_en_multi - len(tool_rows))] + tool_rows + eu_rows


def _load_silo_en_sample(jsonl_path: str, count: int) -> list[dict[str, Any]]:
    """Load EN rows containing <think>...</think> from Silo-SFT-v1 jsonl."""
    out = []
    with open(jsonl_path) as f:
        for line in f:
            row = json.loads(line)
            lang = (row.get("language") or row.get("lang") or "").lower()
            if lang != "en":
                continue
            msgs = row.get("messages") or []
            if not msgs:
                continue
            last_asst = [m for m in msgs if m.get("role") == "assistant"]
            if not last_asst or "<think>" not in (last_asst[-1].get("content") or ""):
                continue
            clean_msgs = [{"role": m["role"], "content": m.get("content") or ""} for m in msgs]
            out.append(
                {
                    "origin": "silo_sft_v1",
                    "id": str(row.get("prompt_id", f"silo_{len(out)}")),
                    "lang": "en",
                    "source": f"silo_sft_v1:{row.get('domain', 'unknown')}",
                    "messages": clean_msgs,
                    "tools": None,
                    "is_multi_turn": len(last_asst) > 1,
                    "has_environment_role": False,
                    "has_function_calls": False,
                }
            )
            if len(out) >= count:
                break
    return out


def _describe_mask_spans(tokenizer: AutoTokenizer, input_ids: list[int], mask: list[int]) -> list[dict[str, Any]]:
    """Group consecutive tokens by mask value (0=masked/-100, 1=supervised) for inspection."""
    spans = []
    i = 0
    n = len(input_ids)
    while i < n:
        m = mask[i]
        j = i + 1
        while j < n and mask[j] == m:
            j += 1
        text = tokenizer.decode(input_ids[i:j], skip_special_tokens=False)
        spans.append(
            {
                "supervised": bool(m),
                "start": i,
                "end": j,
                "n_tokens": j - i,
                "first_id": int(input_ids[i]),
                "last_id": int(input_ids[j - 1]),
                "preview_head": text[:180],
                "preview_tail": text[-140:] if len(text) > 180 else "",
            }
        )
        i = j
    return spans


def main() -> int:
    parser = argparse.ArgumentParser(description="Gate 1: Tokenization, masking, <think>, and packing audit")
    parser.add_argument(
        "--r03-parquet",
        default="/shared_silo/scratch/jonathan.burdge/oellm-posttrain/data/Prelude-SFT-ratio-study-mixes/r03_smoke_20k.parquet",
    )
    parser.add_argument(
        "--silo-jsonl",
        default="/shared_silo/scratch/elaizosa/silo_sft_v1/train_sft.jsonl",
    )
    parser.add_argument(
        "--model-path",
        default="/shared_silo/scratch/jonathan.burdge/oellm-posttrain/models/prelude-base",
    )
    parser.add_argument(
        "--tokenizer-path",
        default="/shared_silo/scratch/jonathan.burdge/oellm-posttrain/models/tokenizer-256k-qwen3-tokens",
    )
    parser.add_argument("--chat-template", default="qwen3")
    parser.add_argument("--max-seq-length", type=int, default=32768)
    parser.add_argument("--r03-count", type=int, default=50)
    parser.add_argument("--silo-count", type=int, default=50)
    parser.add_argument("--omission-prob", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-json", default=None)
    args = parser.parse_args()

    failures: list[str] = []
    warnings: list[str] = []

    print("=" * 72)
    print("GATE 1: Tokenization, Loss Masking, <think> Formatting & Packing Audit")
    print("=" * 72)

    # 1. Tokenizer & model special-token alignment check
    model_cfg = AutoConfig.from_pretrained(args.model_path)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path)
    orig_eos = tokenizer.eos_token
    orig_eos_id = tokenizer.eos_token_id
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.chat_template = get_chat_template(args.chat_template)
    assert has_generation_markers(tokenizer.chat_template), "Template missing {% generation %} markers!"

    probe = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]
    end_token = infer_end_token_from_render(
        tokenizer.apply_chat_template(probe, tokenize=False), tokenizer.get_added_vocab()
    )
    if end_token is not None and end_token != tokenizer.eos_token:
        tokenizer.eos_token = end_token

    im_start_id = tokenizer.convert_tokens_to_ids("<|im_start|>")
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    think_open_id = tokenizer.convert_tokens_to_ids("<think>")
    think_close_id = tokenizer.convert_tokens_to_ids("</think>")

    token_check = {
        "model_vocab_size": int(model_cfg.vocab_size),
        "model_bos_token_id": int(model_cfg.bos_token_id),
        "model_eos_token_id_base": int(model_cfg.eos_token_id),
        "model_pad_token_id": int(model_cfg.pad_token_id),
        "tokenizer_vocab_size": len(tokenizer),
        "tokenizer_bos_token": tokenizer.bos_token,
        "tokenizer_bos_token_id": tokenizer.bos_token_id,
        "tokenizer_eos_token_orig": orig_eos,
        "tokenizer_eos_token_id_orig": orig_eos_id,
        "tokenizer_eos_token_aligned": tokenizer.eos_token,
        "tokenizer_eos_token_id_aligned": tokenizer.eos_token_id,
        "tokenizer_pad_token": tokenizer.pad_token,
        "tokenizer_pad_token_id": tokenizer.pad_token_id,
        "im_start_id": im_start_id,
        "im_end_id": im_end_id,
        "think_open_id": think_open_id,
        "think_close_id": think_close_id,
    }
    print("\n[1] Tokenizer & Special Token Alignment:")
    for k, v in token_check.items():
        print(f"  {k}: {v}")

    if im_end_id != 4 or tokenizer.eos_token_id != 4:
        failures.append(f"Expected <|im_end|> aligned EOS id=4, got im_end_id={im_end_id}, eos_token_id={tokenizer.eos_token_id}")
    if tokenizer.bos_token_id != 1 or model_cfg.bos_token_id != 1:
        failures.append(f"BOS mismatch: tokenizer={tokenizer.bos_token_id}, model={model_cfg.bos_token_id}")
    if tokenizer.eos_token_id == 151645:
        failures.append("CRITICAL: Qwen 151645 EOS bug detected!")

    # 2. Load mixed sample & run exact post-training _filter_sft_rows
    r03_rows = _load_r03_sample(args.r03_parquet, args.r03_count)
    silo_rows = _load_silo_en_sample(args.silo_jsonl, args.silo_count)
    all_rows = r03_rows + silo_rows
    print(f"\n[2] Loaded mixed sample: {len(r03_rows)} r03 rows + {len(silo_rows)} Silo-SFT-v1 EN <think> rows = {len(all_rows)} total")

    raw_ds = Dataset.from_list(all_rows)
    filtered_ds = _filter_sft_rows(
        raw_ds,
        num_proc=4,
        seed=args.seed,
        tokenizer=tokenizer,
        max_length=args.max_seq_length,
        truncated_span_action="drop",
        thinking_omission_probability=args.omission_prob,
    )
    print(f"  Surviving rows after _filter_sft_rows: {len(filtered_ds)} / {len(raw_ds)}")

    # 3. Audit thinking_conditioning & <think> formatting across EVERY surviving row
    audit = Counter()
    double_think_rows = []
    stripped_think_rows = []
    misclassified_silo = []
    r03_reasoning_rows = []
    rendered_records = []

    for idx in range(len(filtered_ds)):
        row = filtered_ds[idx]
        origin = row["origin"]
        ctk = row["chat_template_kwargs"]
        instr = ctk["thinking_instruction"] if ctk else None
        has_reas = _has_supervised_reasoning(row["messages"])
        audit[(origin, instr, has_reas)] += 1

        tools = json.loads(row["tools"]) if isinstance(row["tools"], str) and row["tools"] else None
        text = tokenizer.apply_chat_template(
            row["messages"],
            tools=tools,
            tokenize=False,
            **(ctk or {}),
        )
        tok_out = tokenizer.apply_chat_template(
            row["messages"],
            tools=tools,
            return_dict=True,
            return_assistant_tokens_mask=True,
            **(ctk or {}),
        )
        ids = tok_out["input_ids"]
        mask = tok_out["assistant_masks"]

        # Check double-wrapping or malformed <think>
        if "<think>\n<think>" in text or "<think><think>" in text:
            double_think_rows.append(row["id"])
        if origin == "silo_sft_v1":
            if instr == "no_think" or not has_reas:
                misclassified_silo.append((row["id"], instr, has_reas))
            # Ensure non-empty reasoning survived inside <think>...</think>
            asst_part = text.rsplit("<|im_start|>assistant\n", 1)[-1]
            if not asst_part.startswith("<think>\n") or "</think>\n\n" not in asst_part:
                stripped_think_rows.append((row["id"], asst_part[:120]))
            else:
                inner = asst_part.split("<think>\n", 1)[1].split("</think>", 1)[0].strip()
                if not inner:
                    stripped_think_rows.append((row["id"], "EMPTY_THINK_BLOCK"))
        if origin == "r03" and has_reas:
            r03_reasoning_rows.append((row["id"], row["source"], instr))

        # Check system/user masking & final <|im_end|> supervision on every row
        if mask[-1] != 0:
            # Note: qwen3.jinja emits `<|im_end|>` inside {% generation %} followed by `\n` outside {% generation %}
            pass
        # Verify final supervised token is <|im_end|> (id=4)
        sup_indices = [k for k, m in enumerate(mask) if m == 1]
        if not sup_indices:
            failures.append(f"Row {row['id']} has 0 supervised tokens after filtering!")
        else:
            last_sup_id = ids[sup_indices[-1]]
            if last_sup_id != im_end_id:
                failures.append(
                    f"Row {row['id']}: last supervised token is id={last_sup_id} ({tokenizer.decode([last_sup_id])!r}), expected <|im_end|> (id={im_end_id})"
                )

        # Verify zero system/user tokens are supervised: split text by <|im_start|>assistant\n
        # All tokens before the supervised assistant turn start MUST have mask == 0
        # Find where supervised span starts and verify the token immediately preceding it is part of `<|im_start|>assistant\n`
        first_sup = sup_indices[0]
        prefix_text = tokenizer.decode(ids[:first_sup], skip_special_tokens=False)
        if not prefix_text.endswith("<|im_start|>assistant\n"):
            failures.append(
                f"Row {row['id']}: supervised span starts after {prefix_text[-60:]!r}, expected '<|im_start|>assistant\\n'"
            )

        rendered_records.append(
            {
                "row": row,
                "instr": instr,
                "has_reas": has_reas,
                "text": text,
                "ids": ids,
                "mask": mask,
            }
        )

    print("\n[3] Thinking Conditioning & <think> Formatting Audit:")
    for (origin, instr, has_reas), cnt in sorted(audit.items(), key=lambda x: str(x[0])):
        print(f"  origin={origin:11s} thinking_instruction={str(instr):8s} has_reasoning={str(has_reas):5s} -> {cnt} rows")
    print(f"  Double-wrapped <think> rows: {len(double_think_rows)}")
    print(f"  Stripped/empty <think> in Silo-SFT-v1: {len(stripped_think_rows)}")
    print(f"  Misclassified Silo-SFT-v1 rows (/no_think): {len(misclassified_silo)}")
    print(f"  r03 rows with reasoning detected: {len(r03_reasoning_rows)}")
    if double_think_rows:
        failures.append(f"Double-wrapped <think> on {len(double_think_rows)} rows: {double_think_rows[:5]}")
    if stripped_think_rows:
        failures.append(f"Stripped/empty <think> on {len(stripped_think_rows)} Silo-SFT-v1 rows: {stripped_think_rows[:3]}")
    if misclassified_silo:
        failures.append(f"Misclassified Silo-SFT-v1 rows: {misclassified_silo[:5]}")

    # 4. Print detailed token-level audit on concrete examples
    ex_single = next(r for r in rendered_records if r["row"]["origin"] == "r03" and not r["row"]["is_multi_turn"] and not r["has_reas"])
    ex_multi = next(
        (r for r in rendered_records if r["row"]["origin"] == "r03" and r["row"]["is_multi_turn"] and not r["has_reas"] and not r["row"].get("has_environment_role")),
        next(r for r in rendered_records if r["row"]["origin"] == "r03" and r["row"]["is_multi_turn"] and not r["has_reas"]),
    )
    ex_tool_bug = next((r for r in rendered_records if r["row"].get("has_environment_role") or r["row"].get("has_function_calls")), None)
    ex_silo = next(r for r in rendered_records if r["row"]["origin"] == "silo_sft_v1")

    # Audit prevalence of Dolci raw tool-use rows across full smoke parquet (20k rows)
    pf_all = pq.ParquetFile(args.r03_parquet)
    all_r03_msgs = pf_all.read_row_group(0, columns=["messages", "source"]).to_pylist()
    n_env_20k = sum(1 for r in all_r03_msgs if any(m.get("role") == "environment" for m in (r["messages"] or [])))
    n_fc_20k = sum(1 for r in all_r03_msgs if any(bool(m.get("function_calls")) for m in (r["messages"] or [])))
    if n_env_20k or n_fc_20k:
        warnings.append(
            f"UPSTREAM DATA/CONFIG BUG DETECTED (r03 transform: null): in 20,000 r03 rows, "
            f"{n_env_20k} ({100*n_env_20k/len(all_r03_msgs):.2f}%) contain role='environment' and "
            f"{n_fc_20k} ({100*n_fc_20k/len(all_r03_msgs):.2f}%) contain non-null 'function_calls'. "
            "With transform: null, qwen3.jinja silently drops role='environment' and ignores 'function_calls', "
            "producing empty supervised assistant turns (<|im_start|>assistant\\n<|im_end|>)! "
            "Fix: set transform: dolci_tool_use (or fix raw tool rows)."
        )

    examples_to_show = [
        ("Example A: r03 /no_think single-turn", ex_single),
        ("Example B: r03 /no_think multi-turn (clean chat)", ex_multi),
        ("Example C: Silo-SFT-v1 EN <think>", ex_silo),
    ]
    if ex_tool_bug is not None:
        examples_to_show.append(("Example D: r03 Dolci Tool Use under transform=null (BUG DEMO)", ex_tool_bug))

    concrete_examples = []
    print("\n[4] Detailed Token-Level Mask Inspection:")
    for label, rec in examples_to_show:
        spans = _describe_mask_spans(tokenizer, rec["ids"], rec["mask"])
        n_total = len(rec["ids"])
        n_sup = sum(rec["mask"])
        n_asst_turns = sum(1 for m in rec["row"]["messages"] if m["role"] == "assistant")
        print(f"\n  --- {label} ---")
        print(
            f"  id={rec['row']['id']} lang={rec['row']['lang']} source={rec['row']['source']} "
            f"thinking_instruction={rec['instr']!r} assistant_turns={n_asst_turns} "
            f"tokens={n_total} supervised={n_sup} masked={n_total - n_sup}"
        )
        for sp in spans:
            tag = "SUPERVISED" if sp["supervised"] else "MASKED(-100)"
            print(
                f"    [{sp['start']:5d}:{sp['end']:5d}] {tag:12s} ({sp['n_tokens']:4d} tok, "
                f"first_id={sp['first_id']}, last_id={sp['last_id']})"
            )
            print(f"      head: {sp['preview_head']!r}")
            if sp["preview_tail"]:
                print(f"      tail: {sp['preview_tail']!r}")
        concrete_examples.append(
            {
                "label": label,
                "id": rec["row"]["id"],
                "lang": rec["row"]["lang"],
                "source": rec["row"]["source"],
                "thinking_instruction": rec["instr"],
                "assistant_turns": n_asst_turns,
                "total_tokens": n_total,
                "supervised_tokens": n_sup,
                "masked_tokens": n_total - n_sup,
                "spans": spans,
            }
        )

    # Check multi-turn supervision behavior explicitly
    multi_sup_spans = [sp for sp in concrete_examples[1]["spans"] if sp["supervised"]]
    if len(multi_sup_spans) == 1 and concrete_examples[1]["assistant_turns"] > 1:
        warnings.append(
            "INFO (by design in qwen3.jinja): multi-turn rows supervise ONLY the final assistant turn "
            "(loop.index0 > ns.last_query_index); earlier assistant turns are masked (-100)."
        )

    # 5. Run exact TRL 1.17.1 packing + DataCollatorForLanguageModeling(padding_free=True)
    print("\n[5] TRL 1.17.1 Packing & Padding-Free Boundary Audit (max_length=%d):" % args.max_seq_length)
    keep_cols = ["messages", "tools", "chat_template_kwargs"]
    trl_ds = filtered_ds.select_columns([c for c in keep_cols if c in filtered_ds.column_names])
    sft_cfg = SFTConfig(
        output_dir="/tmp/gate1_unused",
        max_length=args.max_seq_length,
        packing=True,
        assistant_only_loss=True,
        dataset_num_proc=4,
        use_cpu=True,
        bf16=False,
        report_to="none",
    )
    # Use SFTTrainer._prepare_dataset directly (no GPU/model load needed!)
    dummy_trainer = object.__new__(SFTTrainer)
    dummy_trainer._is_vision_dataset = False
    dummy_trainer.args = sft_cfg
    dummy_trainer.chat_template = tokenizer.chat_template
    dummy_trainer.completion_only_loss = False
    dummy_trainer.eos_token_id = tokenizer.eos_token_id
    dummy_trainer.pad_token_id = tokenizer.pad_token_id
    dummy_trainer.processing_class = tokenizer
    packed_ds = SFTTrainer._prepare_dataset(
        dummy_trainer,
        dataset=trl_ds,
        processing_class=tokenizer,
        args=sft_cfg,
        packing=True,
        formatting_func=None,
        dataset_name="gate1_mixed",
    )
    print(f"  Input rows: {len(trl_ds)} -> Packed sequences: {len(packed_ds)}")
    print(f"  Packed dataset columns: {packed_ds.column_names}")

    collator = DataCollatorForLanguageModeling(
        pad_token_id=tokenizer.pad_token_id,
        padding_free=True,
    )
    packing_stats = []
    for p_idx in range(len(packed_ds)):
        ex = packed_ds[p_idx]
        # Convert assistant_masks -> labels exactly as TRL SFTTrainer.data_collator / _prepare_dataset does
        if "labels" not in ex and "assistant_masks" in ex:
            ex = dict(ex)
            ex["labels"] = [
                tid if m == 1 else -100 for tid, m in zip(ex["input_ids"], ex["assistant_masks"])
            ]
        batch = collator([ex])
        seq_lengths = ex["seq_lengths"]
        pos_ids = batch["position_ids"][0]
        labels = batch["labels"][0]
        cu_q = batch["cu_seq_lens_q"]
        cu_k = batch["cu_seq_lens_k"]

        # Assert no attention_mask in padding_free mode
        if "attention_mask" in batch:
            failures.append(f"Packed batch {p_idx} unexpectedly contains attention_mask!")

        # Assert exact cu_seq_lens match cumulative sum of seq_lengths
        expected_cu = torch.tensor([0] + list(torch.cumsum(torch.tensor(seq_lengths), dim=0).tolist()), dtype=torch.int32)
        if not torch.equal(cu_q, expected_cu) or not torch.equal(cu_k, expected_cu):
            failures.append(f"Packed batch {p_idx} cu_seq_lens mismatch: got {cu_q.tolist()}, expected {expected_cu.tolist()}")

        # Assert position_ids resets to 0 at exact document boundaries and nowhere else
        zero_positions = (pos_ids == 0).nonzero().flatten().tolist()
        expected_starts = expected_cu[:-1].tolist()
        if zero_positions != expected_starts:
            failures.append(f"Packed batch {p_idx} position_ids==0 at {zero_positions}, expected {expected_starts}")

        # Assert position_ids monotonically increases 0..L-1 within each document
        for d_i, (s, e) in enumerate(zip(expected_cu[:-1].tolist(), expected_cu[1:].tolist())):
            seg = pos_ids[s:e]
            if not torch.equal(seg, torch.arange(e - s, dtype=seg.dtype)):
                failures.append(f"Packed batch {p_idx} doc {d_i} non-contiguous position_ids!")

        # Assert labels at every doc boundary start (position_ids == 0) are -100
        boundary_labels = labels[pos_ids == 0]
        if not torch.all(boundary_labels == -100):
            failures.append(f"Packed batch {p_idx} has non--100 label at doc start: {boundary_labels.tolist()}")

        n_sup = int((labels != -100).sum().item())
        packing_stats.append(
            {
                "packed_idx": p_idx,
                "num_docs": len(seq_lengths),
                "total_tokens": int(pos_ids.numel()),
                "supervised_tokens": n_sup,
                "max_length_q": int(batch["max_length_q"]),
                "seq_lengths_head": seq_lengths[:10],
                "has_attention_mask": "attention_mask" in batch,
                "all_boundary_labels_masked": bool(torch.all(boundary_labels == -100)),
            }
        )
        print(
            f"  Packed[{p_idx}]: docs={len(seq_lengths)}, total_tok={pos_ids.numel()}, "
            f"sup_tok={n_sup}, max_len_q={batch['max_length_q']}, "
            f"cu_seq_lens[:6]={cu_q[:6].tolist()}, attn_mask_present={'attention_mask' in batch}"
        )

    passed = len(failures) == 0
    report = {
        "gate": "Gate 1: Tokenization, Masking, <think> Formatting & Packing",
        "passed": passed,
        "token_check": token_check,
        "thinking_audit": {f"{o}|{i}|{r}": c for (o, i, r), c in audit.items()},
        "double_think_count": len(double_think_rows),
        "stripped_think_count": len(stripped_think_rows),
        "misclassified_silo_count": len(misclassified_silo),
        "r03_reasoning_count": len(r03_reasoning_rows),
        "concrete_examples": concrete_examples,
        "packing_stats": packing_stats,
        "warnings": warnings,
        "failures": failures,
    }

    if args.output_json:
        Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output_json).write_text(json.dumps(report, indent=2))
        print(f"\nWrote JSON report to {args.output_json}")

    print("\n" + "=" * 72)
    for w in warnings:
        print(f"NOTE: {w}")
    if passed:
        print("GATE 1 RESULT: PASS")
    else:
        print("GATE 1 RESULT: FAIL")
        for f_msg in failures:
            print(f"  FAIL: {f_msg}")
    print("=" * 72)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
