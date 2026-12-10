#!/usr/bin/env python3
"""Gate 3: 16-example overfit + generation stop/closure check via post-training SFTTrainer.

Uses the actual OpenEuroLLM/post-training `build_sft_trainer` code path:
  - packing=True, max_seq_length=32768
  - attn_implementation="flash_attention_2"
  - use_liger_kernel=True
  - gradient_checkpointing=True, selective=True, selective_save_modules=["down_proj"]
  - chat_template="qwen3", thinking_conditioning=True (omission=0.5)
  - assistant_only_loss=True, align_generation_eos -> <|im_end|> (id=4)

Trains 30 steps on 16 fixed examples (6 EN /no_think, 5 EU /no_think, 5 EN <think>),
verifies smooth loss drop to < 0.15 with finite grad norms at every step, and runs
model.generate() on 3 prompts (EN /no_think, EU /no_think, EN /think) to verify:
  - Exact stopping on <|im_end|> (id=4)
  - Clean <think>...</think> closure
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import torch
from transformers import TrainerCallback

from post_training.config import PostTrainingConfig
from post_training.methods.sft import build_sft_trainer


class StepRecorderCallback(TrainerCallback):
    def __init__(self) -> None:
        self.steps: list[dict[str, Any]] = []

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and "loss" in logs:
            self.steps.append(
                {
                    "step": int(state.global_step),
                    "loss": float(logs["loss"]),
                    "grad_norm": float(logs.get("grad_norm", float("nan"))),
                    "learning_rate": float(logs.get("learning_rate", float("nan"))),
                }
            )


def _prepare_16_examples(r03_parquet: str, silo_jsonl: str, out_parquet: Path) -> list[dict[str, Any]]:
    """Build 16 short-to-medium fixed examples: 6 EN /no_think, 5 EU /no_think, 5 EN <think>."""
    pf = pq.ParquetFile(r03_parquet)
    r03_rows = pf.read_row_group(0).slice(0, 10000).to_pylist()

    en_no_think: list[dict[str, Any]] = []
    eu_no_think: list[dict[str, Any]] = []
    seen_eu_langs: set[str] = set()
    preferred_eu = {"de", "fr", "es", "fi", "pl", "it", "nl", "sv", "pt", "cs", "ro", "hu"}

    for r in r03_rows:
        msgs = r.get("messages") or []
        if not msgs or msgs[-1].get("role") != "assistant":
            continue
        if any(m.get("role") == "environment" or m.get("function_calls") for m in msgs):
            continue
        total_chars = sum(len(m.get("content") or "") for m in msgs)
        if total_chars < 80 or total_chars > 3200:
            continue
        if any("<think>" in (m.get("content") or "") for m in msgs):
            continue
        lang = r.get("lang") or ""
        clean_msgs = [{"role": m["role"], "content": m.get("content") or ""} for m in msgs]
        rec = {
            "id": str(r.get("id", "")),
            "group": "en_no_think" if lang == "en" else "eu_no_think",
            "lang": lang,
            "messages": clean_msgs,
            "tools": None,
        }
        if lang == "en" and len(en_no_think) < 6:
            en_no_think.append(rec)
        elif lang in preferred_eu and lang not in seen_eu_langs and len(eu_no_think) < 5:
            seen_eu_langs.add(lang)
            eu_no_think.append(rec)
        if len(en_no_think) >= 6 and len(eu_no_think) >= 5:
            break

    silo_think: list[dict[str, Any]] = []
    with open(silo_jsonl) as f:
        for line in f:
            r = json.loads(line)
            if (r.get("language") or "").lower() != "en":
                continue
            msgs = r.get("messages") or []
            if len(msgs) != 2 or msgs[-1].get("role") != "assistant":
                continue
            asst_c = msgs[-1].get("content") or ""
            if "<think>" not in asst_c or "</think>" not in asst_c:
                continue
            total_chars = sum(len(m.get("content") or "") for m in msgs)
            if total_chars < 150 or total_chars > 2600:
                continue
            silo_think.append(
                {
                    "id": str(r.get("prompt_id", f"silo_{len(silo_think)}")),
                    "group": "en_think",
                    "lang": "en",
                    "messages": [{"role": m["role"], "content": m.get("content") or ""} for m in msgs],
                    "tools": None,
                }
            )
            if len(silo_think) >= 5:
                break

    examples = en_no_think + eu_no_think + silo_think
    assert len(examples) == 16, f"Expected 16 examples, got {len(examples)} ({len(en_no_think)}, {len(eu_no_think)}, {len(silo_think)})"

    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    tbl = pa.Table.from_pylist(
        [{"messages": e["messages"], "tools": e["tools"]} for e in examples]
    )
    pq.write_table(tbl, out_parquet)
    return examples


def main() -> int:
    parser = argparse.ArgumentParser(description="Gate 3: 16-example overfit + generation stop/closure check")
    parser.add_argument(
        "--model-path",
        default="/shared_silo/scratch/jonathan.burdge/oellm-posttrain/models/prelude-base",
    )
    parser.add_argument(
        "--tokenizer-path",
        default="/shared_silo/scratch/jonathan.burdge/oellm-posttrain/models/tokenizer-256k-qwen3-tokens",
    )
    parser.add_argument(
        "--r03-parquet",
        default="/shared_silo/scratch/jonathan.burdge/oellm-posttrain/data/Prelude-SFT-ratio-study-mixes/r03_smoke_20k.parquet",
    )
    parser.add_argument(
        "--silo-jsonl",
        default="/shared_silo/scratch/elaizosa/silo_sft_v1/train_sft.jsonl",
    )
    parser.add_argument(
        "--base-config",
        default="/shared_silo/scratch/jonathan.burdge/oellm-posttrain/configs/sft-r03-smoke-1node-tw.yaml",
    )
    parser.add_argument(
        "--work-dir",
        default="/shared_silo/scratch/jonathan.burdge/oellm-posttrain/validation/gate3_run",
    )
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--lr", type=float, default=5.0e-5)
    parser.add_argument("--loss-threshold", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-json", default=None)
    args = parser.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["WANDB_MODE"] = "disabled"

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    subset_parquet = work_dir / "gate3_16_examples.parquet"

    print("=" * 72)
    print("GATE 3: 16-Example Overfit + Generation Stop/Closure Check")
    print("=" * 72)

    examples = _prepare_16_examples(args.r03_parquet, args.silo_jsonl, subset_parquet)
    print(f"Prepared 16 fixed examples -> {subset_parquet}")
    for i, e in enumerate(examples):
        print(f"  [{i:2d}] {e['group']:11s} lang={e['lang']:3s} id={e['id'][:36]} turns={len(e['messages'])}")

    # Build clean Gate 3 YAML from base config (avoids OmegaConf list-index dot-override)
    import yaml

    raw_cfg = yaml.safe_load(Path(args.base_config).read_text())
    raw_cfg["run_name"] = "gate3-overfit-16ex"
    raw_cfg["model"]["name_or_path"] = args.model_path
    raw_cfg["model"]["tokenizer_name_or_path"] = args.tokenizer_path
    raw_cfg["training"]["max_steps"] = args.steps
    raw_cfg["training"]["num_train_epochs"] = None
    raw_cfg["training"]["learning_rate"] = args.lr
    raw_cfg["training"]["lr_scheduler_type"] = "constant_with_warmup"
    raw_cfg["training"]["lr_scheduler_kwargs"] = None
    raw_cfg["training"]["warmup_steps"] = 2
    raw_cfg["training"]["effective_batch_size"] = 1
    raw_cfg["training"]["per_device_train_batch_size"] = 1
    raw_cfg["training"]["seed"] = args.seed
    raw_cfg["sft"]["max_seq_length"] = 32768
    raw_cfg["sft"]["packing"] = True
    raw_cfg["sft"]["dataset_num_proc"] = 4
    raw_cfg["data"]["num_proc"] = 4
    raw_cfg["data"]["datasets"] = [
        {
            "name": "gate3_16ex",
            "path": str(subset_parquet),
            "split": "train",
            "weight": 1.0,
            "transform": None,
        }
    ]
    raw_cfg["checkpointing"]["save_strategy"] = "no"
    raw_cfg["checkpointing"]["inference_checkpoint_steps"] = None
    raw_cfg["logging"]["report_to"] = ["none"]
    raw_cfg["logging"]["logging_steps"] = 1
    raw_cfg["fsdp"] = None
    raw_cfg["paths"]["output_base"] = str(work_dir)

    gate3_yaml = work_dir / "gate3_config.yaml"
    gate3_yaml.write_text(yaml.safe_dump(raw_cfg, sort_keys=False))
    config = PostTrainingConfig.load(gate3_yaml)

    run_dir = work_dir / "gate3-overfit-16ex"
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    (run_dir / "logs").mkdir(parents=True, exist_ok=True)

    trainer = build_sft_trainer(config, run_dir)
    recorder = StepRecorderCallback()
    trainer.add_callback(recorder)

    print(
        f"\nBuilt SFTTrainer: packed_rows={len(trainer.train_dataset)}, "
        f"model.generation_config.eos_token_id={trainer.model.generation_config.eos_token_id}, "
        f"tokenizer.eos_token_id={trainer.processing_class.eos_token_id}"
    )

    trainer.train()

    print("\n[1] Per-step loss & grad_norm curve:")
    for s in recorder.steps:
        print(
            f"  step {s['step']:2d}: loss={s['loss']:.5f}  grad_norm={s['grad_norm']:.5f}  lr={s['learning_rate']:.2e}"
        )

    failures: list[str] = []
    if not recorder.steps:
        failures.append("No training steps logged!")
    else:
        first_loss = recorder.steps[0]["loss"]
        final_loss = recorder.steps[-1]["loss"]
        min_loss = min(s["loss"] for s in recorder.steps)
        bad_steps = [
            s["step"]
            for s in recorder.steps
            if not math.isfinite(s["loss"]) or not math.isfinite(s["grad_norm"])
        ]
        if bad_steps:
            failures.append(f"Non-finite loss or grad_norm at steps: {bad_steps}")
        if final_loss >= args.loss_threshold:
            failures.append(f"Final loss {final_loss:.4f} >= threshold {args.loss_threshold}")
        if final_loss >= first_loss:
            failures.append(f"Loss did not decrease (first={first_loss:.4f}, final={final_loss:.4f})")

    # 2. Generation stop & <think> closure check on 3 prompts
    print("\n[2] Generation Stop & <think> Closure Check (3 prompts):")
    model = trainer.model
    tokenizer = trainer.processing_class
    model.eval()
    model.gradient_checkpointing_disable()
    model.config.use_cache = True

    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    prompt_picks = [
        ("EN /no_think", next(e for e in examples if e["group"] == "en_no_think"), "no_think"),
        ("EU /no_think", next(e for e in examples if e["group"] == "eu_no_think"), "no_think"),
        ("EN /think", next(e for e in examples if e["group"] == "en_think"), "think"),
    ]

    gen_results = []
    for label, ex, instr in prompt_picks:
        prompt_msgs = ex["messages"][:-1]
        prompt_text = tokenizer.apply_chat_template(
            prompt_msgs,
            tokenize=False,
            add_generation_prompt=True,
            thinking_instruction=instr,
        )
        inputs = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False).to("cuda")
        with torch.no_grad():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=768,
                do_sample=False,
                eos_token_id=model.generation_config.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
            )
        new_ids = out_ids[0, inputs["input_ids"].shape[1] :].tolist()
        decoded = tokenizer.decode(new_ids, skip_special_tokens=False)
        stopped_on_im_end = len(new_ids) > 0 and new_ids[-1] == im_end_id
        has_open_think = "<think>" in decoded
        has_close_think = "</think>" in decoded
        think_closed_cleanly = has_open_think and has_close_think and (decoded.index("<think>") < decoded.index("</think>"))
        answer_after_think = decoded.split("</think>", 1)[1].replace("<|im_end|>", "").strip() if has_close_think else ""
        if instr == "think":
            think_inner = decoded.split("<think>", 1)[1].split("</think>", 1)[0].strip() if think_closed_cleanly else ""
            think_ok = think_closed_cleanly and len(think_inner) > 0 and len(answer_after_think) > 0
        else:
            think_inner = decoded.split("<think>", 1)[1].split("</think>", 1)[0].strip() if think_closed_cleanly else ""
            think_ok = think_closed_cleanly and len(think_inner) == 0 and len(answer_after_think) > 0

        print(f"\n  --- {label} (lang={ex['lang']}, id={ex['id'][:36]}) ---")
        print(
            f"  new_tokens={len(new_ids)}, last_token_id={new_ids[-1] if new_ids else None} "
            f"(im_end_id={im_end_id}), stopped_on_im_end={stopped_on_im_end}, think_ok={think_ok}"
        )
        print(f"  decoded[:320]: {decoded[:320]!r}")
        if len(decoded) > 320:
            print(f"  decoded[-180:]: {decoded[-180:]!r}")

        if not stopped_on_im_end:
            failures.append(f"Generation [{label}] did NOT stop on <|im_end|> (id={im_end_id}); last_id={new_ids[-1] if new_ids else None}, len={len(new_ids)}")
        if not think_ok:
            failures.append(f"Generation [{label}] failed <think> structure check (closed={think_closed_cleanly}, inner_len={len(think_inner)}, ans_len={len(answer_after_think)})")

        gen_results.append(
            {
                "label": label,
                "lang": ex["lang"],
                "id": ex["id"],
                "instruction": instr,
                "new_tokens": len(new_ids),
                "last_token_id": new_ids[-1] if new_ids else None,
                "stopped_on_im_end": stopped_on_im_end,
                "think_closed_cleanly": think_closed_cleanly,
                "think_inner_len": len(think_inner),
                "answer_after_think_len": len(answer_after_think),
                "think_ok": think_ok,
                "decoded_head": decoded[:320],
                "decoded_tail": decoded[-180:] if len(decoded) > 320 else "",
            }
        )

    passed = len(failures) == 0
    report = {
        "gate": "Gate 3: 16-Example Overfit + Generation Stop/Closure",
        "passed": passed,
        "steps_logged": len(recorder.steps),
        "first_loss": recorder.steps[0]["loss"] if recorder.steps else None,
        "final_loss": recorder.steps[-1]["loss"] if recorder.steps else None,
        "min_loss": min(s["loss"] for s in recorder.steps) if recorder.steps else None,
        "loss_curve": recorder.steps,
        "generation_config_eos_token_id": model.generation_config.eos_token_id,
        "generation_checks": gen_results,
        "failures": failures,
    }

    if args.output_json:
        Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output_json).write_text(json.dumps(report, indent=2))
        print(f"\nWrote JSON report to {args.output_json}")

    print("\n" + "=" * 72)
    if passed:
        print("GATE 3 RESULT: PASS")
    else:
        print("GATE 3 RESULT: FAIL")
        for f_msg in failures:
            print(f"  FAIL: {f_msg}")
    print("=" * 72)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
