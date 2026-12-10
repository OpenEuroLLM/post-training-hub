#!/usr/bin/env python3
"""Gate 4 (Phase C): Verify exported HF inference checkpoint in vLLM (EN/DE/FI/EL)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from transformers import AutoConfig, AutoTokenizer
from vllm import LLM, SamplingParams


PROMPTS = [
    ("EN", "Explain in two sentences why oceans are salty."),
    ("DE", "Erkläre in zwei Sätzen, warum der Himmel blau ist."),
    ("FI", "Selitä kahdella lauseella, miksi revontulet syntyvät."),
    ("EL", "Εξήγησε σε δύο προτάσεις γιατί η Γη περιστρέφεται γύρω από τον Ήλιο."),
]


def main() -> int:
    parser = argparse.ArgumentParser(description="Gate 4 Phase C: vLLM export & multilingual stop check")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--output-json", required=True)
    args = parser.parse_args()

    model_dir = Path(args.model_path)
    failures: list[str] = []

    print("=" * 72)
    print(f"GATE 4 Phase C (vLLM Check): {model_dir}")
    print("=" * 72)

    # 1. Inspect saved config / generation_config / tokenizer metadata
    cfg = AutoConfig.from_pretrained(model_dir)
    tok = AutoTokenizer.from_pretrained(model_dir)
    gen_cfg_path = model_dir / "generation_config.json"
    gen_cfg = json.loads(gen_cfg_path.read_text()) if gen_cfg_path.exists() else {}
    im_end_id = tok.convert_tokens_to_ids("<|im_end|>")

    meta = {
        "files": sorted(p.name for p in model_dir.iterdir()),
        "model_type": cfg.model_type,
        "vocab_size": int(cfg.vocab_size),
        "bos_token_id": int(cfg.bos_token_id),
        "config_eos_token_id": cfg.eos_token_id,
        "generation_config_eos_token_id": gen_cfg.get("eos_token_id"),
        "tokenizer_eos_token": tok.eos_token,
        "tokenizer_eos_token_id": tok.eos_token_id,
        "im_end_id": im_end_id,
        "has_chat_template": bool(tok.chat_template),
    }
    print("[1] Exported Checkpoint Metadata:")
    for k, v in meta.items():
        if k != "files":
            print(f"  {k}: {v}")
    print(f"  files ({len(meta['files'])}): {meta['files']}")

    warnings: list[str] = []
    if tok.eos_token_id != 4 or im_end_id != 4:
        failures.append(f"Expected tokenizer eos_token_id == <|im_end|> == 4, got eos={tok.eos_token_id}, im_end={im_end_id}")
    gc_eos = gen_cfg.get("eos_token_id")
    gc_eos_list = gc_eos if isinstance(gc_eos, list) else ([gc_eos] if gc_eos is not None else [])
    if 4 not in gc_eos_list:
        failures.append(f"Expected 4 in generation_config.json eos_token_id, got {gc_eos}")
    if 151645 in gc_eos_list:
        warnings.append(
            f"UPSTREAM BUG INHERITED FROM prelude-base/generation_config.json: "
            f"generation_config.json has eos_token_id={gc_eos} (151645 decodes to {tok.decode([151645])!r} in Prelude 256k!). "
            "Strip 151645 on export or fix base generation_config.json."
        )
    if not tok.chat_template:
        failures.append("Exported tokenizer is missing chat_template!")

    # 2. Load in vLLM and run greedy /no_think generations in EN, DE, FI, EL
    print("\n[2] Loading exported checkpoint in vLLM...")
    llm = LLM(
        model=str(model_dir),
        dtype="bfloat16",
        max_model_len=4096,
        gpu_memory_utilization=0.75,
        enforce_eager=True,
    )
    sp = SamplingParams(
        temperature=0.0,
        max_tokens=160,
        stop_token_ids=[im_end_id],
        include_stop_str_in_output=True,
    )

    formatted_prompts = []
    for lang, q in PROMPTS:
        msgs = [{"role": "user", "content": q}]
        prompt_str = tok.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=True,
            thinking_instruction="no_think",
            enable_thinking=False,
        )
        formatted_prompts.append((lang, q, prompt_str))

    outputs = llm.generate([p[2] for p in formatted_prompts], sp)
    gen_records = []
    for (lang, q, _), out in zip(formatted_prompts, outputs):
        comp = out.outputs[0]
        tok_ids = list(comp.token_ids)
        text = comp.text
        stopped_im_end = len(tok_ids) > 0 and tok_ids[-1] == im_end_id
        finish_reason = comp.finish_reason
        print(f"\n  [{lang}] tokens={len(tok_ids)} finish={finish_reason} last_id={tok_ids[-1] if tok_ids else None}")
        print(f"    text: {text[:320]!r}")
        if not text.strip():
            failures.append(f"[{lang}] Empty generation!")
        if not stopped_im_end:
            failures.append(f"[{lang}] Did not stop on <|im_end|> (id=4): finish={finish_reason}, last_id={tok_ids[-1] if tok_ids else None}")
        gen_records.append(
            {
                "lang": lang,
                "prompt": q,
                "n_tokens": len(tok_ids),
                "finish_reason": finish_reason,
                "last_token_id": tok_ids[-1] if tok_ids else None,
                "stopped_on_im_end": stopped_im_end,
                "text": text,
            }
        )

    passed = len(failures) == 0
    report = {
        "gate": "Gate 4 Phase C: vLLM Export & Multilingual Generation Check",
        "passed": passed,
        "model_path": str(model_dir),
        "metadata": meta,
        "generations": gen_records,
        "warnings": warnings,
        "failures": failures,
    }
    Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_json).write_text(json.dumps(report, indent=2))

    print("\n" + "=" * 72)
    for wm in warnings:
        print(f"WARNING: {wm}")
    print("GATE 4 Phase C (vLLM) RESULT:", "PASS" if passed else "FAIL")
    for fm in failures:
        print(f"  FAIL: {fm}")
    print("=" * 72)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
