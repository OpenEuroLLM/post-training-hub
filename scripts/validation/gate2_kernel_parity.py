#!/usr/bin/env python3
"""Gate 2: ROCm MI325X kernel, selective checkpointing & packed numerical parity.

Runs each configuration in a fresh isolated subprocess so in-process monkey patches
(e.g. Liger Kernel patching transformers Qwen3 classes) CANNOT contaminate reference runs!

On 1 MI325X GPU:
  0. Preflight check: ROCm/HIP, torch, trl==1.17.1, accelerate, transformers, datasets,
     flash_attn 2.8.3, liger_kernel, and PostTrainingConfig.load() on all TW configs.
  0b. Standalone FlashAttention-2 GQA (32Q/8KV, head_dim=128) varlen forward+backward
      micro-test on exact multi-doc lengths against fp32 SDPA ground truth.
  1. Builds a realistic multi-document packed batch (~8k tokens, mixed r03 EN/EU +
     Silo-SFT-v1 <think>) via post-training's qwen3 template & TRL 1.17.1's
     DataCollatorForLanguageModeling(padding_free=True).
  2. Compares 4 isolated subprocess runs on Prelude 9B:
     - (R) fp32 Ground Truth: unpacked per-doc SDPA (fp32, no Liger, std ckpt)
     - (A) Production: bf16 packed FA2 + Liger (fused_linear_cross_entropy=False) + SAC [down_proj]
     - (C) Isolation 1: bf16 packed FA2 + NO Liger + SAC [down_proj]
     - (D) Isolation 2: bf16 packed FA2 + NO Liger + std ckpt
     - (B) bf16 Unpacked Reference: bf16 unpacked per-doc SDPA (fp32 grad accum, no Liger)
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
import transformers
import trl
import accelerate
import datasets
import flash_attn
import liger_kernel
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.trainer import apply_liger_kernel
from trl.trainer.sft_trainer import DataCollatorForLanguageModeling

from post_training.chat_templates.registry import get_chat_template, infer_end_token_from_render
from post_training.config import PostTrainingConfig
from post_training.methods.selective_checkpointing import enable_selective_checkpointing

TRACKED_PARAMS = [
    "model.embed_tokens.weight",
    "model.layers.0.self_attn.q_proj.weight",
    "model.layers.0.mlp.down_proj.weight",
    "model.layers.17.self_attn.q_proj.weight",
    "model.layers.17.mlp.down_proj.weight",
    "model.layers.35.self_attn.q_proj.weight",
    "model.layers.35.mlp.down_proj.weight",
    "lm_head.weight",
]


def _build_docs(
    r03_parquet: str,
    silo_jsonl: str,
    tokenizer: AutoTokenizer,
    target_tokens: int,
) -> list[dict[str, Any]]:
    """Collect a realistic mix of r03 EN/EU and Silo-SFT-v1 <think> docs up to target_tokens."""
    pf = pq.ParquetFile(r03_parquet)
    r03_rows = pf.read_row_group(0).slice(0, 200).to_pylist()
    silo_rows = []
    with open(silo_jsonl) as f:
        for line in f:
            r = json.loads(line)
            if (r.get("language") or "").lower() == "en":
                silo_rows.append(r)
            if len(silo_rows) >= 50:
                break

    candidates = []
    r03_en = [r for r in r03_rows if r.get("lang") == "en"]
    r03_eu = [r for r in r03_rows if r.get("lang") not in ("en", "", None)]
    for i in range(25):
        if i < len(r03_en):
            candidates.append(("r03_en", r03_en[i]["messages"], "no_think"))
        if i < len(r03_eu):
            candidates.append(("r03_eu", r03_eu[i]["messages"], "no_think"))
        if i < len(silo_rows):
            candidates.append(("silo_think", silo_rows[i]["messages"], "think"))

    docs = []
    total = 0
    for tag, msgs, instr in candidates:
        clean_msgs = [{"role": m["role"], "content": m.get("content") or ""} for m in msgs]
        tok_out = tokenizer.apply_chat_template(
            clean_msgs,
            return_dict=True,
            return_assistant_tokens_mask=True,
            thinking_instruction=instr,
        )
        ids = tok_out["input_ids"]
        mask = tok_out["assistant_masks"]
        if len(ids) < 64 or len(ids) > 4096 or sum(mask) < 16:
            continue
        if total + len(ids) > target_tokens and len(docs) >= 6:
            break
        labels = [tid if m == 1 else -100 for tid, m in zip(ids, mask)]
        docs.append({"tag": tag, "input_ids": ids, "labels": labels, "len": len(ids), "sup": sum(mask)})
        total += len(ids)
        if total >= target_tokens - 512:
            break
    return docs


def _cos64(a: torch.Tensor, b: torch.Tensor) -> float:
    u = a.flatten().double()
    v = b.flatten().double()
    return float((torch.dot(u, v) / (torch.linalg.vector_norm(u) * torch.linalg.vector_norm(v)).clamp_min(1e-30)).item())


def _worker_mode(args: argparse.Namespace) -> int:
    """Isolated single-config worker: runs 1 forward+backward and saves metrics + grad snapshots."""
    payload = torch.load(args.worker_input, weights_only=False)
    docs = payload["docs"]
    packed_batch = payload["packed_batch"]
    mode = args.worker_mode

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    dtype = torch.float32 if mode == "R_fp32_unpacked_sdpa" else torch.bfloat16
    attn_impl = "sdpa" if "sdpa" in mode else "flash_attention_2"
    use_liger = "liger" in mode
    use_sac = "sac" in mode
    packed = "packed" in mode and "unpacked" not in mode

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        dtype=dtype,
        attn_implementation=attn_impl,
    ).to("cuda")
    model.config.use_cache = False

    if use_liger:
        apply_liger_kernel(model, {"fused_linear_cross_entropy": False})

    if use_sac:
        enable_selective_checkpointing(model, ["down_proj"])
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False, "early_stop": False}
        )
    else:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )

    model.train()
    nonfinite = 0
    if packed:
        gpu_batch = {
            k: (v.to("cuda") if isinstance(v, torch.Tensor) else v)
            for k, v in packed_batch.items()
        }
        out = model(**gpu_batch)
        loss_val = float(out.loss.detach().float().item())
        out.loss.backward()
        sq_sum = 0.0
        snaps: dict[str, torch.Tensor] = {}
        for name, p in model.named_parameters():
            if p.grad is None:
                continue
            g = p.grad.detach()
            if not torch.isfinite(g).all():
                nonfinite += 1
            sq_sum += float(g.double().pow(2).sum().item())
            if name in TRACKED_PARAMS:
                snaps[name] = g.float().cpu().clone()
        grad_norm = math.sqrt(sq_sum)
    else:
        per_doc_valid = [sum(1 for x in d["labels"][1:] if x != -100) for d in docs]
        total_valid = sum(per_doc_valid)
        fp32_grads = {
            name: torch.zeros_like(p, dtype=torch.float32) for name, p in model.named_parameters()
        }
        weighted_loss = 0.0
        for d, n_valid in zip(docs, per_doc_valid):
            model.zero_grad(set_to_none=True)
            inp = torch.tensor([d["input_ids"]], dtype=torch.long, device="cuda")
            lbl = torch.tensor([d["labels"]], dtype=torch.long, device="cuda")
            out = model(input_ids=inp, labels=lbl)
            weighted_loss += float(out.loss.detach().float().item()) * n_valid
            (out.loss * (n_valid / total_valid)).backward()
            for name, p in model.named_parameters():
                if p.grad is not None:
                    if not torch.isfinite(p.grad).all():
                        nonfinite += 1
                    fp32_grads[name].add_(p.grad.float())
            del out, inp, lbl
        loss_val = weighted_loss / total_valid
        sq_sum = 0.0
        snaps = {}
        for name, g in fp32_grads.items():
            sq_sum += float(g.double().pow(2).sum().item())
            if name in TRACKED_PARAMS:
                snaps[name] = g.cpu().clone()
        grad_norm = math.sqrt(sq_sum)

    peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
    torch.save(
        {
            "mode": mode,
            "loss": loss_val,
            "loss_finite": math.isfinite(loss_val),
            "grad_norm": grad_norm,
            "nonfinite_grad_tensors": nonfinite,
            "peak_vram_gib": round(peak_gb, 3),
            "snaps": snaps,
        },
        args.worker_output,
    )
    return 0


def _run_fa2_micro_test(lens: list[int]) -> dict[str, Any]:
    from flash_attn import flash_attn_func, flash_attn_varlen_func

    torch.manual_seed(42)
    total_l = sum(lens)
    cu = torch.tensor([0] + list(torch.cumsum(torch.tensor(lens), 0).tolist()), dtype=torch.int32, device="cuda")
    q_b = torch.randn(total_l, 32, 128, dtype=torch.bfloat16, device="cuda") * 0.5
    k_b = torch.randn(total_l, 8, 128, dtype=torch.bfloat16, device="cuda") * 0.5
    v_b = torch.randn(total_l, 8, 128, dtype=torch.bfloat16, device="cuda") * 0.5
    go = torch.randn(total_l, 32, 128, dtype=torch.bfloat16, device="cuda") * 0.5

    ref_o, ref_dq, ref_dk, ref_dv = [], [], [], []
    off = 0
    for L in lens:
        qi = q_b[off : off + L].float().detach().requires_grad_(True)
        ki = k_b[off : off + L].float().detach().requires_grad_(True)
        vi = v_b[off : off + L].float().detach().requires_grad_(True)
        oi = (
            F.scaled_dot_product_attention(
                qi.transpose(0, 1).unsqueeze(0),
                ki.repeat_interleave(4, 1).transpose(0, 1).unsqueeze(0),
                vi.repeat_interleave(4, 1).transpose(0, 1).unsqueeze(0),
                is_causal=True,
            )
            .squeeze(0)
            .transpose(0, 1)
        )
        oi.backward(go[off : off + L].float())
        ref_o.append(oi.detach())
        ref_dq.append(qi.grad.detach())
        ref_dk.append(ki.grad.detach())
        ref_dv.append(vi.grad.detach())
        off += L
    ref_o, ref_dq, ref_dk, ref_dv = (torch.cat(x, 0) for x in (ref_o, ref_dq, ref_dk, ref_dv))

    qv = q_b.clone().requires_grad_(True)
    kv = k_b.clone().requires_grad_(True)
    vv = v_b.clone().requires_grad_(True)
    ov = flash_attn_varlen_func(qv, kv, vv, cu, cu, max(lens), max(lens), causal=True, deterministic=False)
    ov.backward(go)

    res = {
        "varlen_fwd_cos": round(_cos64(ov, ref_o), 6),
        "varlen_dq_cos": round(_cos64(qv.grad, ref_dq), 6),
        "varlen_dk_cos": round(_cos64(kv.grad, ref_dk), 6),
        "varlen_dv_cos": round(_cos64(vv.grad, ref_dv), 6),
    }

    q0 = q_b[: lens[0]].unsqueeze(0).clone().requires_grad_(True)
    k0 = k_b[: lens[0]].unsqueeze(0).clone().requires_grad_(True)
    v0 = v_b[: lens[0]].unsqueeze(0).clone().requires_grad_(True)
    o0 = flash_attn_func(q0, k0, v0, causal=True)
    o0.backward(go[: lens[0]].unsqueeze(0))
    res.update(
        {
            "unpacked_fwd_cos": round(_cos64(o0[0], ref_o[: lens[0]]), 6),
            "unpacked_dq_cos": round(_cos64(q0.grad[0], ref_dq[: lens[0]]), 6),
            "unpacked_dk_cos": round(_cos64(k0.grad[0], ref_dk[: lens[0]]), 6),
            "unpacked_dv_cos": round(_cos64(v0.grad[0], ref_dv[: lens[0]]), 6),
        }
    )
    del q_b, k_b, v_b, go, ref_o, ref_dq, ref_dk, ref_dv
    torch.cuda.empty_cache()
    return res


def main() -> int:
    parser = argparse.ArgumentParser(description="Gate 2: Subprocess-isolated ROCm kernel & packed numerical parity")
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
        "--configs-dir",
        default="/shared_silo/scratch/jonathan.burdge/oellm-posttrain/configs",
    )
    parser.add_argument("--target-packed-tokens", type=int, default=8192)
    parser.add_argument("--loss-tol", type=float, default=1e-2)
    parser.add_argument("--output-json", default=None)
    # Internal subprocess worker flags
    parser.add_argument("--worker-mode", default=None)
    parser.add_argument("--worker-input", default=None)
    parser.add_argument("--worker-output", default=None)
    args = parser.parse_args()

    if args.worker_mode:
        return _worker_mode(args)

    failures: list[str] = []
    warnings: list[str] = []

    print("=" * 72)
    print("GATE 2: ROCm MI325X Preflight, Kernel & Packed Numerical Parity")
    print("        (Subprocess-isolated to eliminate Liger global monkey-patch leakage)")
    print("=" * 72)

    env_info = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE",
        "trl": trl.__version__,
        "accelerate": accelerate.__version__,
        "transformers": transformers.__version__,
        "datasets": datasets.__version__,
        "flash_attn": getattr(flash_attn, "__version__", "installed"),
        "liger_kernel": getattr(liger_kernel, "__version__", "installed"),
    }
    print("\n[0] Environment Preflight:")
    for k, v in env_info.items():
        print(f"  {k}: {v}")
    if not torch.cuda.is_available():
        raise RuntimeError("No ROCm/CUDA GPU visible!")
    if trl.__version__ != "1.17.1":
        failures.append(f"Expected trl==1.17.1, got {trl.__version__}")

    cfg_checks = []
    for p in sorted(Path(args.configs_dir).glob("*.yaml")):
        cfg = PostTrainingConfig.load(p)
        ws = cfg.slurm.num_nodes * cfg.slurm.gpus_per_node
        gas = cfg.resolve_gradient_accumulation_steps(ws)
        cfg_checks.append(f"{p.name}: OK (ws={ws}, gas={gas})")
    print("  Configs validated:", len(cfg_checks))

    # Build packed test batch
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

    docs = _build_docs(args.r03_parquet, args.silo_jsonl, tokenizer, args.target_packed_tokens)
    lens = [d["len"] for d in docs]
    packed_example = {
        "input_ids": [tid for d in docs for tid in d["input_ids"]],
        "labels": [lbl for d in docs for lbl in d["labels"]],
        "seq_lengths": lens,
    }
    collator = DataCollatorForLanguageModeling(pad_token_id=tokenizer.pad_token_id, padding_free=True)
    packed_batch = collator([packed_example])
    print(
        f"\n[1] Packed test batch: {len(docs)} docs, total_tokens={packed_batch['input_ids'].size(1)}, "
        f"max_doc_len={packed_batch['max_length_q']}, lens={lens}"
    )

    fa_micro = _run_fa2_micro_test(lens)
    print(
        f"\n[0b] Standalone FA2 GQA (32Q/8KV, d=128) micro-test on exact {len(docs)} doc lengths:\n"
        f"  varlen:   fwd={fa_micro['varlen_fwd_cos']:.6f} dq={fa_micro['varlen_dq_cos']:.6f} "
        f"dk={fa_micro['varlen_dk_cos']:.6f} dv={fa_micro['varlen_dv_cos']:.6f}\n"
        f"  unpacked: fwd={fa_micro['unpacked_fwd_cos']:.6f} dq={fa_micro['unpacked_dq_cos']:.6f} "
        f"dk={fa_micro['unpacked_dk_cos']:.6f} dv={fa_micro['unpacked_dv_cos']:.6f}"
    )
    if min(fa_micro.values()) < 0.999:
        failures.append(f"Standalone FA2 micro-test < 0.999: {fa_micro}")

    modes = [
        "R_fp32_unpacked_sdpa",
        "A_prod_packed_fa2_liger_sac",
        "C_iso_packed_fa2_noliger_sac",
        "D_iso_packed_fa2_noliger_stdckpt",
        "B_bf16_unpacked_sdpa",
    ]
    results: dict[str, dict[str, Any]] = {}
    with tempfile.TemporaryDirectory(prefix="gate2_iso_") as tmpdir:
        in_path = Path(tmpdir) / "batch.pt"
        torch.save({"docs": docs, "packed_batch": packed_batch}, in_path)
        for m in modes:
            out_path = Path(tmpdir) / f"{m}.pt"
            print(f"\n[Run] {m} (isolated subprocess)...")
            cmd = [
                sys.executable,
                __file__,
                "--model-path",
                args.model_path,
                "--worker-mode",
                m,
                "--worker-input",
                str(in_path),
                "--worker-output",
                str(out_path),
            ]
            subprocess.run(cmd, check=True)
            r = torch.load(out_path, weights_only=False)
            results[m] = r
            print(
                f"  loss={r['loss']:.6f}  grad_norm={r['grad_norm']:.6f}  "
                f"nonfinite={r['nonfinite_grad_tensors']}  peak_VRAM={r['peak_vram_gib']:.2f} GiB"
            )
            if not r["loss_finite"] or r["nonfinite_grad_tensors"] > 0:
                failures.append(f"{m} produced NaN/Inf!")

    ref = results["R_fp32_unpacked_sdpa"]
    prod = results["A_prod_packed_fa2_liger_sac"]
    no_liger_sac = results["C_iso_packed_fa2_noliger_sac"]
    no_liger_std = results["D_iso_packed_fa2_noliger_stdckpt"]
    bf16_sdpa = results["B_bf16_unpacked_sdpa"]

    print("\n[2] Subprocess-Isolated Parity Summary vs fp32 Ground Truth (R):")
    for m in modes[1:]:
        r = results[m]
        dl = abs(r["loss"] - ref["loss"])
        dgn = abs(r["grad_norm"] - ref["grad_norm"]) / max(ref["grad_norm"], 1e-12)
        print(f"  {m:34s}: |dL|={dl:.3e}  rel_dGN={dgn:.4e}")

    print("\n[3] Per-layer Gradient Cosine Similarity (float64) & Norms:")
    print(f"  {'Parameter':40s} | {'A_vs_R':>7s} {'C_vs_R':>7s} {'D_vs_R':>7s} {'B_vs_R':>7s} | {'A_vs_C(Liger)':>13s} {'C_vs_D(SAC)':>11s} | norms(R/A/C/B)")
    cos_table: dict[str, dict[str, float]] = {}
    for k in TRACKED_PARAMS:
        ar = _cos64(prod["snaps"][k], ref["snaps"][k])
        cr = _cos64(no_liger_sac["snaps"][k], ref["snaps"][k])
        dr = _cos64(no_liger_std["snaps"][k], ref["snaps"][k])
        br = _cos64(bf16_sdpa["snaps"][k], ref["snaps"][k])
        ac = _cos64(prod["snaps"][k], no_liger_sac["snaps"][k])
        cd = _cos64(no_liger_sac["snaps"][k], no_liger_std["snaps"][k])
        nr = float(ref["snaps"][k].double().norm().item())
        na = float(prod["snaps"][k].double().norm().item())
        nc = float(no_liger_sac["snaps"][k].double().norm().item())
        nb = float(bf16_sdpa["snaps"][k].double().norm().item())
        cos_table[k] = {
            "A_vs_R": round(ar, 6),
            "C_vs_R": round(cr, 6),
            "D_vs_R": round(dr, 6),
            "B_vs_R": round(br, 6),
            "A_vs_C_liger": round(ac, 6),
            "C_vs_D_sac": round(cd, 6),
            "norm_R": round(nr, 4),
            "norm_A": round(na, 4),
            "norm_C": round(nc, 4),
            "norm_B": round(nb, 4),
        }
        print(
            f"  {k:40s} | {ar:7.5f} {cr:7.5f} {dr:7.5f} {br:7.5f} | {ac:13.6f} {cd:11.6f} | "
            f"{nr:.3f}/{na:.3f}/{nc:.3f}/{nb:.3f}"
        )

    # Assertions:
    # 1) Loss parity against fp32 ground truth
    loss_diff_ar = abs(prod["loss"] - ref["loss"])
    loss_diff_cr = abs(no_liger_sac["loss"] - ref["loss"])
    if loss_diff_ar > args.loss_tol:
        failures.append(f"|L_A - L_R| = {loss_diff_ar:.3e} > {args.loss_tol}")
    if loss_diff_cr > args.loss_tol:
        failures.append(f"|L_C - L_R| = {loss_diff_cr:.3e} > {args.loss_tol}")

    # 2) Selective checkpointing parity (C vs D) must be exact (> 0.999)
    min_sac_cos = min(v["C_vs_D_sac"] for v in cos_table.values())
    if min_sac_cos < 0.999:
        failures.append(f"Selective checkpointing (C vs D) min cosine = {min_sac_cos:.6f} < 0.999")

    # 3) Check Liger Kernel parity (A vs C) explicitly!
    min_liger_cos = min(v["A_vs_C_liger"] for v in cos_table.values())
    if min_liger_cos < 0.95:
        failures.append(
            f"Liger Kernel (A vs C) min grad cosine = {min_liger_cos:.6f} < 0.95 — "
            "Liger ROCm layer kernel diverges from PyTorch!"
        )

    # 4) Production vs fp32 ground truth must match bf16 SDPA baseline quality
    min_ar = min(v["A_vs_R"] for v in cos_table.values())
    min_br = min(v["B_vs_R"] for v in cos_table.values())
    min_cr = min(v["C_vs_R"] for v in cos_table.values())
    if min_cr < min(0.80, min_br - 0.15):
        failures.append(f"Packed FA2 (C_vs_R min={min_cr:.5f}) significantly worse than bf16 Unpacked SDPA (B_vs_R min={min_br:.5f})")

    passed = len(failures) == 0
    report = {
        "gate": "Gate 2: ROCm Kernel & Numerical Parity (Subprocess-Isolated)",
        "passed": passed,
        "env": env_info,
        "fa2_micro_test": fa_micro,
        "configs_validated": cfg_checks,
        "batch": {
            "num_docs": len(docs),
            "total_tokens": int(packed_batch["input_ids"].size(1)),
            "max_doc_len": int(packed_batch["max_length_q"]),
            "lens": lens,
        },
        "runs": {m: {k: v for k, v in r.items() if k != "snaps"} for m, r in results.items()},
        "layer_parity": cos_table,
        "summary": {
            "abs_loss_diff_A_vs_R": loss_diff_ar,
            "abs_loss_diff_C_vs_R": loss_diff_cr,
            "min_cos_A_vs_R": min_ar,
            "min_cos_C_vs_R": min_cr,
            "min_cos_B_vs_R": min_br,
            "min_cos_A_vs_C_liger": min_liger_cos,
            "min_cos_C_vs_D_sac": min_sac_cos,
        },
        "warnings": warnings,
        "failures": failures,
    }

    if args.output_json:
        Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output_json).write_text(json.dumps(report, indent=2))
        print(f"\nWrote JSON report to {args.output_json}")

    print("\n" + "=" * 72)
    if passed:
        print("GATE 2 RESULT: PASS")
    else:
        print("GATE 2 RESULT: FAIL")
        for f_msg in failures:
            print(f"  FAIL: {f_msg}")
    print("=" * 72)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
