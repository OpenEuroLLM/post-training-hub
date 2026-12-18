# Prime-RL Native Attention Diagnostic (Advanced Troubleshooting)

This optional diagnostic is for isolating attention-level parity failures, not for normal training workflows. Use it to investigate fixed-phase Prelude 9B TP1 divergences (where fixed, reloaded, and rollout parity checks currently fail) between the eager preserved-HF Qwen3 sampler (`TRITON_ATTN`) and the uncompiled HF trainer (`FA2`). Built on native candidate `b54dc46`, the diagnostic is reviewed with 116 CPU tests passing; GPU execution is still pending.

## When to Use It

Add `capture_hidden_vectors=true` and `capture_attention_layers=[0, 1]` to an existing parity request when you need to separate QKV input drift from attention-kernel differences. Attention capture covers only the fixed phase. It captures actual projection inputs, post-QK-norm/post-RoPE QKV, native attention outputs, and referenced paged KV cache with exact token, position, and journal receipts.

## How to Run

Run inside the original frozen runtime with the original plan and role journal:

```bash
uv run python -m prime_rl.utils.attention_replay observation.json --plan plan.json --journal fixed.sampler.sampler-0.jsonl --output fresh-replay.json
```

Add `--peer-observation` and `--peer-journal` to compare trainer and sampler projection QKV and the full consumed cached prefix while retaining both runtimes.

## Reading Results and Boundaries

Native attention output must replay byte-exactly before an alternative kernel runs. If an alternative fails, native evidence is preserved and the command exits non-zero; missing prefix provenance remains unjoined. Treat alternative-kernel runs strictly as same-runtime counterfactuals—they do not reproduce another engine's dispatch or layout, and they are not full-model qualification.

**Alongside this guide:** [source patch](attention-operand.patch), [pins and validation](ATTENTION_OPERAND_PIN.json), and [detailed review](ATTENTION_OPERAND_REVIEW.md).
