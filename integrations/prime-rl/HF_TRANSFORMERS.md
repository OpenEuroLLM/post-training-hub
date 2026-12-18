# HF Transformers Parity Diagnostic

This diagnostic isolates Prelude 9B trainer/sampler logprob drift. Norm-only HF arithmetic did not close the parity gap, and stock vLLM `model_impl="transformers"` still fuses HF norms, GLU, and QKV ops. Setting `preserve_hf_qwen3_ops = true` bypasses those fusions—retaining Hugging Face norms, GLU, RoPE, and QKV control while using vLLM for parallel linear layers and PagedAttention.

**Status:** Diagnostic only, not a production backend. Tiny synthetic 2-layer TP1 and TP4 probes passed on LUMI; the full Prelude 9B TP4 capture completed but **failed the original numerical limits** on fixed and reloaded tokens. The TP4 sampled rollout phase passed; the later TP1 control also failed qualification. See the [full-model result](../../qualification/prime_rl/lumi/HF_TRANSFORMERS_20261218.md).

## Configuration

Supports dense Qwen3 BF16 in eager mode (DP1, PP1, TP dividing query/KV heads; no quantization, LoRA, or speculation). Use in a standalone inference TOML:

```toml
preserve_hf_qwen3_ops = true
enable_hf_qwen3_rms_norm = false

[model]
enforce_eager = true
dtype = "bfloat16"

[vllm_extra]
model_impl = "transformers"
```

Start every process with `USE_HUB_KERNELS=NO` before Python imports. Because this binds earlier than prior native trainer defaults, treat it as a changed experiment setting rather than proof of unchanged baseline math.

## Running the Probe

Inside an allocated GPU runtime:

```bash
USE_HUB_KERNELS=NO uv run python scripts/parity_diagnostics/hf_transformers_probe.py \
  --output-dir <fresh-dir> --tensor-parallel-size 4
```

See [`HF_TRANSFORMERS_PIN.json`](HF_TRANSFORMERS_PIN.json) for patch stack order, commit pins, runtime caveats, and recorded evidence/limits.
