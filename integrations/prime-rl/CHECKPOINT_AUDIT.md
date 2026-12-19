# Check a Prime-RL checkpoint and export

The native CPU auditor checks saved optimizer state and verifies that an HF export
matches the training checkpoint. It runs locally after training has stopped;
it needs no GPU, scheduler or model download.

Use the [pinned native implementation](CHECKPOINT_AUDIT_PIN.json). The additive
[patch](checkpoint-audit.patch) applies to native `1d52466`, after the existing
request-consistency patch chain, and reconstructs `bdee993`. It adds audit tools
and tests without changing training or site configuration.

From that Prime-RL checkout, using Python with PyTorch and safetensors installed:

```bash
python scripts/parity_diagnostics/checkpoint_audit/audit_tensors.py \
  --checkpoint outputs/run/checkpoints/step_7/trainer \
  --export outputs/run/weights/step_7 \
  --config outputs/run/configs/rl.toml \
  --output audits/run-step-7
```

Choose a new output directory. Keep `report.json` and `tensor-records.jsonl` with
the run evidence. Failed checks return nonzero and preserve available records.
The native README also describes the faster counter-only command and CPU tests.

This version supports final, non-resumed AdamW checkpoints with a no-warmup
cosine schedule, an untied HF model trained in FP32, and its same-name BF16 export.
Every saved model tensor must have optimizer state; frozen tensors, persistent
buffers and other unsupported layouts fail explicitly. A passing artifact audit
does not establish training completion, trainer/sampler agreement or release
eligibility. The failed TensorWave attempt remains failed and was not audited
with this tool.

For an explicitly configured FP32 reference experiment, use the extended
[FP32 candidate](FP32_REFERENCE.md). Its auditor checks exact FP32 tensor bytes
and consistent export metadata; it preserves the BF16 checks described here.
