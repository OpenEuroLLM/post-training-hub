# Explicit FP32 trainer head

This optional native extension computes the fused language-model head's forward
logits and backward accumulation in FP32, then casts input gradients back to
their original dtype. Defaults and optimizer/reduction dtypes are unchanged.
It requires `matmul_precision = "highest"` and refuses an incompatible backend
precision policy rather than changing process-wide settings.

Apply [fp32-head.patch](fp32-head.patch) to native `0e97714`. The patch exactly
recreates native `c6fd7af`; [FP32_HEAD_PIN.json](FP32_HEAD_PIN.json) records the
full commits, tree, file and patch identities. In a combined native recipe:

```toml
[trainer]
matmul_precision = "highest"

[trainer.model]
enable_fp32_lm_head = true
```

The sampler's `inference.enable_fp32_lm_head` remains a separate native setting.
The [combined preparer](COMBINED_PREPARATION.md) patch applies after this extension;
actual CPU preparation preserves both explicit FP32 flags. That combined source
tree has configuration-only qualification and was not the GPU execution source.

The extension passed 85 CPU checks and a synthetic MI250X forward/gradient/update
test with BF16 and FP16 operands. Full Prelude 9B fixed/reload/rollout checks still
[fail their original numerical limits](../../qualification/prime_rl/lumi/PARITY_9B_20261218.md).
This patch is reproducible diagnostic code, not a qualified RL profile.
