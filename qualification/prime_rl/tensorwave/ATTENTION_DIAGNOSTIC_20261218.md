# TensorWave full-model parity diagnostic

*2026-12-18*

The Prelude 9B TP1 parity diagnostic ran end-to-end on TensorWave MI325X hardware (four trainer GPUs on Hugging Face FlashAttention-2 and one preserved-HF sampler GPU on Triton attention), and all 32 native attention replays reproduced byte-for-byte. **All three full-model parity phases remain failed**. Pooled log-probability metrics stay within limits, but registered per-case checks fail across fixed weights, reloaded weights, and live rollouts.

| Phase | Status | Failing case | Metric | Observed | Limit |
| --- | --- | --- | --- | --- | --- |
| Fixed (114 tokens) | Failed | Finnish | Mean abs delta | 0.026 | ≤ 0.02 |
| Fixed (114 tokens) | Failed | Math | p99 abs delta* | 0.110 | ≤ 0.10 |
| Reloaded (114 tokens) | Failed | Finnish | Mean abs delta | 0.024 | ≤ 0.02 |
| Reloaded (114 tokens) | Failed | Math | p99 abs delta* | 0.126 | ≤ 0.10 |
| Rollout (128 tokens) | Failed | Finnish | p99 abs delta* | 0.125 | ≤ 0.10 |

*\*At these per-case sample sizes, nearest-rank p99 equals the single largest token error in the case rather than an estimated population tail. Engine-pair failure flags duplicate these same case outcomes.*

Direct CPU comparison of the captured trainer-native and sampler-native BF16 tensors now pinpoints the first observed cross-engine divergence. Across all four fixed cases, layer 0 attention inputs—projection inputs, Q/K/V, and consumed KV cache—match byte-for-byte, yet the actual native layer 0 attention outputs differ. Maximum absolute differences reach `2.44e-4` for code and math and `4.88e-4` for English and Finnish, and by layer 1 the attention inputs already diverge. Unlike earlier same-runtime kernel replays, this directly measures captured cross-engine outputs. Even so, a local difference at layer 0 does not establish that attention alone causes the final log-probability drift, which engine is more accurate, or how much downstream operations contribute.

**Next step:** Run a single-variable controlled attention experiment with same-engine controls and boundary captures to separate local attention differences from downstream effects. Exact phase metrics, failures and pinned run details are published in [`attention-diagnostic-20261218.json`](attention-diagnostic-20261218.json).
