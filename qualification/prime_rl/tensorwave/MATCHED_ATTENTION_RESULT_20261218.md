# Matched First-Layer Attention Result (Prelude9B / TensorWave)

**Date:** 2026-12-18

Following the [earlier diagnostic](ATTENTION_DIAGNOSTIC_20261218.md), we changed **only** the first decoder layer's sampler attention to the matched implementation. Across all four fixed probe cases, the input to the next decoder layer became byte-exact with the trainer, and mean absolute per-token log-probability divergence (`|Δ logp|`) fell in every case.

This did **not** make the whole model agree, and lower average error did not improve every token. Under unchanged thresholds (mean ≤ 0.02, P99 ≤ 0.10), Finnish and math moved from fail to pass and English stayed passing—**but code regressed from pass to fail**. Code's mean error fell, yet its worst token error rose from `0.0740` to `0.1070`, exceeding the `0.10` P99 limit.

| Case (tokens) | Mean \|Δ logp\| | P99 (= max) \|Δ logp\| | Fixed-case check |
| :--- | :--- | :--- | :--- |
| English (30) | 0.0113 → 0.0103 | 0.0822 → 0.0661 | Pass → Pass |
| Finnish (24) | 0.0258 → 0.0181 | 0.0770 → 0.0714 | Fail → Pass |
| Math (38) | 0.0161 → 0.0139 | 0.1101 → 0.0991 | Fail → Pass |
| Code (22) | 0.0163 → 0.0149 | 0.0740 → **0.1070** | Pass → **Fail** |

**What this means.** Same-engine repeat, shadow/rollback, and original trainer/sampler context controls all passed, backed by a separate on-site CPU audit (36 reconstructed forwards, 20 core checks). That supports interpreting this controlled result for the captured pipeline, with three clear limits:

- **Sparse probes:** With 22–38 scored tokens per case, nearest-rank P99 is simply that case's largest observed token error, not a population tail estimate.
- **Forward-only scope:** Only fixed-token forward passes were tested—no backward pass, optimizer step, or RL rollouts.
- **Verdict unchanged:** This does not qualify ordinary RL or the runtime; the original fixed/reloaded/rollout parity verdict remains **FAILED**.

Exact metrics, hashes, and verification details are in the [machine-readable results](matched-rpc-result-20261218.json).
