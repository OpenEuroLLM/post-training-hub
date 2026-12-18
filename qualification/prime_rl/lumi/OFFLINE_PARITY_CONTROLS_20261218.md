# What changed between the retained parity captures?

The unchanged trainer returned exactly equal log-probabilities at all 114 selected
positions across the first three captures, separately for checkpoint A and
reloaded checkpoint B. Native process exits, separate launch PIDs, log hashes
and all-rank forward/export journals support three executions. This is an
observation on these positions and launches, not a determinism guarantee.

The sampler scores differed across profiles:

| Captures compared | A mean absolute difference | B mean absolute difference | Largest difference across A/B |
|---|---:|---:|---:|
| FP32 head/TP4 and BF16 head/TP4 | 0.014109 | 0.015837 | 0.094831 |
| BF16 head/TP4 and BF16 head/TP1 | 0.024525 | 0.024029 | 0.157563 |

Values are selected-token log-probability differences in nats, not distribution
KL. There is only one sampler capture per profile and phase: these comparisons
cannot separate the configuration change from run-to-run variability or establish
which setting causes more error. Both head settings and both layouts still failed
the original trainer/sampler qualification.

This offline analysis checks checkpoint/input identities, exact tokens, positions,
selected masks and declared scoring conventions before joining each pair. Recorded
runtime differences are restricted to the named sampler settings and bound run
locators. It uses the earlier base-model SFT exports at steps 2 and 4; it does not
compare them with the later released-SFT continuation.

The [ledger](offline-parity-controls-20261218.json) retains source hashes, per-case
values, runtime differences, launch evidence and Opus review dispositions. Its
nearest-rank p99 equals the maximum for these short individual cases; these probes
do not estimate a population tail. No new GPU execution, changed tolerance or
passing qualification follows from this analysis. The result supports inspecting
the actual model computation next.
