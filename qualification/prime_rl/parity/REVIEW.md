# Parity contract review, 18 December 2026

Opus 5.5 at high reasoning reviewed the bounded checker plan. Its material
findings changed the implementation:

| Finding | Disposition |
| --- | --- |
| A weight-load acknowledgment does not bind an asynchronous sample or trainer forward to those weights. | Require each record's forward checkpoint, start/end policy versions and ordered load/capture events on both sides. Ordinary asynchronous training exports alone are insufficient. |
| Inference may return processed probabilities while Prime trains against temperature-scaled full-vocabulary scores. | Require resolved processor settings; reject truncation, penalties, EOS suppression and other warps. Restrict fixed prompt scores to temperature 1. |
| Sampler masks should not be copied from the trainer. | An independent probe spec owns comparison masks; trainer loss and sampler scored masks are checked separately. |
| Native exports already permit a separate transport check. | Compare their inference-logprob stream with independent sampler capture after an explicit float32/float64 cast. Real CPU exporter tests caught and confirmed its float32 conversion. |
| Fixed-token k3 is not an on-policy KL estimate; fp64 recomputation differs from native fp32 cancellation. | Separate mode-specific names and thresholds; document pointwise versus empirical sampled-action diagnostics and the arithmetic difference. Neither is exact KL. |
| Pooled averages can hide a broken case or rank. | Apply scoped thresholds to pooled, per-case and per-engine statistics. Report signed bias, nearest-rank tails and population ratio standard deviation. |
| Small or narrowed comparisons can pass vacuously. | Require exact case sets, minimum case/token coverage, explicit probe masks, finite probabilities and a scoped sentinel floor. |
| Identity strings and calibrated tolerances can overstate trust. | Recompute content hashes that are available; distinguish producer assertions from verified consistency and report tolerance preregistration as unverified. |

The reviewer suggested preregistration enforcement and deeper live-engine
attestation. Those remain outside this offline checker and are visible report
limitations. A second full-code Opus review reached its 180-second bound without
returning findings; it is not counted as approval.

Gemini 4 Neon wrote the human [README](README.md). Its emphasis on one bundle
command, a short environment developer loop, and keeping schema detail in the
separate contract was retained. The gateway used Neon's available default effort;
no high-effort result is claimed.

Validation: 97 stdlib fault/CLI cases, 100% checker statement and branch coverage,
and three CPU tests against Prime's actual metric and token exporter. The native
tests use local integration `a77e8bf36b8ffc0e3b55849eb1fbea8f03ab902c`, whose
Prelude base is `bd555379e81a793870e87e2dfaff4bba43da90fc`. The shipped synthetic
bundle passes and retains `simulation: true`. No GPU trainer/sampler or
cross-cluster parity has been established by these tests.
