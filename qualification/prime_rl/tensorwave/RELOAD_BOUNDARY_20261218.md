# TensorWave Reload Boundary Diagnostic Failure (2026-12-18)

The bounded 7-update ordinary RL diagnostic trial on TensorWave **failed** and remains unqualified. During the first same-run broadcast and physical weight reload, three completed requests crossed generation 0 to 1, tripping the unchanged reload-boundary guard. All 32 step-1 samples consumed by the trainer traced cleanly to generation 0 with no cross-generation overlap; no final checkpoint or export was produced, and optimizer counters were not read. Cleanup is complete, the allocation is released, and verified compact records live in [ordinary-diagnostic-failure-20261218.json](ordinary-diagnostic-failure-20261218.json) (with bulk shards pinned onsite).

## Mechanism and Evidence Limits

Source inspection of frozen vLLM 0.26 explains the boundary mismatch. Despite PrimeRL comments describing it as draining, `keep` mode freezes in-flight requests in place and resumes them after weight loading, retaining KV cache when `clear_cache=false`. Using `wait` alone is also insufficient because waiting or preempted requests can remain unfinished.

Because the current observer snapshots worker state before engine admission and after request completion, a CPU counterexample shows that all-old, all-new, and mixed-weight token generation yield identical crossed-generation observations. Token-level weights for the three failed requests are therefore unknown; this run does not establish mixed-weight decoding, historical causality, or a backend library bug.

## Next Step

This note authorizes no site work, and LUMI remains paused. Next work follows three separate steps:

1. **Finish local review:** The opt-in native `request_drain` candidate is implemented locally with CPU checks passing; complete independent integration review and local checks next. Actual vLLM, GPU, and cache behavior remains unqualified.
2. **Validate the barrier on GPU:** Once local review finishes, an explicitly authorized, bounded fresh-engine GPU diagnostic can itself validate `request_drain`—closing new admission, finishing admitted requests while the engine keeps scheduling, loading weights, confirming cache invalidation, and resuming. Leave the async default, failed guard, and existing evidence intact. Do not gate this sampler validation on prior GPU barrier qualification, parity or backward-pass feasibility, or local tensor transfers when onsite verification is already complete.
3. **Keep numerical parity separate:** Ordinary trainer/sampler numerical parity remains failed under original limits, with no silent limit changes (see [MATCHED_ATTENTION_RESULT_20261218.md](MATCHED_ATTENTION_RESULT_20261218.md)). Separately authorized, quarantined diagnostics can still proceed despite failed parity, but a passing request-consistency diagnostic does not qualify numerical parity, ordinary RL, optimizer completion, or release.
