# Matched-Attention Diagnostic Core

An optional, additive diagnostic patch is available at [matched-attention-core.patch](matched-attention-core.patch) (candidate `e4f562a`, based on `df06bf8`). Apply it only after assembling the [prepared runtime](PREPARED_RUNTIME.md), not directly to upstream or individual component patches. It stays off by default and does not auto-deploy or change the published `PREPARED_RUNTIME` pin.

## Ready

The helper checks captured layer-zero sampler operands against a fresh trainer reference, computing and retaining native and alternative outputs separately from the consumed output. Shadow runs consume native output; interventions consume the alternative only after byte-exact agreement. Failures after native capture attempt restoration, leaving failed restorations failed.

With synthetic CPU callbacks, 141 focused tests pass (66 core, 75 observer). Hashes live in [pin and CPU evidence](MATCHED_ATTENTION_CORE_PIN.json).

## Pending

This helper has not been deployed or run on GPUs. A native driver still needs runtime bindings, callback dispatch, teardown, and run/rollback controls before GPU qualification. Because the [current diagnostic](../../qualification/prime_rl/tensorwave/ATTENTION_DIAGNOSTIC_20261218.md) still fails full-model parity, CPU validation does not qualify ordinary RL.
