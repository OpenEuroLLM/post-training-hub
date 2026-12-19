# Prime RL Parity Qualification

Reusable RL environment verification for each site, trainer, inference engine, container, hardware, and distributed-layout combination. Use this to qualify an environment—not as an experiment-specific workflow.

> **Current status:** The offline checker, [native capture adapter](NATIVE_CAPTURE.md), and [smoke runner](NATIVE_SMOKE.md) pass CPU tests and have retained GPU evidence from one bounded diagnostic: TensorWave FP32 fixed-score, reload, and rollout parity on full Prelude 9B (`UNQUALIFIED_DIAGNOSTIC`; see [fp32-parity-20261219.json](../tensorwave/fp32-parity-20261219.json) and [TensorWave status](../tensorwave/README.md)). Existing BF16 failures remain, LUMI is paused, and this does not qualify BF16, 64K RL, release, or other runtime revisions. The ordinary prepared route (`prepare_rl` -> `prime-rl run` -> postrun) is CPU-qualified, with its connected GPU trial still pending. The adapter writes its own journals; researchers should not manufacture capture evidence.

## What a Bundle Verifies

A single capture bundle must contain three phases, with per-record version/load acknowledgment on both checkpoint phases:

1. **Fixed-score baseline (checkpoint A):** Trainer and inference score the same frozen token sequences.
2. **Publish/reload (checkpoint B):** Re-score the same fixed tokens after weight publish/load; reload must show changed scores.
3. **Policy rollouts (checkpoint B):** Tiny actual policy rollouts scored by the trainer.

The runtime producer API owns capture. Prime's native token exporter emits token/logprob arrays and mismatch metrics, and `trainer_record_from_prime_export` preserves those arrays. An independent sampler trace is mandatory—a teacher prefill request is not rollout proof.

## Quick Start

From the hub root, run the checker on a capture bundle (writes a new report and refuses to overwrite existing files):

```bash
uv run python -m qualification.prime_rl.parity.check /path/to/capture-bundle/bundle.json \
  --output /path/to/new-report.json
```

To exercise the CLI with the synthetic fixture (`simulation: true`):

```bash
uv run python -m qualification.prime_rl.parity.check qualification/prime_rl/parity/examples/bundle.json \
  --output /tmp/parity-report.json
```

**Exit codes:** `0` passed, `1` numeric failure, `2` invalid metadata or contract.

Open the report to inspect per-case and per-engine tails, signed/absolute logprob differences, ratio stats, and empirical mismatch diagnostics. Fixed-score checks are pointwise, not KL.

## Developer Loop

1. Change container, TP/layout, dtype, or runtime settings.
2. Run a **fast smoke** check: short fixed scores, tiny rollouts, and publish/reload.
3. Inspect **identity, shape, and version** failures before numeric drift.
4. Fix the actual cause—never just relax tolerances.
5. Run **broad verification** before promoting the environment: long context near the intended limit, tool turns, packing/position resets, and representative batching.

Probe scope is explicit: no single case proves all regimes.

## Thresholds and Scope

There are no universal tolerances. Calibrate a reviewed, scoped threshold JSON using the same frozen probes, retain the baseline, and label unverified preregistrations clearly.

A calibrated scope is invalidated by any change to container, driver/framework, kernel, dtype, quantization, KV cache, TP/layout/hardware, or scoring/sampling settings.

## Tests

The checker uses only the Python standard library and runs without GPUs:

```bash
uv run python -m pytest qualification/prime_rl/parity/test_check.py
```

Integration tests against the real CPU Prime exporter and metrics require an existing qualified Prime environment.

## Related Docs

- [CAPTURE_CONTRACT.md](./CAPTURE_CONTRACT.md) — full bundle schema and contract rules
- [Prime RL Qualification](../README.md) — qualification status and setup
- [Cluster Setup](../../../docs/CLUSTER_SETUP.md) — cluster configuration
