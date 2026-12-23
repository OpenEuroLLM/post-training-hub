# Prime RL Parity Qualification

Reusable RL environment verification for each site, trainer, inference engine, container, hardware, and distributed-layout combination. Use this to qualify an environment—not as an experiment-specific workflow.

> **Current status:** BF16 is the deployment target; FP32 passes are diagnostic references. LUMI's corrected shared-attention path passes the [scoped final-checkpoint diagnostic](../lumi/bf16-final-checkpoint-parity-20261221.json). The native-sampler comparison still fails some original case limits; broader deployment qualification remains incomplete. See [current progress](../../../docs/PROGRESS.md) for pipeline results. The [native capture adapter](NATIVE_CAPTURE.md) writes its own journals; the [smoke runner](NATIVE_SMOKE.md) and offline checker evaluate them without changing the acceptance limits.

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

**Prelude parity target.** Aim for approximately **1 × 10⁻⁴ mean sampled-action K3** between trainer and inference scores at identical weights. Nonzero BF16 differences are expected—bitwise equality is not the goal—and a small average can still hide localized spikes, so inspect the error distribution (tails and outliers) alongside the mean. This is a practical target, not a universal RL stability boundary, a per-token log-probability tolerance, or runtime certification. During asynchronous training, preserve sampling-time probabilities and report policy lag separately so intentional lag is not mistaken for same-weight numerical mismatch.

**Smoke limits and historical record.** The offline checker retains its original looser engineering tripwires: mean absolute log-probability difference `0.02`, p99 `0.1`, max `0.2`, and pointwise/sampled-action K3 `0.002`. Neither those checker limits nor past pass/fail verdicts—including the [matched comparison](../../../docs/reviews/bf16-threshold-assessment-20261221.json)—are changed or retrospectively relabeled here. Passing these smoke tripwires does not establish the `1 × 10⁻⁴` target.

**Literature context.** The earlier proposed `0.001` monitoring figure is stale. Both [Liu and Li's study](https://richardli.xyz/post/rl-collapse-training-inference/) (cohort mismatch observations) and [Trust Region Masking](https://arxiv.org/html/2512.23075v5) (an average-KL sequence-rejection method) cite `0.001` under different methods and training algorithms; neither establishes a universal stability cutoff or Prelude's adopted target.

**Qualification scope and reuse.** Ordinary environment qualification checks the intended BF16 deployment precision and layout on representative short and long inputs (including actual long RL sequences), verifies weight loading and reloads, and runs a few updates with finite loss and gradients. Subsequent ordinary runs can reuse matching qualification evidence after preflight confirms the resolved setup matches that scope, configuration and assets are valid, and services start cleanly. Changes to the container, framework, model architecture, precision, parallelism, relevant hardware/runtime, or scoring/sampling settings trigger only the affected checks—there is no need to repeat every deep investigation on every run.

**Optional deeper investigations.** The CPU [loss-sensitivity analysis](../../../docs/reviews/native-loss-coefficients-20261221.json), parameter-gradient and optimizer equivalence checks, bounded learning comparisons, and performance tuning are optional deeper investigations when needed, not mandatory ordinary preflight gates.

## Tests

The explicit native `rank_replicated_cases_v1` collector is documented in
[replicated multi-node collection](REPLICATED_CAPTURE.md). It preserves four
unique requests across eight trainer ranks and checks each four-rank numerical
view independently. This additional collector does not establish runtime or
release qualification.

The checker uses only the Python standard library and runs without GPUs:

```bash
uv run python -m pytest qualification/prime_rl/parity/test_check.py
```

Integration tests against the real CPU Prime exporter and metrics require an existing qualified Prime environment.

## Related Docs

- [CAPTURE_CONTRACT.md](./CAPTURE_CONTRACT.md) — full bundle schema and contract rules
- [Prime RL Qualification](../README.md) — qualification status and setup
- [Cluster Setup](../../../docs/CLUSTER_SETUP.md) — cluster configuration
