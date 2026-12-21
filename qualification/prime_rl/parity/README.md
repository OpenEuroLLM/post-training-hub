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

There are no universal tolerances. Calibrate a reviewed, scoped threshold JSON using the same frozen probes, retain the baseline, and label unverified preregistrations clearly.

Nonzero BF16 differences can occur across implementations; bitwise equality is not the deployment goal. The current four-case smoke limits (mean absolute log-probability difference `0.02`, p99 `0.1`, maximum `0.2`, and pointwise/sampled-action K3 `0.002`) are engineering tripwires, not empirically established RL quality boundaries. With only 32 tokens in a case, nearest-rank p99 is its maximum, not a reliable estimate of a population tail. The [matched comparison](../../../docs/reviews/bf16-threshold-assessment-20261221.json) preserves the original passing and failing verdicts.

For calibration, a useful initial target is mean same-weight rollout K3 at or below `0.001`, informed by the low-mismatch cohort in [Liu and Li's study](https://richardli.xyz/post/rl-collapse-training-inference/). This is a proposed monitoring target, not an adopted acceptance rule. [Trust Region Masking](https://arxiv.org/html/2512.23075v5) also reports stability with an average-KL sequence-rejection threshold of `0.001`; its sequence-rejection algorithm differs from this smoke checker and PrimeRL's current loss. Neither source establishes a universal safe cutoff.

Before treating a runtime as ready for serious training, test representative lengths, batching and layouts, including weight reloads. Compare the actual native loss, gradients and optimizer updates against the passing baseline on matched inputs, followed by a bounded learning comparison with a predefined meaningful margin. Preserve sampling-time probabilities and distinguish numerical mismatch from intentional policy lag. Neither a smoke pass nor absence of masked tokens proves equivalent updates; any revised acceptance policy is separate from the original result.

A calibrated scope is invalidated by any change to container, driver/framework, kernel, dtype, quantization, KV cache, TP/layout/hardware, or scoring/sampling settings.

The native CPU [loss sensitivity tool](../../../docs/reviews/native-loss-coefficients-20261221.json) now measures how retained trainer/sampler scores change the actual loss and its derivative with respect to trainer log probabilities, using real advantages, masks and weights. On the first separated-role training batch (32 sequences, 8,066 selected tokens), the coefficient difference was 1.22% in relative L1 norm against an equal-score counterfactual. No coefficient changed strictly between positive and negative; 102 zero-advantage tokens acquired a nonzero coefficient through the mismatch penalty. This measures loss sensitivity only; model gradients, optimizer updates and learning effects remain to be tested.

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
