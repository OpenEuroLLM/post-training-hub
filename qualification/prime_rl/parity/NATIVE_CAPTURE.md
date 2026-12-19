# Prime-RL Native Capture

This guide covers the opt-in capture adapter for Prime-RL environment parity. For full schema and wire-level specifications, see [CAPTURE_CONTRACT.md](CAPTURE_CONTRACT.md).

## Status & Scope

The capture adapter has a [native smoke runner](NATIVE_SMOKE.md) that prepares
the plan and drives trainer/sampler processes inside an existing allocation:

- **Verified on CPU:** Fake-engine, native HTTP-hook/exporter, configuration/transport, and process-ownership tests pass on the pinned CPU patch baselines.
- **Retained GPU diagnostic:** End-to-end GPU capture via the smoke runner passed a bounded TensorWave FP32 fixed-score, reload, and rollout parity check on full Prelude 9B (`UNQUALIFIED_DIAGNOSTIC` on a later TensorWave native revision; see [fp32-parity-20261219.json](../tensorwave/fp32-parity-20261219.json) and [TensorWave status](../tensorwave/README.md)).
- **Still unqualified / pending:** Existing BF16 failures remain, LUMI is paused, and this diagnostic does not qualify BF16, 64K RL, release, or other runtime revisions. The ordinary prepared route (`prepare_rl` -> `prime-rl run` -> postrun) is CPU-qualified, with its connected GPU trial still pending.

## Applying & Enabling

Apply the additive patch `qualification/prime_rl/parity/native-capture.patch` to exact native base `a77e8bf36b8ffc0e3b55849eb1fbea8f03ab902c` (`LumiOpen/prime-rl` prelude `bd555379` + prior local integrations).

Capture is **off by default**. Enable it with three environment variables:

```bash
export PRIME_RL_PARITY_PLAN=/absolute/plan.json
export PRIME_RL_PARITY_OUTPUT=/new/journal-dir
export PRIME_RL_PARITY_PHASE=fixed
```

The plan pins read-only checkpoint A/B snapshots (with file SHA256 manifests), tokenizer/template versions, probe token IDs/masks, runtime profiles, and pre-reviewed tolerances (never inferred from observations).

## Capture Flow

Journals are written automatically at actual load, export, and forward boundaries, capturing worker rank load completion, nonce/state before and after decode, cache resets, and the same-process phase chain.

- **Inference server (single process across phases):** Call `/update_weights` with `weight_dir` and `parity_phase` in `fixed`, `reloaded`, `rollout` order. Send `/inference/v1/generate` with header `x-prime-parity-case`, non-streaming plain token IDs, `temperature=1`, `top_p=1`, `top_k=0`, no warpers/processors, `prompt_logprobs=1` (`fixed`) or `logprobs=1` (`rollout`).
- **Trainer (one step per phase):** Run with `max_steps=1`, `optim.lr=0`, `enable_token_export=true`, `cp=1`, no LoRA/resume, filesystem broadcast, and the same checkpoint at `model.name`. Each probe `case_id` travels in `TrainingSample.env_name` without altering model text. Packed multi-sequence microbatches are not yet supported.

## Collecting & Checking

`collect.py` does not run GPUs. Once journals exist, run from the hub root:

```bash
uv run python -m qualification.prime_rl.parity.collect /private/plan.json /private/journals --output /private/new-bundle
uv run python -m qualification.prime_rl.parity.check /private/new-bundle/bundle.json --output /private/new-report.json
```
