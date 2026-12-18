# Ordinary RL Observation

This optional, default-off native Prime-RL experiment verifies whether an inference request used a physically reloaded same-run trainer broadcast and whether its exact tokens, masks, and sampler logprobs reached both the serialized training batch and native trainer token export.

> **Status:** CPU-tested only; live GPU/vLLM observation is unqualified. Existing full 9B numerical parity still fails—this observer does not change parity or launch runs.

## Usage

Use this for bounded smoke runs once numerical prerequisites pass. It makes no math, precision, loss, or cache policy changes; do not set `PRIME_RL_PARITY_*` variables for an ordinary update.

1. Export `PRIME_RL_OBSERVATION_DIR=/private/new-observations` and a fresh UUID in `PRIME_RL_OBSERVATION_ID` in every component's environment (same UUID across components, fresh directory and UUID per run), and set `trainer.enable_token_export=true`.
2. Optionally set `PRIME_RL_OBSERVATION_REQUIRED=1` to halt on audit errors instead of warning.
3. After all processes exit, verify the run:

```bash
uv run python -m prime_rl.utils.rl_observation /private/new-observations
```

Verification uses the launch UUID from `PRIME_RL_OBSERVATION_ID`; for offline collection, pass `--observation-id <uuid-from-launch>`. Mixed journals or a UUID that differs from the requested launch fail.

The verifier returns `0` when reload consumption is observed (`observed_sampler_to_trainer_token_flow`, `samples_from_observed_trainer_reload`), `2` when trainer-reload consumption cannot be established, and fails on missing, inconsistent, or ambiguous records.

## What It Checks

The observer records same-run trainer broadcast paths, content, and steps; checkpoint byte manifests (rechecking source hashes after load); worker generations before and after each request; and 17 sampled values per parameter. All sampler workers must match on TP config, checkpoint, and generation.

* **Consistency, not proof of everything:** Unique per-process receipt journals and hash chains verify consistency, not authentication. An unchanged parameter sample is inconclusive (not full tensor equality), and recorded cache salts do not qualify caching.
* **Retained prefix only:** Token export occurs after backward and before the optimizer, leaving `completed_run` and `optimizer_steps_verified` false. Track native exits, update counters, checkpoints, and evaluations separately.

## Scope and Limits

Full-shard hashing blocks the first worker RPC and adds I/O on every reload, limiting use to short single-run checks. Supported scope: filesystem transport with local safetensors, non-streaming whole single-turn untruncated text, and DP=1/PP=1 inference without LoRA, speculation, or KV transfer. All-false masks are recorded, though unsupported shipped samples cannot verify. Requests spanning a reload also fail verification if shipped; observation does not change scheduling to drain them.

## Source and Provenance

See [`ORDINARY_RL_OBSERVATION_PIN.json`](ORDINARY_RL_OBSERVATION_PIN.json) for CPU and review provenance and [`ORDINARY_RL_OBSERVATION.patch`](ORDINARY_RL_OBSERVATION.patch) for the reproducible source patch.
