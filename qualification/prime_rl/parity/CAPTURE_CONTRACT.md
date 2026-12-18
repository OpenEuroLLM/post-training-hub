# Native capture contract

This is an offline evidence format and checker. Native producer instrumentation
must capture the observations below. The current helper wraps Prime token-export
arrays; it does not collect sampler traces, interrogate running engines or publish
weights. The [synthetic bundle](examples/bundle.json) is an executable schema
example, permanently marked `simulation: true`.

## Capture at the producer boundary

1. Freeze identified checkpoint weights, tokenizer files and effective chat
   template. Use content manifests, not model aliases or training-step names.
2. Capture each engine's successful load/update acknowledgment and its receipt
   hash. Record the requested and loaded checkpoint, policy version, per-engine
   sequence number and sampler prefix-cache version.
3. Stamp every scoring/generation record with its actual forward checkpoint,
   policy versions at start and end, acknowledgment sequence, and start/end
   sequence numbers from the same engine's ordered event stream. A trainer's
   current weights can differ deliberately from asynchronous rollout weights;
   ordinary live training exports are therefore **not automatically parity data**.
   Use a controlled scoring pass with the same frozen checkpoint on both sides.
4. Retain independent sampler records. Copying tokens and logprobs from a trainer
   export into both captures does not establish independent evidence.
5. Capture resolved sampling/logprob parameters at the engine request boundary.
   Model generation defaults, penalties, EOS suppression, guidance and other
   processors must not be hidden behind the authored configuration.

`sequence_start` must follow the acknowledged load, and both row versions must
match its policy. Each runtime lists the engines being qualified; every engine
needs an acknowledgment and captured records. For distributed execution,
instrument the actual ranks/engine instances being claimed.

## Files in a bundle

`bundle.json` names relative files within its directory. Its `pairs` mapping
contains named trainer/sampler/probe/tolerance file sets. `reload.before` and
`reload.after` name two fixed-score pairs. At least one actual-rollout pair must
exercise the reloaded checkpoint in the same runtime combination. `profile` is
`smoke` or `verification`; it labels the chosen cases, not a universal capability.

Each capture has schema 1, kind `prime_rl_parity_capture`, its role, mode,
`simulation`, explicit current-token logprob alignment, identity, runtime,
acknowledgments and records. Unknown fields are rejected.

| Field | Required meaning |
| --- | --- |
| `identity` | SHA-256 content IDs for checkpoint, tokenizer, effective template and input rows, plus integer policy version. |
| `runtime` | Site, container content ID, environment-manifest ID, producer revision, capture-code ID, engine IDs and effective configuration. |
| `effective_config` | Dtype, quantization, KV-cache dtype, attention backend, TP size, prefix caching, chunked prefill, CUDA graphs, compilation, logprob kernel, hardware and distributed layout. Extra resolved native fields may be retained. Use `null` only where a setting does not apply. |
| `token_ids`, `position_ids` | Exact arrays used for this record, including packed position resets. Padding/attention behavior belongs in the retained effective runtime manifest; this format does not inspect dense attention masks. |
| `logprobs` | Aligned current-token log probabilities, never top-k candidate probabilities substituted for the requested token. |
| trainer `loss_mask` | Native trainable positions; a null logprob in this mask is invalid even if a probe omits it. |
| sampler `scored_mask` | Positions for which the independent sampler has valid scores. The sampler does not author the trainer's loss mask. |
| trainer `sampling_logprobs` | Sampling probabilities actually received by the trainer, checked against the independent sampler after the declared float32/float64 transport cast. |
| sampler `logprob_path` | `prompt` for fixed scoring; `sample` for sampling-time rollout scores. |

`input_digest(records)` computes the shared input content ID. It includes case
IDs, tokens, positions and score/generation semantics, independently of engine
IDs and probabilities. Use IDs that distinguish samples within GRPO groups.

Prime's native `TokenExporter` already exports the relevant token, position,
loss-mask and probability arrays. `trainer_record_from_prime_export` preserves
them and requires the remaining producer context explicitly. Its float export
currently casts to float32, even when the original tensor is float64. Declare
that cast; do not loosen numerical tolerances to conceal transport differences.
The helper intentionally ignores the generic GRPO `is_masked` field.

## Scores and probe selection

Both sides must supply full-vocabulary probabilities with positive per-token
temperatures and the same resolved processors. The supported processor contract
is `UNWARPED` in [check.py](check.py): no top-k/top-p/min-p truncation, penalties,
EOS suppression, token bias, token restrictions, bad-word filtering or guidance.
Unsupported warping fails explicitly; the checker does not guess normalization.
Fixed prompt-logprob probes require temperature 1. Actual rollout generation
temperature must match its captured score temperature. Greedy sampling is outside
this contract.

The separate probe file is the authority for expected case IDs, loss masks and
comparison masks. Case sets must match exactly. Comparison positions must be
trainable, sampler-scored and after their context's first token. Packed context
starts remain unscored. Nulls are permitted only at positions outside the
capture's own valid mask; NaN, infinity and positive log probabilities are invalid.

## Tolerances, metrics and reload

The tolerance file binds the exact capture identities, runtime pair and probe
spec. It requires a rationale, minimum case/token coverage, an explicit logprob
floor for sentinel detection, and numeric limits on mean/p99/max absolute delta
and mode-specific mean k3. **The example limits are synthetic test values.**
Calibration/preregistration timing is not verified and is reported as such.

Metrics retain every compared token and report pooled, per-case and per-engine
results. Percentiles use nearest rank; standard deviation is the population
statistic. No component weighting is applied. The fp64 recomputation
`expm1(trainer_logp - sampler_logp) - (trainer_logp - sampler_logp)` follows the
algebra of Prime's mismatch metric but avoids its fp32 cancellation. It is a
pointwise diagnostic on fixed tokens and an empirical sampled-action diagnostic
on rollouts, never exact KL.

Reload holds tokens, tokenizer, template, masks and runtimes fixed, requires a
new checkpoint/version and fresh receipts, then requires observable changed
sampler scores. A probe with unchanged scores cannot demonstrate this update;
choose a discriminating probe. The post-reload rollout must use the new policy.

The checker verifies input hashes, equality, shapes and acknowledgment ordering.
Live loaded weights, effective runtime facts and engine-resolved parameters
remain producer assertions backed by retained receipts and capture-code review.
Material environment changes require a new capture campaign and scoped review.

## CPU integration checks

The ordinary CI route runs the stdlib fault suite. To additionally exercise
Prime's real CPU metric and token exporter, use the existing
[qualified Prime environment](../README.md):

```bash
PRIME_CHECKOUT=/path/to/patched/prime-rl PYTHONPATH=. \
  /path/to/prime-cpu/bin/python -m pytest \
  qualification/prime_rl/parity/test_native_metrics.py -q
```

These tests establish the capture contract and native-array compatibility;
they do not establish real trainer/sampler or cross-cluster parity.
