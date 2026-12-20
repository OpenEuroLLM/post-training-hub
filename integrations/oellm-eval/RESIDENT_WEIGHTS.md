# Check which weights the evaluator used

The native evaluator can optionally compare its actual scoring model with the
selected HF export. It keeps normal `lm-eval` task loading, batching and scoring,
and saves the weight observations and request/response evidence with the attempt.
Use `--runtime-verification hf-resident-v1` on native retention evaluation, or the
same `runtime_verification` setting in a native routes request.

This update belongs to `oellm-eval`. To add it to the pinned checkout from
[the integration setup](README.md), apply both optional patches in order:

```sh
git apply --check /path/to/hub/integrations/oellm-eval/retention-timeout.patch
git apply /path/to/hub/integrations/oellm-eval/retention-timeout.patch
git apply --check /path/to/hub/integrations/oellm-eval/resident-weights.patch
git apply /path/to/hub/integrations/oellm-eval/resident-weights.patch
```

If the timeout patch is already applied, start with `resident-weights.patch`.
Once installed, `./hub prime-rl postrun` can optionally forward
`"--runtime-verification", "hf-resident-v1"` alongside the five required pairs
in `retention.args.json` (see [Running Native Prime-RL](../../docs/PRIME_RL_POSTRUN.md)).
Native `oellm-eval` owns checkpoint-weight observation, scoring, and detailed
proof; Hub joins the executed policy to the request, attempt, and jobs, retains
`runtime_evidence`, `evaluation_files`, commands, sample choices, logs
(including empty logs), and raw outputs, and rejects missing, altered, or
unsupported proof while preserving the failed attempt.

Then read `docs/posttrain-resident-weights.md` in the native checkout for the
command, supported models and interpretation. Exact source pins and patch
reproduction are in [RESIDENT_WEIGHTS_PIN.json](RESIDENT_WEIGHTS_PIN.json).

The check currently supports local dense causal HF safetensors models on one
device/process. Comparing all checkpoint-backed tensors adds I/O, and disabling
the native logits cache creates an explicitly different evaluation protocol.
Compare candidates using the same protocol. The check establishes weight
correspondence; numerical equivalence, tokenizer/config semantics and cluster
qualification need their own evidence.

On live TensorWave GPU hardware, the full 64-item public `./hub prime-rl postrun` workflow has passed with `hf-resident-v1` on the retained Prelude 9B RL export ([ledger](../../docs/reviews/connected-sft-rl-resident-postrun-20261220.json)), confirming all 399 checkpoint-backed tensors match the export after the declared FP32-to-BF16 cast before and after scoring (`runtime_model_verified: true` for resident weights only; overall qualification remains unassessed). Earlier [native local tests](../../docs/reviews/eval-resident-20261220.json) use tiny CPU models. The [public-CLI Hub tests](../../docs/reviews/hub-evaluator-runtime-20261220.json) combine real tiny BF16 Qwen3 inference with simulated training, audit, and sampler stages, including failure and recovery; those synthetic runs stay `simulation: true` and `runtime_model_verified: false`. The [full Hub CPU suite](../../docs/qualifications/aad4881.json) passes on the latest candidate, plain runs remain unverified by default, and LUMI remains paused.
