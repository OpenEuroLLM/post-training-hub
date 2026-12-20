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
The new option is available through the native evaluator CLI. Hub
`prime-rl postrun` still uses its existing fixed evaluation-option set.

Then read `docs/posttrain-resident-weights.md` in the native checkout for the
command, supported models and interpretation. Exact source pins and patch
reproduction are in [RESIDENT_WEIGHTS_PIN.json](RESIDENT_WEIGHTS_PIN.json).

The check currently supports local dense causal HF safetensors models on one
device/process. Comparing all checkpoint-backed tensors adds I/O, and disabling
the native logits cache creates an explicitly different evaluation protocol.
Compare candidates using the same protocol. The check establishes weight
correspondence; numerical equivalence, tokenizer/config semantics and cluster
qualification need their own evidence.

[Local qualification](../../docs/reviews/eval-resident-20261220.json) uses tiny
random CPU models, including BF16 Qwen3. Those synthetic results remain simulated.
No live GPU validation of this update has run; earlier site results retain their
original evaluator versions. LUMI remains paused.
