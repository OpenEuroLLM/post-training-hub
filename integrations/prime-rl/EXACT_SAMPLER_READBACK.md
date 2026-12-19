# Check the sampler's loaded weights

The [pinned native patch](EXACT_SAMPLER_READBACK_PIN.json) extends the
[FP32 reference](FP32_REFERENCE.md). It compares every expected Qwen3 weight
with the loaded sampler, while the existing request-drain fence prevents
generation or another weight load. Failed comparisons keep admission closed.

Enable it in the native inference configuration:

```toml
[inference.env_vars]
PRIME_RL_EXACT_WEIGHT_READBACK_DIR = "/absolute/fresh/readbacks"
PRIME_RL_EXACT_RELOAD_ARTIFACT_KIND = "filesystem_broadcast"
```

Use TP1/DP1/PP1 with the preserved HF Qwen3 layout. Initial loading permits an
exact upcast of the released BF16 parent; subsequent loads require FP32 source
and resident bytes. Each report covers the complete parameter population and
native vocabulary padding, with two resident passes and immutable-source checks.
The journals link these reports by canonical content digest.

For the final checkpoint, pass the native artifact audit first. Start a fresh
diagnostic sampler with `hf_export` as the artifact kind, explicitly reload that
export with the final update number, then close it. Retain generation one's
`post_update_fp32` report. The initial load alone does not establish this final
reload, and the training sampler's closed lifetime must stay closed.

The [final-reload command](FINAL_SAMPLER_READBACK_PIN.json) now owns that fresh
engine and its bounded cleanup. The [postrun adapter](POSTRUN.md) requires this
stage for FP32 training before evaluation.

The [independent review](../../docs/reviews/exact-sampler-readback.md) accepted
the local contract. All 512 combined native CPU checks pass. Actual GPU readback,
model parity and ordinary RL completion remain pending; a weight comparison
does not establish numerical agreement or evaluation quality.
