# FP32 numerical reference

This native candidate provides a slow reference for dense Qwen3 training and
sampling. It keeps the selected model, tokenizer, epsilon and scientific
thresholds unchanged. Use a separately named experiment and retain the existing
BF16 failures.

The [pinned patch](FP32_REFERENCE_PIN.json) extends the native
[diagnostic lifecycle baseline](DIAGNOSTIC_SUPERVISION_PIN.json). Its component overlays
live in `examples/diagnostics/fp32-reference/` in the reconstructed Prime-RL
checkout. Compose them with the experiment's existing native settings and bind
`${MODEL}` to the selected immutable checkpoint.

One trainer field, `model.compute_dtype`, selects compute and export precision.
The initial FP32 path uses HF eager attention, a preserved-HF vLLM `TRITON_ATTN`
sampler, and filesystem weight transfer. Native validation rejects unsupported
combinations. Eager attention has quadratic memory cost; this reference is
intended for bounded comparisons.

Use `USE_HUB_KERNELS=NO`, explicit FP32 sampler dtype, the required sampler
precision settings, and a fresh Triton cache for the experiment. The native guide
contains the settings. Export metadata alone does not force vLLM's `auto` dtype
policy to retain FP32.

CPU checks cover packed supervision, weight preservation, checkpoint inspection
and bounded process cleanup. GPU arithmetic, full-model trainer/sampler agreement,
post-update reload and successful RL execution remain unqualified. Before calling
this a numerical baseline, retain an in-worker IEEE arithmetic check and exact
post-update weight readback alongside the original parity results.

The additive [complete sampler readback](EXACT_SAMPLER_READBACK.md) now covers
initial parent loading and fenced FP32 updates. Its CPU review is complete;
actual GPU readback remains pending.

After a successful native terminal result, the [postrun adapter](POSTRUN.md)
hands the selected checkpoint to the native auditor and evaluator. Missing
shutdown evidence or a failed audit blocks that handoff. Artifact validation,
numerical parity and evaluation remain separate results.

The [review record](../../docs/reviews/fp32-reference.md) describes corrected
findings, the arithmetic screen's scope and the 408 passing combined CPU checks.
