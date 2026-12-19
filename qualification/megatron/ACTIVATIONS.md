# Locating the HF–Megatron forward difference

## Bounded TensorWave result (2026-12-19)

Same-candidate traced and untraced forward probes completed on one TensorWave
MI325X GPU using the released 9.09B Prelude checkpoint (BF16, 512-token
context, six frozen conversation cases, 97 scored targets; all 399 converted
tensors bit-exact). No model weights, precision, or attention settings were changed.

Remote CPU replay of the retained traces found:

- **Transparent tracing and repeatable native passes:** Traced and untraced
  runs matched bit-for-bit on logits, log probabilities, and losses across all six
  cases. Retained activations also matched bit-for-bit between native's
  `logits` and `loss` passes.
- **Exact through layer-0 input:** `embedding` and `layer.0.input` matched
  bit-for-bit between HF and native Megatron on all six cases.
- **First compared non-exact boundary:** `layer.0.q_proj` is the first compared
  tensor that differs across all six cases, with a maximum absolute delta of
  `0.0009765625` (mean absolute delta ~1.2–1.3×10⁻⁵).

This identifies the **first compared non-exact boundary** under exact
inequality only—not a causal operator, a meaningful-error threshold, or
evidence of an incorrect engine or unacceptable numerical error. Because native
Megatron fuses input normalization with the QKV projection, the result narrows
where a difference first appears without separating normalization from GEMM or
establishing the root cause of downstream output drift. Numerical/gradient
parity and PP4/THD/64K performance remain unqualified (see scope limits below).

The full ~3 GB raw trace archive stays on site. Independent CPU checks passed
on all 18 original trace files at TensorWave; local replay of the derived
layer-0 slices reproduced all 84 comparisons across the six cases. Detailed
source pins, completed steps, and audit scope are recorded in the compact
[evidence](tensorwave-forward-localization-20261219.json) ledger.

## Procedure

Add `--activation-trace` to the existing `gpu_forward_probe.py` command to retain
observations of its six frozen conversation cases. The flag adds hooks to the
existing forwards; it does not change weights, precision, attention settings,
supervision, or the number of forwards.

Each row has three separate trace directories: HF's logits/loss forward, native
logits, and native loss. Each contains a manifest and raw safetensors for
embeddings, layer inputs/outputs, Q/K normalization, projections, attention
operands/output and final normalization. HF's separate input/MLP norm outputs
are retained; native fused norm/projection modules remain fused. Every tensor
retains its original layout and dtype, with all non-PAD input positions selected
explicitly. The manifest also retains the full input, targets, shifted loss mask,
and positions; padding still participates in the original 512-token causal span.

Compare HF BSH tensors with native SBH tensors by transposing the named axes.
HF Q/K normalization outputs are BSHD; native equivalents are SBHD.
Attention operands are HF BHSD and native SBHD. Native QKV projection output
uses grouped QKV order, so it must be split using the declared model's query
groups, heads and head dimension before comparison with HF's three projections.
Do not compare these arrays as if their raw layouts were identical.

Run a separate untraced baseline with the same pinned model, runtime and rows,
then check that the traced run retains exactly the same logits, log probabilities
and losses. Hooks capture detached copies and restore themselves even after a
failed forward. Missing, duplicate or nonfinite observations fail the traced
attempt; earlier evidence is preserved.

This diagnoses the earliest **captured** divergence on the existing single-GPU,
single-span forwards. It does not qualify the native training control's packed
THD/PP4 layout, gradients, throughput or model quality. Captured SDPA API and TE
module calls establish those Python boundaries; the GPU kernel remains unknown.
