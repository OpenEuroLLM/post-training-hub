# Locating the HF–Megatron forward difference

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
then check that the traced run retains exactly the same logits, probabilities
and losses. Hooks capture detached copies and restore themselves even after a
failed forward. Missing, duplicate or nonfinite observations fail the traced
attempt; earlier evidence is preserved.

This diagnoses the earliest **captured** divergence on the existing single-GPU,
single-span forwards. It does not qualify the native training control's packed
THD/PP4 layout, gradients, throughput or model quality. Captured SDPA API and TE
module calls establish those Python boundaries; the GPU kernel remains unknown.
