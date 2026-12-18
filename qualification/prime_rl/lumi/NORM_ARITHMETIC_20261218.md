# Observed normalization arithmetic on LUMI

Direct calls to the installed vLLM normalization provider completed on MI250X
with eight synthetic cases: two input patterns, widths 128 and 4096, and
contiguous versus strided operands. The following references match **every
output exactly in their four respective cases**:

| Input layout | Residual addition used by matching reference | Multiplication by norm weights |
|---|---|---|
| Contiguous, compiled provider path | Sum rounded to BF16 before normalization | FP32, then output cast to BF16 |
| Strided, IR fallback path | Unrounded FP32 sum used for normalization | Normalized value cast to BF16 before multiplication |

Both paths return the residual rounded to BF16. Every case differs from the
HF-style reference that rounds the addition and casts the normalized value
before multiplying by the norm weights. Independent CPU reconstruction confirms
the matching references from the retained original operands.

This corrects the earlier **hypothesis** that the contiguous compiled path uses
the IR definition's unrounded sum. It still does not establish which path the
full model took, whether another shape behaves identically, or how much this
contributes to the measured log-probability differences. The width-128 fused-add
probe is not a Q/K normalization test. Epsilon stays `1e-6`; the historical
[pretraining/export discrepancy](PRETRAINING_CONTRACT_20261218.md) is separate.

The tiny Qwen3 observation check also passes on the GPU. The pinned script checks
exact hook-on/off logits, gradients and RNG, plus captured normalization values
and explicit native-provider outputs. Retained tensors and identities verify
independently; baseline logits/gradients/RNG were asserted during execution and
are not available for independent offline replay. This qualifies the small
instrumentation check, not full Prelude numerical agreement.

The first norm and hook attempts failed on diagnostic API assumptions before
their complete checks. Both failures remain retained. Separate corrected scripts
completed as steps `24604493.2` and `24604493.4`. No training settings or parity
tolerances changed. The [ledger](norm-arithmetic-20261218.json) binds native source,
scripts, runtime bytes rehashed in this allocation, retained tensors, all four
process outcomes and independent verification. Synthetic inputs and actual GPU
execution remain separate facts.
