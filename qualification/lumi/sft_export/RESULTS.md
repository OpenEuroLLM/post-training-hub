# Prelude SFT export check on LUMI

The dated four-update SFT run completed on eight GCDs using two reviewed Phase 1
rows. Both inference exports, at steps 2 and 4, contain all 399 model tensors
(9,093,567,488 elements). Each tensor is bitwise equal to the same-step FP32
optimizer master weights reconstructed from the trainer checkpoint and cast to
BF16. This verifies the repaired resident ZeRO-3 export path for this run.

The final **trainer checkpoint** separately passed a 64-token BF16/SDPA GPU
forward and save/reload check with identical logits. The final **inference
export** completed a [64-item likelihood retention screen](../retention/RESULTS.md)
with no infrastructure failures. Neither selection rule recommended promotion.
Subsequent sampled generation exposed repetitive newline outputs; that behavior
is under investigation. Likelihood-screen completion does not qualify generation.

The [receipt](20261218.json) records the exact source, patch, image, data and
artifact identities. A private control packet retains source rows, traces, logs,
failed attempts and audit code. All 72 retained collection controls were rehashed
locally. Model weights and restricted source rows are not published.

The two rows produced sequences of 441 and 2,021 tokens. The configured 65,536
context is not a capacity result here; the separate dense 64K qualification
remains independent. This run is experiment-only, with original rights and
generator lineage unverified. The producer's `simulation: null` and
`runtime_qualified: false` classifications remain unchanged.

Tensor-value consistency, checkpoint reload and likelihood evaluation are
separate checks. They do not establish training/inference logit agreement,
actual attention-kernel execution, tokenizer equivalence, cross-site agreement,
long-run stability or model quality. The peak observed allocation during this
short-sequence training was 27.77 GiB per GCD; it is not a full-context estimate.
