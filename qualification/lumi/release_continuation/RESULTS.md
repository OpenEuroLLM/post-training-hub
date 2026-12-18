# Release Continuation SFT Qualification Results (2026-12-18)

A 4-step native SFT continuation from released Prelude SFT v0.1 (`facb28d`) completed cleanly on 1 LUMI node (8 GCDs), produced BF16 inference exports that exactly match the BF16 cast of the FP32 optimizer master weights at steps 2 and 4, and passed a HF checkpoint save/reload check with bitwise-equal last-position logits. This qualifies training and export mechanics only—it is not a full training run, establishes no quality or capacity claims, and is not eligible for release.

## What Worked

- **Native continuation run:** Executed as a separately named continuation from released Prelude SFT v0.1 (`facb28d`) in the [dated run](../../../models/prelude/next/sft/2026-12-18-release-continuation/) for 4 optimizer updates (`LR 1e-7`, minimum `2e-8`) on 1 LUMI node (8 GCDs) using the same two reviewed Phase 1 rows.
- **Exact inference exports (steps 2 and 4):** Both exported checkpoints contain 399 tensors (9,093,567,488 elements), and every BF16 tensor exactly equals the BF16 cast of the reconstructed same-step FP32 optimizer master weights.
- **Bitwise trainer reload:** The HF weights in the final trainer checkpoint passed a 64-token BF16/SDPA forward and save/reload check with bitwise-equal logits at the last position. These weight bytes also match the step-4 inference export; the readback does not restore ZeRO optimizer shards.
- **Observed memory:** Peak usage was 27.77 GiB allocated and 31.58 GiB reserved per GCD for the observed inputs.

## What Is Not Established

- **Not a full campaign or promotion:** No model quality improvement or promotion is claimed here.
- **No release eligibility:** The training data remains experiment-only (original rights and generator lineage remain unclear), and `simulation: null` is retained.
- **Not a 65,536-token capacity measurement:** Observed training sequence lengths were 441 and 2,021 tokens; the configured `65536` length was not exercised.
- **Downstream checks remain separate:** Paired evaluation and PrimeRL parity are tracked in separate ledgers and are not claimed complete here.
- **Earlier results unchanged:** The earlier base-model walkthrough and its newline results remain separate; this run does not retroactively fix or supersede them.

## Provenance and Ledger

- **Public ledger:** [20261218.json](20261218.json) records exact artifact identities, hashes, operational history, and full limitations.
- **Weights and private verification:** No model weights are published. The private verification packet contains 405 control files, including all 72 collection controls and 104 run controls independently rehashed.
