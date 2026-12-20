# Prime-RL on TensorWave

**BF16 is the deployment target, and full Prelude 9B BF16 RL remains unqualified on both TensorWave and LUMI.** FP32 results on TensorWave are diagnostic references only.

## Current status

TensorWave's retained connected pipeline—from the SFT step-4 export through bounded seven-update FP32/2048 RL, checkpoint audit, sampler readback, and a 64-item BF16/8192 development eval—completed end to end. A follow-up `./hub prime-rl postrun` pass added opt-in resident-weight verification on the full Prelude 9B export ([resident postrun ledger](../../../docs/reviews/connected-sft-rl-resident-postrun-20261220.json)).

For CLI usage and verification modes, see [Running native Prime-RL](../../../docs/PRIME_RL_POSTRUN.md).

## What this establishes (and what it does not)

- **Established:** Scoped end-to-end plumbing and resident-weight correspondence for the retained FP32/2048 diagnostic layout.
- **Not established:** BF16 training qualification, full evaluation matrix coverage, model quality, 64K RL, or release readiness.
- **Restrictions:** All incumbent and descendant restrictions remain in force—outputs from these diagnostic runs cannot be released or reused for descendant training.

## BF16 diagnosis and site differences

Active BF16 localization is underway on LUMI, where work resumed on 20 December:

- A corrected LUMI BF16 attention provider passes isolated regressions, but full-model parity still fails original limits.
- The latest isolated BLAS-preference experiment on LUMI ([operator ledger](../lumi/bf16-linear-blas-preference-20261220.json)) removes same-input sequence-length differences for retained Finnish/English Q and O operands, while restoring the baseline reproduces them; three selected exact-dot reference points also improve. This is an isolated operator result only—a separate full-model experiment is being implemented and reviewed, and no production defaults or numerical tolerances have changed.

TensorWave runs on MI325X with a separate retained software stack from LUMI's MI250X environment. Because hardware and runtime dependencies differ across sites, LUMI findings and candidate BF16 fixes do not carry over automatically and will require separate verification on TensorWave.

## Live status and historical record

- **Live execution status and current pins:** [`docs/PROGRESS.md`](../../../docs/PROGRESS.md)
- **Prior TensorWave chronology (18–19 December):** [`README_HISTORY_20261220.md`](README_HISTORY_20261220.md) preserves the earlier FP32 bring-up, BF16 parity baseline, reload-boundary diagnostics, failure ledgers, and frozen-runtime inventory verbatim.
