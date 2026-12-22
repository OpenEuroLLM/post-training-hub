# Prime-RL on TensorWave

A connected BF16 Prime-RL chain for Prelude 9B on TensorWave (MI325X) now has
**independently accepted execution evidence** from an SFT step-4 parent through
seven actual RL updates, postrun tensor and optimizer audits, bounded resident
evaluation, and final-export numerical parity.

This verifies an end-to-end BF16 run on a narrow configuration. It is not
production, deployment, or release qualification, and these outputs remain
ineligible for release or descendant training.

## Accepted connected BF16 chain

- **Parent parity gate:** The TensorWave SFT step-4 parent passed the
  four-case, four-trainer-rank, one-sampler BF16 fixed-score, changed-checkpoint
  reload, and rollout check at the original numerical limits
  ([parent ledger](bf16-connected-parent-parity-20261221.json)).
- **Seven-update RL training:** Starting from that parent, ordinary BF16
  training completed seven actual updates across four trainer ranks (312
  completed requests, 69,155 supervised tokens) with clean job completion
  ([completion review](../../../docs/reviews/tensorwave-connected-bf16-completion-20261221.json)).
- **Postrun audit and resident evaluation:** Saved-state and HF export audits
  accepted all 399 model tensors, 798 optimizer moments, and step-7 counters,
  alongside a 64-item evaluation across four frozen 16-item development subsets
  (Belebele EN/FI, Global-MMLU-Lite EN/DE) verifying resident-weight identity
  ([postrun review](../../../docs/reviews/tensorwave-connected-bf16-postrun-20261221.json)).
- **Final step-7 export parity:** Testing the SFT step-4 parent and trained
  step-7 HF export passed fixed-score, changed-checkpoint reload, and rollout
  trainer/sampler parity at unchanged thresholds, with finite retained hidden
  activations
  ([final-export parity review](../../../docs/reviews/tensorwave-connected-final7-parity-20261222.json)).

## What remains open

- **Scope and retained payloads:** Evidence covers one narrow layout (four
  cases, four trainer ranks, one sampler). Full model and optimizer payloads
  remain onsite; independent reviews rely on onsite hashes, retained records,
  and locally decoded hidden tensors rather than inspecting raw weight files.
  Teardown and optional-path warnings remain recorded in the ledgers.
- **Unclaimed areas:** Broader evaluation, learning quality, 64K RL,
  performance, optimizer/RNG state restoration, physical GPU mapping, and
  whole-runtime or deployment qualification remain open.
- **Framework adoption:** No adoption change—TRL remains the current SFT stack
  and Megatron remains an alternative.

## Where to go next

Use [Running native Prime-RL](../../../docs/PRIME_RL_POSTRUN.md) for the public
CLI and verification modes, and [current progress](../../../docs/PROGRESS.md)
for ongoing runs. TensorWave (MI325X) is qualified separately from LUMI
(MI250X). [Earlier site history](README_HISTORY_20261220.md) retains the FP32
bring-up, initial BF16 failures, and frozen-runtime inventory.
