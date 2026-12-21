# Prime-RL on TensorWave

The full Prelude 9B BF16 fixed-score, changed-checkpoint reload, and rollout
diagnostic now **passes independent review on TensorWave (MI325X)** at the
original numerical limits. This clears the diagnostic prerequisite for a
separately admitted ordinary BF16 training run; it does not establish completed
ordinary training or release readiness.

## Accepted results

- **Full-model BF16 diagnostic:** The original four-case cohort passes with
  the corrected attention provider and explicit linear settings. Review covers
  numerical results, retained activation evidence, loaded source/runtime
  identities and process closure ([diagnostic ledger](bf16-matched-three-phase-20261221.json),
  [independent review](../../../docs/reviews/tensorwave-bf16-fullmodel-20261221.json)).
- **Provider and launch preparation:** The corrected MI325X attention provider
  passed [conversion and operator regressions](bf16-native-operator-regression-20261221.json).
  Ordinary-run role imports, CPU preparation and operational budgets have also
  been reviewed; current site admission remains separate.
- **FP32 reference:** The earlier diagnostic chain completed training, audit,
  sampler readback and a small development evaluation with resident-weight
  verification ([postrun ledger](../../../docs/reviews/connected-sft-rl-resident-postrun-20261220.json)).
  BF16 remains the deployment target.

## What remains

The accepted full-model diagnostic uses zero-learning-rate optimizer phases.
Ordinary BF16 updates, export auditing and evaluation need their own accepted
execution evidence. Model quality, 64K RL, broader performance and release
qualification remain open. Diagnostic outputs remain ineligible for release or
descendant training. Teardown warnings and remote model-payload omissions are
retained in the diagnostic ledger.

## Where to go next

Use [Running native Prime-RL](../../../docs/PRIME_RL_POSTRUN.md) for the public CLI
and verification modes, and [current progress](../../../docs/PROGRESS.md) for
ongoing runs. TensorWave's MI325X stack is qualified separately from LUMI's
MI250X stack. [Earlier site history](README_HISTORY_20261220.md) retains the FP32
bring-up, original BF16 failures and frozen-runtime inventory.
