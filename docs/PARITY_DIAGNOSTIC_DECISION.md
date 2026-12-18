# Bounded RL diagnostic while numerical qualification is failed

Decision, 18 December 2026: permit one separately named, two-update native
Prime-RL integration diagnostic under the existing bounded LUMI testing
authorization. This is an explicit exception to the pre-training qualification
sequence in SPEC T08. It does not change the numerical thresholds or qualify
the proposed RL recipe. Opus 5.5 high independently reviewed the scope.

The purpose is to expose reward, filtering, gradient, weight-reload, export and
evaluation integration failures while trainer/sampler numerical work continues.
The newest fixed-prompt measurement already fails its worst-token threshold;
the full failed capture must be retained before this diagnostic starts.

Conditions:

- Use a new `UNQUALIFIED_DIAGNOSTIC` run label and isolated output directory.
  Retain exact code, runtime, inputs, controls and failed-parity evidence.
- Keep the reviewed scientific controls, including zero-advantage filtering.
  Record rewards, filtered groups, contributing tokens, gradients, numeric
  weight changes, policy versions and actual rollout mismatch where available.
  Missing evidence makes the corresponding check unverified.
- Stop on nonfinite values, unknown weight versions, reload mismatches, all
  groups filtered, or violation of a predeclared diagnostic mismatch bound.
  A diagnostic bound is an abort rule, not a new qualification tolerance.
- A code/configuration repair starts a new attempt; it never changes a running
  diagnostic. Preserve all outcomes and errors.
- Stop update work by 11:36 UTC, reserving the last 12 minutes of the owned
  allocation for export checks, evidence collection and cleanup.
- Quarantine resulting checkpoints: no subsequent training, promotion, upload,
  model-quality conclusions or hyperparameter selection may use them. A small
  reevaluation can establish that export and evaluation execute, not improvement.

The integration result and numerical result remain separate. Even a completed
diagnostic does not close the full-pipeline goal. After numerical qualification
passes, the complete chain must run again with the qualified configuration.
This exception is scoped to this diagnostic, not a default launch bypass.
