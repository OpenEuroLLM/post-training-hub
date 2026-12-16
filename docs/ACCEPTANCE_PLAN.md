# Reference acceptance

The CPU criteria below are accepted at `2f3aef3`: 2,220 offline tests at 100%
package coverage, plus a fresh independently verified 44-cell/74-stage matrix.
See [QUALIFICATION.json](QUALIFICATION.json) and [AGENT_MATRIX_FINAL.json](AGENT_MATRIX_FINAL.json).
The numbered sequence remains the gate for future changes. Branch migration and
its reachable-commit verification passed; [DELIVERY.json](DELIVERY.json) records
the exact tree mapping and fresh checkout evidence. Read NORTH_STAR.md at
each gate; unit-test counts alone are not workflow acceptance.

| Criterion | Original implementation responsibility | Required evidence |
|---|---|---|
| A1 Mixes and population ablations | root + data | Three-source weighted mix, cleaner A/B, drop-source A/B, restrictive admission, per-source accounting and remainder |
| A2 Authored data recipes | data + root CLI | Identical rebuild ID, one-line cleaner change, portable provenance |
| A3 Framework A/B | root | Flat config, two native shapes, effective hyperparameters, ignored-field failure retained |
| A4 Arm decisions | root | Recipe treatment chosen by lock/checkpoint; legacy data histories readable |
| A5 Checkpoint evaluation and merge | source_audit + root merge | Independent observations; weighted subprocess merge, evaluate, fork; no invented comparisons |
| A6 Release reporting | source_audit + data | Decision/stage DAG, budgets, metrics sufficient statistics, deterministic exports |
| A7 Code restoration | root + acceptance | Commit A partial run; B rejection names A; worktree A resumes |
| A8 Retained compatibility | acceptance | Synthetic 7fc6822 corpus; verification, report, remaining, history; named migration on incompatibility |
| A9 Registration ancestry | root | Trained weights cannot become a fresh base to evade admission |
| A10 Team discovery | acceptance + root CLI | 2 releases × 2 users × 50 runs; chronological pagination, failures/unresolved visible |
| A11 Judge revision/reuse | data + root | Authored identity, raw verdict repair, zero calls for reselection, decontamination scope |
| Q1 Shared decisions | root | Explicit authoritative release decision mechanism, tested from two execution stores |

1. Close implementation gaps with meaningful contract and failure-path tests.
2. Run clean-checkout journeys and compatibility tests, then complete coverage.
3. Obtain Opus correctness review and Gemini human walkthrough. Gemini owns the
   final human guides; track findings and dispositions.
4. Freeze one application, dependencies, evaluator and scenario catalog. Run
   every required story with fresh Luna and Terra sessions, both handoff role
   directions and composed discovery campaigns. Save every original grade,
   transcript and per-act private workspace. Independently regrade all retained
   acts if the evaluator changes. Interface changes require a new candidate.
5. Qualify the final clean checkout, bounded samples and actual CPU consumer.
6. Replace contents on a new post-training-hub branch, validate the migrated
   checkout and push that branch. Preserve main and prelude-sft-v0.1; publish no
   restricted data, private packets or provider configuration.

Actual GPU convergence, cluster/filesystem deployment, real judge quality,
restricted sources, real historical measurements and remote retention remain
external qualification limits. Capture contracts and shim workflows are local
implementation requirements.
