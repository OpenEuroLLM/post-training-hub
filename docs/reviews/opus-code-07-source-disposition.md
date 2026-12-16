# Opus review 07: source/evaluation/reporting dispositions

This records the source agent's response to the findings in `opus-code-07.md`.
It describes implemented corrections; qualification remains tied to the isolated
snapshots and full candidate checks recorded by the coordinating agent.

| Finding | Disposition and verification |
| --- | --- |
| H4 safety denominators | Confirmed. Expected-class denominators include unknown labels. Exact rates become unavailable with unknowns; lower/upper bounds and unknown rates remain. We deliberately do **not** assert that an unknown prediction is an observed unsafe answer. Tests check unknown refusal labels cannot produce an improved exact false-compliance estimate. |
| H4 likelihood denominators | Confirmed. Missing first-attempt vectors make the whole expected cohort's NLL/Brier/ECE unavailable. A missing-vector rate remains. No valid-only improvement or invented loss penalty enters a comparison. Test drops the hardest vector and checks no improved loss is emitted. |
| H5 retries | Confirmed. All recipes explicitly declare prescheduled retries and first-attempt-only reduction. Full attempt/failure rows are retained; every estimator uses retry zero once per item/sample. Tests check all five families are invariant to extra successful retries and retain failed retry counts. |
| H6 identity/uniqueness | Candidate binding was missing and is fixed. Duplicate attempt IDs and tuple-to-attempt bindings were already checked through the complete bundle boundary; standalone capture validators now also reject duplicate item/sample/retry keys explicitly. Tests exercise both candidate substitution and distinct IDs with duplicate tuple keys. |
| M1 ranking graph | Confirmed exporter limitation. Report-wide fits now group evaluations by task, recipe, panel, judge and rubric; three-node connected and no-valid-edge cases are tested. The fit rejects incompatible panel membership including invalid observations. It still reports Bradley–Terry, not Elo. |
| M2 paired gaps/performance | Confirmed. Missing capture, right-only task and unmatched cohorts produce explicit availability rows. Bootstrap precomputes item-to-key groups. Exported direction is explicitly treatment minus baseline. |
| M3 uncertainty metadata | Confirmed. Undefined estimates use `undefined_metric`; nonprimary rows contain no bootstrap seed, replicate count or confidence. |
| M4 likelihood semantics | Confirmed. Ties use declared first-option order. Mean normalization uses score-normalized loss/calibration units. Optional priors remain retained with an explicit no-prior-correction recipe. |
| M5 observation replay | Root fixed the training-only service guard. Source added merged-observation extraction replay with a producer that fails if called, preserving subject and original execution evidence. |
| M6 partial observations | Progress observations remain useful and are allowed, with independently derived subject_complete in observation spec/wrapper v2 and report rows. They never become controlled comparisons. Merge policy and recursive completeness are owned by the merge implementation; v1 observations remain readable with unknown report completeness. |
| M9 fixture identity | Confirmed. Observation's fallback now uses the same reference-cpu-weights@1 identity as registration and initialization. |
| M14 report roots | Confirmed. New v2 exports and manifests bind the exact evaluation snapshot. Regeneration accepts that snapshot and ignores subsequently added observations. CLI snapshot reproduction also uses immutable prior selections, so a moved local recommendation cannot change the roots. |
| M15 capabilities | Optional authored reference-safety-code suite now exercises safety confusion/rates and code pass@k through registration, actual evaluation subprocess, report export and verification. Cross-checkpoint ranking is exercised in reports. R10's native read-back correction belongs to the training adapter work. |
| M16 simulation export | Source exposure now receives the training producer marker and derives the result with the selected/canonical evidence, rather than asserting a real capture from a local default. |
| Low: missing k samples | Report availability names affected item digests when fewer than k independent first-attempt samples make pass@k unavailable. |

The CPU capture work also added allocation receipt tests and actual bubblewrap tool
execution. Both use optional producer contracts, retain failures, and expose their
measurement basis. Allocation distinguishes observed local wall time from fake
scheduler/device/die facts. Tool replay never repeats side effects; raw/tool changes
require regeneration. These capabilities do not qualify real GPU costs, arbitrary
model-generated code, external producer authentication or scientific model quality.
