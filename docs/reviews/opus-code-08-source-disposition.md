# Review 08: population controls and metric reports

This records the source agent's corrections to `opus-code-08.md` and the
materialization/schema findings in `gemini-docs-08.md`. The original reviews and
their verdicts remain unchanged. Whole-project acceptance belongs to the frozen
candidate qualification and live agent matrix.

| Finding | Disposition and verification |
| --- | --- |
| Opus 1: reversed paired deltas | Confirmed and corrected in the reporter. The stored comparison and exported left/right IDs and values retain the user's argument order. Candidate-to-arm bindings determine the treatment-minus-baseline delta and bootstrap interval. Legacy comparisons without those bindings explicitly use right-minus-left. Availability reasons name actual arms when known and left/right otherwise. A public CLI regression runs both argument orders with distinct synthetic judgment outcomes and checks nonzero deltas, values and intervals. |
| Opus 2: selection-study controls | Confirmed preparation/weight gap. `same_canonical` now fixes preparation, scan scope, weights, canonicalizer and cleaning per recursive leaf. The selected contract intentionally permits judge and selection threshold/policy to vary together as one selection-recipe comparison, including threshold-only studies. This supports the authored judge campaign's distinct score scales. Plans expose sorted `varied_controls`, excluding authored canonical/selection/review IDs. Public planning tests reject preparation, scope and weight drift and admit threshold-only and judge-plus-threshold recipes. |
| Opus 3: mapping under `same_source` | Deliberate policy, now explicit: a pre-judge correction may change canonicalizer adapter/mapping as well as cleaning, while source pins, judge, selection/preparation, scope and weights stay fixed. A real source recipe/materialization/planning regression changes the selected answer column and reports `canonicalizer` as the varied control. |
| Opus 4: mixed judge populations | Recorded limitation. A mix's canonical artifact contains already-selected member records. Judge studies use shared pre-judge leaf populations; this change adds no mixed pre-judge population mechanism. |
| Opus 5: duplicated ranking subjects | Exact scientific protocol grouping already separates repairs that change that protocol. Repeated evaluations of a subject within one matching protocol panel now make the report-wide fit `duplicate_subject`, with no model ratings and an explicit availability row. Individual evaluation evidence remains. A real observational rerun/report test checks the unavailable fit and an explicit one-evaluation snapshot. Different subjects can still form a connected report-wide ranking. |
| Gemini: metadata-only cleaner treatment | Confirmed by failing real materialize/plan regressions before the correction. Omitted versus empty cleaning, source-path spelling and omitted versus empty mapping can change an authored canonical ID without changing policy or content. No-op detection excludes canonical IDs and normalizes empty mappings while retaining actual policy and ordered prepared-content comparisons. A real cleaning change remains valid. |
| Gemini: generation schema example | Schema inspection now includes generated and failed candidates, placeholder pins, prompt/tool fields, scan partition fields and matching eligible/delivered references. A public CLI test verifies the shown fields and that inspecting the schema does not mutate producer defaults. |

Focused qualification:

- Metadata/schema snapshot `/tmp/source-metadata-fixed-TF2n`: 82 tests passed;
  `populations` and `data_capture` reached 100% statements and branches.
- Initial Opus snapshot `/tmp/source-opus08-check-aO2M`: 112 tests passed; one
  new positive-control test had an unsuitable single-row fixture that was correctly
  filtered at threshold 3. The fixture now uses the starter canonical population.
  All three changed modules reached 100% statements and branches on that snapshot.
- Broader snapshot `/tmp/source-opus08-fixed-zART`: 212 tests passed, including
  reporting and composed iteration/lifecycle workflows; two preexisting service
  fixture failures changed a suite without reselecting against its new scan scope.
  The coordinator subsequently corrected those fixtures and confirmed their focused
  checks pass. `populations`, `reporting_metrics` and `data_capture` reached 100%
  statement and branch coverage: 327 statements, 116 branches.
- `/tmp/source-opus08-legacy-3iZK`: the public reversed-CLI/report regression and
  nonzero legacy right-minus-left interval check passed.
- `/tmp/source-report-boundary-q1Ma`: both thinking-mode panel separation and
  historical native-configuration reporting passed. The thinking-mode fixture now
  reselects both arms against each changed suite. Coverage explicitly confirms the
  legacy native-readback availability branch in `reporting.py` is executed.
- Ruff and whitespace checks passed. These focused results do not establish
  overall project completion; the coordinator owns frozen-candidate qualification.

Opus finding 6 and the remaining rereview scope are owned by the coordinating
agent and the native-configuration work. The code-07 source disposition is retained
separately in `opus-code-07-source-disposition.md`.
