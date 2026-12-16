# Review 09: snapshot `/tmp/prelude-opus-09-irhvk6c4`

I found no blocker. This was a read-only review: I didn't run any tests and changed nothing. All 44 Luna/Terra cells and 74 graded stages are still unrun, and this review does not mean the project is done.

## Fixes from review 08

| Item | Status in this snapshot |
|---|---|
| F1 reversed paired deltas | **Closed.** The delta direction now comes from which arm each candidate is. When the inputs are reversed, the result is computed as treatment minus baseline and the left/right values are put back in the order the user typed. Older comparisons without arm information say "right minus left". Messages about missing data name the arms. |
| F2 `same_canonical` fixed fields | **Closed.** Canonical, canonicalizer, cleaning, preparation, scope and weight are all held fixed. Changing judge and threshold together is kept as the documented design. |
| F3 `same_source` mapping | Kept as decided; SPEC §12 describes it. |
| F4 judge over a mix | Kept as a documented limitation. |
| F5 repeated subjects in rankings | **Closed.** A repeated subject marks the ranking `duplicate_subject`, gives no ratings, and adds an availability row. |
| F6 adapter-authored native mapping | Kept as the trust boundary. |
| M5/M6 observation and merging | **Closed.** Observational replay, the `subject_complete` value and the `allow_partial` flag are all enforced. Merge parents are checked for progress, model signature and data admission. Their locks are checked later through the ancestor runs in review/report. |
| M7 training resume | **Closed.** A resume requires the parent to have the same lock (training.py L112), which fixes the model signature. |
| M13 discovery | **Closed** for the original issue: runs whose lock is missing are counted as `unscoped`. A separate low gap is listed as finding 3. |
| M16 simulation flag in reports | **Closed.** `append_source_exposure` now works out `simulation` from its inputs. |
| Strengthened `_validate_lock_configuration` | **Confirmed.** It is called from `run` (L763), from `comparison_payload` for each lock (L1038–1040) and from `review._validate_run`. It rebuilds the full plan from the stored arms and checks changes, arm fields, both arms' inputs, the eval protocol, tokenizer/template against model, suite and preparation, and the budget. Schema-1 locks keep their original reading. The previous-controller subclass in `tests/test_lock_populations.py` correctly reproduces the earlier recipe-only check. |

## Findings

**1. Low–Medium: the new lock check doesn't confirm a lock's adapters match its registered framework**
- **Where:** `src/prelude_hub/service.py` L137–167. The only check is in `comparison_payload` at L1014–1016.
- **What happens:** an imported schema-2 lock can name a `framework` but list different `adapters`. `run` (L749–754) only compares the lock's adapters with the configured bridges, so a user who passes matching `--adapters` can launch it.
  - `review._validate_run` also accepts it, so the resulting checkpoint passes as a fork parent, merge parent, or observation/report subject.
  - Only `compare` rejects it.
  - This is the same kind of "imported lock disagrees with its stored inputs" problem the 08 disposition says is now caught at launch and review.
- **Fix:** move the L1014–1016 check into `_validate_lock_configuration` inside the schema ≥ 2 branch:
  ```python
  if "framework" in lock and lock.get("adapters") != self.store.get(self.resolve(lock["framework"], "framework"))["payload"]["adapters"]:
      raise HubError("ADAPTER_DRIFT", ...)
  ```
  Then add one `ADAPTER_DRIFT` case to `test_lock_fields_cannot_disagree_with_their_retained_experiment_arms`.
- **Not a blocker:** locks frozen by the hub during the live matrix can't produce this mismatch.

**2. Low: `population_control` is not required to match across the two locks in a comparison**
- **Where:** `service.py`, `comparison_payload`, the `shared` tuple (ending around L997).
- **What happens:** `spec_digest` is only a stored claim and is never recomputed. So two locks with the same digest can declare different controls. Each lock rebuilds the plan with its own control, which means the stricter control still gets enforced. What can disagree is the label on the comparison, not the scientific result.
- **Fix:** add `"population_control"` to `shared`.

**3. Low (usability): `hub status` doesn't show failed evaluations or merges**
- **Where:** `src/prelude_hub/discovery.py` L84, which only looks at `run` and `run_request` records.
- **What happens:** a failed or unresolved `hub evaluate` or `hub merge` never shows up in status. Its summary and attention counts are missing, even though the docstring promises "every scoped issue count".
- **Fix:** include `evaluation_request/evaluation_run` and `merge_request/merge_run` in the same loop.
  - Treat a request with no matching result as unresolved.
  - Attach labels from the subject lock where one exists; otherwise count it as `unscoped`.
- If status is meant to cover training only, narrowing the docstring and CLI help is enough.

**4. Cosmetic: wrong label names for selections in `inspect`**
- **Where:** `discovery.py` L46, `"selection": ("canonical", "judge", "threshold")`.
- **What happens:** selection records store `population` and `selection.policy` rather than `canonical` and `threshold`, so `inspect` usually shows only the judge label.
- **Fix:** read the population and the policy/threshold from where they are actually stored.

## Readiness

None of these findings blocks the live matrix. Finding 1 is worth fixing before the freeze if it's cheap; it needs one added check and one added test case. If it lands after the freeze, record it as a known gap.

The snapshot is ready to freeze for the 44-cell Luna/Terra matrix, on one condition: the full offline qualification, including the corrected fixtures from the 18 earlier failures, must pass on this exact snapshot. If finding 1 is fixed first, that qualification has to be rerun on the changed code.
