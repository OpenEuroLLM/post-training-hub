# Review of `/tmp/prelude-opus-08-oll8go3l` (H1–H8, M1–M16 corrections)

**Verdict: not ready to freeze the 44-cell Luna/Terra live matrix on this snapshot.** One confirmed bug produces wrongly labelled report output in an ordinary workflow (Finding 1). A second lets a judge ablation silently change other data choices (Finding 2). Both fixes are small, but each needs a new immutable snapshot and its own offline run.

I only read the code (Read was the only tool that worked; Glob and Grep weren't available) and ran no tests. Nothing here approves the project as complete. The earlier failed live trials and the 7fc6822 result remain historical. I didn't find a code-07 disposition entry in `docs/reviews/` or `REVIEWS.md`, so I checked each correction against the code rather than against a recorded disposition.

## Confirmed code-path findings

### 1. Medium–High: paired deltas are labelled "treatment minus baseline" even when the order is reversed

- **Where:**
  - `cli.py` L165–167: `compare left right` takes the two evaluations in the order typed.
  - `service.py` L949–L978 and L1115–L1118: the comparison checks that the two arms are baseline and treatment, but never puts them in that order. `inputs` keeps the order the user typed.
  - `reporting_metrics.py` L141: `left_id, right_id = payload['inputs']`, and `paired_summary` computes delta = right − left.
  - `reporting_metrics.py` L163 always writes `'delta_direction': 'treatment_minus_baseline'`.
  - `reporting_metrics.py` L148–151 also treats left as the baseline in the `task_absent_in_baseline` reason text.
- **Trigger:** run `hub compare TREATMENT_EVAL BASELINE_EVAL`, which is accepted, then `hub report <comparison>`.
- **Consequence:** every row in `metric_differences` has its sign inverted while saying the opposite. The interval rows are inverted too, and the availability reasons name the wrong arm. A live agent or grader reading the export could reach the opposite conclusion. Choosing which arm to promote is not affected, because that uses `candidates[].arm`.
- **Minimal fix (either one):**
  - In `comparison_payload`, load the locks first, then put `ids` and `payloads` in baseline-then-treatment order before calling `compare_bundles`. New comparisons are then always baseline-first.
  - Or, in the report, work out the label from `payload["candidates"][i]["arm"]` when it is present, and write `right_minus_left` for older schema-1 comparisons.
- **Old comparisons:** keep their stored order as they are; only the report's label for them changes.
- **Regression test:** compare treatment-first, then check the sign and the label.

### 2. Medium: a `same_canonical` (judge) study doesn't fix preparation, threshold or scan scope

- **Where:** `populations.py` L45–47. `same_canonical` only compares the top-level `population`. The list of fields that must stay the same (L50–56) is applied only to `same_source` and `declared_sources`. Separately, `service.plan` repeats only the population-equality check (around L548).
- **Trigger:**
  - Baseline: `hub select C --judge judge-a`.
  - Treatment: `hub select C --judge judge-b --preparation other.yaml` (or a different `--threshold`).
  - Freeze an experiment with population control `same_canonical`. It plans and runs. `NO_DATA_TREATMENT` doesn't fire because the judge differs.
- **Exception:** a scope mismatch is still caught at L60–65 when either leaf has a scope.
- **Consequence:** a run labelled as a judge ablation can carry a second, undeclared data change. This is the failure H1 was meant to close.
- **Minimal fix:** for `same_canonical`, compare every leaf field except `judge`, `selection_policy`, `selection` and `review`. That means at least `preparation`, `scope` and `weight`; `canonical`, `canonicalizer` and `cleaning` are already implied by an equal population.
  - Whether the threshold may vary depends on what `selection_policy` contains. Under M11 it holds the normalized threshold, so a judge study that should keep the threshold fixed needs a policy comparison with the judge field removed.

### 3. Low–Medium (spec decision): `same_source` lets the adapter/mapping change

- **Where:** `populations.py` L50. The `canonicalizer` field is fixed only for `declared_sources` (L52).
- **Trigger:** two builds from the same source pin with a different `--mapping`, run under `same_source`.
- **Consequence:** a "cleaner" study can also be a mapping study. SPEC §12's wording for `same_source` (source bytes, judge, selection/preparation and scope fixed) doesn't clearly settle this.
- **Minimal fix:** add `canonicalizer` to the fixed fields for `same_source`, or state in SPEC that mapping changes count as cleaner changes.

### 4. Low (limitation, not a request for a new mechanism): a judge ablation over a mix can't be expressed

- **Where:** `service.mix` (L477–521) builds a new canonical from the members' already-selected records. As a result, `same_canonical` fails, and `same_source`/`declared_sources` fix `judge`.
- **Consequence:** only judge ablations at the leaf level are possible.
- **Fix:** add one sentence to the docs. Add no new mechanism unless a matrix cell needs this.

## Concerns that need runtime reproduction

### 5. Low–Medium: the cross-evaluation Bradley–Terry ranking can count a repaired evaluation together with its original

- **Where:**
  - `reporting.py` L488–494 adds every stored evaluation whose checkpoint or lock is reachable, including replay/repair evaluations and their originals.
  - L538 passes all of them to `append_cross_rankings` (`reporting_metrics.py` L111–134).
  - That function groups rows by (task, recipe, panel, judge, rubric) and doesn't remove superseded evaluations or check that each checkpoint appears once.
- **Expected trigger:** run a numeric or extraction `replay` on an evaluation with pairwise evidence, then report on the checkpoint or scope. The judge and rubric are unchanged, so both evaluations fall in the same group.
- **Likely consequence:** one model's comparisons are counted twice, which changes the fitted ratings.
- **Minimal fix:**
  - In `append_cross_rankings`, drop any evaluation in the set that is the repair source of another evaluation in the set.
  - Or mark the group `status: duplicate_subject`, with no ratings, when one checkpoint appears in more than one evaluation.

### 6. Low: the configuration read-back trusts the producer's field map

- **Where:**
  - `settings.py` L63–72 finds the effective values by following `receipt["bindings"]`, and those paths are supplied by the producer.
  - `native_style` isn't checked against the adapter descriptor or the registered framework.
- **Trigger:** a bridge writes `{"lr": 5e-5, "decoy": {"lr": 1e-4}, …}` and maps `learning_rate` to `["decoy", "lr"]`. The check passes.
- **Scope:** a dishonest bridge could forge the file anyway, and producer authentication is out of scope. So this only catches mis-mapped honest bridges.
- **Minimal fix:** compare `bindings` and `native_style` against values recorded for the framework in the lock. Otherwise, leave it as a labelled limitation.

## Status of the corrections

| Item | Status | Basis |
|---|---|---|
| H1 data controls | **Partly closed** | Recursive signatures, the duplicate-source check and metadata-only rejection are present. The `same_canonical` gap is Finding 2. |
| H2 scope coverage | Closed | `populations.py` L60–65: every leaf is checked when any leaf is scoped or the purpose is final. |
| H3 reproduction | Closed (code path) | Reproduction uses a scratch store seeded from the closure, refuses judge regeneration (`forbid_producer`) and records measured calls. |
| H4 safety/likelihood unknowns | Closed | Unknown safety results give bounds instead of a value; incomplete likelihood results give no NLL/Brier/ECE value. |
| H5 first-attempt reducers | Closed | Reducers keep first attempts only. The `expected`/`valid`/`invalid` diagnostic counts still cover all attempts; they are labelled, and I accept that. |
| H6 candidate and tuple identity | Closed | Capture keys must be unique and the pairwise candidate must equal the bundle checkpoint. |
| H7 Git decisions | Closed | The Git reader, `--expected` and `--reconcile` work as described, and history is merged. The shared-build target is rejected in both export and local `store.decide` (`store.py` L292–294). |
| H8 native configuration | Closed (code path), with Finding 6 | `worker.py` L14–20/L116; `shim_settings.py` L45–62; the clamp fault halves the learning rate; `settings.py` L56–78 rebuilds the values from the stored file bytes; `training.py` L151–157 requires schema 2 for new locks. |
| M3/M4 interval and tie/normalization labels; M1/M2 availability rows | Present | Read in an earlier pass. |
| M14 report snapshots | Closed | Evaluation and scope snapshots are checked (`reporting.py` L464–470, L495–499). |
| M11, M12 | Deliberate | Not treated as findings. |
| M5, M6, M7, M13, M16 and the rest of M1–M16 | **Not verified this pass** | I didn't read `observation.py`, `merging.py`, `discovery.py` or `reporting_data.py`. The resume check of `model_signature` is also unchecked; it is written at `service.py` L813–815. |

## Documentation

- I found no code-07 entry in `REVIEWS.md` or `docs/reviews/`. `PROGRESS.md` L101–106 mentions the 07 changes only in general terms. Without that entry, nobody can trace the dispositions. This is a gap in the record, not a misleading statement.
- The capability list (`CAPABILITIES`) marks R18 and R20 "available", but they are only reached through the opt-in safety/code suite. That's acceptable if the matrix runs that suite. If it doesn't, Gemini should add a one-line note.

## What it would take to be ready

- **Required:** fix Findings 1 and 2, with regression tests, on a new immutable snapshot, and have the separate offline suite pass on that snapshot.
- **Re-review the diff:** M5–M7, M13 and M16 still need reading.
- **Recommended, not blocking:** Findings 3 and 5.
- **Leave as labelled limitations unless a cell needs them:** Findings 4 and 6.
