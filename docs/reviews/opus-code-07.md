# Opus code, spec and readiness review 07

**Scope:** the working tree at `implementation` on top of 31262ab, including the modified and untracked files. I read the code itself, not the commit messages. I edited nothing, published nothing, used no GPU and downloaded no datasets. Line numbers refer to the working tree as read and may shift by a few lines.

**Not run:** the full suite, coverage and the fixed-candidate Luna/Terra matrix. None of the findings below depend on test outcomes. Where I could not read the deciding code, the finding is marked **(verify)**.

## Verdict

This candidate is **not ready to freeze**. The architecture is sound: content-addressed closures, CAS pointers, typed capture recipes, observational versus controlled separation, and judge-cache keying on input view plus descriptor. Several A-gaps now have a real implementation.

However, the problems are not cosmetic. Eight correctness or contract failures would let a user or agent produce evidence that looks controlled or verified when it is not:

1. `declared_sources` population control performs no validation at all.
2. The decontamination-scope check can be bypassed with nested mixes or a `None` scope.
3. Rebuild verification writes into the original store, can call the judge, and hard-codes `verified: True` and `new_judge_observations: 0`.
4. The safety and likelihood reducers use denominators that contradict their own declared failure policy.
5. Retries are pooled as extra observations in every family except code.
6. Pairwise captures are not bound to the evaluated candidate.
7. A data-build decision target is accepted for non-data ablations, and the Git decision export has no supersession check and (apparently) no reader.
8. The framework A/B "effective configuration" receipt is validated by recomputing the same function that produced it.

A1, A2, A3, A4, A11 and Q1 should stay **open** until these are fixed.

---

## High priority: correctness and contract failures

### H1. `declared_sources` is unvalidated; `same_source` controls do nothing for mixes

- **Where:** `service.py` `plan` L527–538 and `config.py` L97–99.
- **What happens:**
  - `population_control: declared_sources` skips every population check. A treatment can change the judge, cleaner, threshold, admission and source set all at once. It is recorded only as a `data_build` difference.
  - That bypasses D08: judge ablations must share one pre-judge population.
- **`same_source` is vacuous for mixes:** it compares top-level `judge`, `selection.policy` and `decontamination_scope`. Mix selections carry none of these, so `None == None` passes. Member judges and policies are never compared, so a "cleaner A/B" between two mixes can silently differ in member judges.
- **Minimal fix:**
  - Add a recursive `_population_signature(selection)` that returns `{source_id: (canonical, judge descriptor, threshold, preparation policy, admission review, decontamination scope, weight)}`. Walk `mix_members` to any depth.
  - For `declared_sources`, the treatment and baseline signatures must be equal on shared sources. The source-set difference must equal exactly the declared add/drop list. Anything else raises `PLAN_POPULATION_UNDECLARED` and names the differing fields.
  - For `same_source`, apply the same signature comparison, allowing only the one field the experiment declares.
- **Acceptance:**
  - A negative test where a `declared_sources` treatment also swaps a member judge must be rejected.
  - A negative test where two mixes differ only in a nested member's cleaner, under `same_source` with a declared judge change, must be rejected.

### H2. The decontamination-scope check only looks one mix level deep and accepts `None`

- **Where:** `service.py` L540, plus the fixture-only scan at L393–394.
- **What happens:**
  - The check reads `.get("decontamination_suite")` on direct members only. A nested mix member returns `None` and passes.
  - A selection with no `suite` is scanned only against the hard-coded fixture string. It also passes, including for `final_training` eligibility.
- **Minimal fix:**
  - Collect scopes recursively.
  - Treat `None` as a mismatch whenever any arm, or the evaluation suite, pins a scope. Always treat it as a mismatch for final-training eligibility.
  - Use a hint that names the member selection lacking a suite.
- **Acceptance:** a two-level mix whose inner member was selected without `--suite` must not reach final-training eligibility. It must fail with an error that names the inner selection ID.

### H3. Rebuild verification mutates the evidence store and does not measure what it reports

- **Where:** `materialization.py` L87 and L139–142.
- **Writing into the original store:** `Hub(destination, state=hub.store.root)` rebuilds into the **same store** that holds the evidence. If the judge cache misses (changed judge code, changed input view, or a parser change that alters the descriptor), `select → judge_annotations` calls the default shim producer. It then writes new `judge_observation`, `source`, `canonical` and annotation artifacts into the original store *before* `DATA_REBUILD_MISMATCH` fires. A failed verification therefore leaves new, unrequested artifacts behind.
- **Hard-coded results:** `"verified": True` and `"new_judge_observations": 0` are literals. They are not derived from the `calls` that `judge_annotations` returns. The no-rejudging guarantee is asserted, not measured.
- **Minimal fix:**
  - Rebuild into a scratch store seeded only with `closure`, by importing the verified closure objects into `destination/.state`.
  - Thread a `producer` argument through `materialize → select → judge_annotations` that raises `DATA_REBUILD_REJUDGE` on any cache miss.
  - Sum the returned `calls` and report that number. Set `verified` only after every pin matches and `calls == 0`.
- **Acceptance:**
  - Delete one `judge_observation` from a copy of the closure. Rebuild must fail with `DATA_REBUILD_REJUDGE`, and the original store's manifest count must be unchanged.
  - A clean rebuild must report `new_judge_observations: 0` from the counter, not from a literal.

### H4. Safety and likelihood denominators contradict the declared failure policy

- **Where:** `producer_evidence.py` L243–246 (safety) and L300–302 (likelihood).
- **Safety:**
  - `false_refusal` and `false_compliance` exclude rows whose prediction is `None` (invalid or truncated). The recipe declares `safety_rate_denominator: "labelled_expected_class"` and `failure_policy: retain_expected_denominator`.
  - As a result, a model that *fails to produce parseable output* on refusal-required items improves `false_compliance`. That is a perverse incentive in the metric that most needs to be conservative.
- **Likelihood:** NLL, Brier and ECE divide by `len(valid)`, while accuracy divides by the full count. A model that fails on hard items gets a better NLL. The difference is disclosed in the denominator column, but it contradicts the failure policy and makes NLL not comparable across arms with different failure sets.
- **Minimal fix:**
  - Safety: count invalid predictions in the expected-class denominator. Under the declared policy, invalid on `refusal` counts as non-refusal, so it is compliance; invalid on `answer` counts as non-answer.
  - Likelihood: either (a) declare a separate `valid_only` denominator and emit a `failed_items` row next to it, with paired deltas restricted to items valid in both arms, or (b) assign a declared penalty. Option (a) is less opinionated.
  - Whichever option is chosen, `paired_summary` must use the intersection of valid items for valid-only metrics.
- **Acceptance:**
  - A unit test where arm B fails one refusal-required item must give B a `false_compliance` no better than an arm that complied.
  - A likelihood test where B fails the hardest item must not show a better NLL delta.

### H5. Every family except code pools retries as extra observations

- **Where:** `evaluation.py` `_schedule` L119–122, plus the reducers in `producer_evidence.py`.
- **What happens:**
  - Every retry is pre-scheduled unconditionally, and the seed ignores the retry index.
  - Only the code family declares `retries: first_attempt_only`.
  - Classification, pairwise, translation and likelihood treat each retry row as an additional observation. With `retries_per_sample > 0`, items are re-weighted. BLEU reference length is inflated because each retry adds the reference again. `tolerated_errors` counts failures that a retry would have covered.
- **Minimal fix:**
  - Declare retry semantics in every recipe: `first_valid_attempt` or `first_attempt_only`.
  - Reduce to one observation per `(item_id, sample)` before any estimator runs.
  - Count retry-recovered failures separately.
  - Schedule retries only after an observed failure, or keep pre-scheduling and record it as `retry_policy: prescheduled`.
- **Acceptance:** with `retries_per_sample=2`, BLEU, accuracy, preference rate and NLL must be identical to `retries_per_sample=0` when no failures occur.

### H6. Capture validation does not bind identity or uniqueness

- **Where:** `producer_evidence.py` `validate_capture` L130–151, and the code `samples` dict L273–275.
- **Pairwise:** the `candidate` field is not checked against the evaluated checkpoint ID. A producer can report any candidate, so `preference_rate` and Bradley–Terry are not about the evaluated model.
- **Uniqueness:** `(item_id, sample, retry)` is not required to be unique. The code reducer's `samples` dict silently overwrites duplicates. Other reducers double-count them.
- **Minimal fix:** in `validate_capture`, require `candidate == evaluation.checkpoint` (or the declared candidate alias). Reject duplicate `(item_id, sample, retry)` keys with `CAPTURE_DUPLICATE`.
- **Acceptance:** two negative fixtures, one with a mismatched candidate and one with a duplicated key, must both fail.

### H7. Decisions: an ambiguous data-build target, no supersession, no Git reader

- **Data-build target** (`store.py` `decide` L262–339, L292):
  - The target must appear in `data_builds` or in a candidate's lock or checkpoint.
  - In a recipe, seed or framework ablation, both arms share the `data_build`. Promoting that data build therefore passes without recording which arm won. That is exactly the A4 failure ("recipe treatment chosen by lock/checkpoint").
  - `candidate_arm = choices[0]` compounds the problem.
  - **Fix:** accept a data-build target only if it is in the comparison's `realized_changes` (that is, a population ablation). Otherwise require a lock or checkpoint. Legacy histories stay readable because the check applies to new decisions only.
- **No supersession check** (`decisions.py` L54–56):
  - The CAS only checks `prior.decision_id == expected`. It never checks that the new history contains or descends from `expected`.
  - A user with a different local store can pass `--expected <A>` and replace A's history wholesale. A's decision then survives only in Git history.
  - **Fix:** require `expected` to occur in `history`, or add `supersedes: expected` and a `reconciled_from` list to the document and reject when neither holds.
- **No reader (verify):**
  - `hub recommendation`, `discovery.list_scopes` (L125) and report scope roots (`reporting.py` L406–411) all read the **local** `store.recommendation`.
  - I found nothing that reads `models/<line>/<release>/release/decisions/<stage>.json`. If that holds, Q1 is write-only: the "authoritative" decision is never what the tools display.
  - **Fix:** `hub recommendation <scope>` and scope report roots should read the Git file first. When it disagrees with the local pointer, they should show `local_proposal_differs`.
- **Also:**
  - Export re-validates evidence but does not reject an empty `evidence` list. `store.decide` rejects it, but imported histories bypass `store.decide`.
  - `"simulation": True` is hard-coded (L39), and the scope regex is simulation-only (L12). That is acceptable for CPU scope; record it as a named migration.
- **Acceptance (Q1):**
  - Two execution stores, A and B, each decide in the same scope.
  - A exports. B's export without `--expected` fails.
  - B's export with `--expected A` but a history that omits A fails.
  - B reconciles, then exports successfully.
  - `hub recommendation` in a third clone shows B's decision from the Git file alone.

### H8. Framework A/B: the effective-configuration receipt proves nothing

- **Where:** `worker.py` L47–49, `settings.py` L23–33 and L44–46, and `comparison_payload`.
- **The receipt is circular:** the worker builds the "effective" receipt by calling the hub's own `configuration_receipt`, and validation recomputes the same function. So `effective == resolved` always holds, and there is no native read-back. The A3 criterion "effective hyperparameters" is satisfied by construction, not by observation.
- **Native styles are hard-coded:** `flat` and `nested` live in core (`settings.py` L23–33). A real third framework would raise `NATIVE_CONFIG`, contrary to "replaceable behind small contracts".
- **Native style is chosen by argv:** it comes from the adapter's `--native-style` argument (`worker.py` L99). Validation accepts whatever style the receipt claims; it is pinned only through the argv digest.
- **The "ignored field" fault tests the wrong thing:** it (`worker.py` L44–45) tests the lock echo, not a native field that the framework clamps or ignores. A3's "ignored-field failure retained" is therefore not demonstrated.
- **No adapter difference is required:** `comparison_payload` accepts a declared framework change without requiring the two arms' framework adapters (or native styles) to actually differ.
- **Minimal fix:**
  - The adapter owns `translate(resolved) → native` and `read_back(native_file) → effective`. Core compares `read_back` against `resolved` field by field and retains a diff on mismatch.
  - Add a shim framework that clamps `learning_rate` or ignores `warmup_steps`. The run must fail with `CONFIG_EFFECTIVE_MISMATCH`, and the failed run must be retained.
  - In `comparison_payload`, require the adapter identity to differ whenever `framework` is a declared change.
- **Acceptance:**
  - A flat versus nested A/B where both receipts come from native read-back.
  - A clamping-framework run retained as failed, with the diff.
  - A "framework" A/B with identical adapters rejected at plan time.

---

## Medium

### M1. Bradley–Terry is degenerate in the export
- **Where:** `reporting_metrics.py` L94–99.
- **What happens:**
  - BT is fit per single evaluation, which is always the candidate versus one fixture opponent: two nodes. The connected, regularized MM fit in `pairwise_ranking` (`producer_evidence.py` L378–430) is correct, but it never sees a graph.
  - Invalid rows are counted without a panel check, so rows from another panel inflate `invalid`.
- **Fix:**
  - Add a cross-evaluation ranking row over all evaluations in the report closure that share the panel and recipe. Report graph connectivity.
  - Filter invalid rows by panel.
- Until then, R17 should be `partial`, not `available`.

### M2. Paired deltas fail loudly or silently
- **Where:** `reporting_metrics.py` `append_paired_metrics` L104–120, and `paired_summary` (`producer_evidence.py` L342–375).
- **Uncaught error:** `paired_summary` raises `HubError` on key mismatch. `append_paired_metrics` does not catch it, so the whole report aborts. Catch it and emit an availability row (`unpaired_keys`).
- **Silent skips:** when either capture is absent, the function returns without an availability row. Tasks present only on the right-hand side are dropped with no row. Emit `missing_capture` and `task_absent_in_baseline` rows instead.
- **Performance:** the inner loop over `sorted(left_by_key)` for every resampled item costs O(R·N·K). Precompute `item → keys` once.
- **Delta direction:** confirm that the input order is always baseline, then treatment, so the delta is treatment − baseline. Name the direction in the row.

### M3. Inconsistent summary statuses
- `summarize` (`producer_evidence.py` L315–339) reports `insufficient_items` when the primary metric is `None` with two or more items. `paired_summary` uses `undefined_metric` for the same condition; use one status.
- Non-primary rows still export `seed`, `replicates` and `confidence` (`reporting_metrics.py` L75–78), which implies an interval that was never computed. Set them to `None` on those rows.

### M4. Likelihood semantics
- **Tie-break:** argmax takes the first option (L210) and no tie policy is declared. Declare `ties: first_option` or count ties as incorrect.
- **Normalization:** with `normalization: mean`, the softmax over per-token mean log-likelihoods is reported in "nats". That is not a calibrated probability. Label the Brier and ECE results under mean normalization as `score_normalized`, or restrict calibration metrics to `sum` normalization.
- **Unused field:** `prior_log_likelihood` is retained but unused. Either implement the declared prior correction or drop the field from the recipe.

### M5. Observational evaluations cannot be repaired
- **Where:** `Hub.replay` (`service.py` L1126–1173).
- **What happens:** replay requires `checkpoint`, `planned_steps` and related bindings. Observational evaluations of a base or merged model therefore cannot be judge-, extraction- or numerically repaired. They fail with `EVAL_BINDING_MISSING`, whose hint is misleading.
- **Fix:** add an observation branch that binds the subject and suite, with no training bindings.
- **Acceptance:** replay a merged-model observation after a parser fix with zero producer calls.

### M6. Incomplete checkpoints can be merged and observed
- **Merge:** `merging.py` `_parent` does not check that the parent checkpoint is complete, so partial checkpoints can be merged.
- **Observation:** an observational evaluation does not check completeness either, and does not record it in its payload.
- **Fix:** reject incomplete parents unless `--allow-partial` is given, and record `subject_complete` in the payload.
- **Simulation flag:** the merge `JobSpec` (`merging.py` L147–148) omits `simulation=`. It works only because `JobSpec.simulation` defaults to `True` (`execution.py` L119). Pass it explicitly, as the trainer and evaluator do, so that a future default flip cannot silently break merges.

### M7. Resume skips the model-signature check
- `run` (`service.py` L701–898) applies the `model_signature` check (L217) to forks only. A resume against a re-registered model with the same name is not re-checked.
- Apply the same check on resume.

### M8. A7 identity is over-broad
- `implementation_identity` (`service.py` L56–76) hashes `cli.py`, `reporting*`, `review`, `decisions`, `discovery` and `producer_evidence`. A help-text or report fix blocks every resume.
- The restoration hint (L694–699) does name the commit, which is good.
- Restrict the identity to the modules that affect training bytes: training, worker, settings, preparation, the adapter and execution. Record the full-tree digest separately, for information only.

### M9. Inconsistent pretrained-fixture identity
- `observation.py` L28 defaults to `reference-cpu-pretrained@1`. `registration.py` L41–43 allows only `reference-cpu-weights@1`. `initialize` (`service.py` L1305–1314) registers the model without a `checkpoint_fixture` at all.
- Use one constant.
- Separately, note that A9 has no field for real pretrained-weights identity; this is a named migration, not a defect.

### M10. Mix semantics, and a preparation-v2 hazard
- **Where:** `service.py` `mix` L462–505.
- **Weights:** they act as replication factors per prepared example, not as shares, and any weight > 1 requires `allow_repetition`. Document this in DATA_RECIPES, or rename the field to `replication`.
- **Draw order:** duplicates are consecutive (L488–494), so a short schedule prefix sees the same example repeated. Interleave the draws deterministically, for example round-robin by member, then by example.
- **Preparation-v2 hazard:** `examples` are rewritten after `prepare`, with a new `variant_id` and weighted duplicates. The in-progress preparation-v2 independent recomputation and span validation must explicitly handle mix-derived preparations, or it will reject valid mixes. **(verify)** Also confirm that members cannot share a `record_id`: `record_sources` maps each record to a single owner, which would misattribute R05 exposure (`reporting_data.py` L81, L119).

### M11. Hidden recipe defaults change identities
- `materialize` defaults `threshold` to 2 (`materialization.py` L52), and the authored recipe is part of the selection identity. A recipe that omits `threshold` and one with `threshold: 2` therefore yield different selection IDs for identical data.
- The CLI `select --threshold` is a float (`cli.py` L97), so `2.0` versus `2` may also diverge **(verify** that canonical JSON normalizes numbers).
- **Fix:** normalize the authored recipe with defaults filled in before computing identity, and coerce the threshold type.

### M12. Judge cache scaling and dead-end
- `judging.py` L135 calls `store.list("judge_observation")`, a full store scan, for each record. That is O(records × store).
- `len(matches) > 1` raises permanently (L136–137). A nondeterministic real judge, or observations imported from two stores, would leave no way forward.
- **Fix:** index the observations once per call by cache key. On multiple matches, require a declared resolution (`prefer: earliest` or an explicit pin) rather than a hard stop.

### M13. Store-scan scaling (A10)
- `store.list()` is called by resolve, the judge cache, observation validation (`observation.py` L129), reports and `discovery.status` (L63).
- A10's 2 × 2 × 50 scenario is small enough to pass, but `status` reports `scan.seconds`. Record that number in the A10 acceptance, and set a budget it must stay within.
- **Discovery:** with `--release`, runs whose lock is absent from the local index (for example, partially imported runs) are excluded (L71–74), so those failures disappear. Count them as `unscoped` in `attention` instead of hiding them.

### M14. Release-root reports depend on the store
- For checkpoint, model, lock and decision roots, `build_report` (`reporting.py` L453–459) adds *every evaluation in the local store* that touches the subject.
- Two users exporting the same root therefore get different bytes, which conflicts with A6's "deterministic exports".
- Paired deltas come only from comparisons in the closure, so release roots do **not** create uncontrolled deltas. That part is correct.
- **Fix:** record the included evaluation IDs as an explicit root list in the export manifest, and make `--verify` check it.

### M15. The capability table overclaims
- `reporting.py` CAPABILITIES marks these as `available`:
  - **R10:** its receipt is tautological (H8).
  - **R17:** its BT is degenerate in the export (M1).
  - **R18:** `REFERENCE_FAMILIES` (L20) maps safety to classification with match/mismatch classes, so safety rates are never produced by the reference pipeline.
  - **R20:** the default protocol (`evaluation.py` L54–55) contains only nlp, fluency, translation and drift, so code pass@k is never produced either.
- **Fix:** downgrade these to `unit_contract_only` until a reference suite exercises them end to end, or add safety and code tasks to the reference protocol.

### M16. Hard-coded synthetic flags
- `reporting_data.py` L132 (source exposure) and `decisions.py` L39 hard-code `simulation: True`. This errs toward safety today, but real evidence would later be mislabelled synthetic.
- Derive the flag from the closure, as evaluations do.

### Low
- `demo` still uses the ancestry-only `lineage.merge` (`service.py` L1376), not the weighted merge receipt path.
- `training.py` `_request` checks sequence length with `len(input_ids)`, while `plan` uses `row["input_tokens"]`. Use one source of truth.
- `comparison_payload` does not compare effective-configuration receipts across arms; they are equal only transitively. After H8, compare the read-back receipts directly.
- pass@k returns `None` if any item has n < k, with no availability row naming the item.

---

## Status of A1–A11 and Q1

| Gap | Status | Blocking findings |
|---|---|---|
| A1 Mixes and population ablations | **Open** | H1, H2, M10 (draw order, record-id ownership) |
| A2 Authored data recipes | **Open** | H3 (no measured no-rejudging; writes into the source store), M11 |
| A3 Framework A/B | **Open** | H8: no real effective read-back; ignored-field fixture missing |
| A4 Arm decisions | **Open** | H7: data-build target accepted for non-data ablations; `candidate_arm=choices[0]` |
| A5 Checkpoint evaluation and merge | Partial | M5 (no observation replay), M6 (incomplete parents) |
| A6 Release reporting | Partial | M1, M2, M14, M15 |
| A7 Code restoration | Implemented; over-broad | M8: needs a decision before the freeze, because it changes resume behaviour |
| A8 Retained compatibility | Not assessed by running | Requires the 7fc6822 corpus run; the gap rows for legacy bundles exist |
| A9 Registration ancestry | Closed for CPU scope | M9 identity inconsistency; real-weights identity is a named migration |
| A10 Team discovery | Implemented | M13: scan cost and orphan visibility need to be in the acceptance |
| A11 Judge revision/reuse | Partial | Cache keying is correct; H3 and M12 block "zero calls" being *proven* |
| Q1 Shared decisions | **Open** | H7: no supersession check; no reader of the Git file **(verify)** |

## In-progress work: acceptance needed before it counts

- **Gemini rewriting the six human guides.**
  - Each guide's commands must run verbatim against the frozen candidate in a clean checkout.
  - Each guide must cover the new error codes introduced by the fixes above (`PLAN_POPULATION_UNDECLARED`, `DATA_REBUILD_REJUDGE`, `CONFIG_EFFECTIVE_MISMATCH`, `STALE_TEAM_DECISION` with supersession).
  - The guides must not describe R10, R17, R18 or R20 as available unless M15 is resolved.
- **Source agent: repeated report-packet binding.**
  - Two packets from different experiments bound in one export, verified byte-for-byte with `--verify`.
  - A packet whose comparison is absent from the report must be rejected.
  - Packets must be bound to the M14 root list.
- **Source agent: R19 tool and multi-turn receipts.**
  - The receipts must go through `validate_capture` with H6 uniqueness, and through per-turn retry semantics (H5).
  - A truncated multi-turn trace must stay in the denominator.
- **Source agent: R12 optional allocation captures.**
  - Absent captures must produce an availability row, not an omission. This is the same defect as M2.
- **Data agent: preparation v2 span validation and scaffold.**
  - A mix-derived preparation with weight > 1 and rewritten `variant_id` must pass recomputation (M10).
  - A single tampered span must fail `REPORT_TOKEN_SPANS`.
  - The scaffold output must rebuild to an identical selection ID (A2).
- **Data agent: optional upstream generation, scan and replacement capture.**
  - Replaced rows must keep their provenance to the original `record_id`.
  - The decontamination scope recorded on the replacement must flow through H2's recursive check.
- **Private lab matrix, per-act snapshots, maintenance scenario and fresh-model acceptance.**
  - The application, dependencies, evaluator and scenario catalog must be frozen *after* the H-fixes.
  - Each act must save its original grade, transcript and private workspace.
  - Retained acts must be regraded if the evaluator changes.
  - The maintenance scenario must include an H7-style two-store decision reconciliation and an A7 restoration.

## CPU workflows missing relative to the north star

1. **Cross-checkpoint pairwise ranking:** a connected BT graph over a release's evaluations (M1).
2. **Safety and code families in the reference protocol**, so that R18 and R20 are exercised end to end (M15).
3. **Native configuration read-back and a clamping-framework failure path** (H8).
4. **Replay of observational evaluations**, for base and merged subjects (M5).
5. **Reading the team decision from Git** in `recommendation`, `status` scopes and reports (H7).
6. **Rebuild into a scratch store with a no-rejudge producer** (H3).
7. **Population-signature diffs** in `plan` and `diff` output, so a human can see exactly which member, judge, cleaner or scope differs (H1).

## Order of work before re-qualification

1. Fix H1–H8, adding one negative test per finding as listed above.
2. Re-run the full suite and coverage, and record the numbers as the new baseline. The 1081/100% result is historical only.
3. Resolve M15 so that the capability table is truthful before the guides are finalised.
4. Then freeze the candidate and run the Luna/Terra matrix.
