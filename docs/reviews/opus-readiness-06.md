# North-star readiness audit of `post-training-reference` (HEAD 31262ab plus the current working tree)

**Verdict:** the CPU reference is not complete. The code passes its tests, but the north-star loop (vary any one choice → run → compare → decide → report → hand off → maintain releases) only works end to end for one kind of change: swapping a judge on a single source. Below are 11 gaps that shims can test, the evidence that would close each one, and a separate list of genuine deployment limits.

I only read files; I made no writes and ran no tests. I couldn't save a plan file because no write tool was available in this session.

**Correction needed:** `docs/PROGRESS.md:7` says "implemented and qualified", and `:111` says "The north star has been checked against this completed CPU scope". Both should be reworded to "code-qualified; workflow acceptance incomplete" until the items below are closed.

**Working tree is ahead of the docs.** `agent_lab.py:57-58` is at scenario/evaluator v4 and `lab_data.py` adds `data_revision_campaign` (`cleaner_rebuild`, `source_redelivery`, `judge_revision`), while the docs still describe v3. I treated these as in progress, not implemented.

## Strong prior evidence to keep
- Strict bounded parsing and the 34/48 + 48/48 Propella sample coverage, with access failures stated explicitly.
- Real CPU tokenizer/mask tests, plus the pinned Prelude tokenizer/template/TRL qualification (6 cases).
- Content-addressed store, compare-and-swap decisions, unique attempts, `simulation` carried through descendants.
- Exact cumulative resume semantics; resume vs. fork distinction; admission eligibility following checkpoint ancestry.
- Review packet prepare/verify/import with honest `producer_authenticated: false`.
- Report export with explicit gaps and synthetic-telemetry labelling.
- 1,081 tests at 100% statement and branch coverage.
- Live Luna/Terra trials whose failed grades are preserved rather than relabelled.

None of this needs redoing. The gaps below sit above these layers.

## A. Gaps that block a complete CPU reference (all testable with shims)

**A1. Multi-source mixes and data ablations other than a judge swap.**
- Evidence:
  - `hub build` takes one file, `select` takes one canonical population (`service.py:343`), and there is no mix concept anywhere in `src/` beyond one admission field name (`admission.py:23`).
  - `plan` rejects arms with different populations (`DIFFERENT_POPULATIONS`, `service.py:404`). So "old cleaner vs. new cleaner", "drop source X" and "reweight" can't be frozen at all.
  - That rule comes from D08, which is about judge ablations, but it is applied to every data change.
- Acceptance:
  - Build a weighted mix from ≥3 sources, using bounded real samples from ignored storage plus synthetic fixtures.
  - `plan` shows per-source rows, tokens and shares, keeping scheduled exposure separate from capacity.
  - Admission takes the most restrictive outcome across sources: one Llama-derived source blocks `final_training`.
  - A cleaner-change ablation and a drop-one-source ablation both freeze, run and compare.
  - A judge ablation still enforces the same pre-judge population.
  - The report's per-source exposure table (R05) is populated, and `remaining` works per source namespace.
- Relevance to the in-progress `cleaner_rebuild` act: as things stand it can only replace data and rerun. It can't compare old vs. new cleaning.

**A2. The data recipe isn't authored in Git.**
- Evidence:
  - The source, adapter, mapping, cleaning, judge, threshold and review choices are CLI flags and loose JSON files.
  - The experiment YAML then holds pasted hashes (`WORKFLOWS.md:236`, "Paste the returned build ID").
  - Backtracking means re-running build, select ×2 and pasting two hashes. A reviewer reading the PR sees only `data_build: sha256:…`, not "cleaning rule X changed".
- Acceptance:
  - A flat, committed data spec rebuilds to the identical selection ID.
  - A one-line cleaning change appears as a one-line Git diff.
  - `plan` reports the population and accounting change.
  - `review verify` can confirm the rebuild from the committed spec plus the packet.
  - Whether the experiment names the spec path or the build records the spec digest is a design choice; either is fine if it stays flat with no inheritance.

**A3. Swapping frameworks from authored config.** The flat adapter config is already in progress; it also needs to cover:
- **Framework A/B as an arm difference.** Today adapters are injected once per `Hub` (`service.py:93`), are absent from `ARM_FIELDS` (`config.py:83`), and must be equal in both arms (`"adapters"` in `service.py:795`). A framework A/B is structurally impossible.
- **Something real to translate.** A recipe is only `name` + `allow_repetition` (`registration.py:17`).
- Acceptance:
  - A committed flat file selects the trainer/evaluator with no Python.
  - Two shim frameworks with different native config shapes translate a small explicit hyperparameter set (e.g. lr, batch, sequence length, packing).
  - Each shim echoes what it was given, what it resolved and what actually took effect (R10).
  - A fixture where one framework clamps or ignores a field fails and the failure is retained.
  - An `adapter` A/B ablation runs and compares.
  - `ADAPTER_DRIFT` still fires on reruns.

**A4. Recommendations can only name a data build.**
- Evidence:
  - The target is resolved as kind `selection` (`service.py:936`) and must appear in `data_builds` (`store.py:291`).
  - For recipe, steps, seed, base-model or adapter ablations both arms share the build, so the decision can't say which arm won.
- Acceptance:
  - A recipe ablation promotes the treatment, and `hub recommendation` shows the winning arm's lock/checkpoint and the changed field.
  - Data-ablation decisions and existing decision histories still read correctly.

**A5. Evaluating any checkpoint, and merge as a real step.**
- Evidence:
  - The evaluator is only called inside `run` (`service.py:666`).
  - `merge` only records ancestry (`lineage.py:151-178`) and can't be a parent (`MERGE_RUNTIME_UNAVAILABLE`).
  - So there is no base-model reference evaluation, no evaluation of a merged model, and no re-evaluation of an old release on a newer suite.
- Acceptance:
  - `evaluate CHECKPOINT --suite` creates a new attempt bound to that checkpoint.
  - A merge worker subprocess emits a method/coefficients receipt (R09), and the merged checkpoint can be evaluated and forked.
  - Evaluations that aren't paired stay observational: they never become controlled comparisons (E04 unchanged).
- Relevance to the in-progress resume/fork/merge scenario: it must exercise evaluating the merge, or "merge" stays ancestry-only.

**A6. Release-level report.**
- Evidence: `hub report` only accepts comparisons (`reporting.py:302`). The D4.1 tables describe a release's stage DAG and its chosen checkpoints, not only paired ablations.
- Acceptance:
  - Export a report from a release scope or decision chain: stage lineage, per-stage budgets and recipe-as-it-took-effect, the merge receipt, and the chosen checkpoints' evaluations.
  - No deltas across uncontrolled pairs; availability rows R01–R24 present.
  - Depends on A4 and A5.

**A7. Recovering code pins for long-lived work.**
- Evidence:
  - `code_digest` hashes every module except three (`service.py:58-62`), including `cli.py`, `reporting.py` and `review.py`. A teammate's help-text fix therefore blocks every in-flight resume.
  - The lock records no Git commit (only the review packet has `source_checkout`), so "restore the pinned checkout" can't be acted on.
- Acceptance:
  - Script the journey: freeze and run partially at commit A; land an unrelated CLI change at commit B; resume at B fails with a hint naming commit A; a worktree at A resumes successfully and stays comparable.
  - Write down which modules count as scientific code.

**A8. A compatibility corpus for retained v1 artifacts.**
- Evidence: `AGENT_RESULTS.md:197-200` records an earlier comparison rejected by newer code (`REVIEW_COMPARISON`). The v1 contract changed without a version bump, which violates `OPERATIONS.md:35-48`.
- Acceptance:
  - A small committed synthetic store/packet set from qualified commit 7fc6822 and from the final candidate.
  - Tests confirm `verify`, `report`, `remaining` and decision history either still work on it or fail with a named migration path.
  - Any change to a v1 payload requires a new version.

**A9. Model registration can bypass the license/Llama ancestry check.**
- Evidence: `checkpoint_fixture` is free text (`registration.py:36`). Registering a checkpoint's weights as a new base model drops its ancestry, so ancestry-based admission and `remaining` stop following its history.
- Acceptance:
  - Either registration binds a checkpoint artifact and inherits its admission ancestry, or it is restricted to pretrained models and fork is the only route from trained weights.
  - A test shows a v2 model derived from a Llama-ablation checkpoint can't enter `final_training`.
- This adversarial case belongs in the in-progress registration scenario.

**A10. Bounded, scoped status** (in progress).
- Evidence: runs are listed in content-hash order (`store.py:230`), so the human view's `runs[-20:]` (`cli.py:509`) is an arbitrary 20, not the latest.
- Acceptance:
  - With ≥2 releases × 2 users × ≥50 runs, status filtered to a release or experiment lists newest first.
  - Failed and unresolved runs are never hidden by the limit.
  - JSON output pages; scan latency is recorded.

**A11. Data-side judge identity and reuse.**
- Evidence:
  - `--judge` only accepts `judge-a`/`judge-b` (`cli.py:84`).
  - `select` recomputes annotations every time (`service.py:352`), contrary to D07's "retained verdicts can be reselected without rejudging".
  - Decontamination checks against a hard-coded string (`service.py:357`), not the registered suite's items.
- Acceptance:
  - An authored judge identity (version, rubric, prompt digest).
  - Changing only the threshold reselects with zero judge calls; the shim counts invocations to prove it.
  - A defect in parsing judge verdicts is repaired from the retained raw verdicts.
  - `plan` flags a mismatch between the decontamination scope and the eval suite.
- Relevance to the in-progress `judge_revision` act: it must introduce a new judge identity, not swap between a/b.

## B. Decision needed from you
**Q1. Recommendations across clusters.** Decision pointers live only in each state root, and `review import` deliberately doesn't install them. With one store per cluster, two users can both "promote" in the same scope without ever conflicting. The north star calls for multiple clusters, so this needs a decision. One option is committing scoped decision records to Git, where two people deciding the same scope would collide as a merge conflict, which is the outcome you want here. The other is to declare one authoritative state root per release. Either way it needs a test with two state roots.

## C. Deliberately out of scope for the CPU reference (state and leave)
Garbage collection / retention tooling, a discovery index beyond measured scale, authenticated producers. Each needs only a written note.

## D. Genuine deployment qualification limits (not CPU blockers)
- Real GPU/framework execution and convergence.
- Real Slurm/Apptainer and filesystem semantics (`flock`, `rename`) on NFS/Lustre.
- Packing inside the trainer.
- Real judge, language-ID and near-dedup quality.
- The 11 historical and 3 restricted sources.
- Merge numerics.
- GPU cost accounting (R12).
- oellm-eval runtime hooks.
- Durable remote retention.
- Historical D4.1 measurements.

## E. Acceptance sequence and evidence
1. **Close A1–A11 with contract tests**, each traced in `TEST_MATRIX.md`, keeping 100% statement and branch coverage.
2. **Extend the clean-checkout script** with these journeys:
   - cleaner backtrack via committed spec → ablation → decision;
   - framework A/B from flat config;
   - recipe ablation promotion;
   - merge → evaluate → fork;
   - v1 maintenance resume after `main` has moved;
   - v2 from v1 checkpoint;
   - release report;
   - two users × two releases.
3. **New-human walkthrough** using only the README and WORKFLOWS docs, with friction recorded. Then Opus 5.5 high and Gemini 4 Neon high reviews, with dispositions in `REVIEWS.md`.
4. **Freeze one candidate**, then run the full Luna/Terra matrix (all scenarios × both models, fresh sessions, one application digest):
   - Record the original grade for every trial.
   - Any grader correction keeps the original grade and re-grades every retained trial under the corrected evaluator.
   - No coaching.
   - Each new scenario also has a scripted forged-success case that the grader rejects.
   - Capability changes alter `code_digest`, so running the matrix before step 1 would just have to be redone.
5. **Update `QUALIFICATION.json`, `AGENT_RESULTS.md` and `PROGRESS.md`.** After acceptance, root handles the branch replacement and push to `OpenEuroLLM/post-training-hub`. `qualification/.venv` is already ignored by the `.venv/` rule.
