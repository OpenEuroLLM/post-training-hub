**Disposition: not ready to qualify.** I found three remaining high-impact issues. One lets the review verifier report forged evaluation scores as `verified`. One lets experiment-only data reach a `final_training` result through a fork. One leaves the policy behind a "final candidate" label unidentified. The reporting core itself looks sound. Everything below comes from reading the code: I had read-only tools, ran nothing, wrote no plan file, and couldn't run `git` to confirm HEAD is still `6144964`.

**Prior findings.** Rechecked in source: 1 (`service.py:561-624`), 2 (`training.py:104`), 5 (`service.py:519`) and 6 (`service.py:916-927`) are fixed. For 3, the ambiguity hook exists at `service.py:1008`, but I didn't trace how `lineage.py` uses it. I didn't recheck 7, because I didn't reread `agent_lab.py`. I accept the finding 4 disposition (release experiments may reuse an earlier base model; the model home is only an API default).

## Settled core findings

**1. (P0) The packet verifier and report exporter accept a forged evaluation if the run's real evaluation is among its inputs.**
- `_context` (`review.py:209-213`) only requires the run's evaluation to be somewhere in the compared evaluation's ancestry.
- `_validate_repairs` (`review.py:101`) skips any evaluation whose `repair` is `None`. It also replays only the evaluations being compared, so the intermediate evaluations they were repaired from are never replayed (`:116`).
- **Reproduction A (no repair metadata):**
  1. Copy the treatment run's evaluation payload and set `inputs=[run_eval]`.
  2. Set one attempt to `verdict.value=0` and `score=0.0`. The trace hashes don't cover verdict or score, so they stay valid.
  3. Reseal `bundle_id`, `put` the copy, then `hub.compare(baseline_eval, forged)` and `prepare_review`.
  4. `verify_review` returns `verified: True` with the changed `right_mean`, and `build_report` exports the forged scores.
- **Reproduction B (forged intermediate repair):**
  1. Build an intermediate evaluation with forged verdicts and repair metadata `numeric`/`[]`.
  2. Run `hub.replay(intermediate, "numeric", {})`. A numeric replay keeps the parent's verdicts, so the accepted result inherits the forgery.
  3. Replaying the accepted evaluation from its unchecked parent reproduces it exactly, so it passes.

  A forged parent could also flip attempt `status`, which replay skips.
- The existing tests (`test_review.py:365-411`) only call `_validate_repairs` on evaluations that have repair metadata.
- **Fix:** each compared evaluation must reach a run-bound `run.evaluation` through repairs that each replay successfully. A historical step whose adapter is unavailable should only be allowed under an extraction-level descendant, and only if raw output, status, error, finish reason and token counts are unchanged from the root. Anything else should fail with `REVIEW_REPAIR`.

**2. (P1) Final-training eligibility doesn't carry through a fork from a checkpoint trained on experiment-only data.**
- `_lock_admission` (`service.py:125-134`) checks only the current lock's data build. A fork only checks `model_signature` (`service.py:519`).
- **Reproduction:**
  1. Run an ablation lock on data admitted under a Llama override.
  2. Freeze a `final_training` experiment on final-candidate data with the same base model, tokenizer and template.
  3. Run both arms with `parent=<ablation checkpoint>` and `continuation="fork"`. Both arms share the same origin, so the comparison is eligible.
  4. The comparison says `purpose: final_training`, and the review report shows `final_data_candidate: [true, true]`.
- That contradicts NORTH_STAR ("propagate the most restrictive eligibility through mixes and descendants").
- The packet verifier has the same gap: `_validate_run` (`review.py:140-170`) checks neither ancestor admission nor the fork family rule. So a crafted packet with a fork from another model family also verifies.
- **Fix:**
  - When a lock is `final_training`, walk the checkpoint ancestry and require every ancestor lock's re-derived admission to be `final_candidate`.
  - Repeat that walk, and the fork family check, in `_validate_run`.

**3. (P1/P2) A "final candidate" label doesn't say which policy granted it.**
- A review may embed its own policy (`admission.py:263`). The policy ID is only checked for format, so a policy with different content can reuse `dataset-admission@1`.
- **Reproduction:** embed `{id: "dataset-admission@1", allowlisted_licenses: ["CC-BY-NC-4.0"], frontier_model_ids: ["gpt-2"]}` with signoff. The result is `final_candidate: true`, and a final run and comparison pass.
- The sanitized review report gives only `final_data_candidate` booleans (`review.py:265`), with no policy ID or digest. The CLI also prints only "final-training candidate: True".
- The digest is retained in the private assessment, so this is misleading rather than hidden.
- **Fix:**
  - Reject a custom policy that reuses a known ID with different content.
  - Put each arm's policy `id` and `policy_digest` in the review report and CLI summary.
  - Optionally, require `final_training` to use a policy pinned in the repository.

## Reporting (`reporting.py`), possibly still receiving tests

- **Denominators look correct.**
  - The metric denominator is items × samples × (retries + 1). `validate_bundle` (`evaluation.py:159-161`) enforces that same count, and it matches `compare_bundles`.
  - Failed and rejected attempts contribute 0 while their score stays null.
  - A declared task with no items gets a null mean plus a gap row.
- **Telemetry is bound exactly** to committed steps and per-attempt token counts (`training.py:174-175, 192-212`).
- **The privacy allowlist (`_label`) and CSV/LaTeX escaping look adequate.**
- The exporter inherits finding 1 through `_context`. Otherwise I found no report-specific blocker.
- Minor: resumed lineages produce several `training.csv` rows with cumulative totals. R09 warns against summing them, but the `rules` block doesn't.

## Locations and import

- Location descriptors are typed, have no credentials, require a full commit (Hugging Face) or `version == packet_id` (internal), and always return `locations_verified: False`.
- Import checks that artifact identities are unchanged.
- I found no issue in either.

## Scope limits

- Read in full: `review.py`, `admission.py`, `service.py`, `reporting.py`, the relevant parts of `training.py` and `evaluation.py`, the admission and report-requirements docs, and the review and admission tests.
- Not reread: `agent_lab`, `lineage`, `store`, `catalog`, `sampling`, `consumer`, `worker`, CLI rendering, `PROGRESS.md`, or full test and coverage traceability.
