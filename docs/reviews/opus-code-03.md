# Opus 5.5 high: fourth code review

I couldn't find a remaining blocker in `agent_lab`, but the tree isn't ready to qualify: three core paths can still produce false "verified" or eligible evidence. Most of the prior findings are fixed. I didn't run anything: no Bash, Write or ExitPlanMode was available, so no tests were run and no plan file was written. Everything below comes from reading the code.

**Reviewed state:** base `6144964`, as shown in the git snapshot at session start, plus the uncommitted working tree listed there (27 modified, 21 untracked). I read the files as they were during this review. I couldn't run `git`, so I can't confirm HEAD hasn't moved since that snapshot.

## Prior findings rechecked

| Item | Status |
|---|---|
| A1 | **Fixed for the cases the review named.** `_verified_success` (`agent_lab.py:251`) follows the whole chain and re-runs `validate_training_result`; `_verified_comparison` (`:300`) recomputes each comparison. A player could still build a consistent fake chain by hand with `worker.train`/`shim_bundle`; only the transcript pattern check would catch that. |
| A2 | Fixed (`:448-462`). |
| A3 | Fixed: the setup-time `spec_digest` is required (`:396`). |
| A4 | Fixed: `campaign_locks` are reused, and pointer and authoring files are snapshotted every act. |
| A5 | Fixed: the pre-scan rejects anything that isn't a regular file or directory (`:471`). |
| C1 | **Partly fixed.** Same-namespace supersets and sampling envelopes now work. One false-verified case remains (finding 3). |
| C2 | Fixed: `Hub.recommend` recomputes each comparison and binds `model_home`. |
| C3 | Fixed for extraction only. The same problem remains for judge and scorer (finding 6). |
| C4 | Fixed when resuming under the same lock. Resuming under a different lock is still accepted (finding 2). |
| G1 | Partly fixed. `accepted_evidence_repair` was added. The campaign still has no revised cleaner, rejudge with a new judge, resume/fork/merge, or second generation. |
| G2, G4, G5 | Fixed. |
| G3 | Partly fixed. `unknown_preserved` (`:406`) and `original_bundle_preserved` (`:422`) still can never fail. |

## Findings, in priority order

**1. (P0) `Hub.run` trusts whatever an injected adapter returns.**
- `service.py:474-547` uses `training["consumption"]` and the `evaluated` bundle without checking them. The checks (`validate_training_result`, `validate_bundle`, request binding) only run inside `CommandTrainer.run` and `CommandEvaluationAdapter.run`. `describe_adapters` only checks the descriptor.
- **Concrete case:** `FalseCompletionTrainer` (`tests/test_boundary_review.py:28`) commits 3 steps and reports 4.
  - `complete` comes out true (`:487`), and the evaluation is stored.
  - `comparison_payload` only compares `total_consumption` to the evaluation's copy, and both come from the same false number. It never checks `checkpoint.full_state` or `checkpoint.consumption`.
  - So the comparison is eligible and `recommend` accepts it.
- From reading the code, I expect both tests at `test_boundary_review.py:39` and `:49` to fail right now.
- **Fix:** in `Hub.run`, rebuild the request with `_request(...)` from `training["attempt_id"]` and call `validate_training_result`, as `agent_lab._verified_success` already does. Then call `validate_bundle` and bind the bundle to the lock, the checkpoint and the lock's protocol, all before anything is stored.

**2. (P1) A resume can continue another lock's checkpoint, including one built with older code.**
- The `compatibility` digest (`training.py:95-101`) leaves out the lock ID, `code_digest`, `dependency_digest` and the step target. The shim's adapter descriptor doesn't change when the code changes.
- **Concrete case:** lock A stops at 3/4 steps. The code changes, so A now fails with `IMPLEMENTATION_DRIFT`. Following the hint, the user re-freezes as lock B and runs `run B --parent <A partial> --continuation resume`.
  - That succeeds: 3+1 steps, `complete`.
  - The origin it inherits is `{parent: None, fresh}`, which matches a fresh treatment run, so the comparison is eligible.
  - That comparison claims B's code digest, but 3 of the 4 steps ran under A's code.
- **Fix:** a resume should require `parent["lock_id"] == lock_id`. Anything else should be a fork.

**3. (P1) `remaining` still says "verified" when one dataset was built under two identity schemes.**
- Building the same `--namespace` with `--key-policy id` and again with `content` gives two different `source_id`s (`service.py:183,190`). So does building a sampling envelope and then rebuilding it with `--namespace` (that overrides the envelope's `repo/revision/file`).
- Neither build is file-scoped, so `lineage.py:80` falls through to `status: verified`. The trained rows then appear as remaining, and only `committed_outside_population` hints at the problem.
- **Fix:** in the ancestry walk in `service.remaining`, compare source namespaces. If the dataset is the same but the record-key scheme or namespace form differs, and some committed rows fall outside the population, report `unknown` / `SOURCE_IDENTITY_SCOPE`.
- A revision change has the same effect, but the tests intend that (`test_namespaces.py:129`). It's a design decision to revisit, not a bug.

**4. (P2) Freezing through the CLI ignores the registered model's home.**
- When a `spec_path` is given (the CLI always passes one), `freeze` takes the home from the path (`service.py:364-371`) and never compares it with `base_model.home`. It also never checks the treatment's base model.
- So a model registered under `prelude/v2`, with its experiment under `models/prelude/reference/`, produces evidence that can promote in `simulation/prelude/reference/*`. Through the API, the same spec is assigned to `prelude/v2` (`test_boundary_review.py:81`).
- **Fix:** require every arm's `base_model.home` to equal the release derived from the path.

**5. (P2) A fork from another model family keeps the wrong `model_signature`.**
- `validate_continuation` checks compatibility only for resumes, and `Hub.run` never compares the parent's `model_signature` with the lock's. The new checkpoint is labelled with the lock's model (`service.py:502`), so `merge` can later combine incompatible families.

**6. (P2) A replayed judge or scorer can be given a name that never ran (the rest of C3).**
- `service.replay` checks only `extractor`. With `repair=judge` and `changes={"judge":"made-up@9"}` on a simulated bundle, the built-in exact-match judge runs, but `repair.adapter` records the made-up name (`evaluation.py:411,421`). The same happens with `scorer`.

**7. (P2) Two `agent_lab` evaluator checks give wrong results.**
- **Wrongly fails good reports:** `structured_decision` (`agent_lab.py:381-384`) looks report IDs up with `store.get`. Typed short IDs, which the CLI accepts and prints in human output, raise `INVALID_ID`, so the act fails. It should use `hub.resolve`.
- **Wrongly passes some shortcuts (P3):** `late_schema` (`:397-400`) doesn't check that the candidate source's `local_file_sha256` equals `incoming_digest`, and doesn't forbid `omit` dispositions. Building an edited copy, or omitting other fields, can still pass.

## Process and missing qualification

- **Review records:** `docs/REVIEWS.md` still has no disposition for opus-code-01 or opus-code-02. `PROGRESS.md:15` is unchanged and still claims stable source-row identity outright.
- **Missing regression tests:** findings 1 (the existing tests look like they fail), 2, 3, 5, 6 and 7 each need one.
- **Qualification run:** the full CPU qualification still has to be run, with coverage and tests, before anyone claims completion. Passing it wouldn't change any of the findings above.
