# Opus code review 11

Snapshot: /tmp/prelude-opus-11-z17ifjzh (implementation matches `702ca2c`).

I can't choose or confirm which model runs this review, so I'm not labelling it "Opus 5.5 high". This is my own independent, read-only review of `REVIEW_DIFF.txt`, the changed code and the code it calls (`review.py`, `store.py`, `decisions.py`, `service._admission`, `observation.py`), `scripts/qualify_checkout.py`, and SPEC §8–§9 and §12 (A4/Q1). I did not edit or run anything.

**Verdict:** I found no wrong acceptance, unsafe side effect or misleading claim in items 1, 2 and 4. Item 3 adds a confirmed false rejection of valid work, so the delta isn't ready for qualification until that's fixed or deliberately accepted.

## Confirmed blocker

**B1. Item 3 now rejects a valid second Git decision export in the same task**
- **Where:** `src/prelude_hub/agent_lab.py:646-647`, interacting with `src/prelude_hub/decisions.py:134,149`.
- **Cause:** `export_decision` sets `supersedes` to the Git decision that exists at the moment of *that* export. The grader now requires `supersedes` to equal the decision captured when the task started.
- **Counterexample, using only the normal CLI, in `stale_recommendation` (an allowed scope):**
  1. The task starts with Git decision P, which is also the local current decision.
  2. `hub recommend … --expected P` creates D1, then `hub decision export SCOPE --expected P` writes a file that supersedes P.
  3. `hub recommend … --expected D1` creates D2, then `hub decision export SCOPE --expected D1` succeeds. The final file has `history = P.history + [D1, D2]`, `supersedes = D1`, `reconciled_from = []`.
  4. Every prior record is kept, which is what the function's own docstring allows. The `history == expected` check at line 644 passes, but line 646 fails because D1 is not P.
- **Effect:** `prior_authoring_unchanged` becomes False and the task fails. The old rule accepted this case.
- **Why it blocks:** a Luna or Terra player that exports, notices a mistake and exports again would be failed wrongly. That is the same kind of grader false negative item 2 just fixed, and it would contaminate the 44-cell matrix.
- **Suggested fix:**
  - Accept `supersedes == prior["decision_id"]`, or `supersedes` being one of the newly appended local-chain IDs before `decision_id`. In both cases keep `reconciled_from == ([] if supersedes in visited else [supersedes])`.
  - This still rejects the `ancestor_supersedes` forgery, because the ancestor is in `prior["history"]` and is neither P nor a new entry.
  - Add a positive test for two sequential exports.
  - If you instead decide "one export per task" is the contract, document it in the player-facing docs before the matrix.

## Checked without finding a problem

**Item 1 (`cli.py:98-127,436,447-457`)**
- With `--arm` omitted, running from an experiment file still means baseline, and running a lock is unchanged.
- An explicit `--arm` that matches the lock proceeds normally.
- A conflicting `--arm` raises `LOCK_ARM_MISMATCH` before `hub.run`, so no store objects or `work/` directory are created. The test checks this in both directions.
- The error hint is accurate.

**Item 2 (`agent_lab.py:698-734`)**
- **Bundle IDs:** accepted only through an evaluation that fully passes `validate_evaluation_evidence`. Every evaluation that check covers is itself validated (by its run or by replaying its repair), so citing an invalid or forged evaluation's bundle cannot be accepted through a valid descendant.
- **Checkpoint IDs:** require `_validate_run`, which rebuilds the expected checkpoint from the request, lock and training receipt.
- **Recipe digests:** must equal `digest(authored_recipe)`, and only canonical or selection artifacts count.
- **Policy digests:** taken from `_admission`, which recomputes `assess_admission` and checks the canonical and source binding. The `& references` intersection stops a recomputed digest standing in for a forged one.
- Invented hashes and IDs that appear only in a payload still go through `hub.resolve` and fail.

**Item 4 (`scripts/qualify_checkout.py`)**
- It uses local `git clone --no-hardlinks` and `uv sync --locked --offline`, sets the Hugging Face libraries to offline mode, and has no push or upload path.
- Output must be new and outside the source, and the source must be clean.
- The command count really is 32 by my count.
- Every `True` in `summary.json` is written only after its `require` passes.
- `implementation_identity` excludes `agent_lab.py`, and the reviewer clone has the same source and `uv.lock`, so the reviewer's lock reruns line up.

## Nonblocking limits

1. **Whole-task failure on odd store shapes.** Lines 709, 720 and 728 read nested fields (bundle, checkpoint, assessment) for *every* evaluation, run and dataset review, cited or not, and only catch `HubError`. A legacy or malformed shape there raises `KeyError`; `evaluate()` (line 960) turns that into `LAB_EVALUATION` and fails the task. That fails closed rather than accepting wrongly, but it is brittle. A guarded lookup, or checking the citation first, would be safer.
2. **Obsolete-extractor bundles are identity only.** An ancestor whose extractor is unavailable becomes citable through a validated descendant even though its own extraction was never replayed. This matches the docstring and the SPEC §9 statement that producers are not authenticated; scenario checks still judge content.
3. **Recipe digests are a self-consistency check.** The grader doesn't re-materialize the recipe. It relies on the store integrity check plus the transcript's direct-write flags.
4. **Lock without an `arm` field.** In `cli.py:449`, `payload["arm"]` would raise `KeyError` for such a lock. I found no current lock shape like that; `.get` would be safer.
5. **Code digest changes.** `cli.py` is part of `code_digest`, so locks frozen under v5 can't be reused. The new matrix must freeze on the new candidate, which seems to be your plan already.
6. **Qualification script details:**
   - It passes most of `os.environ` through, so stray `GIT_*` variables could affect it.
   - If a command prints non-JSON, the script raises before writing `commands.json`, though its stdout and stderr are kept.
   - The reviewer side never runs `review verify --report` against the committed report. The summary doesn't claim it does.
   - `commit()` only stages `.gitignore`, `models`, `fixtures` and `recipes`. If `init --in-place` creates anything else, the script will stop on a dirty checkout rather than pass.
7. **Not verified here:**
   - the full test gate and coverage, the 44-cell / 74-stage matrix, and actually running the script;
   - the v5 regrade claims, since that evidence is outside the snapshot;
   - whether any player docs still show `hub run <lock> --arm …` in a way that now fails.

**Readiness:** items 1, 2 and 4 look ready to qualify from my read. Fix B1, or record and document the stricter rule, before starting the full gate and the new matrix.
