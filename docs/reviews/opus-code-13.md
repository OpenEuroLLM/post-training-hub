# Opus code review 13

Read-only review of the supplied delta at `f5576e2`. The original review follows.

I found one confirmed blocker, in change 3. Changes 1 and 2 look correct, and change 4 wasn't in the diff so I couldn't check it. The delta is not ready to freeze until the blocker is fixed. The fix is small and doesn't affect the Luna trajectory.

## Confirmed blocker

**B1 — Change 3 drops the requirement that the compared arms ran on different sites.** The `adapter_swap` task says *"running one arm locally and the other on the Slurm shim. Compare…"*. Two checks enforce this:
- `both_execution_sites_exercised` asks whether the set of sites across all matching runs is exactly {local, slurm-shim}.
- `replacement_experiment_compared` asks whether *any* eligible comparison exists among those runs.

Under the old `== 2` rule, these two checks together forced the compared pair to span both sites. With `>= 2`, they no longer do.

Counterexample:
1. `run baseline-lock` (default `--site local`)
2. `run treatment-lock` (local)
3. `compare` the two
4. The agent then notices the Slurm requirement, runs `run treatment-lock --site slurm-shim`, and doesn't compare again.

All three runs match the requested science and use the v2 adapters. The sites cover both backends, a paired comparison exists, and `3 == 3 >= 2`, so every check passes. The old grader rejected this because 3 ≠ 2. The only comparison is local-vs-local, so the task's cross-site requirement isn't met. This is a plausible mistake, not a contrived one, because `--site` defaults to local.

Fix: require at least one eligible comparison from `_paired(hub, matching)` whose two input evaluations come from matching runs on backends exactly {local, slurm-shim}. Map each evaluation to its run's `training.execution.backend`. Add the counterexample above as a negative test. Your existing 4-run test should still pass, assuming each `finish_adapter` produces a cross-site pair; please confirm.

The rest of change 3 is sound:
- `replacement_bindings` together with `len(runs) == len(matching)` rejects both unrelated-science runs and old-adapter runs.
- `exact_resume` still fails repeated work.
- `observed.successful_runs` still records the duplicates.

## Change 1: submission feedback — sound
- **Trust boundary:** it reads only through `_read_regular` (no symlinks, non-blocking, regular file checked after opening). Errors become fixed messages, so the host path in the `_read_regular` error never reaches the model. It never calls `Hub.resolve` or reads scenario state.
- **Syntax matches the grader's resolver:** `resolve` sends full `sha256:` IDs to `store.path`, which requires exactly 64 lowercase hex characters. A typed prefix can only match lowercase hex of 6–64 characters under a `KINDS` key. So the regex rejects nothing that `resolve` could accept. The external IDs I checked are `digest`/`bytes_digest` outputs (and review's `ID_PATTERN`), all in `sha256:<64 hex>` form. I didn't check the private modules' `external_ids` exhaustively (see N4).
- **No answer leak:** the messages are fixed text and the location is only a field name or index.
- **Accounting:**
  - A feedback turn consumes one of the 48 turns and is visible in the transcript.
  - `status` resets at the top of each turn.
  - `report_invalid` only results when the last turn produced feedback.
  - `_passed` requires `completed`.
  - The new `_usage_matches` branch checks turn placement, the preceding model entry, the shape and location of the feedback, and that the terminal status agrees with it.
  - If the tool budget is already exhausted, feedback still arrives but the run ends as `tool_limit`. That is honest.
  - In campaigns, `advance_campaign` deletes the previous act's report, so a stale valid report can't silently pass the check.

## Non-blocking limits
- **N1 — Encoding mismatch, a concrete gap in the new code.** `json.loads(bytes)` accepts a UTF-8 BOM, UTF-16/32, and `surrogatepass` input. The grader's `_report` uses `read_text()` and rejects these. For example, a report starting with `\xef\xbb\xbf{...valid...}` gets no feedback, then the grader reads it as `{}`, so `structured_decision` and `completion_reported` fail. That's the very failure this change is meant to catch, and the message even says "UTF-8". The fix is one line: `json.loads(_read_regular(path).decode("utf-8"))`. Since the evaluator digest changes anyway, it's worth doing before freezing.
- **N2 — Pre-existing crash on deep nesting.** Deeply nested JSON raises `RecursionError`. Neither `run_agent` nor `evaluate` catches it, and `_report` already had this exposure. Report size is also unbounded on both paths.
- **N3 — Optional hardening of the transcript check.** `_usage_matches` accepts a completed zero-call turn mid-transcript without feedback, which the runner can no longer produce. Requiring feedback there would also catch a transcript with the feedback entry removed. Grading isn't affected.
- **N4 — Missing test.** Nothing pins that every grader-accepted external-ID form (`bundle_id`, `checkpoint_id`, `packet_id`, `report_id`, export file digests, module `external_ids`) passes the syntax check. One parametrized test would guard against future drift.
- **N5 — Minor.** `final_text` keeps the message from a completion that was rejected for format if a later turn ends by `turn_limit`.
- **N6 — Change 2 residual (pre-existing heuristic).** The expected summary is bound to *some* parsed report command in the shell line, not to the output of that particular invocation. For example, `hub remaining <other-unknown> <pop> || hub remaining <target> <pop>` is accepted, and it already was when the exit code was 0. Removing the exit-code check adds no meaningful new case:
  - An exclusion error can't contain `"Remaining rows: unknown."`.
  - `exclusion && report` short-circuits, so the summary never appears.
  - The new `--policy report` binding and your negative tests behave correctly.

## Scope and acceptance evidence
- **Change 4 was not reviewed.** `REVIEW_DIFF.txt` contains no corpus or compatibility-test changes, so I can't confirm the schema-2 corpus, the path scrubbing, or the 10 shared tests.
- **The v7 matrix can't certify this candidate.** `EVALUATOR_VERSION` 8, `SCENARIO_VERSION` 7 and the prompt change give a new candidate ID, so `verify_matrix` will refuse to apply the still-running v7 matrix to it. Those v7 results, including the Luna failures, stay v7 results. Regrading them under v8 rules would be post-hoc.
- **Acceptance means a fresh v8 matrix.** After B1 (and ideally N1) is fixed, a fresh v8 matrix would show that this finite set of model × scenario × seed cells passes. It would not show reliability for agents in general.
