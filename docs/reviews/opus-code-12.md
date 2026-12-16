# Opus code review 12

Snapshot: /tmp/prelude-opus-12-jjzwknpb.

**Not ready for the final freeze yet.** I found one confirmed false rejection that this delta introduces, in item 2. I found no false acceptance or hidden budget/side-effect error in items 1, 3, 4 or 5. I only read code and ran nothing, so the 1901 tests, coverage and the new focused tests are taken from your report, not checked by me.

## Blocker

**N1. The human-readable `remaining` query is now rejected when the command redirects output** (`agent_lab.py:539-567`, `_remaining_target`)
- **Cause:** the new code passes every token of the command to the strict CLI parser, so shell redirection tokens now cause an `unrecognized arguments` error. The old code only looked at the two operands after `remaining` and ignored anything trailing.
- **Counterexample:** in `coarse_remaining` (standalone, and act 6 of the campaign), the player runs `hub remaining ckpt:<12hex> canonical:<12hex> 2>&1`.
  1. Exit code is 0 and stdout contains the exact unknown-status summary.
  2. `_shell_commands` splits the command at the `&` in `2>&1`, giving `[hub, remaining, ckpt:…, canonical:…, "2>"]` and `["1"]`.
  3. The parser fails on `2>`, the error is swallowed, and the function returns False.
  4. `evidence_queried` becomes False and the cell fails.
- **Old behaviour:** the previous lexer produced the same `"2>"` trailing token, and the old code accepted the command anyway.
- **Same failure for:** `… 2>/dev/null`, and `… > out.txt; cat out.txt`.
- **Scope:** `--json` queries are unaffected, because that path compares the parsed JSON regardless of the command. `merge_remaining` is unaffected, because `_query_observed` still uses its own tolerant parsing.
- **Why it blocks:** this is a regression from accepted behaviour, not just a limit of the shell heuristic. LLM players append `2>&1` very often, so it would contaminate the matrix.
- **Narrow fix:** in `_remaining_target`, cut each argv at the first token matching `^\d*[<>]` before parsing. Neither `<` nor `>` can appear in a valid ID or option here. A redirect placed earlier in the command would still be rejected, which errs toward rejection. The exact-output comparison still guards against stdout that was redirected away.
- **Tests to add:** `2>&1`, `2>/dev/null`, and `> f; cat f` as positives.

## Should fix in the same function (confirmed, low probability)

**N2. An abbreviated help flag crashes the grader.**
- `--h`, `--he` and `--hel` are not filtered, and the CLI parser accepts abbreviations, so each one triggers help.
- Help prints to the grader's stdout and raises `SystemExit(0)`. Neither `_remaining_target`, `evaluate()` nor `run_cell` catches that.
- **Example:** `hub remaining --he | head -1; hub remaining <ckpt> <pop>`. The output contains the summary and the exit code is 0, so the grader reaches the parse and crashes.
- **Effect in the matrix:**
  - That cell's `report.json` is never written.
  - When `pool.map` re-raises the exception, `run_matrix` exits with status 0 without writing `summary.json`.
- **Fix:** also catch `SystemExit` (or override `exit` on a grader-only parser), or skip any token that is a prefix of `--help` and at least 3 characters long.

## Checked without finding a problem

**Item 1 (supersedes)**
- `prior_heads = {P} ∪ (visited − retained − {current})` accepts every real `export_decision` sequence I traced:
  - P → D1 → D2, in the order export, recommend, export.
  - The reconcile path, where P is not in the local chain.
  - An export at a local-only head that existed before the task, followed by a later export.
- `history == expected` still holds because the local chain is linear, so the D1 entries come before the D2 entries.
- It rejects an older captured ancestor, the current head, and invented IDs.
- **Accepted limit:** a hand-edited `supersedes` pointing at an intermediate entry that was never exported, or back at P, would pass. Without Git history this is self-consistent evidence, not authentication.

**Item 2, apart from N1 and N2**
- Removing `--json` and the global options matches `main()` exactly: first occurrence only, `--flag=value` rejected the same way, and a missing path raises `HubError`.
- Accepting any valid `--policy` is safe. A non-report policy either fails on unknown status (exit 2) or produces a different count line whenever its result differs, so exact text matching still holds.

**Item 3 (`merge` as a legacy consumer)**
- In a merge, `MERGE_RUNTIME_UNAVAILABLE` is raised only by `_parent`, for a parent without model state.
- That happens after the parent-count and weight checks and before any `store.put` or work directory. So there are no side effects and the run count doesn't change.
- The `direct` check still requires a token resolving to `legacy_merge`, and the error-code check is exact.

**Item 4 (gateway retry)**
- Classification:
  - HTTP 429, 500, 502, 503 and 504 are transient; other statuses are not.
  - Python is 3.12, so `socket.timeout` counts as `TimeoutError`.
  - `RemoteDisconnected` counts as a `ConnectionError`.
  - A URL error caused by a timeout or connection error is transient.
  - DNS, SSL and invalid-JSON errors are terminal.
- Bounds: at most 3 attempts per outage, with sleeps of 1s then 2s. The last turn in the budget raises without sleeping, and a successful response resets the retry count.
- Budget and transcript: each failed attempt is one numbered `model_error` entry. The terminal failure is logged once. `_usage_matches` accepts all of this.
- History is unchanged on failure, and tool calls happen only after a parsed response, so no tool is ever repeated. No fallback model is used.
- **Nonblocking, existed before this delta:** `http.client.IncompleteRead` and `BadStatusLine` are not `OSError`, so they still escape the error handling uncaught.

**Item 5 (prompt clarifications)**
- The `adapter_swap` wording matches the existing `_requested_lock` and adapter-descriptor checks, so wrong experiments are still rejected.
- The instruction to list only IDs matches `_evaluate`, which tries to resolve every report artifact. File paths still fail as before.
- The version bumps correctly force a fresh matrix.

**Nonblocking design note, unchanged:** a player who exports, then records another recommendation without exporting again, fails `prior_authoring_unchanged`, because the file's `decision_id` no longer matches the current local decision.

## Readiness
Fix N1, ideally together with N2 since they are in the same function, and add the redirect test cases. After that I see no reason in this delta not to freeze and run the fresh 44-cell / 74-stage matrix.
