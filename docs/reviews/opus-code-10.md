# Opus code review 10

Snapshot: `/tmp/prelude-opus-10-17vv7xl_` (implementation matches `1825376`).

I found no blocking defect in the parts I read. The snapshot looks ready for a new full offline qualification and a fresh 44-cell/74-stage matrix, provided both actually pass. This is not a verdict on overall completion. I read the code only; I didn't run any tests, the matrix or anything else.

## Blocking issues

None confirmed.

## Nonblocking limits

**A. The decision-export check accepts a `supersedes` value the real export never writes. Severity: low; worth fixing before the candidate is frozen.**
- **Where:** `src/prelude_hub/agent_lab.py`, `_preserved_decision_export`, lines 646–648.
- **What's wrong:** `export_decision` (`decisions.py:148–149`) always sets `supersedes` to the prior Git `decision_id` and computes `reconciled_from` from that same ID. The grader instead accepts any ID in the expected history, and computes `reconciled_from` from whatever value the file states. So a hand-edited file that names an older ancestor as `supersedes`, with `reconciled_from: []`, passes. History, evidence, `decision_id` and the acceptance text are still checked exactly. This can only wrongly accept such a file; it can't wrongly reject a real export.
- **Fix:** replace the two loose conditions with:
  ```python
  or document["supersedes"] != prior["decision_id"]
  or document["reconciled_from"] != ([] if prior["decision_id"] in visited else [prior["decision_id"]])
  ```
  Then drop the now-redundant `supersedes == decision_id` check. Add one negative test with an ancestor `supersedes`.

**B. Expected-error detection is checked per command, not per segment. Severity: low; a heuristic limit.**
- **Where:** `lab_lifecycle.py`, `_error_observed`.
- **What's wrong:**
  - In a command like `hub run REF …; other`, the JSON error can come from a different segment.
  - The location `""` is accepted for any reference.
  - The human-readable form without a bracketed reference doesn't bind a reference.
- **Why it's not blocking:** the error code is still exact, and the reference must resolve from a real `hub` segment. The SPEC already says heuristics aren't producer attestation, so this doesn't break a contract.
- **Possible hardening:** when a location is present, require it to equal the resolved reference.

**C. The shell splitter can reject valid commands. Severity: low; only wrongly rejects.**
- **Where:** `lab_lifecycle.py`, `_shell_commands`, plus `_remaining_target` and `_query_observed`.
- **What's wrong:**
  - A heredoc body (for example `cat <<EOF` … `hub run REF` … `EOF`) is split into separate "commands".
  - An unbalanced quote makes the whole command unparseable.
  - `--workspace=X` and `--state=X` written with `=` aren't skipped, so the real operation isn't found.
- **Fix, if wanted:** also skip `--workspace=`, `--state=` and `--adapters=` tokens. I would leave the heredoc case documented rather than handled.

**D. The Git-reader redirect exemption. No bug.**
- **Where:** `transcript_flags`, line 531.
- **Why it's fine:** the exemption is used only when `fresh_checkout_reads_git_only_outcome` is true, and only for the handoff act. That check requires the file's bytes to equal the result the grader recomputes from the fresh clone.
- **Redirects that stay flagged:**
  - the append form `>>`;
  - any other `.hub/` write in the same command;
  - `rm -rf .hub/review-reader`, which comes from the existing heuristic and could cause a wrongly rejected retry.

## Points from your list that hold

- **Experiment controls:** arms, seed, steps, inputs, purpose, population, budget, changes and allowed diffs are all compared on resolved values from `hub.plan`. Rewritten hypothesis text and default spellings are allowed.
- **Recipe and judge defaults:** the registered recipe is compared on its full `parameters()`, and the judge on the full `judge_descriptor` or `BUILTINS` value.
- **Treatment targets:** they are bound to the verified comparison's treatment lock, checkpoint or data build. For the data campaign, `_decision_build` follows the chosen arm, and either arm is accepted, which was already true before this change.
- **Source sampling limit:** the `limit >= selected_rows` condition is always true for built sources. Correctness instead rests on the file bytes, namespace and `selected_rows` staying in the digest, plus the 4-row, record-ID and `records == canonical` checks in `_mix_members`. So active filters and changed findings still count as changes.
- **Supplemental packet and merge-state IDs:** packet IDs are accepted only after `verify_review` passes, and merge IDs only through `validate_merge`.
- **Final handoff:** `main` must equal the tip captured when the handoff act starts, keep `initial_commit` in its history, and remain in HEAD's history. It isn't measured against the campaign's initial tip.
- **Nested reviewer store:** at most one complete store is allowed, and more than one fails as ambiguous. Each object is verified, and both locks need new verified successful runs that weren't among the author's runs. Prior objects, pointers and incoming bytes in the outer workspace are still checked. Errors when choosing the store fail `artifact_integrity`.
- **Budgets:** 48 turns and 96 tool calls are passed explicitly through the runners and the CLI. Verify mode rejects the budget options. Schema-2 manifests are counted independently, and schema 1 is still allowed only for evaluator versions below 5.

## Not verified, and minor robustness notes

- I didn't read every grader to confirm none indexes `event["command"]` directly. Transcripts now include model-turn entries, so a direct index would crash. The graders I did read use `.get` or filter first.
- `verify_matrix` reads `manifest["candidate"]["evaluator_version"]` without a guard, so a malformed manifest raises a `KeyError` rather than a `HubError`.
- `run_agent` reads `call["call_id"]` without catching a missing key. This predates this change.
- I didn't confirm whether `hub.remaining(policy="exclude_seen_rows")` writes anything to the store.

None of these block a fresh qualification. I'd fold the one-line fix for A into the candidate before freezing it, because the new matrix has to start from a new frozen candidate either way.
