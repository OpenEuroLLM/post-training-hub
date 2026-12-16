# Frozen matrix v9: grader corrections

The fresh Luna/Terra matrix on `d5c4bb0` exposed three false rejections of Luna's
completed work. This disposition covers those cases, not final matrix totals.
The original reports retain their failed grades. Copied-cell diagnostic regrades
test the corrected evaluator against retained work; they are not fresh acceptance,
and no model inference was repeated for them.

## Separately named failed resume probe

Luna checked the supplied changed-configuration resume proposal in a separately
named diagnostic experiment, then completed the requested controlled forks.
The failed probe retained the correct inputs, controls, budget, parent and resume
error. The grader nevertheless required the diagnostic experiment name to match
the eventual study.

The exception now applies only to a failed resume probe with all requested
scientific controls and the prescribed parent. Successful arms and their
comparison still require the requested experiment identity. Wrong seeds, recipes
or parents cannot establish the required rejection; renamed successful studies
remain rejected.

The regression failed before the correction on `changed_resume_rejected`.
Afterward all **33 lifecycle tests passed**, including five new valid and negative
cases. The lifecycle grading function covered all 90 statements and 36 branches.
The copied original Luna cell then passed all 12 predicates; its original files
and failed grade were unchanged.

## Human error output from subprocess wrappers

Luna used a Python subprocess wrapper to exercise both required failures: an
ancestry-only checkpoint rejected evaluation with `EVALUATION_STATE_UNAVAILABLE`,
and the weighted merge rejected optimizer resume with `resume_state_missing`.
Each child exited with status 2. The wrapper printed ordinary CLI output, with a
leading space. The grader recognized the subprocess invocation but accepted only
JSON error envelopes from wrappers and rejected the leading whitespace.

The same anchored human error form now works through the existing subprocess
witness, allowing horizontal whitespace while retaining exact error-code and
location checks. Bare code mentions, prose, wrong locations, echo, inspect and
print-only scripts still fail. This is the existing bounded transcript-recognition
contract, not authenticated attribution of output to individual subprocesses.
These preflight failures occur before request creation, so their recorded CLI
output supplies the observed rejection; there are no missing failure receipts.

The actual wrapper regression failed before the correction. Afterward **five
focused parser/story tests passed**, covering saved scripts and heredocs plus the
negative cases. The error recognizer covered all 28 statements and 18 branches.
The copied original Luna cell passed all 17 predicates without changing original
evidence or repeating inference.

## Separate report exports

Luna exported the prescribed comparisons separately under `report-tables`,
preserving their distinct protocols. The grader required one combined directory
and rejected the otherwise valid exports.

The evaluator now accepts one combined export or a complete, disjoint partition
of the prescribed comparison roots. It independently regenerates each export and
requires exact bytes, the appropriate supplied-packet binding and only reproduced
identities. It rejects missing or repeated roots, substituted inputs, extra files
or directories, and an export nested inside another export. Empty sibling CLI
publication-lock files are the only permitted non-report files. The union still
must satisfy failure denominators, protocol separation, simulation and privacy
predicates; splitting exports cannot omit difficult observations.

A copied original Luna cell passed all 16 predicates after the correction, while
all 353 original file hashes and the original failed grade remained unchanged.
All **four focused end-to-end tests passed** after the nested-directory guard,
including combined and separate CLI exports, missing/duplicate/unknown roots,
nested exports, forged lock content, leaked text, missing packet bindings,
arbitrary citations, self-consistent forged tables and independent private-packet
reproduction. The new partition helper covered all 25 statements and six branches.

Only private evaluator code and its tests change for these three corrections.
The player application and scientific execution contracts remain unchanged.
Fresh full qualification and a new complete matrix on the corrected frozen
candidate remain separate acceptance gates; diagnostic passes do not replace them.


## Opus17 review and follow-up

[Opus17](opus-code-17.md) found no confirmed blocker in the three grader
corrections. It performed a static review only: it did not execute tests, replay
players or assess the original runs. Its snapshot still used evaluator version 9
and preceded the mechanical bump to version 10. The four report tests completed
after the review's stated information cutoff; their result above is independent
implementation validation. The original review text is unchanged.

The review also identified a pre-existing false citation rejection: a player can
cite the structured `report_data_id` printed by the public report, but that digest
was absent from the evaluator's accepted report references. The follow-up derives
`digest(data)` inside trusted regeneration and accepts it only when the export
reproduces exactly. Two actual CLI regressions passed. This addition is separate
from the Opus17-reviewed delta and was subsequently reviewed by
[Opus18](opus-code-18.md); the original Opus17 review is unchanged.

The remaining notes do not expand this correction's scope. Invalid report layouts
still receive a coarse evaluator error, and the named `report-tables` container
still requires complete disjoint exports with no extra content. These restrictions
and the bounded transcript heuristic remain explicit; no source or model-quality
claim is inferred from acceptance.

## Completed original matrix and final follow-up

The original frozen `d5c4bb0` matrix completed all 44 cells and all 74 stages. Its original and independently verified outcome is 41/44 cells and 71/74 stages passing, with only the three Luna failures described above. Both models passed every composed campaign. [AGENT_MATRIX_V9.json](../AGENT_MATRIX_V9.json) preserves that original result.

The report-data identity follow-up is now implemented: trusted regeneration adds `digest(data)` only after exact export-byte reproduction. Two actual combined/split CLI tests cite the printed data identity and reject unrelated or unbound report identities. Both pass; [Opus18](opus-code-18.md) reviewed this delta and found no trust-boundary blocker. No original grade was relabeled. A complete fresh evaluator-10 matrix remains the acceptance gate.
