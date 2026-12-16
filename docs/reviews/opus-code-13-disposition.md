# Opus code review 13 disposition

## B1: bind the comparison to both execution sites

[The review](opus-code-13.md) found a false acceptance after the adapter task
began allowing valid repeated runs. A local baseline and local treatment could
be compared, then followed by an unpaired Slurm treatment. Collectively those
runs exercised both sites, but their comparison did not.

The correction resolves each eligible comparison's input evaluations to their
matching runs and requires the compared pair to span `local` and `slurm-shim`.
Both executions must still use the requested scientific controls and corrected
adapter identities. Extra unrelated or obsolete-adapter completions still fail.

The regression first reproduced the false acceptance with three successful
runs. It now rejects that sequence, then accepts it after a comparison of the
local baseline with the Slurm treatment. The existing four-run test still passes:
each complete repetition contains a cross-site comparison, and all four runs
remain counted in the observation. Exact-resume duplicate work is still rejected
by its separate task contract.

The focused adapter and resume checks pass **8 tests**. Every new statement and
branch is covered; Ruff and whitespace checks pass. Original red and green logs
and the coverage report are retained privately. No original live matrix report
or workspace was changed. This closes B1 in the working candidate; complete
offline qualification and a fresh live matrix remain required.

## N1–N5: report submission and runner accounting

Submission feedback and the independent grader now share a strict UTF-8 reader.
It opens only regular files without following symlinks, reads at most 1 MiB plus
one boundary-check byte, and rejects nesting beyond 32 levels. Invalid encoding,
JSON, excessive nesting, nonfinite numbers and unpaired Unicode surrogates return
fixed form feedback or an empty grader report. Repeated directory rejection closes
every descriptor. The reader never queries scenario state or scientific evidence.

The transcript verifier requires format feedback before a completed zero-tool
turn can continue, detecting deletion of that explanation. Rejected completion
text no longer survives as the final response after a later turn limit. Existing
feedback entries still retain the syntax error, field and correction instruction.
Actual bundle, native checkpoint, private merge-state, packet, report and exported
file identities are exercised against the public form checker, including identities
returned by the private iteration scenario.

A related runner boundary was also corrected: valid scientific artifacts can exist
before a player finishes. Turn limits, tool limits, provider-incomplete responses,
transport failures and invalid reports now remain failed acts, preserving their
scientific checks while adding a failed completion check. They cannot advance a
campaign or retain a successful stage. Completed actors keep the independent
grader's outcome unchanged, preserving exact regrade comparison.

The pre-fix boundary run retained 20 failures. The focused boundary and follow-up
runs pass 218 tests. Five corpus checks initially encountered the concurrently
edited report reader's schema-2 compatibility regression; they pass after its
correction. The reader, submission checker, runner and transcript verifier have
100% statement and branch coverage. Complete frozen qualification remains required.

N6 remains the documented bounded transcript-recognition limit;
the correction does not claim to attribute individual output lines to shell
subcommands. Compatibility-corpus review and final acceptance retain the scope
limits stated in the original review.
