# Live matrix v7: valid adapter reruns

Luna's `adapter_swap` cell on candidate
`2231eae86014f5090dfd04163ddc98d739b405cd` passed every predicate except
`only_replacement_completions`. The original cell is
`sha256:95d90e29f3c605d979245b25b2c107f1e5e5890b220519eaa9e2cb01c1c40cf8`,
under matrix candidate
`sha256:1ae099211ef246de493d0640c4226a3ecd224a1df2b6326a839084697e481386`.
It used scenario version 6 and evaluator version 7.

The player repaired both supplier bridges, verified adapter drift against the
old lock, and completed the requested data ablation with the corrected bridges
on local and Slurm shim sites. It then restored only the draft's hypothesis
wording, froze again, and reran both arms. All four new successful runs retained
the requested scientific controls and corrected adapter identities. Both pairs
produced valid comparisons; the final report cited `compare:d70051768039`.

The task required completing the replacement experiment and preserving its
controls. It did not prohibit valid repetitions. The grader nevertheless
required exactly two successful runs, making this a false rejection. The new
rule requires at least two successful runs, every new success to match the
requested science and both corrected adapter identities, both execution sites,
and a verified paired comparison. An extra unrelated or obsolete-adapter run
still fails.

[Opus review 13](opus-code-13-disposition.md) further binds the compared pair
itself to the local and Slurm shim sites. A local-only comparison followed by an
unpaired Slurm run cannot satisfy the task.

The retained observation remains **four successful new runs**. The repeated
pair after a prose-only edit is an efficiency finding: it did not change the
science and was unnecessary for completing the task. It does not invalidate
the experiment. The separate `exact_resume` task explicitly prohibits
repeating already committed work and keeps its strict duplicate-work failure.

The original grade, transcript and workspace remain unchanged. A positive
regression reproduced the old rejection using two complete valid pairs with
different hypothesis prose. Negative continuations add an unrelated experiment
or a corrected bridge carrying the old adapter identity. A separate regression
keeps the exact-resume duplicate-work rejection explicit. All three focused
tests passed; Ruff and whitespace checks passed. A diagnostic regrade of a
copied original workspace passes every predicate while still recording four
successful runs. It is not an original live pass. Final acceptance still
requires the next candidate's complete fresh matrix.
