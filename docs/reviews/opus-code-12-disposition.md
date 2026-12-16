# Opus code review 12 disposition

[The review](opus-code-12.md) identified two `remaining` transcript-parser
regressions. Neither changed the public hub command or scientific evidence.

N1 is corrected: trailing shell redirection tokens are removed before passing
the command's arguments to the public CLI parser. A real `hub remaining ... 2>&1`
query reproduced the rejection first. Tests now run that command, `2>/dev/null`
and `> remainder.txt; cat remainder.txt` successfully, while retaining exact
resolved checkpoint/population checks and exact retained-result matching.
Wrong checkpoint references and altered unknown-status output still fail.
This is a bounded shell-recognition rule; interleaved redirects remain outside
its supported syntax.

N2 was corrected separately after the review snapshot: help abbreviations
(`--h`, `--he`, `--hel`, `--help`, and short `-h` forms) are rejected before
parsing, and `SystemExit` is caught. Tests verify that these commands produce no
grader output and that a valid policy abbreviation still works. The implementation
does not replace process-global stdout, so concurrent matrix graders cannot
interfere with one another's output.

The combined focused regression passes, with every statement and branch in
`_remaining_target` covered. Ruff and whitespace checks pass. The original red
and green results remain retained separately. Full offline qualification and a
fresh complete live matrix are still required for the resulting candidate.

The review found no blocking issue in sequential decision exports, bounded
gateway retries, legacy merge proof or the task-clarity changes. Its remaining
transport and producer-authentication observations remain explicit limits.
