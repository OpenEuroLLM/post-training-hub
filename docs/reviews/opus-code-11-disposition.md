# Opus code review 11 disposition

The [original review](opus-code-11.md) found one blocking grader false rejection:
two legitimate successive Git decision exports in one task failed the stricter
preservation rule introduced after review 10. This was reproduced with the real
`Hub.recommend` and `export_decision` services: the first export passed, and the
second failed despite retaining every captured history record.

Evaluator 7 accepts an export that supersedes either the captured Git head or a
new intermediate decision in the local chain before the current head. It still
requires the exact combined history, unchanged prior records, verified evidence,
correct scope and reconciliation edge. An older captured ancestor, the current
head itself, or an unrelated identity remains invalid. This corrects the initial
review-10 remedy; the original reviews and earlier live grades remain preserved.

The positive two-export regression fails on evaluator 6 and passes with the
correction. Negative tests reject older-ancestor, self and unrelated supersession;
the prior history/path/kind/scope regressions also pass. The focused run passes
both tests with every statement and branch in `_preserved_decision_export`
covered. Ruff and whitespace checks pass. These checks do not establish the
separate complete offline qualification or live matrix gates.

The remaining review observations are nonblocking robustness or trust limits.
No additional product change follows from them. In particular, a citable nested
identity identifies retained evidence; it does not authenticate its producer or
replace the scenario's independent scientific and workflow checks.
