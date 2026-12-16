# Opus code review 10 disposition

[The original review](opus-code-10.md) found no blocking source defect in
`1825376`; its readiness assessment remained conditional on offline and live
acceptance. It did not run either gate.

Finding A identified a real false acceptance: an export could name an older
captured ancestor while retaining an otherwise valid history. The initial
correction required the exact Git decision captured at task entry. Its focused
regression reproduced the false acceptance and then passed. That correction
was not covered by the original `1825376` matrix.

Opus review 11 subsequently found that the stricter rule rejected two legitimate
sequential exports in one task. Evaluator 7 therefore also permits an intermediate
new local-chain decision as the previous export head, while continuing to reject
older captured ancestors and self-supersession. The reconciliation edge is derived
from that accepted head. See [the follow-up disposition](opus-code-11-disposition.md)
for the red/green reproduction. The original review text remains unchanged.

Findings B and C describe limits of transcript command heuristics. Those checks
supplement independently verified artifacts and do not authenticate a producer.
The review's malformed-manifest and provider-response notes are nonblocking
robustness suggestions. They do not justify claiming a completed acceptance gate.

The next live run will retain its original grades and every evaluated stage.
Corrections to its evaluator must remain distinct from those original grades.
