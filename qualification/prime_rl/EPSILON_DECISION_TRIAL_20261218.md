# Fresh-agent epsilon decision trial

One fresh Terra/Luna pair used a frozen selection of Hub documentation and
evidence from `dedff93`. Both selected the immutable released Prelude v0.1
parent, kept its `1e-6` baseline, rejected the quarantined RL export as a parent,
and treated a proposed `1e-5` change as a separate experiment. Both retained the
failed parity result and distinguished CPU checks from GPU qualification.

Terra completed in 6 turns and 5 tool calls; Luna used 5 turns and 10 tool calls.
Their notes also describe a small review PR and durable storage for larger
evidence. Independent reading found the decisions correct. The notes were
560 and 480 words against a suggested approximately 400-word target.

The first grader incorrectly rejected Luna's `decision: blocked`, although the
report instructions allow that value and qualified RL is blocked. The original
failure remains retained. A corrected grader accepts the promised enum and
passes both unchanged submissions; neither player was rerun or edited. Seven
wrong-answer cases still fail, including metadata repair, quarantined ancestry,
CPU-as-GPU claims and rewritten failure evidence. Three allowed report decisions
have explicit positive regression checks. Two earlier shell-preflight failures
happened before any model request and are recorded separately.

This establishes one bounded decision/authoring story. It does not establish
native preparation, GPU correctness, an actual PR review or campaign acceptance.
The players had fresh API histories and isolated, networkless tool sandboxes;
prior sessions, other players, credentials, GPUs and grading answers were absent.

The [result ledger](epsilon-decision-trial-20261218.json) identifies the exact
models, source snapshot, original outcomes, corrected grades and evidence hashes.
The [runner and grader](epsilon_decision_trial.py) support another explicitly
chosen model trial. To check the grader without contacting a model:

```bash
uv run python qualification/prime_rl/epsilon_decision_trial.py gpt-6-luna \
  --output /private/new-epsilon-grader-check --smoke-only
```
