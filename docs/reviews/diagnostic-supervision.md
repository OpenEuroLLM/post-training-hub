# Native diagnostic lifecycle review

The [retained integration](../../integrations/prime-rl/DIAGNOSTIC_SUPERVISION_PIN.json)
contains the exact native tree, patch, file hashes, test receipt and review hashes.
It changes lifecycle handling; the caller retains its scientific inspector and
acceptance limits.

Independent source review found two errors: descriptor-close failures could hide
the original signal error, and unreadable known process identities could disappear
from ownership checks. Both now remain explicit failures, with regressions.

Opus 5.5 high then found five additional cases:

- A late final-drain alarm could escape the report-writing path.
- An inconclusive stop from the first drain scan could be discarded.
- Two terminal scans could produce an observation inconsistent with its outcome.
- A zombie leader could still have live worker threads.
- An interruption during launch could leave a pre-exec child unobserved.

The corrected implementation catches late alarms, preserves stops, uses one
terminal observation and checks zombie thread groups. The last case remains an
explicit recovery boundary: a lost launch handle produces unknown ownership and
failed cleanup, requiring independent scheduler cleanup. It never adopts arbitrary
new child processes or reports success from an empty marker scan.

Opus accepted those corrections at native `dc880b6`. Its remaining suggestion,
protecting an alarm delivered immediately while arming the drain timer, is included
in `7aab081` and independently checked. All **30 real CPU process tests pass**;
native lint and format checks pass, and the retained patch reconstructs the exact
native tree. Tests include real pidfd failures, PID reuse protection, a leader
exiting while its thread remains alive, delayed pre-exec launch and timer-boundary
injections.

This is lifecycle qualification on the CPU development host. It does not qualify
GPU processes, a cluster, numerical accuracy, optimizer completion or evaluation.
The historical TensorWave cleanup error's exact cause remains unknown.
