# Bound a native diagnostic's lifetime

The [pinned native helper](DIAGNOSTIC_SUPERVISION_PIN.json) owns process cleanup
and final evidence collection. The caller supplies the prepared command, its
scientific inspector and an execution deadline. Cluster settings and scientific
thresholds stay outside the helper.

The [additive patch](diagnostic-supervision.patch) applies after the
[checkpoint-audit baseline](CHECKPOINT_AUDIT_PIN.json). In that Prime-RL checkout,
`scripts/parity_diagnostics/SUPERVISION.md` describes the API and CPU tests.

Final evidence scans share a bounded budget. Reports preserve the original stop,
unknown exit status and separate cleanup failures. Cleanup uses ownership markers,
PID start times and Linux pidfds; one target's syscall error does not prevent
attempts to stop other verified targets. A zombie leader with live threads still
counts as running.

If interruption loses the launch handle before the child becomes observable,
ownership remains unknown and the handoff fails. Recover that case using
independent scheduler-step cleanup. The helper does not claim orphan-free cleanup
at this boundary.

Thirty CPU tests and independent/Opus review cover these lifecycle contracts.
The [review record](../../docs/reviews/diagnostic-supervision.md) retains findings
and corrections. Actual site cleanup, successful training, numerical parity and
checkpoint evaluation still require their own evidence. The earlier failed
TensorWave attempt is unchanged.
