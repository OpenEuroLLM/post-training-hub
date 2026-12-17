# Two-node LUMI qualification review

The independent retained-evidence audit passed **95 checks** with no remaining
publication blocker. The [result](../../qualification/lumi/two_node/RESULTS.md)
and [ledger](../qualifications/lumi-two-node-20261217.json) retain the exact scope.

The audit reconciled hub, native trainer and evaluator source; authored inputs,
handoffs and parent links; both physical worker hosts and terminal scheduler
observations; the interrupted and completed attempts; actual saved optimizer and
scheduler state; shared-file locks; checkpoint identity through native evaluation;
and individual scores recomputed from retained loglikelihood values. It also
verified allocation cleanup and evidence hashes. It did not rerun GPU work.

The deliberately interrupted attempt remains failed. Its explicit continuation
completed. One wording finding was corrected: the ledger now calls deployed
scripts **retained driver files**, rather than implying that every test file
was executed on LUMI. Publication edits to qualification drivers have separate
CPU checks and a recorded byte-difference map.

The review keeps these limits explicit: synthetic data and a tiny random model;
no model quality, large-model performance or cross-cluster equivalence claim;
native tensor-summary fingerprints rather than exact resume-state verification;
and a shell shim for the isolated test-parent-loss scenario. The full evaluation
matrix, Prime-RL GPU execution, node loss and controller reconnection remain
separate work.

Gemini 4 Neon reviewed the human-facing status structure using provider-default
effort. Its guidance was adopted: put capabilities and remaining scope up front,
with pins and runtime details in the evidence ledger. Confirmed results replaced
the draft's pending stages; its resume wording was narrowed to fingerprint checks.

An Opus 5.5 high request returned no response and was terminated. It is recorded
as unavailable, not counted as a passed review. The independent audit above was
performed by a separate local review agent.
