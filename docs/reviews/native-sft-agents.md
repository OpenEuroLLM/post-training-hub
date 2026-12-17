# Fresh-user trials: native SFT execution

Terra completed the full run/status/finish/resume task in nine tool calls. Its
retained work passes all 17 independent checks and narrative review. Luna also
executed recovery correctly, but exhausted the harness's 12-tool budget before
writing the requested note and report. Its result remains **partial**, with 15
execution/evidence checks passed. An earlier Luna session stopped because the
model gateway timed out; that unavailable outcome is also preserved.

The task started from the README, a prepared profile, reviewed synthetic data and
an allocation identifier. The actor copied the baseline, changed one training
setting, encountered a failed training attempt and delayed accounting, finished
collection, and resumed the original experiment. It had to preserve the baseline,
failed evidence and scientific inputs without assembling scheduler commands,
writing receipts or choosing generated output directories.

The actual CLI, application service, tokenization/preparation, worker guard and
collector ran in a network-isolated sandbox. Only Slurm and native producer /
training boundaries were substituted. A controller outside the sandbox owned
fault counters and the submission audit; it accepted no code or host-file
operations. Each actor had a fresh conversation and workspace, with no previous
trial, evaluator, oracle, credentials or external network access.

Terra's original grade is preserved as failed: the evaluator mishandled model-turn
metadata in the live transcript. The corrected evaluator ignores those transport
rows. Regrading the **same** retained work reproduces the old error and passes
all checks; no actor result or workspace was rewritten. A regression includes
mixed transport/command rows, and six adversarial grader checks reject altered
inputs, relabelled failure, changed handoff, extra training, missing command
observations and escaping links.

The 12-tool cap was too restrictive as a general usability requirement. Reading
guides/help, inspecting both attempts and locating evidence are reasonable user
actions; this result does not show an incorrect recovery decision. The next
scenario should allow about 30 tool calls while retaining bounded provider and
overall time. No further trial was started.

The sandbox provided both the checkout launcher and an installed-equivalent
`hub` alias. Launcher availability and later command-hint fixes have separate
[focused checks](native-sft-execution.md).

This is a bounded synthetic execution-UX trial, not a GPU qualification, optimizer
restoration result, broad acceptance matrix or release approval. The
[ledger](../qualifications/native-sft-agents.json) records exact source pins,
original outcomes, the separate reassessment and evidence hashes.
