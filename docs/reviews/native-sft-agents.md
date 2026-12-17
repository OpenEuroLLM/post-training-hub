# Fresh-user trials: native SFT execution

Terra completed the new run/status/finish/resume workflow in nine tool calls.
Its retained work passes all 17 independent checks and narrative review. Luna's
first trial stopped after reading the README because the model gateway timed
out; it provides no execution-usability result. One final bounded fresh Luna
session is in progress.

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

This is a bounded synthetic execution-UX trial, not a GPU qualification, optimizer
restoration result, broad acceptance matrix or release approval. The
[ledger](../qualifications/native-sft-agents.json) records exact source pins,
original outcomes, the separate reassessment and evidence hashes.
