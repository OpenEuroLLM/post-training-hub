# Fresh-user trials: native SFT execution

On frozen commit `c48da51`, Terra completed the full run/status/finish/resume
and reporting task in nine tool calls. All 17 independent checks and narrative
review passed. Luna's fresh session stopped after two documentation calls when
its third model request timed out. That session is **unavailable**, with no
execution-usability conclusion; current full-task acceptance for Luna remains open.

| Fresh actor | Tools / turns | Outcome |
|---|---:|---|
| Terra | 9 / 10 | Completed; 17/17 checks and narrative review passed |
| Luna | 2 / 3 | Gateway timeout before authoring or execution; no retry or replacement model |

Scenario 2 allowed 30 tool calls and 40 turns, with a 150-second request setting,
a 1,200-second trial deadline and zero transport retries. These are test-harness
budgets, not product limits. The two actors used the same frozen application
snapshot, separate workspaces and fresh conversations. Neither had access to
previous sessions, evaluator, oracle, credentials or an external network.

The task started from the README, a prepared profile, reviewed synthetic data and
an allocation identifier. The actor had to copy the baseline, change one training
setting, encounter a failed attempt and delayed accounting, finish collection,
and resume the original experiment. It also had to preserve earlier evidence,
write a research note, and explain what belongs in the config/evidence PR.

The actual CLI, application service, streamed tokenization/preparation, worker
guard and collector ran inside the sandbox. Preparation and collection used
schema 2, including retained preparation-reference sidecars. Only Slurm and
native producer/training boundaries were substituted. An outside controller
owned fault counters and the independent submission audit; it accepted no code
or host-file operations.

Terra followed the printed recovery instructions without assembling scheduler
commands, writing receipts or inventing generated paths. Its note named both
attempts and collections, preserved the failed exit-75 result, and correctly
limited its claims to synthetic completion and observed checkpoint steps. It
separated authored configs and review evidence from private bindings/data and
did not claim GPU training, optimizer restoration, model quality or release
approval. One broad generated-file listing exceeded the tool output budget;
it recovered by reading named evidence files.

Earlier outcomes remain intact and separate:

- The original Terra session on `598dbeb` completed the task, but its first grade
  failed because the evaluator mishandled model-turn metadata. Regrading the
  same retained trace with the corrected evaluator passed all 17 checks and
  narrative review. The original failure and result bytes remain preserved.
- An earlier Luna session on `598dbeb` stopped after three gateway timeouts.
- The fresh Luna retry on `11733a2` executed recovery correctly and passed 15
  execution/evidence checks, but exhausted its 12-tool budget before writing
  the requested note and report. It remains **partial**, not passed. Reading
  guides, inspecting attempts and reporting are reasonable user actions; that
  restrictive budget motivated scenario 2. Separate sessions are not combined
  into one successful result.

The scripted grader regression includes mixed transport/command rows. Six
adversarial cases reject altered inputs, relabelled failure, changed handoff,
extra training, missing command observations and escaping links. The sandbox
provides both the checkout launcher and an installed-equivalent `hub` alias;
launcher availability has separate [focused checks](native-sft-execution.md).

These are guided synthetic execution-UX trials, not GPU qualification, exact
optimizer restoration, a broad acceptance matrix or release approval. The
[ledger](../qualifications/native-sft-agents.json) records source pins, original
outcomes, separate narrative reviews and evidence hashes.
