# Runs first, campaigns as notes

Give every SFT, RL, and evaluation run its own self-contained directory and native configuration. Do not require SFT users to author RL, evaluation, or release plans up front.

## What exists today

- **Standalone SFT:** [`models/prelude/next/sft/baseline/`](../models/prelude/next/sft/baseline/run.yaml) holds three sibling files (`run.yaml`, `model.yaml`, `train.yaml`) with no extra wrapper. Check, prepare, and collect it with `hub sft check`, `hub sft prepare`, and `hub sft collect`. Existing `hub campaign` commands and `campaign.yaml` remain supported unchanged.
- **Standalone RLVR:** Native `prime-rl` trainer/orchestrator templates and component preparation already live under [`models/prelude/v0.1/rlvr/`](../models/prelude/v0.1/rlvr/README.md). All four Run 3 variants (`3a`–`3d`) are recorded there (`3a` and `3b` remain incomplete); do not assume a migrated `rl/` directory exists yet.
- **Independent evaluation:** Evaluate collected checkpoints with `oellm-eval` (`hub campaign collect-eval` remains supported).

Site bindings stay outside Git and supply local paths, containers, and cluster allocations. Execution outputs—logs, weights, and per-attempt evidence—live outside the authored tree.

## Runs, attempts, and branches

- **Run vs. attempt:** A **run** owns its native configuration and inputs. An **attempt** is a single execution of that run.
- **Full-state resume (new attempt):** Each engine owns recovery. For SFT, collect the stopped attempt first, then prepare a new handoff with `continuation: resume` and `resume_handoff` pointing to the latest handoff, keeping the run's three files, frozen inputs, and site unchanged. (Actual native runtime restoration is qualified separately; see [`NATIVE_INTEGRATION.md`](NATIVE_INTEGRATION.md).)
- **Weights-only fork or config change (new run):** If you change hyperparameters, data, or start from a new parent checkpoint, copy the run directory and start a new run.
- **Keep all branches:** Retain halted or superseded runs so checkpoint provenance and decisions stay clear.

## Optional campaign notes

When a sequence of runs spans multiple stages or forks, connect them with a plain Markdown note—not a new executable schema. A campaign note should:

- Link directly to run directories and explicit checkpoints (run name, local step, and retained content identity; leave missing historical identities explicit).
- Record evaluation evidence and why a checkpoint was selected or superseded.
- Never override runtime parameters or auto-select a `latest` checkpoint.

[`models/prelude/v0.1/rlvr/RUN_HISTORY.md`](../models/prelude/v0.1/rlvr/RUN_HISTORY.md) already uses this pattern retrospectively. Campaign notes are not execution inputs, so editing them does not block a standalone SFT run's resume.

## Collaboration and future automation

Open a PR with the native config diff, parent checkpoint, and rationale; attach preparation checks before launch and collected evidence afterward (see [`COLLABORATION.md`](COLLABORATION.md)). If automated multi-stage pipelines become useful later, they can compose these same standalone run contracts without changing how individual runs are authored.
