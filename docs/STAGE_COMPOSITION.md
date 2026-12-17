# Runs first, campaigns when useful

Give every SFT, RL, and evaluation run its own directory and native configuration. A **campaign** is an optional map that connects runs and chosen checkpoints as work unfolds.

Existing entry points stay usable while we test this layout. The directories below are proposed paths within a model release; they do not introduce new CLI commands.

## Proposed layout

```text
sft/
  baseline/               # Native SFT config and input references
  shorter-cooldown/
rl/
  run1/                   # Native trainer, orchestrator, and inference configs
  run2/
  run3a/
  run3b/
  run3c/
  run3d/
eval/
  checkpoint-screen/      # Native evaluation case and selection policy
campaigns/
  prelude-iteration.yaml  # Optional links, selections, and decision notes
```

A run directory is the unit you copy, edit, and review. It holds native configs and lightweight references to code and inputs, while site bindings supply local paths, containers, and cluster allocations. Execution outputs—logs, weights, and per-attempt evidence—live outside the authored tree in artifact storage.

Every run must work without a campaign file. Campaigns only point to runs and selected artifacts; they never duplicate learning rates, batch sizes, or environment mixes, and multiple campaigns can reference the same checkpoint without copying it.

## How it handles real work

- **Standalone experiments:** Copy a run directory, tweak its native config, validate, and launch. No campaign required.
- **Crash recovery vs. new branches:** If a job is interrupted, start a new *attempt* of the same run using native full-state resume (preserving optimizer, scheduler, RNG, and data state). If you change the schedule, rewards, or dataset, start a new *run* forked from explicitly selected weights—not a full-state resume.
- **Keeping all branches:** Failed or superseded runs stay in the tree so we never lose track of what was tried or why a checkpoint was chosen. For Prelude, the retained active line is Run 1 (step 90) → Run 2 (step 150, keeping its 250-step cosine horizon intact) → Run 3d (step 150). Run 3a, 3b, and 3c belong alongside 3d; Run 3b follows 3a, while 3c and 3d return to Run 2 step 150. Their complete configs are still being recovered; known fields and gaps stay explicit.
- **Comparing checkpoints:** Evaluate candidate checkpoints with a shared eval run so selection decisions rest on comparable evidence.

## Collaboration and future automation

Open a PR with the native config diff, parent checkpoint, and rationale. Attach CPU validation before launch, record actual run and eval evidence afterward, and update campaign selections in follow-up PRs without rewriting earlier attempts.

If we later want automated multi-stage recipes, they can compose these same standalone runs and artifact contracts. Automation stays optional—never a prerequisite for day-to-day exploration.

Before locking in any manifest schema or CLI changes, let's test this layout on the core workflows: a standalone run, an interrupted full-state resume, a weights-only fork, a rejected branch, and a checkpoint selection.
This applies the small interfaces and independent domain models in *Architecture Patterns with Python* (Percival and Gregory), as described in our [north star](../NORTH_STAR.md).
