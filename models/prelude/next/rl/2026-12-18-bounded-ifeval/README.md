# A small, real Prelude RLVR run

A bounded native Prime-RL recipe that adapts historical Run 3d to two GRPO optimizer updates on four English IFEval prompts, exercising native rewards, fastText language shaping, checkpoint export, and filesystem weight reloads.

> **Blocked on 9B parity:** Config preparation passes, but actual RL training is blocked by current 9B trainer/sampler parity failures. See the [parity results](../../../../../qualification/prime_rl/lumi/PARITY_9B_20261218.md) for failed profiles and ongoing diagnostics.
>
> **Experiment-only:** The four-row dataset's [quality review](../../../../../qualification/prime_rl/lumi/DATA_REVIEW_20261218.md) restricts it to experiments. Neither this run nor its descendants may become release candidates.

## Prepare and run

1. Copy `bindings.example.json` to a private file pointing to an identified SFT export and the reviewed four-row Arrow dataset.
2. From the hub root, render the run config with the [native combined preparer](../../../../../integrations/prime-rl/COMBINED_PREPARATION.md):

   ```bash
   python -m prime_rl.utils.prepare_rl \
     --config models/prelude/next/rl/2026-12-18-bounded-ifeval/rl.template.toml \
     --site clusters/prime-lumi-tp4.toml.example \
     --bindings /private/paths.json --output /private/new-rl-attempt
   ```

3. Once parity is resolved and your runtime and checkpoint are qualified, launch inside the site runtime:

   ```bash
   python -m prime_rl.entrypoints.rl @ /private/new-rl-attempt/rl.toml
   ```

Training settings live in `rl.template.toml`; the site preset supplies cluster layout and device masks, while site setup supplies the Slurm allocation and container. Keep the full private attempt directory for review.

## What this variant tests

This is a small diagnostic adaptation of Run 3d, not a replay of its training result:

- **Kept from Run 3d:** learning rate, loss coefficients, sample mixer, and zero-advantage filtering.
- **Scaled down for fast turnaround:** 2048 context, 768 completion budget, batch size 32, group size 8, zero warmup, and checkpoints every step (without thinking, a teacher, or format/length penalties).

## What counts as a passing run

A valid run shows real reward variation, nonzero gradients, two optimizer updates with numeric weight changes, an acknowledged sampler reload, and re-evaluation of the exported checkpoint. Keep zero-advantage filtering enabled—repeated zero-reward batches need diagnosis.
