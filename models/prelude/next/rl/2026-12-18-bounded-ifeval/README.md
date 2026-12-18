# A small, real Prelude RLVR run

This recipe adapts historical Run 3d to two optimizer updates on four reviewed
English IFEval prompts. It uses native Prime-RL rewards, fastText language shaping,
GRPO training, checkpoint export and filesystem weight reloads.

**Execution is blocked by the current 9B trainer/sampler parity failures.** The
recipe passes native configuration preparation; it has not completed RL training.
The [parity results](../../../../../qualification/prime_rl/lumi/PARITY_9B_20261218.md)
record the failed profiles and ongoing diagnostics.

Choose an identified SFT export and the reviewed four-row Arrow dataset in a
private copy of `bindings.example.json`. The dataset's
[quality review](../../../../../qualification/prime_rl/lumi/DATA_REVIEW_20261218.md)
is experiment-only; this run and its descendants cannot become release candidates.

Use the pinned [native combined preparer](../../../../../integrations/prime-rl/COMBINED_PREPARATION.md)
from the hub root:

```bash
python -m prime_rl.utils.prepare_rl \
  --config models/prelude/next/rl/2026-12-18-bounded-ifeval/rl.template.toml \
  --site clusters/prime-lumi-tp4.toml.example \
  --bindings /private/paths.json --output /private/new-rl-attempt
```

After qualifying the selected runtime and checkpoint, the native launch command
inside that runtime is `python -m prime_rl.entrypoints.rl @ /private/new-rl-attempt/rl.toml`.
The site owns its Slurm allocation, container and launch budget. Science remains in
`rl.template.toml`; the site preset supplies the four-trainer/four-sampler layout,
local service address and device masks. Keep the whole private attempt for review.

The bounded variant uses context 2048, completion budget 768, batch 32 and groups
of eight. It preserves Run 3d's learning rate, loss coefficients, sample mixer and
zero-advantage filter. It selects no-thinking responses, no teacher, no format or
length penalty, warmup zero and checkpoints every step. These are explicit
changes from the historical campaign, not a replay of its training result.

A successful attempt needs real reward variation, nonzero gradients, two optimizer
updates, numeric weight changes, an acknowledged sampler reload and reevaluation
of the identified export. Zero-advantage filtering must remain enabled; repeated
zero-reward batches are a failed experiment to diagnose.
