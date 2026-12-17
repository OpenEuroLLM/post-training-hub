# Prelude RLVR: historical run recipes

These are the recorded PrimeRL experiments that followed the Prelude v0.1 SFT
checkpoint. **Prelude v0.1 is the SFT release; these RL continuations are separate.**

The six TOMLs preserve the training settings, nine-environment reward mix,
thinking-mode rules and sampling settings from the historical runs. Local paths
and server addresses are replaced with `${...}` bindings. They are reference
recipes awaiting local inputs and runtime validation, not ready-to-submit jobs.

## Choose the run you want to reproduce

| Recipe | Starting checkpoint | Recorded horizon and selected lineage |
|---|---|---|
| [Run 1](run1_j66852/orch_config.toml) · [trainer](run1_j66852/train_config.toml) | Retained global-step-60 checkpoint | Configured for 240 steps; the retained restart ran 90 steps to global step 150 |
| [Run 2](run2_j67029/orch_config.toml) · [trainer](run2_j67029/train_config.toml) | Run 1 `weights/step_90` (global step 150) | Configured for 250 steps; selected at local step 150 / global step 300 |
| [Run 3d](run3d_j67615/orch_config.toml) · [trainer](run3d_j67615/train_config.toml) | Run 2 `weights/step_150` (global step 300) | Configured for 150 steps, reaching global step 450 |

Keep the recorded horizons when reproducing a run: they affect the cosine
learning-rate schedule. The initial global-step-0–60 configuration was not
archived, so Run 1 cannot recreate that missing segment from the SFT model alone.

## Bind your inputs and execution site

Copy [bindings.example.yaml](bindings.example.yaml) outside Git and fill it for
one run. It separates local policy/judge checkpoints, nine dataset paths,
rollout/judge endpoints, and cluster settings from the scientific TOMLs. All
values start unbound. The two later runs also need the original prompt-exclusion
cursor files; their names are recorded, but their bytes are not included here.

The historical setup used six nodes with eight MI325X GPUs each: one trainer,
one Qwen3.8-27B judge, and four rollout nodes. It ran
[`LumiOpen/prime-rl` at `bd555379`](https://github.com/LumiOpen/prime-rl/tree/bd555379e81a793870e87e2dfaff4bba43da90fc)
with Python 3.12 and `primus_v26.2_moefix.sif`. Container bytes, local dependency
wheels, model/data hashes, GlotLID and NLTK resources still need to be supplied
and verified on the chosen site.

There is no Hub renderer or launcher for these binding files yet. Do not pass
the placeholder TOMLs directly to PrimeRL. The
[pinned historical launcher](https://github.com/OpenEuroLLM/post-training-hub/blob/34f57176b7bb82cb1e7292ae066870ab6a6e8a4e/scripts/rl/launch_prelude_9b_rlvr.sbatch)
shows the actual inference, orchestrator and `torchrun` commands. It renders its
own configs from environment variables and uses smaller smoke defaults; running
it unchanged does not reproduce these saved settings.

## What is retained

[provenance.json](provenance.json) records each original source file and SHA256,
the exact engine/submodule commits, every replaced binding field, and the
remaining reproduction gaps. Parsing and comparison confirmed that all
nonbinding values—including every numeric and boolean setting—match the source
TOMLs. No PrimeRL training or container check was run for this backport.

The retained status is `historical_recipe_not_runtime_qualified`. For the
reported training history, reward definitions and local-only datasets, see the
[original technical reference](https://github.com/OpenEuroLLM/post-training-hub/blob/34f57176b7bb82cb1e7292ae066870ab6a6e8a4e/docs/prelude-9b-v3-tech-report-reference.md#5-phase-3--32k-mixed-rlvr-lumiopenprime-rlbd555379).
