# Prelude RLVR: historical run recipes

Recorded PrimeRL experiments that followed the [Prelude v0.1 SFT release](../README.md). **Prelude v0.1 is the pre-RL SFT model; these RL continuations are separate.**

The six TOML templates keep the executed training settings, nine-environment reward mix, thinking-mode rules, and sampling parameters intact, with local paths and server addresses parameterized as `${...}` placeholders. They are reference recipes awaiting local bindings and runtime validation, not ready-to-submit jobs.

## Runs and lineage

| Run | Starting checkpoint | Schedule and horizon | Completed / selected lineage |
|---|---|---|---|
| [Run 1](run1_j66852/orch_config.toml) · [trainer](run1_j66852/train_config.toml) | Retained global-step-60 checkpoint | Constant `1e-6`, configured `max_steps = 240` | Restart ran 90 local steps (g60 → g150) |
| [Run 2](run2_j67029/orch_config.toml) · [trainer](run2_j67029/train_config.toml) | Run 1 `weights/step_90` (g150) | Cosine `1e-6 → 1e-7`, configured `max_steps = 250` | Selected at local step 150 (g151 → g300) |
| [Run 3d](run3d_j67615/orch_config.toml) · [trainer](run3d_j67615/train_config.toml) | Run 2 `weights/step_150` (g300) | Cosine `4e-7 → 1.5e-7`, configured `max_steps = 150` | Completed 150 steps (g301 → g450) |

Keep the recorded `max_steps` values when reproducing a run—in Run 2 especially, `max_steps = 250` governs the cosine learning-rate decay up to the selected step 150 checkpoint. Full replay from the SFT model is not self-contained: the initial g0–g60 config was not archived, and the prompt-exclusion cursor files used by Run 2 and Run 3d (`exclude_tasks_run1_step150.json`, `exclude_tasks_run2_step150.json`) are external and not included here.

## Inputs and execution site

Copy [`bindings.example.yaml`](bindings.example.yaml) outside Git and fill it in for one run. All values start unbound and separate local policy/judge checkpoints, nine dataset paths, rollout/judge endpoints, and cluster settings from the TOMLs.

- **Historical topology:** 6 nodes × 8 MI325X GPUs — 1 trainer node, 1 `Qwen3.8-27B` judge node, and 4 rollout nodes (32 vLLM instances).
- **Engine and runtime:** [`LumiOpen/prime-rl` (`bd555379`)](https://github.com/LumiOpen/prime-rl/tree/bd555379e81a793870e87e2dfaff4bba43da90fc) with Python 3.12 and `primus_v26.2_moefix.sif`. Container bytes, local dependency wheels, model/data hashes, GlotLID, and NLTK resources must be supplied and verified on your target site.
- **No Hub renderer yet:** Do not pass the placeholder TOMLs directly to PrimeRL. The [pinned historical launcher](https://github.com/OpenEuroLLM/post-training-hub/blob/34f57176b7bb82cb1e7292ae066870ab6a6e8a4e/scripts/rl/launch_prelude_9b_rlvr.sbatch) shows the inference, orchestrator, and `torchrun` commands, but it renders its own configs from environment variables with smaller smoke defaults and does not consume these six files directly.

## Provenance and reference

All training, reward, and sampling settings match the original source TOMLs; only local paths and endpoints were parameterized. [`provenance.json`](provenance.json) records the source files, hashes, engine/submodule commits, replaced binding fields, and reproduction gaps. PrimeRL and the container runtime have not been executed or validated here.

For the training history, reward definitions, and local-only datasets, see the [original technical reference](https://github.com/OpenEuroLLM/post-training-hub/blob/34f57176b7bb82cb1e7292ae066870ab6a6e8a4e/docs/prelude-9b-v3-tech-report-reference.md#5-phase-3--32k-mixed-rlvr-lumiopenprime-rlbd555379).
