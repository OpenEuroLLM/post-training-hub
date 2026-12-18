# Prelude: next

Start new SFT experiments from [`sft/baseline/`](sft/baseline/run.yaml) (a 2-step fixture). You do not need to configure RLVR, evaluation, or release campaigns to run SFT. For real-scale work, see the [Stage 1 scale candidate](sft/prelude-v01-scale/README.md) and [LUMI qualification runbook](../../../docs/MORNING_LUMI.md).

## Before you start

To run on a cluster, you need:

- An active Slurm allocation (`SLURM_JOB_ID`).
- A private JSON bindings preset pointing to your local model assets, site paths, container, and scheduler settings ([Cluster setup](../../../docs/CLUSTER_SETUP.md)). Assets are never auto-downloaded.
- A reviewed UTF-8 conversational `.jsonl` dataset. Preparation streams records without fixed row or file-size caps (memory scales with the largest record) and rejects over-context assistant prefixes rather than silently truncating them.

`./hub` uses system Python 3.11+ stdlib; the native container provides training dependencies, so no `uv sync` or virtualenv is needed on the cluster.

## Authoring and running an experiment

Each SFT run directory contains three files:

| File | What it controls |
|---|---|
| `run.yaml` | Run name, owner, and native trainer refs |
| `model.yaml` | Base model, tokenizer, and chat template pins |
| `train.yaml` | Native training settings (edit hyperparameters here; baseline is 2 steps) |

Copy `sft/baseline/`, use a [date plus descriptive tags](NAMING.md) for the directory and `name` in `run.yaml`, and edit `train.yaml`:

```bash
cp -r models/prelude/next/sft/baseline models/prelude/next/sft/2026-12-18-new-mix
```

Launch the run (passing either the run directory or `run.yaml`):

```bash
./hub sft run models/prelude/next/sft/2026-12-18-new-mix \
  --bindings /private/prelude-lumi.json \
  --data /private/reviewed.jsonl \
  --allocation "$SLURM_JOB_ID"
```

Verify the printed model, dataset, and site summary at startup—both `--bindings` and `--data` are scientific inputs.

## Status, resuming, and finishing

- **Check status and logs:** `./hub sft status <attempt-dir>`
- **Resume an interrupted run:**
  ```bash
  ./hub sft resume <attempt-dir> --allocation "$SLURM_JOB_ID"
  ```
  `resume` creates a new attempt preserving the original run's science, dataset, site, and world size. Do not edit continuation fields in your bindings file. If you change hyperparameters, data, or parent weights, start a new run directory instead.
- **Finish delayed collection:**
  ```bash
  ./hub sft finish <attempt-dir> --allocation "$SLURM_JOB_ID"
  ```
  `finish` only observes the original step and collects outputs; it never launches training. If the controller was hard-killed before recording process evidence, inspect the step manually before recovering.

## Next steps

- **RL:** The [dated Nibbling adaptation](rl/2026-12-18-nibble-rl/README.md) starts from released SFT v0.1 and has independently prepared teacher and distillation configs. Native CPU validation is complete; GPU qualification is pending.
- **Evaluation:** These SFT commands never reserve allocations, auto-evaluate, or upload outputs. Evaluate collected checkpoints separately with `oellm-eval`.
- **PR review:** Commit your run directory (`run.yaml`, `model.yaml`, `train.yaml`) and keep private bindings and datasets outside Git ([Collaboration](../../../docs/COLLABORATION.md)).
- **Advanced CLI:** Installed `uv run hub` supports YAML bindings and lower-level `check`/`prepare`/`collect` commands ([Native integration](../../../docs/NATIVE_INTEGRATION.md), [Reference](../../../docs/REFERENCE.md)).
- **Prior results and legacy paths:** A tiny synthetic two-node LUMI baseline passed separately ([results](../../../qualification/lumi/two_node/RESULTS.md)); real-scale and public-interface GPU qualification are tracked in the [LUMI runbook](../../../docs/MORNING_LUMI.md). Historical Prelude v0.1 and RLVR recipes live under [`models/prelude/v0.1/`](../v0.1/README.md).
