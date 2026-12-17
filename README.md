# OpenEuroLLM Post-Training Hub

This repository keeps post-training run configurations—model pins and native training settings—in small YAML files under `models/`, while domain trainers handle execution.

## Everyday SFT run

From a checkout on a cluster with an active Slurm allocation (`SLURM_JOB_ID`), a private JSON bindings preset, and a reviewed `.jsonl` dataset:

```bash
./hub sft run models/prelude/next/sft/baseline \
  --bindings /private/prelude-lumi.json \
  --data /private/reviewed.jsonl \
  --allocation "$SLURM_JOB_ID"
```

`./hub` uses Python 3.11+ from the system—no `uv sync` or virtualenv is needed on the cluster, and the native container provides training dependencies.

`run` validates your inputs, creates a fresh attempt directory, launches the native trainer on your allocation, waits for completion, and retains logs, metrics, and checkpoint locations automatically. Check the printed model, dataset, and site paths at startup: your bindings preset selects local model assets as well as site/container settings, and nothing is downloaded automatically.

## Checking status and recovering

- **Check progress or log paths:** `./hub sft status <attempt-dir>`
- **Resume an interrupted run:** `./hub sft resume <attempt-dir> --allocation "$SLURM_JOB_ID"`
- **Finish pending collection:** If Slurm accounting or collection is delayed, use `./hub sft finish <attempt-dir> --allocation "$SLURM_JOB_ID"`; it never launches training. A hard-killed controller with missing process evidence needs manual inspection.

## Current scope

The current data adapter supports 1–100 conversations (up to 2 MB), and the baseline recipe runs 2 steps. `run` does not reserve Slurm allocations, auto-evaluate checkpoints, or upload outputs. The underlying bounded two-node LUMI training and evaluation path passed separately; the new `run` interface is undergoing its own qualification. Full-corpus training and release readiness remain open.

## Where to go next

- **First time on a cluster?** See [Cluster setup](docs/CLUSTER_SETUP.md) for obtaining or configuring a private JSON bindings preset.
- **Changing experiments, resuming, and PR review:** [Prelude next guide](models/prelude/next/README.md)
- **Historical Prelude v0.1 and RLVR:** [models/prelude/v0.1](models/prelude/v0.1/README.md)
- **Offline CPU walkthrough:** [CPU workflow](docs/CPU_WORKFLOW.md)
- **Reference & advanced CLI (`check`/`prepare`/`collect`):** [Reference](docs/REFERENCE.md)
