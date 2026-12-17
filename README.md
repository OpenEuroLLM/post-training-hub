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

`./hub` runs with system Python 3.11+—no `uv sync` or virtualenv is needed on the cluster, and the native container supplies training dependencies.

`run` validates your inputs, creates a fresh attempt directory, launches the native trainer on your allocation, waits for completion, and retains logs, metrics, and checkpoint locations. Check the printed model, dataset, and site paths at startup: your bindings preset selects local model assets as well as site settings, and nothing is downloaded automatically.

## Status and recovery

- **Check progress and logs:** `./hub sft status <attempt-dir>`
- **Resume an interrupted run:** `./hub sft resume <attempt-dir> --allocation "$SLURM_JOB_ID"` (creates a new attempt using the original science, data, site, and world size)
- **Finish delayed collection:** `./hub sft finish <attempt-dir> --allocation "$SLURM_JOB_ID"` (observes and collects only; never launches training; inspect manually if a hard-killed controller left missing process evidence)

## Scope

The training path streams UTF-8 JSONL inputs without fixed row-count or file-size caps, rejecting over-context assistant prefixes rather than silently truncating them. The `baseline` recipe is a 2-step fixture; the [real-scale Prelude candidate](models/prelude/next/sft/prelude-v01-scale/README.md) is separate and not yet GPU-qualified. These SFT commands never reserve Slurm allocations, auto-evaluate checkpoints, or upload outputs.

## Where to go next

- **First time on a cluster?** [Cluster setup](docs/CLUSTER_SETUP.md)
- **Authoring experiments, resuming, and PR review:** [Prelude next guide](models/prelude/next/README.md)
- **Real-scale Prelude candidate:** [Prelude Stage 1 scale candidate](models/prelude/next/sft/prelude-v01-scale/README.md)
- **Historical Prelude v0.1 and RLVR:** [models/prelude/v0.1](models/prelude/v0.1/README.md)
- **Offline CPU walkthrough:** [CPU workflow](docs/CPU_WORKFLOW.md)
- **Reference and lower-level CLI (`check`/`prepare`/`collect`):** [Reference](docs/REFERENCE.md)
