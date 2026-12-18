# OpenEuroLLM Post-Training Hub

A lightweight hub for post-training experiments. Native SFT and RL configs live in small, dated directories under `models/`. Domain trainers run the jobs; `./hub sft` handles SFT launch, recovery, and run evidence.

## Run SFT on a cluster

From a checkout with an active Slurm allocation (`SLURM_JOB_ID`), a private bindings preset for your cluster and local model assets, and a reviewed Prelude Phase 1 JSONL subset:

```bash
./hub sft run models/prelude/next/sft/2026-12-18-export-chain \
  --bindings /private/prelude-lumi.json \
  --data /private/reviewed.jsonl \
  --allocation "$SLURM_JOB_ID"
```

`2026-12-18-export-chain` is a four-step walkthrough of the actual 9.09B stack; the full Stage 1 candidate is separate. `./hub` runs on system Python 3.11+ with no cluster virtualenv or `uv sync`, and never downloads assets, reserves allocations, or uploads outputs.

## Track and recover runs

- **Check progress and logs:** `./hub sft status <attempt-dir>`
- **Resume an interrupted run:** `./hub sft resume <attempt-dir> --allocation "$SLURM_JOB_ID"`
- **Collect delayed outputs:** `./hub sft finish <attempt-dir> --allocation "$SLURM_JOB_ID"`

## Current status

- **SFT:** `2026-12-18-export-chain` completed on 9.09B on LUMI (4 steps, exports at 2 and 4; [weight audit and checkpoint readback passed; likelihood screen completed](qualification/lumi/sft_export/RESULTS.md); repetitive sampled generation is under investigation). Dense 64K training, recovery, and readback passed on 1-node TensorWave and 2-node LUMI; the full scientific schedule is not yet qualified.
- **RL:** Native RL is authored separately. A frozen LUMI runtime passes 13 CPU imports. Tiny-model GPU parity passed; Prelude 9B parity, RL updates, export, and reevaluation remain in progress.

## Where to go next

- **Authoring Prelude experiments:** [Prelude next guide](models/prelude/next/README.md)
- **First time on a cluster:** [Cluster setup](docs/CLUSTER_SETUP.md)
- **Full Stage 1 SFT candidate:** [Prelude Stage 1 scale candidate](models/prelude/next/sft/prelude-v01-scale/README.md)
- **PR and evidence workflow:** [Collaboration](docs/COLLABORATION.md)
- **Offline CPU walkthrough:** [CPU workflow](docs/CPU_WORKFLOW.md)
- **Historical Prelude v0.1 and RLVR:** [models/prelude/v0.1](models/prelude/v0.1/README.md)
- **CLI reference (`check`/`prepare`/`collect`):** [Reference](docs/REFERENCE.md)
