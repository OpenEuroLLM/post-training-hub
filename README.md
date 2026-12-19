# OpenEuroLLM Post-Training Hub

A lightweight hub for post-training experiments. Actual SFT and RL recipes live in small, dated directories under `models/`; offline CPU fixtures and tiny tests stay separate. `./hub sft` handles SFT launch, recovery, and run evidence, while `./hub prime-rl` runs and audits natively prepared Prime-RL bundles.

## Quickstart: run SFT on a cluster

From a checkout with an active Slurm allocation (`SLURM_JOB_ID`), a private bindings preset for your cluster and local model assets, and a reviewed Prelude Phase 1 JSONL subset:

```bash
./hub sft run models/prelude/next/sft/2026-12-18-release-continuation \
  --bindings /private/prelude-lumi.json \
  --data /private/reviewed.jsonl \
  --allocation "$SLURM_JOB_ID"
```

`2026-12-18-release-continuation` is a 4-step continued-SFT runtime walkthrough starting from the pinned released Prelude SFT v0.1 checkpoint (low LR `1e-7`, 2 reviewed rows). It exercises the 9.09B training and export path—it is not a reproduction of original training or a model improvement. The full Stage 1 recipe lives separately in [`models/prelude/next/sft/prelude-v01-scale/`](models/prelude/next/sft/prelude-v01-scale/README.md).

`./hub` runs on system Python 3.11+ with no virtualenv or `uv sync`, and never downloads assets, reserves allocations, or uploads outputs.

## Track and recover SFT runs

- **Check progress and logs:** `./hub sft status <attempt-dir>`
- **Resume an interrupted run:** `./hub sft resume <attempt-dir> --allocation "$SLURM_JOB_ID"`
- **Collect delayed outputs:** `./hub sft finish <attempt-dir> --allocation "$SLURM_JOB_ID"`

## Current status

- **SFT walkthrough (`2026-12-18-release-continuation`):** Training, collection, exact export audit, checkpoint readback, and paired evaluation completed. The 64-item screen and four generation probes per checkpoint retain the released incumbent. See [SFT results](qualification/lumi/release_continuation/RESULTS.md) and [evaluation](qualification/lumi/release_continuation/EVALUATION.md).
- **Full Stage 1 SFT (`prelude-v01-scale`):** Dense 64K training, recovery, and readback passed on 1-node TensorWave and 2-node LUMI; the full scientific schedule is not yet qualified.
- **Native Prime-RL:** On TensorWave, the full Prelude 9B FP32 reference completed its bounded end-to-end diagnostic (seven native RL updates, checkpoint audit, fresh FP32 sampler reload/readback, and a 64-item BF16/8192 development evaluation). The public `prime-rl postrun` workflow also completed that postrun workflow on the existing seven-update FP32 checkpoint without retraining, independently audited from retained records at its pinned execution commit. Both establish a bounded diagnostic workflow only—neither qualifies a release, model improvement, later CPU-only changes, or the ordinary BF16 recipe. See [TensorWave status](qualification/prime_rl/tensorwave/README.md) for commit pins, limits, and preserved earlier failures. Next, use this FP32 baseline to diagnose the ordinary BF16 recipe. LUMI work is paused.

## Where to go next

- **Authoring Prelude experiments:** [Prelude next guide](models/prelude/next/README.md)
- **Full Stage 1 SFT recipe:** [Prelude Stage 1 scale candidate](models/prelude/next/sft/prelude-v01-scale/README.md)
- **Native Prime-RL recipe (unqualified):** [Bounded IFEval RL](models/prelude/next/rl/2026-12-18-bounded-ifeval/README.md)
- **Native Prime-RL CLI (`./hub prime-rl run` / `postrun`; prepared-bundle GPU trial pending):** [Running native Prime-RL](docs/PRIME_RL_POSTRUN.md)
- **First time on a cluster:** [Cluster setup](docs/CLUSTER_SETUP.md)
- **Offline CPU fixtures and tiny tests:** [CPU workflow](docs/CPU_WORKFLOW.md)
- **PR and evidence workflow:** [Collaboration](docs/COLLABORATION.md)
- **Historical Prelude v0.1 and RLVR:** [models/prelude/v0.1](models/prelude/v0.1/README.md)
- **CLI reference (`check`/`prepare`/`collect`):** [Reference](docs/REFERENCE.md)
