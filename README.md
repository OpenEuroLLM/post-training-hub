# OpenEuroLLM Post-Training Hub

A lightweight hub for post-training experiments. Actual SFT and RL recipes live in small, dated directories under `models/`; offline CPU fixtures and tiny tests stay separate. `./hub sft` handles SFT launch, recovery, and run evidence, while `./hub prime-rl` runs and audits natively prepared Prime-RL bundles.

Our experiment tooling and environment checks belong here. See the agreed
[scope and pre-training checks](docs/VALIDATION_SCOPE.md).

## Quickstart: run SFT on a cluster

From a checkout with an active Slurm allocation (`SLURM_JOB_ID`), a private bindings preset for your cluster and local model assets, and a reviewed Prelude Phase 1 JSONL subset:

```bash
./hub sft run models/prelude/next/sft/2026-12-18-release-continuation \
  --bindings /private/prelude-lumi.json \
  --data /private/reviewed.jsonl \
  --allocation "$SLURM_JOB_ID"
```

`2026-12-18-release-continuation` is a 4-step continued-SFT runtime walkthrough starting from the pinned released Prelude SFT v0.1 checkpoint (low LR `1e-7`, 2 reviewed rows). It exercises the 9.09B training and export path—it is not a reproduction of original training or a model improvement. The full Stage 1 recipe lives separately in [`models/prelude/next/sft/prelude-v01-scale/`](models/prelude/next/sft/prelude-v01-scale/README.md).

TRL (`post-training-trl`) is the default, maintained SFT path. The everyday SFT
commands run on system Python 3.11+ with JSON bindings and site files; YAML
loading and preparation run inside the configured container. Advanced
`check/prepare/collect` commands require an installed Hub environment; see
[Selecting an SFT implementation](docs/SFT_IMPLEMENTATIONS.md), including the
unqualified Megatron exploration path. The checkout launcher never downloads
assets, reserves allocations, or uploads outputs.

## Track and recover SFT runs

- **Check progress and logs:** `./hub sft status <attempt-dir>`
- **Resume an interrupted run (TRL):** `./hub sft resume <attempt-dir> --allocation "$SLURM_JOB_ID"`
- **Collect delayed outputs:** `./hub sft finish <attempt-dir> --allocation "$SLURM_JOB_ID"`

## Current status

- **SFT walkthrough (`2026-12-18-release-continuation`):** Training, collection, exact export audit, checkpoint readback, and paired evaluation completed. The 64-item screen and four generation probes per checkpoint retain the released incumbent. See [SFT results](qualification/lumi/release_continuation/RESULTS.md) and [evaluation](qualification/lumi/release_continuation/EVALUATION.md).
- **Full Stage 1 SFT (`prelude-v01-scale`):** Dense 64K training, recovery, and readback passed on 1-node TensorWave and 2-node LUMI; the full scientific schedule is not yet qualified.
- **Native Prime-RL (`>=32,768` context target):** Active RL targets a minimum 32,768-token training context (trajectories need not all reach 32K) across two retained recipes, both under validation and unqualified for release: [Poro-source stock async 32K](models/prelude/next/rl/2026-12-23-poro-source-async-32k/README.md) (two math arms; run/resume diagnostic) and [native 9-arm Run 3d 32K](models/prelude/next/rl/2026-12-23-native-nine-arm-32k/README.md) (nine reward arms, 49K judge; CPU-checked only). See [LUMI](qualification/prime_rl/lumi/README.md) and [TensorWave](qualification/prime_rl/tensorwave/README.md) evidence or [live status](https://github.com/OpenEuroLLM/post-training-hub/issues).

## Where to go next

- **Authoring Prelude experiments:** [Prelude next guide](models/prelude/next/README.md)
- **Merge compatible BF16 exports on CPU:** [Checkpoint merging](docs/CHECKPOINT_MERGING.md)
- **Choose TRL or explore Megatron:** [SFT implementations](docs/SFT_IMPLEMENTATIONS.md)
- **Full Stage 1 SFT recipe:** [Prelude Stage 1 scale candidate](models/prelude/next/sft/prelude-v01-scale/README.md)
- **32K+ RL recipes (under validation):** [Poro-source async math diagnostic](models/prelude/next/rl/2026-12-23-poro-source-async-32k/README.md) or [native 9-arm Run 3d](models/prelude/next/rl/2026-12-23-native-nine-arm-32k/README.md); the earlier shorter-context [ordinary BF16 IFEval smoke](models/prelude/next/rl/2026-12-21-ordinary-bf16-ifeval/README.md) remains available for its own scope.
- **Native Prime-RL CLI (`./hub prime-rl run` / `status` / `postrun`):** [Running native Prime-RL](docs/PRIME_RL_POSTRUN.md). Inspect an existing preparation with `./hub prime-rl status <prep-dir>`; this reads saved evidence without site access or relaunching workers.
- **First time on a cluster:** [Cluster setup](docs/CLUSTER_SETUP.md)
- **Offline CPU fixtures and tiny tests:** [CPU workflow](docs/CPU_WORKFLOW.md)
- **PR and evidence workflow:** [Collaboration](docs/COLLABORATION.md)
- **Historical Prelude v0.1 and RLVR:** [models/prelude/v0.1](models/prelude/v0.1/README.md)
- **CLI reference (`check`/`prepare`/`collect`):** [Reference](docs/REFERENCE.md)
