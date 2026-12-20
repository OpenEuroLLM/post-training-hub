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

The everyday `sft run/status/resume/finish` controller runs on system Python 3.11+
with JSON bindings and site files. It prepares YAML-authored runs inside the
configured container. Advanced `sft check/prepare/collect` commands require the
installed Hub environment; local preparation also needs the compatible tokenizer
dependencies. Use `uv run hub ...` there, or `python -m prelude_hub ...` in the
selected installed environment. `native_python` selects subsequent native
subprocesses; it does not select the interpreter for local canonicalization.
The checkout launcher never downloads assets, reserves allocations, or uploads outputs.

## Track and recover SFT runs

- **Check progress and logs:** `./hub sft status <attempt-dir>`
- **Resume an interrupted run:** `./hub sft resume <attempt-dir> --allocation "$SLURM_JOB_ID"`
- **Collect delayed outputs:** `./hub sft finish <attempt-dir> --allocation "$SLURM_JOB_ID"`

## Current status

- **SFT walkthrough (`2026-12-18-release-continuation`):** Training, collection, exact export audit, checkpoint readback, and paired evaluation completed. The 64-item screen and four generation probes per checkpoint retain the released incumbent. See [SFT results](qualification/lumi/release_continuation/RESULTS.md) and [evaluation](qualification/lumi/release_continuation/EVALUATION.md).
- **Full Stage 1 SFT (`prelude-v01-scale`):** Dense 64K training, recovery, and readback passed on 1-node TensorWave and 2-node LUMI; the full scientific schedule is not yet qualified.
- **Native Prime-RL:** The connected TensorWave workflow—from the retained SFT step-4 export through bounded seven-update FP32/2048 RL and `./hub prime-rl postrun` (audit, fresh sampler readback, and 64-item BF16 eval)—now includes opt-in resident-weight verification on the full Prelude 9B export ([ledger](docs/reviews/connected-sft-rl-resident-postrun-20261220.json)). This confirms resident-weight correspondence only; overall qualification remains unassessed, and release or descendant reuse is not permitted. See [detailed status](docs/PROGRESS.md) for pins, limits, and LUMI status.

## Where to go next

- **Authoring Prelude experiments:** [Prelude next guide](models/prelude/next/README.md)
- **Full Stage 1 SFT recipe:** [Prelude Stage 1 scale candidate](models/prelude/next/sft/prelude-v01-scale/README.md)
- **Native Prime-RL recipe (unqualified):** [Bounded IFEval RL](models/prelude/next/rl/2026-12-18-bounded-ifeval/README.md)
- **Native Prime-RL CLI (`./hub prime-rl run` / `postrun`):** [Running native Prime-RL](docs/PRIME_RL_POSTRUN.md)
- **First time on a cluster:** [Cluster setup](docs/CLUSTER_SETUP.md)
- **Offline CPU fixtures and tiny tests:** [CPU workflow](docs/CPU_WORKFLOW.md)
- **PR and evidence workflow:** [Collaboration](docs/COLLABORATION.md)
- **Historical Prelude v0.1 and RLVR:** [models/prelude/v0.1](models/prelude/v0.1/README.md)
- **CLI reference (`check`/`prepare`/`collect`):** [Reference](docs/REFERENCE.md)
