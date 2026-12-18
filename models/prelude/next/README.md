# Prelude: next

Post-training experiments for the next Prelude line live here as dated, tagged directories (`YYYY-MM-DD-tag`; see [NAMING.md](NAMING.md)). Native SFT and RL configs are authored separately—you do not need RL, evaluation, or release wiring to run SFT.

## Prerequisites

- An active Slurm allocation (`SLURM_JOB_ID`).
- A private bindings JSON pointing to your cluster paths, container, and local model assets ([Cluster setup](../../../docs/CLUSTER_SETUP.md)). Assets are never auto-downloaded.
- A local reviewed UTF-8 JSONL dataset matching the run’s `source.yaml`. The example below uses a Prelude Phase 1 subset; [source authoring](../../../docs/SOURCE_INTERFACE.md) covers other formats.

`./hub` runs with system Python 3.11+ on the cluster (the native container supplies training dependencies, so no virtualenv or `uv sync` is needed).

## SFT layout and quickstart

Each SFT directory keeps the run and its inputs together:

| File | Controls |
|---|---|
| `run.yaml` | Experiment name, owner, and native trainer refs |
| `model.yaml` | Base model, tokenizer, and chat template pins |
| `train.yaml` | Native training hyperparameters |
| `source.yaml` | Input format and field mapping for schema-2 runs |

To exercise real 9.09B SFT and checkpoint export, run [`sft/2026-12-18-export-chain/`](sft/2026-12-18-export-chain/run.yaml) against your local reviewed data:

```bash
./hub sft run models/prelude/next/sft/2026-12-18-export-chain \
  --bindings /private/prelude-lumi.json \
  --data /private/reviewed.jsonl \
  --allocation "$SLURM_JOB_ID"
```

This bounded 4-step walkthrough completed on LUMI (with inference exports at steps 2 and 4 on 2 reviewed Phase 1 rows under experiment-only license disposition; [export weight audit and trainer-checkpoint readback passed; likelihood evaluation completed](../../../qualification/lumi/sft_export/RESULTS.md); repetitive sampled generation is under investigation). Its data review is scoped to that experiment; it does not approve a training corpus.

## Authoring a new SFT experiment

Copy a working run directory, give it a dated tag, update `name` in `run.yaml`, and edit `train.yaml`. If you change the data, update `source.yaml` and replace the copied `data-selection.json` with [your own data review](../../../docs/DATASET_REVIEW.md):

```bash
cp -r models/prelude/next/sft/2026-12-18-export-chain models/prelude/next/sft/2026-12-18-new-mix
```

Pass either the run directory or `run.yaml` to `./hub sft run` (and to `check`/`prepare` when using the lower-level CLI). Check the printed model, dataset, and site paths at startup.

## Status, resume, and finish

- **Status and logs:** `./hub sft status <attempt-dir>`
- **Resume an interrupted run:** `./hub sft resume <attempt-dir> --allocation "$SLURM_JOB_ID"` (creates a new attempt with the original science, data, site, and topology; start a new run directory if you change inputs or hyperparameters)
- **Finish delayed collection:** `./hub sft finish <attempt-dir> --allocation "$SLURM_JOB_ID"` (collects outputs from the existing step without launching training)

## Scale candidate, RL, and next steps

- **Stage 1 scale candidate:** [`sft/prelude-v01-scale/`](sft/prelude-v01-scale/README.md) holds the full-budget proposal and staged probes. Dense 64K training, recovery, and readback passed on 1-node TensorWave and 2-node LUMI; the full scientific schedule is not yet qualified.
- **RL:** Authored separately under `rl/`, starting with [`rl/2026-12-18-nibble-rl/`](rl/2026-12-18-nibble-rl/README.md). A frozen LUMI runtime passes 13 CPU imports. Tiny-model GPU parity passed; Prelude 9B parity, RL updates, export, and reevaluation remain in progress.
- **Evaluation, PRs, and reference:** Evaluate exported checkpoints separately with `oellm-eval`. See [Collaboration](../../../docs/COLLABORATION.md) for the branch, PR, and evidence loop; [Native integration](../../../docs/NATIVE_INTEGRATION.md) and [Reference](../../../docs/REFERENCE.md) for lower-level CLI (`check`/`prepare`/`collect`); and [`models/prelude/v0.1/`](../v0.1/README.md) for historical recipes.
