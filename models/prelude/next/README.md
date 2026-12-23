# Prelude: next

Post-training experiments for the next Prelude line live here as dated directories (`YYYY-MM-DD-tag`; see [NAMING.md](NAMING.md)). Native SFT and RL configs are authored separately—you do not need RL, evaluation, or release wiring to run SFT. Offline CPU fixtures and tiny tests are kept separately in [CPU workflow](../../../docs/CPU_WORKFLOW.md).

## Prerequisites

- An active Slurm allocation (`SLURM_JOB_ID`).
- A private bindings JSON pointing to your cluster paths, container, and local model assets ([Cluster setup](../../../docs/CLUSTER_SETUP.md)). Assets are never auto-downloaded.
- A local reviewed UTF-8 JSONL dataset matching the run's `source.yaml` ([source authoring](../../../docs/SOURCE_INTERFACE.md)).

`./hub` uses system Python 3.11+ on the cluster; the native container provides training dependencies.

## SFT layout and quickstart

Each SFT directory keeps the experiment config and data interface together:

| File | Controls |
|---|---|
| `run.yaml` | Experiment name, owner, and native trainer refs |
| `model.yaml` | Base model, tokenizer, and chat template pins |
| `train.yaml` | Native training hyperparameters |
| `source.yaml` | Input format and field mapping |

To verify the 9.09B SFT and export path, run [`sft/2026-12-18-release-continuation/`](sft/2026-12-18-release-continuation/run.yaml):

```bash
./hub sft run models/prelude/next/sft/2026-12-18-release-continuation \
  --bindings /private/prelude-lumi.json \
  --data /private/reviewed.jsonl \
  --allocation "$SLURM_JOB_ID"
```

This is a 4-step **continued-SFT runtime walkthrough** starting from the pinned released Prelude SFT v0.1 checkpoint (2 reviewed Phase 1 rows, low LR `1e-7`). Training, collection, exact export audit, checkpoint readback and paired evaluation completed. The evaluation retains the released incumbent; this is not a model-improvement claim. See [SFT results](../../../qualification/lumi/release_continuation/RESULTS.md) and [evaluation](../../../qualification/lumi/release_continuation/EVALUATION.md). The earlier base-model walkthrough's repeated-newline failure remains in its [own ledger](../../../qualification/lumi/sft_export/RESULTS.md).

## Authoring a new SFT experiment

Copy a working run directory, give it a dated tag, update `name` in `run.yaml`, and edit `train.yaml`. If you change datasets, update `source.yaml` and replace the copied `data-selection.json` with [your own data review](../../../docs/DATASET_REVIEW.md):

```bash
cp -r models/prelude/next/sft/2026-12-18-release-continuation models/prelude/next/sft/2026-12-18-new-mix
```

Pass either the run directory or `run.yaml` to `./hub sft run` (and to `check`/`prepare` in the lower-level CLI). Verify the printed model, dataset, and site paths at startup.

## Track, resume, and finish

- **Status and logs:** `./hub sft status <attempt-dir>`
- **Resume an interrupted run:** `./hub sft resume <attempt-dir> --allocation "$SLURM_JOB_ID"` (reuses the original config, data, and topology; start a new run directory if you change inputs or hyperparameters)
- **Finish delayed collection:** `./hub sft finish <attempt-dir> --allocation "$SLURM_JOB_ID"` (collects outputs from the existing step without relaunching training)

## Full-scale SFT, RL, and references

- **Recovered v3 experiment:** [`sft/2026-12-22-v3-repeat/`](sft/2026-12-22-v3-repeat/README.md) keeps Stage 1, three independent cooldowns and the 55/25/20 merge separate, with local checkpoint pins and explicit historical/source gaps. Actual parent pins and conditioning support are required before launch.
- **Completed v3 engineering recipe:** [`sft/2026-12-23-v3-engineering/`](sft/2026-12-23-v3-engineering/README.md) packages the three-step Stage 1, independent two-step cooldowns, merge and native evaluation settings. Private datasets/runtime and a new merged-export readback remain required; this is not historical replay or full-pipeline qualification.
- **Full Stage 1 SFT:** [`sft/prelude-v01-scale/`](sft/prelude-v01-scale/README.md) holds the full-budget Stage 1 recipe and staged probes. Dense 64K training, recovery, and readback passed on 1-node TensorWave and 2-node LUMI; the full scientific schedule is not yet qualified.
- **Poro-source async RL (`>=32,768` minimum context target):** [`rl/2026-12-23-poro-source-async-32k/`](rl/2026-12-23-poro-source-async-32k/README.md) links the stock asynchronous two-arm math diagnostic (English/Finnish) with native prepare, run, audit, and recovery. Native TOMLs own the science; remains under validation (numerically and full-32K unqualified).
- **Native nine-arm RL (`>=32,768` minimum context target):** [`rl/2026-12-23-native-nine-arm-32k/`](rl/2026-12-23-native-nine-arm-32k/README.md) links the corrected Run 3d nine-reward-arm path on a single 8-GPU node with a frozen 49K judge (fresh parent, not Run 2 replay). Native Prime-RL owns the TOMLs and commands; currently CPU-checked only and under validation.
- **Earlier shorter-context BF16 IFEval smoke:** [`rl/2026-12-21-ordinary-bf16-ifeval/`](rl/2026-12-21-ordinary-bf16-ifeval/README.md) and the [Prime-RL run/postrun guide](../../../docs/PRIME_RL_POSTRUN.md) remain available for their shorter-context BF16 smoke scope (unqualified for 32K or release; see [detailed status](../../../docs/PROGRESS.md)).
- **Evaluation, workflow, and history:** Evaluate exported checkpoints separately with `oellm-eval`. See [Collaboration](../../../docs/COLLABORATION.md), [Native integration](../../../docs/NATIVE_INTEGRATION.md), [Reference](../../../docs/REFERENCE.md), and [`models/prelude/v0.1/`](../v0.1/README.md).
