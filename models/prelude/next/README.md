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

This is a 4-step **continued-SFT runtime walkthrough** starting from the exact pinned released Prelude SFT v0.1 checkpoint (2 reviewed Phase 1 rows, low LR `1e-7`)—not a reproduction of original training or a model improvement. Training and step 2/4 exports have completed, with collection, audit, and eval currently pending; the released parent matches across HF and vLLM on all 4 sanity prompts (natural EOS on translation, with a Finnish quality caveat). It supersedes `2026-12-18-export-chain`, which passed weight export checks but degenerated to repeated newlines on both HF and vLLM and is not a usable RL parent ([export ledger](../../../qualification/lumi/sft_export/RESULTS.md)).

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

- **Full Stage 1 SFT:** [`sft/prelude-v01-scale/`](sft/prelude-v01-scale/README.md) holds the full-budget Stage 1 recipe and staged probes. Dense 64K training, recovery, and readback passed on 1-node TensorWave and 2-node LUMI; the full scientific schedule is not yet qualified.
- **Native Prime-RL (blocked):** [`rl/2026-12-18-bounded-ifeval/`](rl/2026-12-18-bounded-ifeval/README.md) uses Prime-RL's native combined preparer and direct entrypoint with a separate site config. Config preparation works, but RL training is blocked by 9B trainer/sampler numerical parity failures across 3 variants; an explicit FP32 trainer head is CPU-tested and awaiting GPU qualification ([parity ledger](../../../qualification/prime_rl/lumi/PARITY_9B_20261218.md)).
- **Evaluation, workflow, and history:** Evaluate exported checkpoints separately with `oellm-eval`. See [Collaboration](../../../docs/COLLABORATION.md), [Native integration](../../../docs/NATIVE_INTEGRATION.md), [Reference](../../../docs/REFERENCE.md), and [`models/prelude/v0.1/`](../v0.1/README.md).
