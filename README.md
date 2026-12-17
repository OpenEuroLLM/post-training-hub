# OpenEuroLLM Post-Training Hub

This repository holds post-training run configurations and coordination tools for OpenEuroLLM models. Each run keeps its scientific choices—model pins and native training settings—in small YAML files under `models/<line>/<release>/`, while domain repositories handle execution (`OpenEuroLLM/post-training` for SFT, `prime-rl` for RLVR, WP3 tools for data packaging, and `oellm-eval` for evaluation).

## Quick start: standalone Prelude SFT (`models/prelude/next/sft/baseline/`)

Requires Python 3.12+ and [`uv`](https://docs.astral.sh/uv/).

**1. Install and check the run**

```bash
uv sync --locked
uv run hub sft check models/prelude/next/sft/baseline/run.yaml
```

This checks the run's three authored files (`run.yaml`, `model.yaml`, `train.yaml`) without bindings, downloads, or runtime state.

**2. Edit settings and point to local assets**

- Edit scientific settings in [`models/prelude/next/sft/baseline/train.yaml`](models/prelude/next/sft/baseline/train.yaml) (currently a two-step SFT recipe).
- Copy [`examples/bindings/prelude-local.yaml`](examples/bindings/prelude-local.yaml) outside Git and point it to your pinned trainer checkout, local model/tokenizer/template, conversational `.jsonl` subset, output directory, and site configuration. The [LUMI example](clusters/lumi-native.yaml.example) keeps container and scheduler settings separate.

**3. Prepare an SFT handoff**

```bash
uv run hub sft prepare models/prelude/next/sft/baseline/run.yaml \
  --bindings /path/to/private/bindings.yaml \
  --output /path/to/fresh-handoff
```

`hub sft prepare` validates local inputs (currently bounded to 1–100 conversations / 2 MB) and delegates schema validation, code freezing, and launch rendering to `OpenEuroLLM/post-training`. It writes an inspectable handoff into a fresh directory without downloading assets or starting training.

**4. Launch and collect**

Run the exact `argv` and `cwd` from `command.json` through one outer scheduler task per node with the configured GPUs. The native launcher owns its container and distributed processes. After the attempt stops, collect its configuration, metrics, and checkpoint inventory:

```bash
uv run hub sft collect /path/to/fresh-handoff \
  --output /path/to/fresh-evidence \
  --execution-receipt /path/to/attempt-process-result.json
```

Evaluate collected checkpoints independently with pinned `oellm-eval` (existing `hub campaign collect-eval` remains supported; see [native eval qualification](qualification/native_eval/README.md)). See [`models/prelude/next/README.md`](models/prelude/next/README.md) for resume rules and the existing `campaign.yaml` entrypoint.

## RLVR and historical Prelude v0.1

- **Standalone RLVR:** Historical `prime-rl` trainer/orchestrator templates, bindings, and native component preparation live under [`models/prelude/v0.1/rlvr/`](models/prelude/v0.1/rlvr/README.md), with lineage and fork decisions recorded in [`RUN_HISTORY.md`](models/prelude/v0.1/rlvr/RUN_HISTORY.md).
- **Prelude v0.1 / SFT v3:** Backported stages, 55/25/20 merge, data accounting, and report inputs live under [`models/prelude/v0.1/`](models/prelude/v0.1/README.md).

## Current scope

- **Available locally:** Standalone SFT `check` / `prepare` / `collect` (sharing the same native preparation and collection services as `hub campaign`), bounded dataset sampling and review, portable review packets, and report-table exports. See [`docs/NATIVE_INTEGRATION.md`](docs/NATIVE_INTEGRATION.md) for the explicit upstream patch, resume constraints, and locking contract.
- **Qualified on LUMI:** Bounded two-node native SFT, interrupt/continue, checkpoint checks, and native evaluation in a second container. See [what passed and its limits](qualification/lumi/two_node/RESULTS.md).
- **Pending:** Full-corpus and release readiness, large-model/strategy qualification, the complete evaluation matrix, Prime-RL GPU execution, and frozen consortium evaluation policy ([OpenEuroLLM/Taskboard#464](https://github.com/OpenEuroLLM/Taskboard/issues/464)).
- **Offline walkthroughs:** Try the offline CPU loop on synthetic fixtures in [`docs/CPU_WORKFLOW.md`](docs/CPU_WORKFLOW.md). Earlier single-GPU Slurm diagnostics are documented in [`docs/GPU_WORKFLOW.md`](docs/GPU_WORKFLOW.md) and do not qualify the native launcher above.

## Guides

- **Prelude next & run-first layout:** [`models/prelude/next/README.md`](models/prelude/next/README.md) · [`docs/STAGE_COMPOSITION.md`](docs/STAGE_COMPOSITION.md)
- **Native integration & upstream gaps:** [`docs/NATIVE_INTEGRATION.md`](docs/NATIVE_INTEGRATION.md) · [`docs/UPSTREAM_GAPS.md`](docs/UPSTREAM_GAPS.md)
- **Workflows, datasets, and reports:** [`docs/WORKFLOWS.md`](docs/WORKFLOWS.md) · [`docs/DATASET_REVIEW.md`](docs/DATASET_REVIEW.md) · [`docs/DATA_RECIPES.md`](docs/DATA_RECIPES.md) · [`docs/REPORTS.md`](docs/REPORTS.md)
- **Collaboration & PR review:** [`docs/COLLABORATION.md`](docs/COLLABORATION.md)
- **Offline CPU walkthrough, GPU diagnostics, and reference:** [`docs/CPU_WORKFLOW.md`](docs/CPU_WORKFLOW.md) · [`docs/GPU_WORKFLOW.md`](docs/GPU_WORKFLOW.md) · [`docs/ADAPTERS.md`](docs/ADAPTERS.md) · [`docs/PROGRESS.md`](docs/PROGRESS.md) · [`docs/REFERENCE.md`](docs/REFERENCE.md)
