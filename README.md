# OpenEuroLLM Post-Training Hub

**OpenEuroLLM Post-Training Hub** is the thin T4.6 coordination, configuration, and QA-enforcement hub for post-training campaigns. It holds per-model campaign homes (`models/<line>/<release>/`), versioned contracts, immutable locks/receipts, and validation gates, while specialized OpenEuroLLM repositories own data pipelines, training/RL engines, and canonical evaluation execution.

## Proposed Prelude campaign (`models/prelude/next/`)

Install the pinned controller with `uv sync --locked`, then inspect the proposed Prelude campaign and prepare a bounded local-data SFT configuration handoff for a pinned `OpenEuroLLM/post-training` checkout:

```bash
# 1. Read-only campaign inspection: pins, owners, and readiness facts
uv run hub campaign check models/prelude/next/campaign.yaml

# 2. Prepare an immutable native SFT handoff (fresh output dir; no downloads or launch)
uv run hub campaign prepare models/prelude/next/campaign.yaml \
  --bindings /private/prelude-bindings.yaml \
  --output /work/prelude-run-001
```

See [`models/prelude/next/README.md`](models/prelude/next/README.md) and [`examples/bindings/prelude-local.yaml`](examples/bindings/prelude-local.yaml) for local bindings and the emitted native config/`launch.py` handoff, and [**docs/WORKFLOWS.md**](docs/WORKFLOWS.md) for the full researcher workflow. Edit the authored YAML and prepare a new handoff for each change; generated launch inputs are immutable. The campaign home holds seven authored YAML files: [`campaign.yaml`](models/prelude/next/campaign.yaml) (`campaign`), [`model.yaml`](models/prelude/next/model.yaml) (`model`), [`configs/data.yaml`](models/prelude/next/configs/data.yaml) (`data_plan`, referencing [`examples/catalog/dataset-inventory.json`](examples/catalog/dataset-inventory.json)), [`configs/sft.yaml`](models/prelude/next/configs/sft.yaml) (`training_plan`), [`configs/evaluation.yaml`](models/prelude/next/configs/evaluation.yaml) (`evaluation_plan`), [`experiments/judge-ab.yaml`](models/prelude/next/experiments/judge-ab.yaml) (`ablation_plan`, proposed next controlled experiment), and [`release/requirements.yaml`](models/prelude/next/release/requirements.yaml) (`release_requirements`).

## Ownership: thin hub vs. domain repositories

| Layer | Owning OpenEuroLLM repo(s) | What lives in `post-training-hub` |
|---|---|---|
| **Data & sidecars** | WP3 references (`training-data-catalogue`, `training-data-collection`, `training-data-packer`) & post-training repos (`post-training-decontamination`, `decontamination-benchmarks`, `posttraining-translation`, `openeurollm-model-identity`, `prelude-rl-environments`) | Pinned snapshots, sidecar schemas, dataset-admission reviews, selection/mix recipes |
| **SFT canonicalizer & QA** | Starts in `post-training-hub` (data -> multi-backend training boundary; movable later) | Canonical conversation schema, fail-closed adapters, tokenizer/collator loss-mask tests, permanent contract/drift validators |
| **Training, RL & conversion** | `OpenEuroLLM/post-training`, `oellm-rlvr`, `megatron-to-hf` | Campaign configs, native config handoff, immutable locks, lineage/consumption receipts |
| **Canonical evaluation** | Pinned `oellm-eval`, `JudgeArena`, upstream harnesses, consortium policy ([OpenEuroLLM/Taskboard#464](https://github.com/OpenEuroLLM/Taskboard/issues/464)) | Campaign suite configs, execution-receipt validation, per-example bundle checks, comparisons |
| **Released-checkpoint QA** | `post-training-hub` | Pre-publication QA gates in [`models/prelude/next/release/requirements.yaml`](models/prelude/next/release/requirements.yaml) |

## Current readiness

- **Available locally:** `hub campaign check` and `hub campaign prepare`, with CPU supervision and pinned native-consumer checks, bounded dataset sampling, SFT canonicalization, dataset admission, review packets, and report exports. Preparation produces an immutable handoff; GPU execution through this new native launcher remains unqualified.
- **Pending domain bindings:** Qualified `oellm-eval` receipt adapter (local greedy generation is a bounded execution screen only) and automated checks for pending gates in [`models/prelude/next/release/requirements.yaml`](models/prelude/next/release/requirements.yaml) (RoPE 4.x/5.x parity, tokenizer/GGUF conversion, `LICENSE`/model-card lint, identity/mode probes).
- **Bounded single-GPU reference route:** Documented separately in [**docs/GPU_WORKFLOW.md**](docs/GPU_WORKFLOW.md) (1 GPU, offline local weights, TensorWave synthetic-row trials; LUMI unqualified; live status in [`docs/PROGRESS.md`](docs/PROGRESS.md) and [`docs/GPU_QUALIFICATION.json`](docs/GPU_QUALIFICATION.json)).

## Guides

| Guide | Purpose |
|---|---|
| [**docs/WORKFLOWS.md**](docs/WORKFLOWS.md) | Primary Prelude path: `campaign check`/`prepare`, dataset admission, canonical eval, release QA |
| [**docs/DATASET_REVIEW.md**](docs/DATASET_REVIEW.md) | Aggregate decomposition, multilingual quality review, license allowlist & Llama restriction |
| [**docs/COLLABORATION.md**](docs/COLLABORATION.md) | Commit-before-freeze PR loop, private `hub review` packets, Git team decisions |
| [**docs/REPORTS.md**](docs/REPORTS.md) | Deterministic CSV/JSON/LaTeX technical-report exports (`hub report`) |
| [**docs/GPU_WORKFLOW.md**](docs/GPU_WORKFLOW.md) | Bounded single-GPU Slurm lock/resume/fork/evidence-screen route (`hub_gpu`, `configure.py`) |
| [**docs/ADAPTERS.md**](docs/ADAPTERS.md) | Training, evaluation, and optional WP3 `training-data-packer` adapters |
| [**docs/CPU_WORKFLOW.md**](docs/CPU_WORKFLOW.md) | Offline CPU dev loop (`hub demo`, `hub init`, `hub doctor`), backtracking, error recovery, full CLI index |
| [**docs/REFERENCE.md**](docs/REFERENCE.md) | Executable contracts, sample coverage, maintainer operations, qualification ledgers |

## Local development and offline tests

Requires Python 3.12+ and [`uv`](https://docs.astral.sh/uv/). `hub doctor`, `hub init`, and `hub demo` are offline CPU development commands, not GPU provisioning.

```bash
uv sync --locked && uv run pytest && uv run hub doctor
```

See [**docs/CPU_WORKFLOW.md**](docs/CPU_WORKFLOW.md) for the offline walkthrough and [**docs/PRELUDE_CONSUMER.md**](docs/PRELUDE_CONSUMER.md) for the pinned Prelude tokenizer/TRL collator check.
