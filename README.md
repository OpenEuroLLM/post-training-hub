# Prelude Hub

Prelude Hub is a reproducible post-training workflow for research teams running parallel model lines across clusters. Declare a scientific change in flat YAML, preview its data and budget impact before spending compute, freeze immutable locks, and hand off verifiable evidence without overwriting history.

**Start offline:** The default CPU workflow needs no GPUs, weights, or credentials. Opt-in single-GPU Slurm execution is covered in [the GPU guide](docs/GPU_WORKFLOW.md); current qualification and scope limits live in [PROGRESS.md](docs/PROGRESS.md).

## Quick start (CPU only, ~2 minutes)

Requirements: Python 3.12+ and [`uv`](https://docs.astral.sh/uv/). No GPUs, model weights, or remote credentials are needed.

```bash
# 1. Install pinned dependencies
uv sync --locked

# 2. Verify local readiness (CPU tokenizer, loss masks, and configured adapter subprocesses)
uv run hub doctor

# 3. Run the end-to-end two-arm CPU demo in a fresh directory
uv run hub demo --workspace /tmp/prelude-demo
```

To start an editable campaign instead of the demo, run `uv run hub init /tmp/prelude-work` (or `uv run hub init . --in-place` inside an existing Git checkout), then follow [**docs/WORKFLOWS.md**](docs/WORKFLOWS.md).

## What the CPU workflow exercises

| Real work | Simulated work (`simulation: true`) |
|---|---|
| Bounded data parsing, cleaning, deduplication, admission checks, selection and mixing | LLM quality judgments and generated evaluation answers |
| Tokenization, chat templates and loss-mask validation | Training optimizer steps, checkpoint weights and model merges |
| Immutable storage, checkpoint lineage, evidence verification and technical reports | Scheduler submission and optional synthetic measurements |

Simulation stays visible in every descendant artifact. Passing this workflow establishes software behavior; scientific claims need real measurements and their own review. The hub does not download full corpora or upload data, models or evidence.

## Five concepts to keep in mind

1. **Authored files and runtime state.** Keep scientific YAML, code, reusable site templates and team decisions in Git. Generated artifacts belong in the ignored `.hub/` store; filled private site bindings stay outside Git.
2. **Data recipes and mixes.** Recipes describe canonicalization, cleaning, judging and selection; mixes combine their pinned results with explicit weights. Admission rules follow every source into its descendants.
3. **Experiments and locks.** An experiment states a hypothesis and the permitted difference between two arms. Commit code and authored inputs before freezing; locks pin what actually runs and reject implementation drift.
4. **Science and execution.** Framework adapters define training and evaluation behavior, while site files bind scheduler, paths and worker environment. Moving a lock to another site preserves its scientific choices when the pinned code and numerical runtime stay the same.
5. **Lineage and team decisions.** Remaining-data queries follow a checkpoint's ancestry, and review packets carry independently verifiable evidence. Reviewed Git decision files own the team's recommendation; local proposals remain distinct.

## Guides

| Guide | Start here when you want to... |
|---|---|
| [**docs/WORKFLOWS.md**](docs/WORKFLOWS.md) | Run the daily CLI loop, materialize/mix data, backtrack after discoveries, find a release among many runs, merge/evaluate, or recover from errors |
| [**docs/GPU_WORKFLOW.md**](docs/GPU_WORKFLOW.md) | Run, resume, fork and evaluate on a real GPU, or set up a site and pinned worker runtime |
| [**docs/DATASET_REVIEW.md**](docs/DATASET_REVIEW.md) | Review dataset quality, decompose aggregates, apply the license allowlist & Llama restriction, and bind `--review` before proposing data |
| [**docs/COLLABORATION.md**](docs/COLLABORATION.md) | Work across dev/HPC checkouts, commit before freezing, hand off `hub review` packets, verify/reproduce as a reviewer, and export team Git decisions |
| [**docs/REPORTS.md**](docs/REPORTS.md) | Export, verify, and safely read deterministic CSV/JSON/LaTeX technical-report tables (`hub report`) |
| [**docs/ADAPTERS.md**](docs/ADAPTERS.md) | Register or swap training/evaluation framework bridges, compare frameworks, and understand the request/result port contract |
| [**docs/REFERENCE.md**](docs/REFERENCE.md) | Browse executable contracts, maintainer operations, sample coverage, qualification snapshots, and project history |

## Running local tests

```bash
# Offline CPU test suite (no credentials, GPUs, or downloads)
uv run pytest

```

The separately pinned Prelude tokenizer and TRL collator check is documented in [PRELUDE_CONSUMER.md](docs/PRELUDE_CONSUMER.md).
