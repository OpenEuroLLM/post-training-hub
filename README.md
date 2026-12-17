# Prelude Hub

Prelude Hub is a reproducible, CPU-testable post-training hub for research teams maintaining parallel model lines and releases over years.

Declare one scientific change in a flat YAML file, preview its exact data and budget impact before spending compute, freeze immutable locks, execute them on any site, and verify, repair, or report evidence without overwriting history.

> **Scope & qualification status:** The offline CPU reference is the accepted local baseline—no GPUs, weights, or credentials are needed for the quick start or offline test suite. Bounded single-GPU Slurm execution is available as an opt-in workflow under active integration ([**docs/GPU_WORKFLOW.md**](docs/GPU_WORKFLOW.md)); neither qualifies model releases or unexecuted sites such as LUMI. For version-pinned CPU qualification snapshots and delivery records, see [`docs/PROGRESS.md`](docs/PROGRESS.md), [`docs/ACCEPTANCE_PLAN.md`](docs/ACCEPTANCE_PLAN.md), [`docs/QUALIFICATION.json`](docs/QUALIFICATION.json), and [`docs/AGENT_RESULTS.md`](docs/AGENT_RESULTS.md).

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

Global flags work anywhere on the command line: `--workspace DIR`, `--state DIR`, `--adapters FILE`, `--allocation JOB_ID`, and `--json` (machine-readable envelopes and full `sha256:` IDs).

To start an editable campaign instead of the demo, run `uv run hub init /tmp/prelude-work` (or `uv run hub init . --in-place` inside an existing Git checkout), then follow [**docs/WORKFLOWS.md**](docs/WORKFLOWS.md).

## What is real vs. what is simulated

This reference executes real data engineering, tokenization, lineage, verification, and reporting contracts on CPU while substituting subprocess shims for GPU and LLM work:

| Real on CPU | Simulated on CPU (`simulation: true`) |
|---|---|
| Bounded reading (JSON/JSONL, CSV/TSV, Parquet, Arrow), strict canonicalization, deterministic cleaning, flat authored data recipes (`hub materialize`), and weighted mixes (`hub mix`) | Training optimizer steps, checkpoint weights, synthetic step telemetry, and weighted model merges (`hub merge`) |
| Cached raw judge observation joins, parser repair, exact structural dedup, fixture overlap checks, and attested dataset admission policy evaluation (`hub register dataset-review`) | LLM quality judges (`judge-a`, `judge-b`, or authored judge YAML) and evaluation generation/scoring |
| Real CPU tokenization, Jinja chat templates, per-channel token spans, and exact label-mask checks — plus a separate pinned Prelude tokenizer + actual TRL collator CPU check ([`docs/PRELUDE_CONSUMER.md`](docs/PRELUDE_CONSUMER.md)) | Native framework bridge translation receipts (native JSON write + independent read-back only; no real batching, packing numerics, or convergence) |
| Immutable content-addressed storage, checkpoint ancestry, local private evidence packets (`hub review`), Git-scoped decision exports (`hub decision export`), and deterministic report tables (`hub report`) | Slurm job submission (`slurm-shim`), RL reward preflight, and optional bounded capture/metric producers |

**Explicit boundaries:** The default CPU quick start and offline test suite load no model weights, use no GPUs, and submit no cluster jobs. Real single-GPU training, greedy workflow screening, and allocation-bound Slurm steps are strictly opt-in through explicit GPU adapters, an external site YAML, and `--allocation JOB_ID` ([**docs/GPU_WORKFLOW.md**](docs/GPU_WORKFLOW.md)). No command downloads full corpora or pushes/uploads remotely. Preserved bounded real-dataset sampling covers **34/48** top-level Prelude catalog entries plus **48/48** Propella components (inaccessible local/restricted sources remain explicit); parsing a bounded sample never establishes dataset quality or final-training eligibility. Every simulated artifact permanently propagates `simulation: true` to all descendants so synthetic plumbing can never be mistaken for scientific model quality.

## Five concepts to keep in mind

1. **Authored files vs. runtime store.**
   Human-authored YAML, compact review reports, and scoped team decision files live in Git (`models/<line>/<release>/`, `clusters/`). Generated artifacts—builds, locks, attempts, receipts, notes, and local recommendation proposals—live in `.hub/` (ignored by Git, or relocated via `--state`). Never hand-edit generated hashes or manifests.
2. **Data recipes, admission, and weighted mixes.**
   A *canonical* build holds validated, cleaned pre-judge conversations; a *selection* (`build:`) applies dedup, decontamination, judge observations, explicit preparation, and an optional pinned dataset admission review (`--review`). Weighted mixes (`hub mix`) use positive integer replication factors interleaved across members (no hidden fractions), keeping unique capacity separate from committed exposure and propagating the most restrictive admission policy.
3. **Experiment spec vs. frozen lock.**
   An experiment YAML states one hypothesis, `purpose` (`ablation` or `final_training`), `population_control`, `baseline`, `treatment`, and exact `allowed_diffs`. Commit authored code and configs **before** running `hub freeze`: the experiment path under `models/<line>/<release>/experiments/` owns the release scope, and `hub run` refuses to launch if code, `uv.lock`, or adapters drift after freezing.
4. **Scientific lock vs. execution site & framework bridge.**
   Cluster bindings (`local`, `slurm-shim`, or a site YAML) are attached only at run time, so moving machines never alters scientific config. Training and evaluation frameworks sit behind explicit ports (`--adapters FILE` or registered `framework:` refs) with no shell interpolation.
5. **Checkpoint-scoped lineage, verifiable handoff, and Git-owned decisions.**
   Remaining-data queries always belong to one checkpoint's ancestry—never a global pool. `hub review` packages the full private closure alongside a compact pretty `review.json` for PR review. `hub recommendation` reads the scoped Git decision file (`models/<line>/<release>/release/decisions/<stage>.json`, exported via `hub decision export`) first and separately flags any differing local proposal; the reviewed, merged Git file owns the team outcome.

## Guides

| Guide | Start here when you want to... |
|---|---|
| [**docs/WORKFLOWS.md**](docs/WORKFLOWS.md) | Run the daily CLI loop, materialize/mix data, backtrack after discoveries, find a release among many runs, merge/evaluate, or recover from errors |
| [**docs/GPU_WORKFLOW.md**](docs/GPU_WORKFLOW.md) | Configure and run frozen experiments on a real GPU inside an owned Slurm allocation (site bindings, `configure.py`/`qualify.py`, resume/fork, and evidence boundaries) |
| [**docs/DATASET_REVIEW.md**](docs/DATASET_REVIEW.md) | Review dataset quality, decompose aggregates, apply the license allowlist & Llama restriction, and bind `--review` before proposing data |
| [**docs/COLLABORATION.md**](docs/COLLABORATION.md) | Work across dev/HPC checkouts, commit before freezing, hand off `hub review` packets, verify/reproduce as a reviewer, and export team Git decisions |
| [**docs/REPORTS.md**](docs/REPORTS.md) | Export, verify, and safely read deterministic CSV/JSON/LaTeX technical-report tables (`hub report`) |
| [**docs/ADAPTERS.md**](docs/ADAPTERS.md) | Register or swap training/evaluation framework bridges, compare frameworks, and understand the request/result port contract |
| [**docs/REFERENCE.md**](docs/REFERENCE.md) | Browse executable contracts, maintainer operations, sample coverage, qualification snapshots, and project history |

## Running local tests

```bash
# Offline CPU test suite (no credentials, GPUs, or downloads)
uv run pytest

# Optional: separately pinned Prelude tokenizer + actual TRL collator CPU check
scripts/qualify_prelude.sh --download   # ~76 MB tokenizer/template files only
scripts/qualify_prelude.sh
```
