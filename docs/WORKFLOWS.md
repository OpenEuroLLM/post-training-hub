# Prelude Researcher Workflow

This guide walks through the end-to-end campaign workflow: inspecting and editing a campaign, sampling and admitting data, preparing a native SFT handoff for `OpenEuroLLM/post-training`, and handling evaluation, QA, and PR review.

## 1. Choose, check, and edit a campaign

Campaigns live under `models/<line>/<release>/`. The active Prelude proposal is [`models/prelude/next/`](../models/prelude/next/README.md). Start by checking its pins, owners, and pending work:

```bash
uv run hub campaign check models/prelude/next/campaign.yaml
```

Edit authored scientific YAML—such as training hyperparameters in [`models/prelude/next/configs/sft-native.yaml`](../models/prelude/next/configs/sft-native.yaml)—and commit those changes in Git. Keep filled local bindings, private data samples, and checkpoints outside Git.

## 2. Sample, review, and mix datasets

Candidate sources are listed in [`examples/catalog/dataset-inventory.json`](../examples/catalog/dataset-inventory.json) (current sampling coverage is in [`docs/SAMPLE_COVERAGE.md`](SAMPLE_COVERAGE.md)).

### Pull bounded subsets

Acquire revision-pinned subsets into an ignored local directory without downloading full corpora:

```bash
uv run hub sample --mode acquire --output samples --workers 2
uv run hub sample --mode components --output samples
uv run hub sample --mode qualify --output samples
uv run hub sample --mode report --output samples
```

Inaccessible cluster-local or gated sources stay explicitly blocked rather than silently substituted.

### Review quality and licenses before training

Successful sampling is not dataset approval. Before using a source in an experiment or final training:

1. **Write a data recipe** pointing to your bounded subset with an immutable dataset revision namespace (`uv run hub inspect --schema data`; see [`docs/DATA_RECIPES.md`](DATA_RECIPES.md)).
2. **Scaffold and register a dataset review** covering component decomposition, representative `(group, language)` quality reviews, license evidence, and reviewer signoff (see [`docs/DATASET_REVIEW.md`](DATASET_REVIEW.md)):

   ```bash
   uv run hub register dataset-review \
     --scaffold canonical:<canon-prefix> \
     --output ./review-draft.yaml
   # Complete the review draft, then register it:
   uv run hub register dataset-review ./review-draft.yaml
   ```

   Non-allowlisted or Llama-derived components may enter a scoped ablation only with an explicit override; they are never eligible for final training.
3. **Build and mix:** Pin the registered review ID (and decontamination suite ID) in your data recipe, run `uv run hub materialize <recipe.yaml>`, and combine multiple sources with `uv run hub mix <mix.yaml>`.

## 3. Prepare and run native SFT

Copy [`examples/bindings/prelude-local.yaml`](../examples/bindings/prelude-local.yaml) outside Git. Bind your pinned trainer checkout, local weights/tokenizer/template, reviewed `.jsonl` subset, output directory and native site configuration. Then prepare a handoff into a fresh directory:

```bash
uv run hub campaign prepare models/prelude/next/campaign.yaml \
  --bindings /path/to/prelude-local.yaml \
  --output /path/to/new-prepared-run
```

Inspect `config.yaml`, `preparation.json`, `command.json`, and the generated `README.md`. Run the recorded command through **one scheduler task** on an owned node with the declared GPU count. Its native launcher owns the container and distributed processes; keep the recorded `flock` wrapper to prevent simultaneous attempts on the same run. See [`models/prelude/next/README.md`](../models/prelude/next/README.md) and [native integration](NATIVE_INTEGRATION.md) for the supported profile and upstream patch.

The recorded `cwd` is a fresh attempt directory under your output
root. Scheduler scripts and step evidence belong there; the native checkout and
prepared handoff stay immutable.

Generated handoffs are immutable: edit the authored YAML and prepare a fresh directory for every change. For an interrupted run with unchanged inputs, use `continuation: resume` and `resume_handoff` in a new binding. Native CPU preparation passes with packed and unpacked fixtures; [progress](PROGRESS.md) records current runtime qualification separately from the earlier single-GPU result.

After execution, collect the native configuration, metrics, history and checkpoint inventory:

```bash
uv run hub campaign collect /path/to/new-prepared-run \
  --output /path/to/new-evidence-dir \
  --execution-receipt /path/to/attempt-process-result.json
```

Missing process-exit evidence remains partial; a file inventory does not prove correct full-state resume.

## 4. Evaluate, review, and check release readiness

- **Canonical evaluation (`configs/evaluation.yaml`):** Owned by pinned `oellm-eval` and the consortium policy under discussion in [OpenEuroLLM/Taskboard#464](https://github.com/OpenEuroLLM/Taskboard/issues/464). `hub campaign collect-eval` checks and retains native reports against an explicit expected-job request. Its [request format and qualification guide](../qualification/native_eval/README.md) distinguish report completeness from the pending inference, runtime and canonical-policy qualification.
- **Controlled experiments:** [`models/prelude/next/experiments/judge-ab.yaml`](../models/prelude/next/experiments/judge-ab.yaml) is an authored proposal, not an executable `hub plan` / `hub freeze` spec (use `uv run hub inspect --schema experiment` for the hub's executable experiment schema).
- **Pre-publication checkpoint QA:** [`models/prelude/next/release/requirements.yaml`](../models/prelude/next/release/requirements.yaml) tracks required checks (weight/config and RoPE parity across Transformers 4.x/5.x, tokenizer and GGUF conversion, `LICENSE`/model-card hygiene, behavioral probes, data eligibility, and retained evidence). Automated validators are still pending.
- **PR review and report tables:** Follow [`docs/COLLABORATION.md`](COLLABORATION.md) for PR handoffs (`hub review`) and team decisions, and [`docs/REPORTS.md`](REPORTS.md) to export deterministic CSV, JSON, and LaTeX tables (`hub report`).

For an existing `oellm-eval` attempt containing `jobs.csv`, raw `results/` and
`report.csv`, collect a selected checkpoint's evaluation into a new directory:

```bash
uv run hub campaign collect-eval /path/to/native-training-collection \
  --checkpoint checkpoints/checkpoint-2 \
  --attempt /path/to/oellm-eval-attempt \
  --request /path/to/evaluation-request.json \
  --output /path/to/new-evaluation-evidence
```

## 5. Other workflows

- **Single-GPU Slurm diagnostic path:** [`docs/GPU_WORKFLOW.md`](GPU_WORKFLOW.md) — separate bounded 1-GPU lock, resume, fork, and generation-screen workflow (`hub_gpu` inside an owned allocation; exercised on TensorWave with synthetic rows, LUMI unqualified; live status in [`docs/PROGRESS.md`](PROGRESS.md)).
- **Offline CPU walkthrough and full CLI index:** [`docs/CPU_WORKFLOW.md`](CPU_WORKFLOW.md) — `hub demo`, `hub init`, `hub doctor`, backtracking, error recovery, and every CLI command.
- **Adapters and detailed contracts:** [`docs/ADAPTERS.md`](ADAPTERS.md) (training, evaluation, and optional WP3 `training-data-packer` adapters) and [`docs/REFERENCE.md`](REFERENCE.md) (specs, sample coverage, operations, and qualification ledgers).
