# Prelude Researcher Workflow

This guide covers the primary T4.6 campaign workflow: inspecting the proposed Prelude campaign in `models/prelude/next/`, admitting real bounded datasets, preparing a local-data SFT configuration handoff for `OpenEuroLLM/post-training`, and aligning evaluation and pre-publication checkpoint QA.

Related guides: [**docs/DATASET_REVIEW.md**](DATASET_REVIEW.md) (quality & license admission), [**docs/DATA_RECIPES.md**](DATA_RECIPES.md) (flat authored data/mix recipes & judge caching), [**docs/COLLABORATION.md**](COLLABORATION.md) (PR loop, `hub review`, and Git decisions), [**docs/REPORTS.md**](REPORTS.md) (technical-report tables), [**docs/GPU_WORKFLOW.md**](GPU_WORKFLOW.md) (bounded single-GPU Slurm lock/evidence route), [**docs/ADAPTERS.md**](ADAPTERS.md) (framework & WP3 adapters), and [**docs/CPU_WORKFLOW.md**](CPU_WORKFLOW.md) (offline CPU demo, backtracking, error recovery, and full CLI index).

---

## 1. Inspect the proposed campaign (`models/prelude/next/`)

Each model release owns one flat home under `models/<line>/<release>/` organized around seven authored YAML kinds (see [`models/prelude/next/README.md`](../models/prelude/next/README.md) for the campaign overview and local bindings example):

| File | Authored kind | Role |
|---|---|---|
| [`models/prelude/next/campaign.yaml`](../models/prelude/next/campaign.yaml) | `campaign` | Release scope, component pins, owners, and readiness gaps |
| [`models/prelude/next/model.yaml`](../models/prelude/next/model.yaml) | `model` | Target Prelude base checkpoint, tokenizer and chat-template revision pins |
| [`models/prelude/next/configs/data.yaml`](../models/prelude/next/configs/data.yaml) | `data_plan` | Candidate upstream sources from the Prelude inventory, cleaning rules, and admission requirements |
| [`models/prelude/next/configs/sft.yaml`](../models/prelude/next/configs/sft.yaml) | `training_plan` | Editable native `OpenEuroLLM/post-training` SFT settings (starts bounded at 2 steps / `max_seq_length: 512`) |
| [`models/prelude/next/configs/evaluation.yaml`](../models/prelude/next/configs/evaluation.yaml) | `evaluation_plan` | Canonical evaluation plan targeting pinned `oellm-eval`, consortium policy, and [OpenEuroLLM/Taskboard#464](https://github.com/OpenEuroLLM/Taskboard/issues/464) |
| [`models/prelude/next/experiments/judge-ab.yaml`](../models/prelude/next/experiments/judge-ab.yaml) | `ablation_plan` | Proposed next controlled Judge A/B experiment (authored plan—not an executable `hub plan` spec or generated evidence) |
| [`models/prelude/next/release/requirements.yaml`](../models/prelude/next/release/requirements.yaml) | `release_requirements` | Proposed pre-publication checkpoint QA gates (not all automated yet) |

Start with a read-only campaign check:

```bash
uv run hub campaign check models/prelude/next/campaign.yaml
```

`campaign check` inspects resolved pins, owners, and readiness facts across the campaign home. It does not download data or weights, schedule jobs, run training, or certify pending release QA.

---

## 2. Sample, review, and admit real datasets

Candidate upstream sources are cataloged in [`examples/catalog/dataset-inventory.json`](../examples/catalog/dataset-inventory.json) with bounded sampling outcomes in [`docs/SAMPLE_COVERAGE.md`](SAMPLE_COVERAGE.md).

### Acquire bounded revision-pinned subsets

Pull bounded subsets into an ignored local directory (`samples/`) without downloading full corpora or committing restricted source text:

```bash
uv run hub sample --mode acquire --output samples --workers 2
uv run hub sample --mode components --output samples
uv run hub sample --mode qualify --output samples
uv run hub sample --mode report --output samples
```

Inaccessible historical cluster-local files and gated sources stay explicitly blocked rather than silently substituted.

### Complete quality and license admission

Catalog presence or successful sample parsing is **not** dataset approval. Before binding a source to an ablation or final-training mix:

1. **Canonicalize with a pinned namespace:** Author a flat data recipe (`uv run hub inspect --schema data`; examples in [**docs/DATA_RECIPES.md**](DATA_RECIPES.md)) pointing to your bounded local subset with an immutable `org/dataset@<40-char-sha-or-sha256>/config/split` namespace and explicit `key_policy`, `mapping`, and `cleaning`. SFT canonicalization and tokenizer/template/collator loss-mask verification live in this hub at the data -> multi-backend training boundary; domain scanners (`post-training-decontamination`, `posttraining-translation`, `prelude-rl-environments`, WP3 `training-data-packer`) stay in their owning repositories.
2. **Decompose and review representative strata:** Scaffold a review draft from the canonical build, then complete aggregate component decomposition, representative `(group, language)` quality reviews (including frontier agentic reviews with recorded attribution) across all seven risk dimensions, allowlisted license evidence, `llama_derived` lineage, and recorded reviewer signoff ([**docs/DATASET_REVIEW.md**](DATASET_REVIEW.md)):

   ```bash
   uv run hub register dataset-review \
     --scaffold canonical:<canon-prefix> \
     --output ./review-draft.yaml
   # Complete licenses, quality findings, and signoff, then register:
   uv run hub register dataset-review ./review-draft.yaml
   ```

   Non-allowlisted or Llama-derived components may enter a scoped `purpose: ablation` run only with an explicit `experiment_override` and passing quality reviews; they can never qualify as `final_candidate: true` for `purpose: final_training`.
3. **Pin full IDs in data/mix recipes:** Copy the full 64-hex `sha256:` `dataset-review` ID (and decontamination `suite` ID) into your data recipe (`review:`, `suite:`), run `uv run hub materialize <recipe.yaml>`, and compose multi-source mixes with integer replication weights via `uv run hub mix <mix.yaml>`.

---

## 3. Prepare a bounded SFT configuration handoff

Once your local model weights, tokenizer, chat template, and reviewed canonical JSONL data paths are ready, copy [`examples/bindings/prelude-local.yaml`](../examples/bindings/prelude-local.yaml) outside Git and fill your local paths (see [`models/prelude/next/README.md`](../models/prelude/next/README.md)), then compile a configuration handoff into a **fresh** output directory:

```bash
uv run hub campaign prepare models/prelude/next/campaign.yaml \
  --bindings /private/prelude-bindings.yaml \
  --output /work/prelude-run-001
```

What `campaign prepare` does—and does not do:

- **Emits immutable native launch inputs:** Binds your explicit local model, tokenizer, data, and template paths for a pinned `OpenEuroLLM/post-training` checkout. `launch.py` registers the qualified corrected chat template in the training repository's names-only template registry and invokes upstream `train.py`; using it preserves intended assistant-turn supervision (the raw Qwen template alone limits supervision to the final user exchange, which can include multiple assistant tool-call turns).
- **Runs purely locally:** Never downloads models or datasets, never submits Slurm jobs, and never launches native training automatically. Producing a configuration handoff is not runtime or release qualification.
- **Keeps authoring and execution explicit:** Inspect `config.yaml`, `accelerate.yaml`, `preparation.json` and `command.json`, then use `command.json`'s exact `argv` and `cwd` in your pinned `OpenEuroLLM/post-training` environment. Edit the authored YAML and prepare a fresh handoff for changes. The launcher checks prepared config/data/template/profile hashes, the tokenizer inventory, and exact tokens and supervision masks before invoking native training. Cluster submission remains separate site, account, and owned-allocation setup.

CPU preparation and the pinned native-consumer path have been checked; GPU execution through this new native launcher still needs qualification. The separately exercised diagnostic GPU route is described below.

Commit authored changes under `models/prelude/next/` in Git while keeping filled private bindings and large data/checkpoint artifacts outside Git ([**docs/COLLABORATION.md**](COLLABORATION.md)).

---

## 4. Canonical evaluation and pre-publication checkpoint QA

### Canonical evaluation (`configs/evaluation.yaml`)

Canonical scientific evaluation is owned by pinned `oellm-eval` and upstream harnesses. Bind the campaign subset to the consortium evaluation policy discussed in [OpenEuroLLM/Taskboard#464](https://github.com/OpenEuroLLM/Taskboard/issues/464); the discussion is still open.

- A fully qualified `oellm-eval` receipt adapter for importing runtime execution receipts into the hub is **still pending binding**.
- Do not confuse local greedy generation screens (`transformers-greedy-screen@1` in the bounded GPU workflow below) with canonical scientific evaluation.

### Pre-publication checkpoint QA (`release/requirements.yaml`)

Before publishing any candidate checkpoint to Hugging Face, the hub tracks four pre-publication verification areas in [`models/prelude/next/release/requirements.yaml`](../models/prelude/next/release/requirements.yaml):

1. **Config & loader parity:** `config.json` / `generation_config.json` canonicalization (including top-level `rope_theta` parity) verified across target `transformers` 4.x and 5.x versions.
2. **Tokenizer & converter compatibility:** Special tokens, chat-template rendering (`/think`, `/no_think`, tool calls), and `llama.cpp` GGUF conversion checks.
3. **Repository & model-card hygiene:** Matching `LICENSE` and `README.md` YAML metadata, pinned parent checkpoint / experiment references, and no internal hostnames or stale draft placeholders.
4. **Behavioral & identity smoke probes:** Configurable mode-adherence, formatting, and model-identity probes with explicit pass/warn thresholds recorded in the release receipt.

These requirements are **not all implemented yet**; check [`models/prelude/next/release/requirements.yaml`](../models/prelude/next/release/requirements.yaml) for current gate status before release.

---

## 5. Bounded Hub artifact/lock & single-GPU integration route

Alongside the primary `campaign prepare` -> `OpenEuroLLM/post-training` handoff above, the hub includes a self-contained immutable lock/receipt and single-GPU Slurm execution route for bounded integration tests, resume/fork verification, portable review packets, and report-table exports:

- **Single-GPU Slurm workflow ([docs/GPU_WORKFLOW.md](GPU_WORKFLOW.md)):** Uses `qualification/gpu/configure.py` + a private site YAML + the `hub_gpu` wrapper (`uv run --project qualification/gpu --locked hub ...`) with an owned `--allocation`. Supports 1 GPU, offline local weights, `micro_batch_size: 1`, `gradient_accumulation: 1`, and `packing: false` (exercised on TensorWave with synthetic rows; LUMI is unqualified; live status in [`docs/PROGRESS.md`](PROGRESS.md) and [`docs/GPU_QUALIFICATION.json`](GPU_QUALIFICATION.json)).
- **Inspecting retained GPU generation evidence:** In that bounded route, `hub_gpu inspect eval:<id>` lists retained files and points to `hub_gpu inspect eval:<id> --file generation.json` to display verified bounded JSON (`traces[].attempt_id`, `input_ids`, `output_ids` plus byte size and `sha256`) directly through the store. (This applies to evaluations produced by the bounded hub GPU evaluator; it does not mean the new `campaign prepare` native-config handoff imports external execution receipts yet.)
- **Executable experiment specs vs. `ablation_plan`:** `hub plan` / `hub freeze` consume the hub's executable `experiment` schema (`hub inspect --schema experiment`), **not** the authored `ablation_plan` at `models/prelude/next/experiments/judge-ab.yaml`.
- **Review handoff, reports, and offline CPU work:** Package verified evidence with `hub review` ([**docs/COLLABORATION.md**](COLLABORATION.md)), export deterministic CSV/JSON/LaTeX tables with `hub report` ([**docs/REPORTS.md**](REPORTS.md)), and see [**docs/CPU_WORKFLOW.md**](CPU_WORKFLOW.md) for offline `hub demo`/`hub init`/`hub doctor`, backtracking, CPU-only `hub merge`/`hub replay`, error recovery, and the full CLI command index.
