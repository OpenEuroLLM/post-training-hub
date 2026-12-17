# OpenEuroLLM Post-Training Hub

This repository holds post-training campaign configurations and coordination tools for OpenEuroLLM models. Each model release keeps its scientific choices—model pins, data plans, training settings, and evaluation targets—in small YAML files under `models/<line>/<release>/`, while domain repositories handle heavy execution (`OpenEuroLLM/post-training` for training, WP3 tools for data packaging, and `oellm-eval` for evaluation).

## Quick start: Prelude campaign (`models/prelude/next/`)

Requires Python 3.12+ and [`uv`](https://docs.astral.sh/uv/).

**1. Install and check the campaign**

```bash
uv sync --locked
uv run hub campaign check models/prelude/next/campaign.yaml
```

This checks the authored YAML files, pinned revisions, owners, and pending items without downloading anything or running jobs.

**2. Edit settings and point to local assets**

- Edit scientific settings in `models/prelude/next/`—for example, training hyperparameters in [`models/prelude/next/configs/sft.yaml`](models/prelude/next/configs/sft.yaml) (which starts small at 2 steps / 512 tokens).
- Copy [`examples/bindings/prelude-local.yaml`](examples/bindings/prelude-local.yaml) outside Git and point it to your pinned `OpenEuroLLM/post-training` checkout, local model weights, tokenizer, chat template, conversational `.jsonl` data subset, and an existing output directory you own.

**3. Prepare an SFT handoff**

```bash
uv run hub campaign prepare models/prelude/next/campaign.yaml \
  --bindings /path/to/prelude-local.yaml \
  --output /path/to/new-run-dir
```

`campaign prepare` validates your local inputs, writes prepared examples with checked supervision masks, and generates launch files (`config.yaml`, `command.json`, `launch.py`, and a generated `README.md`) into a new directory. It does not download assets or start training. Treat the generated directory as immutable: to change settings, edit the authored YAML and prepare a fresh directory.

**4. Launch and review**

Inspect the generated files, then run the exact `argv` and `cwd` from `command.json` inside your installed `OpenEuroLLM/post-training` environment on **one** allocated GPU (the launcher refuses CPU execution or multiple visible GPUs). Commit authored YAML changes in Git and use [`docs/COLLABORATION.md`](docs/COLLABORATION.md) for PR review.

See [`models/prelude/next/README.md`](models/prelude/next/README.md) for the exact launch command and binding requirements.

After the job ends, retain its configuration, metrics and checkpoint inventory:

```bash
uv run hub campaign collect /path/to/new-run-dir --output /path/to/new-evidence-dir
```

After evaluating a collected checkpoint with pinned `oellm-eval`, use
`hub campaign collect-eval` to retain its jobs, raw samples and checked report
values. See the [request format and CPU qualification](qualification/native_eval/README.md).

The original **Prelude v0.1 / SFT v3** campaign is backported under
[`models/prelude/v0.1/`](models/prelude/v0.1/README.md), including its four stages,
55/25/20 merge, data accounting and technical-report inputs.

## What works today and what is pending

- **Ready locally:** Campaign inspection, single-GPU SFT handoff preparation and native output collection, bounded dataset sampling and review, portable review packets, and report-table exports. The native prepare → train → collect path passed on LUMI with a tiny random model and synthetic conversations; see [the qualification](qualification/lumi/README.md).
- **Still pending:** Native evaluation runtime qualification and frozen consortium evaluation policy ([OpenEuroLLM/Taskboard#464](https://github.com/OpenEuroLLM/Taskboard/issues/464)), plus automated validators for the release checklist in [`models/prelude/next/release/requirements.yaml`](models/prelude/next/release/requirements.yaml). [`models/prelude/next/experiments/judge-ab.yaml`](models/prelude/next/experiments/judge-ab.yaml) is an authored proposal and cannot be passed to `hub freeze`.
- **Runnable walkthroughs today:** To try the full CLI loop offline on tiny synthetic fixtures (no GPU or weights needed), see [`docs/CPU_WORKFLOW.md`](docs/CPU_WORKFLOW.md). For the separate single-GPU Slurm diagnostic workflow exercised on TensorWave with synthetic rows, see [`docs/GPU_WORKFLOW.md`](docs/GPU_WORKFLOW.md)—those trials are separate from and do not qualify the new native launcher above.

## Guides

- **Run the Prelude campaign:** [`models/prelude/next/README.md`](models/prelude/next/README.md) · [`docs/WORKFLOWS.md`](docs/WORKFLOWS.md)
- **Sample, review, and mix datasets:** [`docs/DATASET_REVIEW.md`](docs/DATASET_REVIEW.md) · [`docs/DATA_RECIPES.md`](docs/DATA_RECIPES.md)
- **Review PRs and export report tables:** [`docs/COLLABORATION.md`](docs/COLLABORATION.md) · [`docs/REPORTS.md`](docs/REPORTS.md)
- **Offline CPU walkthrough, tests, and CLI reference:** [`docs/CPU_WORKFLOW.md`](docs/CPU_WORKFLOW.md) (`uv sync --locked && uv run pytest && uv run hub doctor`)
- **Single-GPU Slurm diagnostics and adapters:** [`docs/GPU_WORKFLOW.md`](docs/GPU_WORKFLOW.md) · [`docs/ADAPTERS.md`](docs/ADAPTERS.md)
- **Specs, live status, and qualification history:** [`docs/PROGRESS.md`](docs/PROGRESS.md) · [`docs/REFERENCE.md`](docs/REFERENCE.md)
