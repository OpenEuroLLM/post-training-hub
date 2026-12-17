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

- Edit scientific settings in `models/prelude/next/`—for example, training hyperparameters in the native [`configs/sft-native.yaml`](models/prelude/next/configs/sft-native.yaml), which starts with two steps.
- Copy [`examples/bindings/prelude-local.yaml`](examples/bindings/prelude-local.yaml) outside Git and point it to your pinned trainer checkout, local model/tokenizer/template, conversational `.jsonl` subset, output directory and site configuration. The [LUMI example](clusters/lumi-native.yaml.example) keeps container and scheduler settings separate.

**3. Prepare an SFT handoff**

```bash
uv run hub campaign prepare models/prelude/next/campaign.yaml \
  --bindings /path/to/prelude-local.yaml \
  --output /path/to/new-run-dir
```

`campaign prepare` checks the local inputs and supervision policy, then asks the native trainer to validate and freeze its configuration/code and generate its launch script. It writes an inspectable handoff into a new directory without downloading assets or starting training. To change settings, edit the authored YAML and prepare a fresh handoff.

**4. Launch and review**

Inspect the generated files, then run the exact `argv` and `cwd` from `command.json` through one scheduler task on an owned node with the configured GPUs. The native launcher owns its container and distributed processes; the command's lock prevents overlapping attempts on the same run. Commit authored YAML changes in Git and use [`docs/COLLABORATION.md`](docs/COLLABORATION.md) for PR review.

See [`models/prelude/next/README.md`](models/prelude/next/README.md) for the exact launch command and binding requirements.

After the job ends, retain its configuration, metrics and checkpoint inventory:

```bash
uv run hub campaign collect /path/to/new-run-dir --output /path/to/new-evidence-dir \
  --execution-receipt /path/to/attempt-process-result.json
```

After evaluating a collected checkpoint with pinned `oellm-eval`, use
`hub campaign collect-eval` to retain its jobs, raw samples and checked report
values. See the [request format and CPU qualification](qualification/native_eval/README.md).

The original **Prelude v0.1 / SFT v3** campaign is backported under
[`models/prelude/v0.1/`](models/prelude/v0.1/README.md), including its four stages,
55/25/20 merge, data accounting and technical-report inputs.

## What works today and what is pending

- **Ready locally:** Campaign inspection, producer-owned SFT preparation and native output collection, bounded dataset sampling and review, portable review packets, and report-table exports. Native CPU checks cover packed and unpacked supervision. [Native integration](docs/NATIVE_INTEGRATION.md) records the explicit upstream patch and current supported profile; [progress](docs/PROGRESS.md) separates it from earlier GPU qualification.
- **Still pending:** Native evaluation runtime qualification and frozen consortium evaluation policy ([OpenEuroLLM/Taskboard#464](https://github.com/OpenEuroLLM/Taskboard/issues/464)), plus automated validators for the release checklist in [`models/prelude/next/release/requirements.yaml`](models/prelude/next/release/requirements.yaml). [`models/prelude/next/experiments/judge-ab.yaml`](models/prelude/next/experiments/judge-ab.yaml) is an authored proposal and cannot be passed to `hub freeze`.
- **Runnable walkthroughs today:** To try the full CLI loop offline on tiny synthetic fixtures (no GPU or weights needed), see [`docs/CPU_WORKFLOW.md`](docs/CPU_WORKFLOW.md). For the separate single-GPU Slurm diagnostic workflow exercised on TensorWave with synthetic rows, see [`docs/GPU_WORKFLOW.md`](docs/GPU_WORKFLOW.md)—those trials are separate from and do not qualify the new native launcher above.

## Guides

- **Run the Prelude campaign:** [`models/prelude/next/README.md`](models/prelude/next/README.md) · [`docs/WORKFLOWS.md`](docs/WORKFLOWS.md)
- **Sample, review, and mix datasets:** [`docs/DATASET_REVIEW.md`](docs/DATASET_REVIEW.md) · [`docs/DATA_RECIPES.md`](docs/DATA_RECIPES.md)
- **Review PRs and export report tables:** [`docs/COLLABORATION.md`](docs/COLLABORATION.md) · [`docs/REPORTS.md`](docs/REPORTS.md)
- **Offline CPU walkthrough, tests, and CLI reference:** [`docs/CPU_WORKFLOW.md`](docs/CPU_WORKFLOW.md) (`uv sync --locked && uv run pytest && uv run hub doctor`)
- **Single-GPU Slurm diagnostics and adapters:** [`docs/GPU_WORKFLOW.md`](docs/GPU_WORKFLOW.md) · [`docs/ADAPTERS.md`](docs/ADAPTERS.md)
- **Specs, live status, and qualification history:** [`docs/PROGRESS.md`](docs/PROGRESS.md) · [`docs/REFERENCE.md`](docs/REFERENCE.md)
- **Integration limitations and upstream follow-up:** [`docs/UPSTREAM_GAPS.md`](docs/UPSTREAM_GAPS.md)
