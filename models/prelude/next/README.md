# Prelude: next campaign

Configuration home for the proposed next Prelude SFT campaign.

## Campaign files

[`campaign.yaml`](campaign.yaml) wires together six files in this directory:

| File | What it defines |
|---|---|
| [`model.yaml`](model.yaml) | Pinned base model, tokenizer, and chat template |
| [`configs/sft.yaml`](configs/sft.yaml) | Editable native `OpenEuroLLM/post-training` SFT settings (starts small at 2 steps / 512 tokens) |
| [`configs/data.yaml`](configs/data.yaml) | Candidate datasets, sampling bounds, and processing notes (proposal) |
| [`configs/evaluation.yaml`](configs/evaluation.yaml) | Target `oellm-eval` revision and protocol notes ([Taskboard #464](https://github.com/OpenEuroLLM/Taskboard/issues/464); policy not yet frozen) |
| [`experiments/judge-ab.yaml`](experiments/judge-ab.yaml) | Proposed Judge A/B experiment design (proposal; cannot be passed to `hub freeze`) |
| [`release/requirements.yaml`](release/requirements.yaml) | Pre-publication checkpoint QA checklist (requirements only; validators pending) |

## 1. Check and edit the campaign

```bash
uv sync --locked
uv run hub campaign check models/prelude/next/campaign.yaml
```

Add `--json` to see exact pins and pending items.

To change training settings (such as `max_steps`, `learning_rate`, or `max_seq_length`), edit [`configs/sft.yaml`](configs/sft.yaml). The current bounded single-GPU handoff requires batch size `1`, `packing: false`, `bfloat16`, and offline mode.

## 2. Bind local inputs

Copy [`examples/bindings/prelude-local.yaml`](../../../examples/bindings/prelude-local.yaml) outside Git and fill in local paths to:

- a clean checkout of `OpenEuroLLM/post-training` at the pinned revision,
- local model weights, tokenizer, and `qwen3.jinja` chat template,
- a bounded conversational `.jsonl` training subset (1–100 conversations, ≤ 2 MB, preserving multi-turn messages and tool calls),
- an existing output-root directory that you own.

Nothing is downloaded automatically.

## 3. Prepare the SFT handoff

```bash
uv run hub campaign prepare models/prelude/next/campaign.yaml \
  --bindings /path/to/prelude-local.yaml \
  --output /path/to/new-prepared-run
```

This creates a new directory containing ready-to-run native launch inputs—most importantly `config.yaml` and `accelerate.yaml`, `prepared.jsonl` and its mask-check receipt `preparation.json`, `launch.py`, `command.json`, and a generated `README.md`.

Generated files are immutable. To adjust any setting, edit the authored YAML and prepare a fresh output directory.
Preparation also creates a separate `<run-name>.execution` directory under your
output root for scheduler scripts and step evidence. `command.json` records it as
`cwd`; the native training output is created later by the trainer.

## 4. Launch training in your trainer environment

Inspect `config.yaml`, `preparation.json`, and `command.json`, then run the exact `argv` and `cwd` from `command.json` inside your installed, pinned `OpenEuroLLM/post-training` environment (Python 3.12):

```bash
python - <<'PY'
import json
import subprocess
from pathlib import Path

command = json.loads(Path("/path/to/new-prepared-run/command.json").read_text())
subprocess.run(command["argv"], cwd=command["cwd"], check=True)
PY
```

Launch via `launch.py` rather than calling upstream `train.py` directly:

- `launch.py` registers the corrected multi-turn chat template and verifies prepared hashes and exact token/mask parity in the worker before training starts.
- Your execution site must expose **exactly one** allocated GPU to the worker; `launch.py` refuses CPU execution or multiple visible GPUs.

## 5. Collect evidence for review

After the worker exits, collect its outputs into a fresh evidence directory:

```bash
uv run hub campaign collect /path/to/new-prepared-run \
  --output /path/to/new-evidence-dir
```

The report retains the native config, metrics, Trainer history and checkpoint
file hashes without loading or copying weights. Missing process-exit evidence
leaves the run partial. Checkpoint steps do not establish row-level consumption
or safe resume. Keep the collection with the private evidence for your PR.

## Status and next steps

- **Native GPU execution:** The native prepare → train → collect path passed on LUMI with a tiny random model, including exact worker tokens/masks and checkpoint roundtrip checks. [Qualification details](../../../qualification/lumi/README.md) keep this bounded test separate from full Prelude training. Cluster submission stays separate.
- **Evaluation and release QA:** `hub campaign collect-eval` retains reports from pinned `oellm-eval`; see the [request format and CPU qualification](../../../qualification/native_eval/README.md). Native inference, canonical-policy qualification and automated release-QA validators remain pending.
- **Related guides:** [`docs/WORKFLOWS.md`](../../../docs/WORKFLOWS.md) (full researcher loop), [`docs/COLLABORATION.md`](../../../docs/COLLABORATION.md) (PR review), and [`docs/GPU_WORKFLOW.md`](../../../docs/GPU_WORKFLOW.md) (separate single-GPU Slurm diagnostic path exercised on TensorWave).
