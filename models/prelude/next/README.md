# Prelude: next campaign

Working configuration home for the next Prelude SFT campaign. Start by checking pins, owners, and readiness gaps:

```bash
uv sync --locked
uv run hub campaign check models/prelude/next/campaign.yaml
```

| File | Role |
|---|---|
| [`model.yaml`](model.yaml) | Base model, tokenizer, and chat-template revision pins |
| [`configs/data.yaml`](configs/data.yaml) | Candidate sources, bounded sampling/review rules, and processing owners |
| [`configs/sft.yaml`](configs/sft.yaml) | Editable native `OpenEuroLLM/post-training` SFT config (starts at 2 steps / 512 tokens) |
| [`configs/evaluation.yaml`](configs/evaluation.yaml) | Pinned `oellm-eval` revision, protocol modes/metrics, and [Taskboard#464](https://github.com/OpenEuroLLM/Taskboard/issues/464) policy |
| [`experiments/judge-ab.yaml`](experiments/judge-ab.yaml) | Proposed Judge A/B `ablation_plan` (controls & pending bindings; not an executable `hub freeze` spec) |
| [`release/requirements.yaml`](release/requirements.yaml) | Declared pre-publication QA checks (`requirements_only`, not approval) |

## Prepare a native SFT handoff

Copy [`examples/bindings/prelude-local.yaml`](../../../examples/bindings/prelude-local.yaml) outside Git and point it at your pinned `OpenEuroLLM/post-training` checkout, local weights/tokenizer, chat template, canonical conversational JSONL subset (with tools and multi-turn assistant messages preserved), and an existing output-root directory that you own. Create that directory before preparation. No command downloads these assets.

```bash
uv run hub campaign prepare models/prelude/next/campaign.yaml \
  --bindings /path/to/prelude-local.yaml \
  --output /path/to/new-prepared-run
```

The handoff contains `config.yaml`, `launch.py`, `prepared.jsonl`, the mask-check receipt `preparation.json`, upstream/effective chat templates, `manifest.json`, `command.json`, and a generated `README.md`. Inspect or edit `config.yaml`, then use the recorded command in your installed, pinned `OpenEuroLLM/post-training` environment:

```bash
accelerate launch --num_processes 1 --num_machines 1 \
  --mixed_precision bf16 --dynamo_backend no \
  /path/to/new-prepared-run/launch.py \
  --config /path/to/new-prepared-run/config.yaml
```

Inspect the emitted `launch.py` before execution. `launch.py` registers the qualified corrected chat template in the training repository's names-only template registry and invokes upstream `train.py`; using this launcher preserves intended assistant-turn supervision (the raw Qwen template alone limits supervision to the final user exchange, which can include multiple assistant tool-call turns).

## Scope, review, and next steps

- **Handoff vs. execution:** `campaign prepare` emits a configuration handoff only—it does not schedule jobs, run training, or certify runtime, evaluation, or release readiness. Cluster submission and site bindings stay separate.
- **Canonical eval & release QA:** Canonical evaluation targets `oellm-eval` and the consortium policy (frozen suite and qualified receipt bridge pending). `release/requirements.yaml` lists pending pre-publication checks, not release approval.
- **Guides:** See [`docs/WORKFLOWS.md`](../../../docs/WORKFLOWS.md) for dataset admission and the full researcher loop, [`docs/COLLABORATION.md`](../../../docs/COLLABORATION.md) for Git/PR review and retained storage, and [`docs/GPU_WORKFLOW.md`](../../../docs/GPU_WORKFLOW.md) for the separate diagnostic single-GPU Slurm path (TensorWave workflow evidence; LUMI pending qualification).
