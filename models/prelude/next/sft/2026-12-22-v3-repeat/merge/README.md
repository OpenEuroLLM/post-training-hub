# Trio merge

Merge the three accepted final cooldown exports with the historical 55/25/20
weights. **The inputs remain unbound; this repeat has no merged checkpoint.**

| Input | Required ancestry | Weight |
|---|---|---:|
| [Safety](../safety/run.yaml) final export | Accepted final Stage 1 export | 0.55 |
| [Short-think](../short-think/run.yaml) final export | The same Stage 1 export | 0.25 |
| [Long-context](../long-context/run.yaml) final export | The same Stage 1 export | 0.20 |

Use the standalone merger in
[`OpenEuroLLM/post-training@91ce696`](https://github.com/OpenEuroLLM/post-training/tree/91ce696d3ebda347fd932f337a597d0ac3c3c808)
([draft PR #85](https://github.com/OpenEuroLLM/post-training/pull/85)). From its
checkout, in the native Python environment, bind the exact audited inference
exports directly:

```bash
python scripts/merge_checkpoints.py \
  --component /path/to/safety-final-export 0.55 \
  --component /path/to/short-think-final-export 0.25 \
  --component /path/to/long-context-final-export 0.20 \
  --output /path/to/new-trio-export
```

This runs on a Linux CPU host. The output must be a fresh path. Keep the inputs
immutable and retain their stage collections and shared Stage 1 identity.
The native tool checks content compatibility; the campaign evidence establishes
ancestry. Every configuration field, including RMSNorm epsilon, and the tokenizer
and template files must match. See the
[native guide](https://github.com/OpenEuroLLM/post-training/blob/91ce696d3ebda347fd932f337a597d0ac3c3c808/docs/checkpoint-merging.md)
for memory, sharding and recovery guidance.

Retain `merge_manifest.json` alongside the output inventory and parent evidence.
For a later Hub run, compute the
[Hub checkpoint pin](../README.md#model-inventory-pin-and-run-commands) from the
complete export, including `merge_manifest.json`; the native summary's digest
covers only inference files.
Independent readback, evaluation and RL-parent admission follow the merge.
The [CPU review receipt](../../../../../../docs/reviews/native-checkpoint-merge-20261223.json)
records 55 passing checks and a golden comparison against the
[historical v0.1 merger](https://github.com/OpenEuroLLM/post-training-hub/blob/34f57176b7bb82cb1e7292ae066870ab6a6e8a4e/scripts/stage2/merge_bf16_linear.py).
The new tool preserves its ordered FP32-to-BF16 arithmetic while preserving the
inputs' configuration and token IDs. It does not apply the historical tool's
configuration rewrites. The CPU checks do not establish a completed three-arm
campaign or a full-size Prelude merge.
