# OpenEuroLLM Post-Training Evaluation Suites

All evaluation comparisons in `post-training-hub` are anchored to **versioned, code-validated suite manifests** in this directory. Never compare models across ad-hoc metric subsets or mismatched decoding protocols.

## Available Suites & Composable Extensions

| Suite / Extension | Manifest | Typical Wall Time (8× GPU Node) | When to Use |
|---|---|---|---|
| **`sft-ablation-v1`** | [`sft-ablation-v1.yaml`](sft-ablation-v1.yaml) | `~45–55 min` | **Default fast screen** for `0.5B–2.0B` SFT dataset, cleaning, mix-ratio, and LR ablations (`8` core tasks + response-length audit). |
| **`sft-ablation-v1+bfcl`** | `sft-ablation-v1.yaml` (`extensions.bfcl`) | `+5 min` *(1 GPU)* | Add structured tool-calling (`BFCL Non-Live`) to any ablation checkpoint. |
| **`sft-ablation-v1+reasoning`** | `sft-ablation-v1.yaml` (`extensions.aime25_gpqa`) | `+15–25 min` | Add `AIME 2025` + `GPQA Diamond` for reasoning-backbone comparisons *(interpret single-pass `1–4 pp` deltas cautiously)*. |
| **`posttrain-broad-v1`** | [`posttrain-broad-v1.yaml`](posttrain-broad-v1.yaml) | `~4h` (`/no_think`) / `~8h` (`/think`) | **Full release-candidate suite** across all 9 pillars and all **35 OpenEuroLLM release languages** (`configs/target-languages.yaml`). |
| **`+ruler`** *(extension)* | `posttrain-broad-v1.yaml` (`extensions.ruler`) | `+2–4h` *(n=100)* | **`RULER 4k → 131k`** (9 tasks, raw completion) — separated due to multi-node runtime; mandatory for long-context pilots & release candidates. |
| **`+tblite`** *(extension)* | `posttrain-broad-v1.yaml` (`extensions.tblite`) | `+10–12h` | **`OpenThoughts-TBLite`** (100 containerized Linux terminal tasks via Harbor) — run on release candidates. |
| **`+val-loss`** *(extension)* | `posttrain-broad-v1.yaml` (`extensions.val_loss`) | `+15–30 min` | **Pretraining validation-set loss** decomposed per dataset & per language. |

## Core Evaluation Standards (Enforced by Code)

1. **Strict 35-language scope:** All European aggregates filter strictly to [`configs/target-languages.yaml`](../target-languages.yaml) (zero Russian `ru` or Georgian `ka` leakage in EU roll-ups).
2. **One canonical primary metric per benchmark:** Headline charts and summary tables read `primary_metric` from the suite manifest; secondary metrics and per-language breakouts live in companion JSONs (`results/canary/per_lang/`).
3. **Separate base vs. post-trained protocols:** Pretraining base anchors use completion-native / 5-shot / sliding-window BPB protocols; chat/IF/tool tasks are reserved for post-trained checkpoints.
4. **Always pair quality with generation hygiene:** Report truncation (`trunc_pct`), repetition (`Rep24`), `/think` target-language compliance (`LangOK`), and response/`<think>` length audits (`scripts/eval/audit_response_lengths.py`) alongside accuracy.
5. **Respect scale & variance caveats:** Single-seed `0.5B` pilots are for directional decisions; never claim victory on `1–4 pp` single-pass deltas on small-N generative tasks (`AIME25` `n=30`, `GPQA` `n=198`).
