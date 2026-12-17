# Prelude v0.1

Historical record of the **Prelude SFT v3** campaign that produced **Prelude v0.1** (`OpenEuroLLM/prelude-v0.1`), keeping the executed training configs, data preparation record, weight merge, and technical-report tables together. To start a new campaign instead, use [`../next/`](../next/README.md).

## What was trained

| Stage | Parent | Context | Stored tokens | Steps (1 epoch) | Merge weight |
|---|---|---:|---:|---:|---:|
| [Stage 1 trunk](configs/s1-23b-fp5.yaml) | [Base model](model.yaml) | 65,536 | 23.07B | 5,572 | — |
| [Safety cooldown](configs/s2-2s-safe.yaml) | Stage 1 | 32,768 | 1.12B | 545 | 55% |
| [Short-think cooldown](configs/s2-4-short-think.yaml) | Stage 1 | 32,768 | 1.10B | 532 | 25% |
| [Long-context cooldown](configs/s2-lc-specialist.yaml) | Stage 1 | 65,536 | 1.00B | 242 | 20% |

The three cooldown arms branch independently from the final Stage 1 checkpoint. Their 55/25/20 BF16 linear merge produced **S2-Merge-Trio-Safe**, the released Prelude v0.1 SFT checkpoint. Each stage YAML preserves the executed `OpenEuroLLM/post-training` settings (`num_train_epochs: 1`, packing, optimizer, and FSDP2) with local paths set to `null`; the step counts above are what those 1-epoch runs took.

## RLVR continuations (post-v0.1)

**Prelude v0.1 is the pre-RL SFT release.** The separate PrimeRL experiments that followed it (`run1_j66852`, `run2_j67029`, `run3d_j67615`) live in [`rlvr/`](rlvr/README.md). Those configs are parameterized reference recipes awaiting local bindings and runtime validation—not ready-to-submit jobs and not part of the SFT release.

## Files in this directory

- [`model.yaml`](model.yaml) — Base model, tokenizer, special tokens, and release aliases.
- [`configs/data.yaml`](configs/data.yaml) — Executed data cleaners, arguments, and materialized Stage 2 datasets (`OpenEuroLLM/prelude-v0.1-phase-2-*`).
- [`configs/stage1-mix.yaml`](configs/stage1-mix.yaml) and [`reports/stage1-accounting.yaml`](reports/stage1-accounting.yaml) — Planned Stage 1 mix vs. realized component counts (kept separate because some initial pool-size estimates differed).
- [`reports/prelude_v01_tech_report_table41.csv`](reports/prelude_v01_tech_report_table41.csv) — Technical-report Table 4.1 inputs, with [cell notes](reports/prelude_v01_tech_report_table41_cell_notes.csv), [per-language results](reports/prelude_v01_tech_report_table41_per_language.csv), [contamination audit](reports/prelude_v01_table41_contamination.md), and [evaluation notes](configs/evaluation.yaml).
- [`execution-requirements.yaml`](execution-requirements.yaml) — Historical 8-node × 8-GPU TensorWave job shapes and required local asset bindings.
- [`provenance.yaml`](provenance.yaml) — Pinned source URLs, exact backport edits, missing inputs, and recorded lessons.

## Checking and reproducing

```bash
uv run hub campaign check models/prelude/v0.1/campaign.yaml
```

This verifies the archived manifest and stage lineage without downloading assets or launching jobs. `hub campaign prepare` currently supports only the single-GPU profile in [`../next/`](../next/README.md); replaying this 8-node distributed SFT campaign requires supplying local model/data paths, site bindings, and a distributed launcher.

Before attempting a replay, note three historical gaps:

- **Published Phase 1 omits FinePDFs:** `OpenEuroLLM/prelude-v0.1-phase-1` contains the 8,089,478 SFT rows, but historical Stage 1 training also mixed in 378,875 FinePDFs EU-34 prose rows (~1.20B tokens) that must be prepared separately.
- **Unpinned environment and early Stage 2 build quirks:** Original container digests (`primus_v26.1.sif` + `overlay_py310`) and some download revisions were not recorded. Historical Stage 2 builders also had salted-hash and repeat-ID quirks, so use the materialized Phase 2 Parquet datasets for replay (details in [`configs/data.yaml`](configs/data.yaml) and [`provenance.yaml`](provenance.yaml)).
- **Reference record, not fresh approval:** Component licenses and Table 4.1 scores are preserved as historical records rather than newly reviewed dataset admissions or canonical `oellm-eval` runs.
