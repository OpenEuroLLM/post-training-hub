# Prelude 9B v3 — Exact Full-Scale SFT Training Configs

These four YAML files are the exact `OpenEuroLLM/post-training` (`491f3a402f610a92889f396e8c5dac6115e4a5ce`) training configurations used to train the Stage-1 trunk and the three Stage-2 cooldown arms merged into **`S2-Merge-Trio-Safe`** (`openeurollm/prelude-9b-sft-v3@main`).

| Config | Role | `max_seq_length` | LR Schedule | Seed | Dataset Input |
|---|---|---:|---|---:|---|
| [`full-scale-s1-23b-fp5.yaml`](./full-scale-s1-23b-fp5.yaml) | Stage-1 Trunk (`23.07B` tok, `5,572` steps) | `65,536` | Cosine `2.0e-5 → 4.0e-6` (`3%` warmup) | `42` | `stage1_23b_fp5_shards` (`47` shards) |
| [`full-scale-s2-2s-safe.yaml`](./full-scale-s2-2s-safe.yaml) | Stage-2 Arm 1 (`55%` merge weight, `545` steps) | `32,768` | Cosine `4.0e-6 → 1.0e-6` (`5%` warmup) | `205` | `s2_2s_safe_1p1b.parquet` |
| [`full-scale-s2-4-short-think.yaml`](./full-scale-s2-4-short-think.yaml) | Stage-2 Arm 2 (`25%` merge weight, `532` steps) | `32,768` | Cosine `4.0e-6 → 1.0e-6` (`5%` warmup) | `204` | `s2_4_short_think_1p1b.parquet` |
| [`full-scale-s2-lc-specialist.yaml`](./full-scale-s2-lc-specialist.yaml) | Stage-2 Arm 3 (`20%` merge weight, `242` steps) | `65,536` | Cosine `4.0e-6 → 1.0e-6` (`5%` warmup) | `205` | `s2_lc_specialist_1p0b.parquet` |

> **Portability note:** Cluster-local `/shared_silo/...` paths in these YAMLs are preserved verbatim as executed on TensorWave; override `container.image`, `model.name_or_path`, `model.tokenizer_name_or_path`, `data.datasets[0].path`, and `paths.output_base` when re-running on another cluster.
