# Declarative Clean SFT Mix Specs (`configs/mixes/`)

Each YAML file in this directory defines a reproducible, governance-checked Prelude 9B clean SFT candidate mix referencing canonical `dataset_id` entries in `datasets/registry.yaml`. Every mix enforces a strict **`<= 2.00×` max-epoch ceiling** across all components at full scale and can be subsampled proportionally to `2.0B` or `0.5B` without rebalancing.

## Candidate Ladder

| Spec File | Full Scale | EN `<think>` | Curated EU Dialogue | `FinePDFs EU34` | Max Epochs |
|---|---:|---:|---:|---:|---:|
| `mix-10b-fp5.yaml` | `10.0B` | `64.0%` (`6.4B`) | `14.5%` | `5.0%` (`0.5B`) | `2.00×` |
| `mix-10b-fp0.yaml` | `10.0B` | `69.0%` (`6.9B`) | `14.5%` | `0.0%` | `2.00×` |
| `mix-23b-max1x-fp0.yaml` | `23.0B` | `80.9%` (`18.6B`, `1×`) | `7.2%` | `0.0%` | `2.00×` |
| `mix-25b-max1x-fp8.yaml` | `25.0B` | `74.4%` (`18.6B`, `1×`) | `6.6%` | `8.0%` (`2.0B`) | `2.00×` |
| `mix-43.5b-max2x-fp0.yaml` | `43.5B` | `85.5%` (`37.2B`, `2×`) | `3.8%` | `0.0%` | `2.00×` |
| `mix-47b-max2x-fp7.yaml` | `47.0B` | `79.1%` (`37.2B`, `2×`) | `3.5%` | `7.4%` (`3.5B`) | `2.00×` |

## Quickstart

1. Copy `pools.example.yaml` to a local file and point each `dataset_id` to your locally cleaned Parquet pools (built by `scripts/clean/*.py`).
2. Dry-run and verify pool token capacities & epoch ceilings:
   ```bash
   python3 scripts/mixes/materialize_mix.py \
     --spec configs/mixes/mix-23b-max1x-fp0.yaml \
     --pools-config /path/to/local_pools.yaml \
     --scale 500m \
     --plan-only
   ```
3. Materialize a deterministic mix (single Parquet for `500m`/`2b`, or sharded via `--shard-tokens 500000000` for `10b–47b`):
   ```bash
   python3 scripts/mixes/materialize_mix.py \
     --spec configs/mixes/mix-23b-max1x-fp0.yaml \
     --pools-config /path/to/local_pools.yaml \
     --scale 500m \
     --output /path/to/out/mix_23b_max1x_fp0_500m.parquet
   ```
4. Validate the materialized mix (schema, weights, `<= 2.0×` epochs, `<think>` closure, zero `<unused>`/`SYNTHETIC-2` leaks, `max_seq_length`, and optional `qwen3.jinja` render smoke test):
   ```bash
   python3 scripts/mixes/validate_mix.py \
     --spec configs/mixes/mix-23b-max1x-fp0.yaml \
     --mix-path /path/to/out/mix_23b_max1x_fp0_500m.parquet
   ```
