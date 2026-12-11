# Cluster Adapters

`OpenEuroLLM/post-training-hub` is **cluster-agnostic by design**:
- All **declarative specs** (`datasets/registry.yaml`, `configs/mixes/*.yaml`, `configs/eval-suites/*.yaml`, `configs/views/*.yaml`, `experiments/*.yaml`) and **portable Python tools** (`scripts/clean/`, `scripts/mixes/`, `scripts/eval/`, `scripts/validate_registry.py`) contain zero cluster-specific paths or scheduler assumptions.
- **Cluster-specific glue** (Slurm `#SBATCH` wrappers, container images, ROCm/CUDA overlays, local `pools.yaml` path maps, and site evaluation runners) lives inside `clusters/<cluster-name>/`.

## Available Cluster Adapters

| Cluster | Hardware | Status | Guide |
|---|---|---|---|
| **`tensorwave`** | AMD MI325X (`8×` GPU nodes, ROCm 7.2) + Model Factory | **Active** | [`clusters/tensorwave/README.md`](tensorwave/README.md) |
| **`_template`** | Any Slurm / Kubernetes HPC site (LUMI, MareNostrum, Leonardo, Jupiter, etc.) | **Template** | [`clusters/_template/README.md`](_template/README.md) |

## Adding a New Cluster

1. Copy `clusters/_template/` → `clusters/<your-cluster>/`.
2. Add your local `pools.yaml` (derived from [`configs/mixes/pools.example.yaml`](../configs/mixes/pools.example.yaml) — never commit secrets or private tokens).
3. Add scheduler wrappers (`train_*.sbatch`, `eval_*.sbatch`, `cpu_prep.sbatch`) that invoke the portable upstream [`OpenEuroLLM/post-training`](https://github.com/OpenEuroLLM/post-training) trainer and this hub's portable Python scripts.
4. Run `python3 scripts/validate_registry.py && pytest -q` before opening a PR.
