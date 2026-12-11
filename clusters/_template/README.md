# Cluster Adapter Template (`clusters/<cluster-name>/`)

Copy this directory to `clusters/<your-cluster>/` to adapt `post-training-hub` to your HPC site (e.g., LUMI, MareNostrum, Leonardo, Jupiter) without modifying portable configs or Python scripts.

## Checklist

1. **`pools.yaml` (local / gitignored or cluster-path template):** Map every approved dataset ID from `datasets/registry.yaml` to local cleaned parquet paths (see [`configs/mixes/pools.example.yaml`](../../configs/mixes/pools.example.yaml)).
2. **Environment & container pins:** Document your PyTorch / ROCm / CUDA container and pinned [`OpenEuroLLM/post-training`](https://github.com/OpenEuroLLM/post-training) revision (see [`configs/external-repos.yaml`](../../configs/external-repos.yaml)).
3. **Scheduler wrappers:**
   - `cpu_prep.sbatch` → runs `scripts/mixes/materialize_mix.py` & `scripts/mixes/validate_mix.py`
   - `train_1node.sbatch` → invokes upstream `OpenEuroLLM/post-training` SFT/DPO trainer + `scripts/validation/finalize_inference_ckpt.py`
   - `eval_sft_ablation_v1.sbatch` → executes [`configs/eval-suites/sft-ablation-v1.yaml`](../../configs/eval-suites/sft-ablation-v1.yaml) and writes standard summary JSON to `results/canary/<run-tag>.json`
4. **Verify:** Run `python3 scripts/validate_registry.py && pytest -q`.
