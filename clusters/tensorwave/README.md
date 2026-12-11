# Cluster Adapter: TensorWave (AMD MI325X / ROCm 7.2)

Cluster-specific runtime setup, Slurm wrappers, and Model Factory notes for running OpenEuroLLM post-training campaigns on **TensorWave (`tw`)**.

## Mandatory Scheduler Policy

- **Designated partitions ONLY:**
  - Normal QoS: `--account=amd-tw-verification --partition=amd-tw-verification`
  - Preemptible backlog QoS: `--account=amd-tw-verification --partition=amd-tw-backlog --qos=backlog`
- **Prohibited:** Never submit to `hissu` or any unauthorized partition (enforced automatically by `scripts/validate_registry.py` on all `.sbatch` files). Never run compute directly on login nodes.

## Runtime & Environment

- **Container & overlay setup:** See [`docs/prelude-posttrain-tw-prep.md`](../../docs/prelude-posttrain-tw-prep.md) for the pinned `OpenEuroLLM/post-training` commit, ROCm 7.2 / `trl==1.17.1` overlay, and `attn_implementation: flash_attention_2` requirement (MI325X uses FA2, not Hopper FA3).
- **Local dataset pools map:** Copy [`configs/mixes/pools.example.yaml`](../../configs/mixes/pools.example.yaml) to a local `pools.yaml` pointing at your cleaned parquet directories under `/shared_silo/scratch/...`.

## Slurm Wrappers (Reusable Entry Points)

- **Zero-GPU CPU data prep & mix materialization:** [`scripts/clean/run_cpu_job.sbatch`](../../scripts/clean/run_cpu_job.sbatch)
- **1-node SFT pilot training:** [`scripts/train/train_pilot_1node.sbatch`](../../scripts/train/train_pilot_1node.sbatch)
- **Fast `sft-ablation-v1` evaluation:** [`scripts/eval/run_canary_eval.sbatch`](../../scripts/eval/run_canary_eval.sbatch) (`SKIP_AIME25=1` for ~50 min single-node screen)
- **Forgetting & hallucination trajectory sweeps:** [`scripts/eval/run_forgetting_trajectory.sbatch`](../../scripts/eval/run_forgetting_trajectory.sbatch), [`scripts/eval/run_hallucination_trajectory.sbatch`](../../scripts/eval/run_hallucination_trajectory.sbatch)

## Model Factory Extensions (`+bfcl`, `+reasoning`, `+ruler`)

For extended evaluations (`BFCL`, `AIME25`, `GPQA Diamond`, `RULER 4k → 131k`), TensorWave users can dispatch jobs via the site `tw-mf` CLI:
- `bfcl_nonlive` / `aime25` / `gpqa:diamond`: `tw-mf submit --wrapper lighteval` (or `lighteval-dp8`) with `--set VLLM_SERVER_ARGS="reasoning_parser=qwen3"`.
- `RULER 4k → 131k`: `tw-mf mf run workflows/jobs/smoke/ruler-model.json --input model=<artifact-id> --set context_lengths="[4096,8192,16384,32768,65536,131072]" --set samples_per_length=100 --set max_model_len=131072 --set apply_chat_template=false`.
