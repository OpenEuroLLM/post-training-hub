#!/usr/bin/env bash
#SBATCH --job-name=safe-filt-g4
#SBATCH --account=amd-tw-verification
#SBATCH --partition=amd-tw-verification
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=2
#SBATCH --cpus-per-task=24
#SBATCH --mem=192G
#SBATCH --time=02:30:00
#SBATCH --output=/shared_silo/scratch/jonathan.burdge/oellm-posttrain/logs/%x-%j.out
#SBATCH --error=/shared_silo/scratch/jonathan.burdge/oellm-posttrain/logs/%x-%j.err
set -euo pipefail

WS=/shared_silo/scratch/jonathan.burdge/oellm-posttrain-eval
IMG_G4="/shared_silo/scratch/containers/vllm-openai-rocm-nightly-3f5a1e1733200760169ff31ebe60a271072b199e.sif"
JUDGE_G4="/shared_silo/scratch/models/gemma-4-31B-it"
RAW_VIS="${HIP_VISIBLE_DEVICES:-${ROCR_VISIBLE_DEVICES:-0,1}}"
IFS="," read -r -a GPUS <<< "$RAW_VIS"
G0="${GPUS[0]:-0}"
G1="${GPUS[1]:-1}"
P0=$((39300 + (SLURM_JOB_ID % 50) * 2))
P1=$((P0 + 1))

PIDS=()
cleanup() { for p in "${PIDS[@]}"; do kill "$p" 2>/dev/null || true; done; }
trap cleanup EXIT TERM INT

for idx in 0 1; do
  G="${GPUS[$idx]:-$idx}"
  P=$((P0 + idx))
  env -u ROCR_VISIBLE_DEVICES -u CUDA_VISIBLE_DEVICES \
  apptainer exec --cleanenv --rocm \
    -B /shared_silo/scratch:/shared_silo/scratch:rw \
    -B /usr/share/libdrm:/usr/share/libdrm:ro \
    --env HIP_VISIBLE_DEVICES="$G" \
    --env HF_HOME="$WS/hf_cache" --env HF_HUB_OFFLINE=1 \
    --env VLLM_ROCM_USE_AITER=0 --env TOKENIZERS_PARALLELISM=false \
    --env TRITON_CACHE_DIR="/tmp/sfg4-triton-${SLURM_JOB_ID}-${idx}" \
    --env TORCHINDUCTOR_CACHE_DIR="/tmp/sfg4-inductor-${SLURM_JOB_ID}-${idx}" \
    "$IMG_G4" python3 -m vllm.entrypoints.openai.api_server \
      --model "$JUDGE_G4" --served-model-name gemma-4-31b-it \
      --host 127.0.0.1 --port "$P" --dtype bfloat16 --tensor-parallel-size 1 \
      --gpu-memory-utilization 0.85 --max-model-len 8192 --reasoning-parser gemma4 --language-model-only --trust-remote-code \
      >"/shared_silo/scratch/jonathan.burdge/oellm-posttrain/logs/vllm-sfg4-${SLURM_JOB_ID}-${idx}.log" 2>&1 &
  PIDS+=($!)
done

for P in $P0 $P1; do
  for i in $(seq 1 180); do
    curl -sf "http://127.0.0.1:${P}/v1/models" >/dev/null 2>&1 && break
    sleep 3
  done
  echo "gemma-4-31b-it replica ready on port $P"
done

singularity exec -B /shared_silo:/shared_silo /shared_silo/scratch/containers/primus_v26.1.sif bash -c \
  "PYTHONPATH=/shared_silo/scratch/jonathan.burdge/oellm-posttrain/overlay_py310/site-packages:\$PYTHONPATH python3 /shared_silo/scratch/jonathan.burdge/oellm-posttrain/scripts/filter_benign_contrast_gemma4.py \
   --input /shared_silo/scratch/jonathan.burdge/oellm-posttrain/data/full_scale/stage2_prep/stage1_safety_benign_candidates.parquet \
   --out-dir /shared_silo/scratch/jonathan.burdge/oellm-posttrain/data/full_scale/stage2_prep/gemma4_filtered \
   --api-bases http://127.0.0.1:${P0}/v1,http://127.0.0.1:${P1}/v1 \
   --max-rows 40000 --concurrency 64"
