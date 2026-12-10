#!/usr/bin/env bash
#SBATCH --job-name=oellm-val-gate4-eval
#SBATCH --account=amd-tw-verification
#SBATCH --partition=amd-tw-verification
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=00:30:00
#SBATCH --output=/shared_silo/scratch/jonathan.burdge/oellm-posttrain/validation/logs/%x-%j.out
#SBATCH --error=/shared_silo/scratch/jonathan.burdge/oellm-posttrain/validation/logs/%x-%j.err

# Gate 4 (Phase C): 1-GPU vLLM load + EN/DE/FI/EL generation + 35-lang FLORES+/Bouquet bpb check
# on the exported step-15 HF inference checkpoint.

set -euo pipefail

POSTTRAIN_ROOT="/shared_silo/scratch/jonathan.burdge/oellm-posttrain"
EVAL_ROOT="/shared_silo/scratch/jonathan.burdge/oellm-posttrain-eval"
VAL_DIR="${POSTTRAIN_ROOT}/validation"
MODEL_PATH="${1:-${POSTTRAIN_ROOT}/outputs_sft/smoke/sft-r03-smoke-1node-tw/inference_checkpoints/step-15-phaseA}"
VLLM_IMG="${VLLM_IMG:-/shared_silo/scratch/containers/vllm-dev_nightly_main_20260514_20260515.sif}"
CORPUS_JSON="${EVAL_ROOT}/runs/suite/bpb_eu/_corpus_35langs.json"
BPB_OUT="${VAL_DIR}/results/gate4_bpb_step15"

mkdir -p "${VAL_DIR}/logs" "${VAL_DIR}/results" "${BPB_OUT}"
rm -f "${BPB_OUT}/result.json"

echo "=== [1/2] vLLM Load & EN/DE/FI/EL /no_think Generation Check ==="
apptainer exec --cleanenv --rocm \
  -B /shared_silo/scratch:/shared_silo/scratch:rw \
  -B /usr/share/libdrm:/usr/share/libdrm:ro \
  --env HF_HOME="${EVAL_ROOT}/hf_cache" \
  --env HF_HUB_OFFLINE=1 \
  --env HF_DATASETS_OFFLINE=1 \
  --env VLLM_ROCM_USE_AITER=0 \
  --env TOKENIZERS_PARALLELISM=false \
  --env TRITON_CACHE_DIR="/tmp/g4vllm-triton-${SLURM_JOB_ID}" \
  --env TORCHINDUCTOR_CACHE_DIR="/tmp/g4vllm-inductor-${SLURM_JOB_ID}" \
  "${VLLM_IMG}" python3 "${VAL_DIR}/gate4_eval_export.py" \
    --model-path "${MODEL_PATH}" \
    --output-json "${VAL_DIR}/results/gate4_vllm_report.json"

echo ""
echo "=== [2/2] 35-Language FLORES+ & Bouquet bpb Weight-Gather Check ==="
apptainer exec --cleanenv --rocm \
  -B /shared_silo/scratch:/shared_silo/scratch:rw \
  -B /usr/share/libdrm:/usr/share/libdrm:ro \
  --env HF_HOME="${EVAL_ROOT}/hf_cache" \
  --env HF_HUB_OFFLINE=1 \
  --env HF_DATASETS_OFFLINE=1 \
  --env VLLM_ROCM_USE_AITER=0 \
  --env TOKENIZERS_PARALLELISM=false \
  --env TRITON_CACHE_DIR="/tmp/g4bpb-triton-${SLURM_JOB_ID}" \
  --env TORCHINDUCTOR_CACHE_DIR="/tmp/g4bpb-inductor-${SLURM_JOB_ID}" \
  "${VLLM_IMG}" python3 "${EVAL_ROOT}/suite/runners/run_bpb_eval.py" \
    --corpus-json "${CORPUS_JSON}" \
    --model-tag "gate4-smoke-step15" \
    --model-path "${MODEL_PATH}" \
    --out-dir "${BPB_OUT}" \
    --langs all \
    --window-size 2048 \
    --backend auto

echo "=== Gate 4 Phase C COMPLETE ==="
