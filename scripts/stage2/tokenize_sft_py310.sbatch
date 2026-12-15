#!/usr/bin/env bash
# CACHE-INVARIANCE: Always run tokenize_sft_py310.sbatch (--tokenize-only) FIRST with the EXACT same
# config YAML, data.num_proc, sft.dataset_num_proc, container/overlay, and HF_DATASETS_CACHE before
# train_sft_8node.sbatch. Changing data.num_proc or Python/datasets version causes a full cache miss.
#SBATCH --job-name=tok-py310
#SBATCH --account=amd-tw-verification
#SBATCH --partition=amd-tw-verification
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=96
#SBATCH --mem=384G
#SBATCH --time=03:00:00
#SBATCH --output=/shared_silo/scratch/jonathan.burdge/oellm-posttrain/logs/%x-%j.out
#SBATCH --error=/shared_silo/scratch/jonathan.burdge/oellm-posttrain/logs/%x-%j.err

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_FILE="${ENV_FILE:-${SCRIPT_DIR}/tw_v261.env}"
if [[ ! -f "${ENV_FILE}" && -f "/shared_silo/scratch/jonathan.burdge/oellm-posttrain/env/tw_v261.env" ]]; then
  ENV_FILE="/shared_silo/scratch/jonathan.burdge/oellm-posttrain/env/tw_v261.env"
fi
source "${ENV_FILE}"

RAW_CONFIG_PATH="${1:?Usage: sbatch tokenize_sft_py310.sbatch <config_yaml>}"
CONFIG_PATH="$(realpath "${RAW_CONFIG_PATH}")"
mkdir -p "${HF_HOME}" "${HF_DATASETS_CACHE}" "${OELLM_POSTTRAIN_ROOT}/outputs_sft/full_scale"

BIND_ARGS=(
  -B /shared_silo/scratch
  -B "${ROCM71_HIP_FIX}:/opt/venv/lib/python3.10/site-packages/torch/lib/libamdhip64.so"
  -B "${ROCM71_HIP_FIX}:/opt/venv/lib/python3.10/site-packages/torch/lib/libamdhip64.so.7"
)
if [[ -f "${TW_RDMA_HOST_LIB}" ]]; then
  BIND_ARGS+=(-B "${TW_RDMA_HOST_LIB}:${TW_RDMA_CONT_LIB}")
fi

echo "=== Py3.10 Tokenize-only pre-caching ==="
echo "Job ID:    ${SLURM_JOB_ID}"
echo "Node:      $(hostname)"
echo "Config:    ${CONFIG_PATH}"
echo "HF_HOME:   ${HF_HOME}"
echo "Container: ${CONTAINER_IMAGE} (+ ROCm 7.1 fix)"
echo "Overlay:   ${OVERLAY_SITE_PACKAGES}"

export WORLD_SIZE=1

apptainer exec --rocm "${BIND_ARGS[@]}" "${CONTAINER_IMAGE}" bash -lc "
  set -euo pipefail
  export PATH=\"/opt/venv/bin:/opt/rocm/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin\"
  export PYTHONNOUSERSITE=1
  export PYTHONPATH=\"${OVERLAY_SITE_PACKAGES}:${POST_TRAINING_REPO}/src\"
  export HF_HOME=\"${HF_HOME}\"
  export HF_HUB_CACHE=\"${HF_HUB_CACHE}\"
  export HUGGINGFACE_HUB_CACHE=\"${HUGGINGFACE_HUB_CACHE}\"
  export HF_DATASETS_CACHE=\"${HF_DATASETS_CACHE}\"
  export WANDB_MODE=offline
  export WORLD_SIZE=1

  cd \"${POST_TRAINING_REPO}\"
  /opt/venv/bin/python3 -m accelerate.commands.launch \
    --num_machines 1 \
    --num_processes 1 \
    --mixed_precision bf16 \
    --dynamo_backend no \
    scripts/train.py \
    --config \"${CONFIG_PATH}\" \
    --tokenize-only
"
echo "=== Py3.10 Tokenize-only complete at $(date -u +%FT%TZ) ==="
