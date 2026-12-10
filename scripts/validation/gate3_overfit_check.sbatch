#!/usr/bin/env bash
#SBATCH --job-name=oellm-val-gate3
#SBATCH --account=amd-tw-verification
#SBATCH --partition=amd-tw-verification
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=00:30:00
#SBATCH --output=/shared_silo/scratch/jonathan.burdge/oellm-posttrain/validation/logs/%x-%j.out
#SBATCH --error=/shared_silo/scratch/jonathan.burdge/oellm-posttrain/validation/logs/%x-%j.err

set -euo pipefail
source /shared_silo/scratch/jonathan.burdge/oellm-posttrain/env/tw.env

VAL_DIR="${OELLM_POSTTRAIN_ROOT}/validation"
mkdir -p "${VAL_DIR}/logs" "${VAL_DIR}/results"

BIND_ARGS=(-B /shared_silo/scratch)
if [[ -f "${TW_RDMA_HOST_LIB}" ]]; then
  BIND_ARGS+=(-B "${TW_RDMA_HOST_LIB}:${TW_RDMA_CONT_LIB}")
fi

apptainer exec --rocm "${BIND_ARGS[@]}" "${CONTAINER_IMAGE}" bash -lc "
  set -euo pipefail
  export PYTHONNOUSERSITE=1
  export PYTHONPATH=\"${OVERLAY_SITE_PACKAGES}:${POST_TRAINING_REPO}/src\"
  export HF_HOME=\"${HF_HOME}\"
  export HF_DATASETS_CACHE=\"${VAL_DIR}/gate3_run/hf_datasets_cache\"
  export HF_HUB_OFFLINE=1
  export HF_DATASETS_OFFLINE=1
  export TRANSFORMERS_OFFLINE=1
  export WANDB_MODE=disabled
  export WORLD_SIZE=1
  /opt/venv/bin/python3 \"${VAL_DIR}/gate3_overfit_check.py\" \
    --output-json \"${VAL_DIR}/results/gate3_report.json\" \"\$@\"
" -- "$@"
