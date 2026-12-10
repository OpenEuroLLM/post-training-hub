#!/usr/bin/env bash
#SBATCH --job-name=oellm-val-gate1b
#SBATCH --account=amd-tw-verification
#SBATCH --partition=amd-tw-verification
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:20:00
#SBATCH --output=/shared_silo/scratch/jonathan.burdge/oellm-posttrain/validation/logs/%x-%j.out
#SBATCH --error=/shared_silo/scratch/jonathan.burdge/oellm-posttrain/validation/logs/%x-%j.err

set -euo pipefail
source /shared_silo/scratch/jonathan.burdge/oellm-posttrain/env/tw.env

VAL_DIR="${OELLM_POSTTRAIN_ROOT}/validation"
mkdir -p "${VAL_DIR}/logs" "${VAL_DIR}/results"

apptainer exec -B /shared_silo/scratch "${CONTAINER_IMAGE}" bash -lc "
  set -euo pipefail
  export PYTHONNOUSERSITE=1
  export PYTHONPATH=\"${OVERLAY_SITE_PACKAGES}:${POST_TRAINING_REPO}/src\"
  export HF_HOME=\"${HF_HOME}\"
  export HF_HUB_OFFLINE=1
  export HF_DATASETS_OFFLINE=1
  export TRANSFORMERS_OFFLINE=1
  /opt/venv/bin/python3 \"${VAL_DIR}/gate1b_dolci_tool_use.py\" \
    --output-json \"${VAL_DIR}/results/gate1b_report.json\" \"\$@\"
" -- "$@"
