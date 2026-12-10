#!/usr/bin/env bash
#SBATCH --job-name=oellm-data-prep-cpu
#SBATCH --account=amd-tw-verification
#SBATCH --partition=amd-tw-verification
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=192G
#SBATCH --time=02:00:00
#SBATCH --output=/shared_silo/scratch/jonathan.burdge/oellm-posttrain/logs/%x-%j.out
#SBATCH --error=/shared_silo/scratch/jonathan.burdge/oellm-posttrain/logs/%x-%j.err

# Generic zero-GPU Slurm CPU runner for OpenEuroLLM deterministic data prep scripts.
# Strictly uses --account=amd-tw-verification --partition=amd-tw-verification (0 GPUs, 0 hissu).
#
# Usage:
#   sbatch --job-name=clean-r03 run_cpu_job.sbatch clean_r03_euromultisynth.py --workers 32
#   sbatch --job-name=clean-silo run_cpu_job.sbatch clean_silo_sft_en.py --workers 32
#   sbatch --job-name=clean-id --cpus-per-task=8 --mem=64G run_cpu_job.sbatch clean_model_identity.py

set -euo pipefail

if (( $# < 1 )); then
  echo "Usage: $0 <script.py> [script args...]" >&2
  exit 2
fi

SCRIPT_NAME="$1"
shift

source /shared_silo/scratch/jonathan.burdge/oellm-posttrain/env/tw.env

DATA_PREP_DIR="${DATA_PREP_DIR:-${OELLM_POSTTRAIN_ROOT}/data_prep}"
SCRIPT_PATH="${SCRIPT_NAME}"
if [[ ! -f "${SCRIPT_PATH}" ]]; then
  SCRIPT_PATH="${DATA_PREP_DIR}/${SCRIPT_NAME}"
fi
if [[ ! -f "${SCRIPT_PATH}" ]]; then
  echo "ERROR: Script not found: ${SCRIPT_NAME} (checked ${DATA_PREP_DIR})" >&2
  exit 1
fi

mkdir -p "${HF_HOME}" "${HF_HUB_CACHE}" "${HF_DATASETS_CACHE}" \
  "${OELLM_POSTTRAIN_ROOT}/data/clean_pilots" \
  "${OELLM_POSTTRAIN_ROOT}/data/clean_releases" \
  "${OELLM_POSTTRAIN_ROOT}/logs"

# Read HF token from standard user cache location if present (never hardcoded)
if [[ -z "${HF_TOKEN:-}" && -f "${HOME}/.cache/huggingface/token" ]]; then
  export HF_TOKEN="$(cat "${HOME}/.cache/huggingface/token")"
  export HUGGING_FACE_HUB_TOKEN="${HF_TOKEN}"
fi

echo "=== Zero-GPU CPU Data Prep ==="
echo "Job ID:    ${SLURM_JOB_ID:-local}"
echo "Partition: ${SLURM_JOB_PARTITION:-local}"
echo "Node:      $(hostname)"
echo "CPUs:      ${SLURM_CPUS_PER_TASK:-$(nproc)}"
echo "Script:    ${SCRIPT_PATH} $*"
echo "Container: ${CONTAINER_IMAGE}"
echo "Start:     $(date -u +%FT%TZ)"

apptainer exec -B /shared_silo/scratch "${CONTAINER_IMAGE}" bash -lc '
  set -euo pipefail
  export PYTHONNOUSERSITE=1
  export PYTHONPATH="'"${OVERLAY_SITE_PACKAGES}"'"
  export HF_HOME="'"${HF_HOME}"'"
  export HF_HUB_CACHE="'"${HF_HUB_CACHE}"'"
  export HUGGINGFACE_HUB_CACHE="'"${HUGGINGFACE_HUB_CACHE}"'"
  export HF_DATASETS_CACHE="'"${HF_DATASETS_CACHE}"'"
  export TOKENIZERS_PARALLELISM=false
  exec /opt/venv/bin/python3 -u "$@"
' -- "${SCRIPT_PATH}" "$@"

echo "=== Complete at $(date -u +%FT%TZ) ==="
