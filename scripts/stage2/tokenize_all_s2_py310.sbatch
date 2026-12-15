#!/usr/bin/env bash
#SBATCH --job-name=tok-s2-all
#SBATCH --account=amd-tw-verification
#SBATCH --partition=amd-tw-verification
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=256G
#SBATCH --time=01:30:00
#SBATCH --output=/shared_silo/scratch/jonathan.burdge/oellm-posttrain/logs/tok-s2-all-%j.out
#SBATCH --error=/shared_silo/scratch/jonathan.burdge/oellm-posttrain/logs/tok-s2-all-%j.err

set -euo pipefail
source /shared_silo/scratch/jonathan.burdge/oellm-posttrain/env/tw_v261.env

BIND_ARGS=(
  -B /shared_silo/scratch
  -B "${ROCM71_HIP_FIX}:/opt/venv/lib/python3.10/site-packages/torch/lib/libamdhip64.so"
  -B "${ROCM71_HIP_FIX}:/opt/venv/lib/python3.10/site-packages/torch/lib/libamdhip64.so.7"
)
if [[ -f "${TW_RDMA_HOST_LIB}" ]]; then
  BIND_ARGS+=(-B "${TW_RDMA_HOST_LIB}:${TW_RDMA_CONT_LIB}")
fi

CONFIGS=(
  full-scale-s2-0-orig.yaml
  full-scale-s2-1-nofp.yaml
  full-scale-s2-2-eudense.yaml
  full-scale-s2-2s-stripped.yaml
  full-scale-s2-3-eudense-lc.yaml
  full-scale-s2-lc-specialist.yaml
)

for cfg in "${CONFIGS[@]}"; do
  echo "=== Pre-tokenizing ${cfg} at $(date -u +%FT%TZ) ==="
  apptainer exec --rocm "${BIND_ARGS[@]}" "${CONTAINER_IMAGE}" bash -lc "
    set -euo pipefail
    export PATH='/opt/venv/bin:/opt/rocm/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin'
    export PYTHONNOUSERSITE=1
    export PYTHONPATH='${OVERLAY_SITE_PACKAGES}:${POST_TRAINING_REPO}/src'
    export HF_HOME='${HF_HOME}'
    export HF_HUB_CACHE='${HF_HUB_CACHE}'
    export HUGGINGFACE_HUB_CACHE='${HUGGINGFACE_HUB_CACHE}'
    export HF_DATASETS_CACHE='${HF_DATASETS_CACHE}'
    export WANDB_MODE=offline
    export WORLD_SIZE=1
    cd '${POST_TRAINING_REPO}'
    /opt/venv/bin/python3 -m accelerate.commands.launch       --num_machines 1 --num_processes 1 --mixed_precision bf16 --dynamo_backend no       scripts/train.py       --config '/shared_silo/scratch/jonathan.burdge/oellm-posttrain/configs/${cfg}'       model.name_or_path=/shared_silo/scratch/jonathan.burdge/oellm-posttrain/models/prelude-base-clean-meta       --tokenize-only
  "
done
echo "=== ALL 6 STAGE-2 ARMS PRE-TOKENIZED SUCCESSFULLY at $(date -u +%FT%TZ) ==="
