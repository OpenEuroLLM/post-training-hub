#!/usr/bin/env bash
#SBATCH --job-name=oellm-pilot-1n
#SBATCH --account=amd-tw-verification
#SBATCH --partition=amd-tw-verification
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=96
#SBATCH --mem=512G
#SBATCH --exclusive
#SBATCH --time=04:00:00
#SBATCH --signal=B:USR1@300
#SBATCH --open-mode=append
#SBATCH --output=/shared_silo/scratch/jonathan.burdge/oellm-posttrain/logs/%x-%j.out
#SBATCH --error=/shared_silo/scratch/jonathan.burdge/oellm-posttrain/logs/%x-%j.err

# 1-Node (8 x MI325X) FSDP2 Pilot Launcher + Automatic BF16 Finalization & Optimizer Prune.
# Strictly targets --account=amd-tw-verification --partition=amd-tw-verification.
#
# Usage:
#   sbatch --job-name=exp1a-r03-raw-500m train_pilot_1node.sbatch /path/to/config.yaml [extra overrides...]

set -euo pipefail
source /shared_silo/scratch/jonathan.burdge/oellm-posttrain/env/tw.env

CONFIG_PATH="${1:?Usage: sbatch train_pilot_1node.sbatch <config.yaml> [overrides...]}"
shift
EXTRA_ARGS="$*"

GPUS_PER_NODE=8
WORLD_SIZE=$((SLURM_NNODES * GPUS_PER_NODE))
MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
MASTER_ADDR=$(getent hosts "$MASTER_ADDR" | awk '{print $1}')
MASTER_PORT=$((29500 + SLURM_JOB_ID % 2000))
export MASTER_ADDR MASTER_PORT GPUS_PER_NODE WORLD_SIZE

# Read run_name, output_base, and base model_name_or_path from config YAML inside the container
read -r RUN_DIR BASE_MODEL_PATH <<< "$(apptainer exec -B /shared_silo/scratch "${CONTAINER_IMAGE}" \
  env PYTHONNOUSERSITE=1 PYTHONPATH="${OVERLAY_SITE_PACKAGES}:${POST_TRAINING_REPO}/src" \
  /opt/venv/bin/python3 -c '
import sys, yaml
cfg = yaml.safe_load(open(sys.argv[1]))
run_dir = cfg["paths"]["output_base"].rstrip("/") + "/" + cfg["run_name"]
model_path = (cfg.get("model") or {}).get("model_name_or_path") or (cfg.get("model") or {}).get("name") or ""
print(run_dir, model_path)
' "${CONFIG_PATH}")"

# Pre-train safety gate: verify base checkpoint metadata (BOS/EOS/PAD, zero stale Qwen3 151645, BF16)
VALIDATOR="${OELLM_POSTTRAIN_ROOT}/scripts/validate_checkpoint_metadata.py"
if [[ -n "${BASE_MODEL_PATH}" && -d "${BASE_MODEL_PATH}" && -f "${VALIDATOR}" ]]; then
  echo "=== Pre-train checkpoint metadata check: ${BASE_MODEL_PATH} ==="
  python3 "${VALIDATOR}" --stage base "${BASE_MODEL_PATH}"
fi

mkdir -p "${HF_HOME}" "${HF_DATASETS_CACHE}" "$(dirname "${RUN_DIR}")"

BIND_ARGS=(-B /shared_silo/scratch)
if [[ -f "${TW_RDMA_HOST_LIB}" ]]; then
  BIND_ARGS+=(-B "${TW_RDMA_HOST_LIB}:${TW_RDMA_CONT_LIB}")
fi

echo "=========================================="
echo "1-Node Pilot SFT started at: $(date -u +%FT%TZ)"
echo "Job ID:    ${SLURM_JOB_ID}"
echo "Node:      $(hostname) (${MASTER_ADDR}:${MASTER_PORT})"
echo "GPUs:      ${WORLD_SIZE} (1 x 8 MI325X)"
echo "Config:    ${CONFIG_PATH}"
echo "Run Dir:   ${RUN_DIR}"
echo "Container: ${CONTAINER_IMAGE}"
echo "=========================================="

handle_signal() {
  echo "[$(date -u +%FT%TZ)] Received SIGUSR1 — timeout approaching. Requeuing ${SLURM_JOB_ID}..."
  scontrol requeue "${SLURM_JOB_ID}"
}
trap handle_signal USR1

srun --export=ALL --wait=60 --kill-on-bad-exit=1 \
  apptainer exec --rocm "${BIND_ARGS[@]}" "${CONTAINER_IMAGE}" \
  bash -lc "
    set -euo pipefail
    umask 002
    export PYTHONNOUSERSITE=1
    export PYTHONPATH=\"${OVERLAY_SITE_PACKAGES}:${POST_TRAINING_REPO}/src\"
    export HF_HOME=\"${HF_HOME}\"
    export HF_HUB_CACHE=\"${HF_HUB_CACHE}\"
    export HUGGINGFACE_HUB_CACHE=\"${HUGGINGFACE_HUB_CACHE}\"
    export HF_DATASETS_CACHE=\"${HF_DATASETS_CACHE}\"
    export WANDB_MODE=disabled
    export NODE_RANK=\"\${SLURM_NODEID:-0}\"
    export NNODES=\"\${SLURM_NNODES:-1}\"
    export NPROC_PER_NODE=${GPUS_PER_NODE}
    export WORLD_SIZE=${WORLD_SIZE}

    cd \"${POST_TRAINING_REPO}\"
    /opt/venv/bin/python3 -m accelerate.commands.launch \
      --num_machines \"\$NNODES\" \
      --num_processes \"\$WORLD_SIZE\" \
      --machine_rank \"\$NODE_RANK\" \
      --main_process_ip \"${MASTER_ADDR}\" \
      --main_process_port \"${MASTER_PORT}\" \
      --mixed_precision bf16 \
      --dynamo_backend no \
      --use_fsdp \
      --fsdp_version 2 \
      --fsdp_reshard_after_forward true \
      --fsdp_auto_wrap_policy TRANSFORMER_BASED_WRAP \
      --fsdp_state_dict_type SHARDED_STATE_DICT \
      --fsdp_offload_params false \
      --fsdp_cpu_ram_efficient_loading false \
      --fsdp_sync_module_states true \
      --fsdp_activation_checkpointing false \
      --same_network \
      --rdzv_backend static \
      --max_restarts 0 \
      --role \"\$(hostname -s):\" \
      scripts/train.py \
      --config \"${CONFIG_PATH}\" ${EXTRA_ARGS}
  " &

wait $!

echo "=== Training complete at $(date -u +%FT%TZ) — finalizing BF16 inference checkpoint & pruning optimizer shards ==="
apptainer exec -B /shared_silo/scratch "${CONTAINER_IMAGE}" bash -lc "
  set -euo pipefail
  export PYTHONNOUSERSITE=1
  export PYTHONPATH=\"${OVERLAY_SITE_PACKAGES}:${POST_TRAINING_REPO}/src\"
  /opt/venv/bin/python3 \"${OELLM_POSTTRAIN_ROOT}/scripts/finalize_inference_ckpt.py\" \
    --run-dir \"${RUN_DIR}\" \
    --eos-token-id 4 \
    --bos-token-id 1 \
    --pad-token-id 262144 \
    --prune-optimizer-checkpoints
"

echo "=== 1-Node Pilot SFT + BF16 Finalization COMPLETE at $(date -u +%FT%TZ) ==="
