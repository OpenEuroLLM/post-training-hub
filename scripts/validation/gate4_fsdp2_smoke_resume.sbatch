#!/usr/bin/env bash
#SBATCH --job-name=oellm-val-gate4-train
#SBATCH --account=amd-tw-verification
#SBATCH --partition=amd-tw-verification
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=96
#SBATCH --mem=512G
#SBATCH --exclusive
#SBATCH --time=01:30:00
#SBATCH --output=/shared_silo/scratch/jonathan.burdge/oellm-posttrain/validation/logs/%x-%j.out
#SBATCH --error=/shared_silo/scratch/jonathan.burdge/oellm-posttrain/validation/logs/%x-%j.err

# Gate 4 (Phases A & B): 1-node x 8 MI325X FSDP2 smoke + sharded resume + HF export.
#   Phase A: Clean run steps 1 -> 15 (save sharded ckpt at step 10, export HF ckpt at step 15).
#   Phase B: Remove checkpoint-15 (if any), auto-resume from checkpoint-10 for steps 10 -> 15,
#            and verify exact LR/loss/grad_norm continuity.

set -euo pipefail
source /shared_silo/scratch/jonathan.burdge/oellm-posttrain/env/tw.env

VAL_DIR="${OELLM_POSTTRAIN_ROOT}/validation"
CONFIG_PATH="${1:-${OELLM_POSTTRAIN_ROOT}/configs/sft-r03-smoke-1node-tw.yaml}"
RUN_DIR="${OELLM_POSTTRAIN_ROOT}/outputs_sft/smoke/sft-r03-smoke-1node-tw"
LOG_A="${VAL_DIR}/logs/gate4_phaseA_${SLURM_JOB_ID}.log"
LOG_B="${VAL_DIR}/logs/gate4_phaseB_${SLURM_JOB_ID}.log"

mkdir -p "${VAL_DIR}/logs" "${VAL_DIR}/results" "${HF_HOME}" "${HF_DATASETS_CACHE}"

# Clean smoke run directory for fresh Phase A
rm -rf "${RUN_DIR}"

GPUS_PER_NODE=8
WORLD_SIZE=$((SLURM_NNODES * GPUS_PER_NODE))
MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
MASTER_ADDR=$(getent hosts "$MASTER_ADDR" | awk '{print $1}')
MASTER_PORT=$((29500 + SLURM_JOB_ID % 2000))
export MASTER_ADDR MASTER_PORT GPUS_PER_NODE WORLD_SIZE

BIND_ARGS=(-B /shared_silo/scratch)
if [[ -f "${TW_RDMA_HOST_LIB}" ]]; then
  BIND_ARGS+=(-B "${TW_RDMA_HOST_LIB}:${TW_RDMA_CONT_LIB}")
fi

run_train() {
  local phase_name="$1"
  local port="$2"
  local out_log="$3"
  echo "=========================================="
  echo "Gate 4 ${phase_name} starting at $(date) on $(hostname) (port=${port})"
  echo "=========================================="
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
        --main_process_port \"${port}\" \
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
        --config \"${CONFIG_PATH}\"
    " 2>&1 | tee "${out_log}"
}

# Phase A: Steps 1 -> 15 (saves checkpoints/checkpoint-10 and inference_checkpoints/step-15)
run_train "Phase A (steps 1->15)" "${MASTER_PORT}" "${LOG_A}"

# Preserve Phase A exported HF checkpoint and ensure auto-resume starts strictly from checkpoint-10
if [[ ! -d "${RUN_DIR}/checkpoints/checkpoint-10" ]]; then
  echo "ERROR: Missing sharded checkpoint ${RUN_DIR}/checkpoints/checkpoint-10!"
  exit 1
fi
if [[ ! -d "${RUN_DIR}/inference_checkpoints/step-15" ]]; then
  echo "ERROR: Missing exported HF checkpoint ${RUN_DIR}/inference_checkpoints/step-15!"
  exit 1
fi
rm -rf "${RUN_DIR}/inference_checkpoints/step-15-phaseA"
mv "${RUN_DIR}/inference_checkpoints/step-15" "${RUN_DIR}/inference_checkpoints/step-15-phaseA"
rm -rf "${RUN_DIR}/checkpoints/checkpoint-15"

# Record GPU memory / checkpoint sizes
echo "=== Checkpoint Disk Footprint ==="
du -sh "${RUN_DIR}/checkpoints/checkpoint-10" "${RUN_DIR}/inference_checkpoints/step-15-phaseA"

# Phase B: Auto-resume from checkpoint-10 for steps 10 -> 15
run_train "Phase B (resume 10->15)" "$((MASTER_PORT + 1))" "${LOG_B}"

# Parse & verify resume parity + throughput projections
apptainer exec -B /shared_silo/scratch "${CONTAINER_IMAGE}" \
  /opt/venv/bin/python3 "${VAL_DIR}/gate4_parse_smoke.py" \
    --phase-a-log "${LOG_A}" \
    --phase-b-log "${LOG_B}" \
    --resume-step 10 \
    --total-steps 15 \
    --output-json "${VAL_DIR}/results/gate4_train_report.json"

echo "=== Gate 4 (Phases A+B) COMPLETE at $(date) ==="
