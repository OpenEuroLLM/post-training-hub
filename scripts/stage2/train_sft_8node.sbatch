#!/usr/bin/env bash
# CACHE-INVARIANCE: Always run tokenize_sft_py310.sbatch (--tokenize-only) FIRST with the EXACT same
# config YAML, data.num_proc, sft.dataset_num_proc, container/overlay, and HF_DATASETS_CACHE before
# train_sft_8node.sbatch. Changing data.num_proc or Python/datasets version causes a full cache miss.
#SBATCH --job-name=oellm-sft-8node
#SBATCH --account=amd-tw-verification
#SBATCH --partition=amd-tw-verification
#SBATCH --nodes=8
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=96
#SBATCH --mem=0
#SBATCH --exclusive
#SBATCH --time=36:00:00
#SBATCH --signal=B:USR1@300
#SBATCH --open-mode=append
#SBATCH --output=/shared_silo/scratch/jonathan.burdge/oellm-posttrain/logs/%x-%j.out
#SBATCH --error=/shared_silo/scratch/jonathan.burdge/oellm-posttrain/logs/%x-%j.err

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_FILE="${ENV_FILE:-${SCRIPT_DIR}/tw_v261.env}"
if [[ ! -f "${ENV_FILE}" && -f "/shared_silo/scratch/jonathan.burdge/oellm-posttrain/env/tw_v261.env" ]]; then
  ENV_FILE="/shared_silo/scratch/jonathan.burdge/oellm-posttrain/env/tw_v261.env"
fi
source "${ENV_FILE}"

RAW_CONFIG_PATH="${1:?Usage: sbatch train_sft_8node.sbatch <config_yaml> [overrides...]}"
CONFIG_PATH="$(realpath "${RAW_CONFIG_PATH}")"
shift
EXTRA_ARGS="$*"

GPUS_PER_NODE=8
WORLD_SIZE=$((SLURM_NNODES * GPUS_PER_NODE))
if (( 64 % WORLD_SIZE != 0 )); then
  echo "ERROR: WORLD_SIZE=${WORLD_SIZE} does not evenly divide effective_batch_size=64." >&2
  exit 1
fi

# Node-0 real IP on eno0 fabric interface (never 127.0.1.1)
MASTER_ADDR=$(ip -4 -o addr show eno0 | awk '{print $4}' | cut -d/ -f1)
MASTER_PORT=$((29500 + SLURM_JOB_ID % 2000))

export MASTER_ADDR MASTER_PORT GPUS_PER_NODE WORLD_SIZE
mkdir -p "${HF_HOME}" "${HF_DATASETS_CACHE}" "${OELLM_POSTTRAIN_ROOT}/outputs_sft/full_scale"

BIND_ARGS=(
  -B /shared_silo/scratch
  -B "${ROCM71_HIP_FIX}:/opt/venv/lib/python3.10/site-packages/torch/lib/libamdhip64.so"
  -B "${ROCM71_HIP_FIX}:/opt/venv/lib/python3.10/site-packages/torch/lib/libamdhip64.so.7"
)
if [[ -f "${TW_RDMA_HOST_LIB}" ]]; then
  BIND_ARGS+=(-B "${TW_RDMA_HOST_LIB}:${TW_RDMA_CONT_LIB}")
fi

echo "=========================================="
echo "8-Node Full-Scale SFT started at: $(date -u +%FT%TZ)"
echo "Job ID:      ${SLURM_JOB_ID}"
echo "Partition:   ${SLURM_JOB_PARTITION}"
echo "Container:   ${CONTAINER_IMAGE} (+ ROCm 7.1 signal-pool fix)"
echo "Overlay:     ${OVERLAY_SITE_PACKAGES}"
echo "Nodes:       ${SLURM_NNODES} x ${GPUS_PER_NODE} MI325X (WORLD_SIZE=${WORLD_SIZE})"
echo "Nodelist:    ${SLURM_JOB_NODELIST}"
echo "Master:      ${MASTER_ADDR}:${MASTER_PORT}"
echo "Config:      ${CONFIG_PATH}"
echo "Overrides:   ${EXTRA_ARGS:-<none>}"
echo "=========================================="

handle_signal() {
  echo "[$(date -u +%FT%TZ)] Received SIGUSR1 — timeout approaching. Requeuing job ${SLURM_JOB_ID}..."
  scontrol requeue "${SLURM_JOB_ID}"
}
trap handle_signal USR1

srun --export=ALL --wait=60 --kill-on-bad-exit=1 \
  apptainer exec --rocm "${BIND_ARGS[@]}" "${CONTAINER_IMAGE}" \
  bash -lc "
    set -euo pipefail
    umask 002
    export PATH=\"/opt/venv/bin:/opt/rocm/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin\"
    export PYTHONNOUSERSITE=1
    export PYTHONPATH=\"${WANDB_SHIM_DIR}:${OVERLAY_SITE_PACKAGES}:${POST_TRAINING_REPO}/src\"
    export HF_HOME=\"${HF_HOME}\"
    export HF_HUB_CACHE=\"${HF_HUB_CACHE}\"
    export HUGGINGFACE_HUB_CACHE=\"${HUGGINGFACE_HUB_CACHE}\"
    export HF_DATASETS_CACHE=\"${HF_DATASETS_CACHE}\"
    export WANDB_MODE=offline
    export NODE_RANK=\"\${SLURM_NODEID}\"
    export NNODES=\"\${SLURM_NNODES}\"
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
      --config \"${CONFIG_PATH}\" \
      slurm.num_nodes=${SLURM_NNODES} ${EXTRA_ARGS}
  " &

wait $!
echo "=== 8-Node Full-Scale SFT finished cleanly at: $(date -u +%FT%TZ) ==="
