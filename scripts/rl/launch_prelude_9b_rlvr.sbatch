#!/usr/bin/env bash
#SBATCH --job-name=prelude-9b-rl
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --gpus-per-node=8
#SBATCH --exclusive=user
#SBATCH --mem=0
#SBATCH --time=06:00:00
#SBATCH --output=logs/rl-%x-%j.out
#SBATCH --error=logs/rl-%x-%j.err

# =============================================================================
# Portable OpenEuroLLM Prelude 9B RLVR Launcher (LumiOpen/prime-rl@poro3)
#
# Supply cluster-specific --account / --partition on the sbatch CLI, e.g.:
#   sbatch --account=<acct> --partition=<part> -N 4 --export=ALL launch_prelude_9b_rlvr.sbatch
#
# Required env vars:
#   PRIME_RL_DIR     : checkout of LumiOpen/prime-rl (branch poro3, commit 499fb3dd)
#   POLICY_MODEL     : path to Prelude 9B BF16 final_clean checkpoint
#   JUDGE_MODEL      : path to local judge (e.g. Qwen3.6-35B-A3B or Qwen3.8-27B)
#   RL_DATA_DIR      : output dir of build_prelude_rl_prompts.py
#   RL_DATASETS_DIR  : dir holding klear_math_30k_{en,fi}, Dolci-Think-RL-7B, ifeval-fi, mtifeval-{en,fi}
#   CONTAINER        : ROCm/CUDA Apptainer/Singularity SIF (e.g. primus_v26.2_moefix.sif)
#
# Optional env vars:
#   RL_MODE          : mixed (default) | nothink_fast
#   BATCH_SIZE       : default 256  | GROUP_SIZE: default 8 | MAX_STEPS: default 30
#   WANDB_SHIM_DIR   : optional path to FastTrackML wandb_shim (prepended to PYTHONPATH)
#   FASTTRACKML_URL  : optional FastTrackML server URL when using WANDB_SHIM_DIR
#   NET_IFACE        : NCCL/GLOO interface (default eno0; e.g. hsn0 on LUMI)
#   HUB_ROOT         : path to post-training-hub (auto-detected from script location)
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HUB_ROOT="${HUB_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"

PRIME_RL_DIR="${PRIME_RL_DIR:?PRIME_RL_DIR required}"
POLICY_MODEL="${POLICY_MODEL:?POLICY_MODEL required}"
JUDGE_MODEL="${JUDGE_MODEL:?JUDGE_MODEL required}"
RL_DATA_DIR="${RL_DATA_DIR:?RL_DATA_DIR required}"
RL_DATASETS_DIR="${RL_DATASETS_DIR:?RL_DATASETS_DIR required}"
CONTAINER="${CONTAINER:?CONTAINER required}"

RL_MODE="${RL_MODE:-mixed}"
NET_IFACE="${NET_IFACE:-eno0}"
SING_BIN="${SING_BIN:-$(command -v apptainer || command -v singularity)}"
GPU_FLAG="${GPU_FLAG:---rocm}"

EN_MATH_DATASET="$RL_DATASETS_DIR/klear_math_30k_en"
FI_MATH_DATASET="$RL_DATASETS_DIR/klear_math_30k_fi"
EN_IFEVAL_DATASET="$RL_DATASETS_DIR/Dolci-Think-RL-7B"
FI_IFEVAL_DATASET="$RL_DATASETS_DIR/ifeval-fi/fi_dataset.jsonl"
EN_MTIFEVAL_DATASET="$RL_DATASETS_DIR/mtifeval-en"
FI_MTIFEVAL_DATASET="$RL_DATASETS_DIR/mtifeval-fi"
EU31_JUDGE_DATASET="${EU31_JUDGE_DATASET:-$RL_DATA_DIR/prelude_rl_eu34_balanced.jsonl}"
EU34_THINK_DATASET="${EU34_THINK_DATASET:-$EU31_JUDGE_DATASET}"
SAFETY_CAL_DATASET="${SAFETY_CAL_DATASET:-$RL_DATA_DIR/prelude_rl_safety_cal.jsonl}"
LID_MODEL="${LID_MODEL:-/shared_silo/scratch/models/glotlid/model_v3.bin}"

BATCH_SIZE="${BATCH_SIZE:-256}"
GROUP_SIZE="${GROUP_SIZE:-8}"
OVERSAMPLING_FACTOR="${OVERSAMPLING_FACTOR:-2.0}"
TEMPERATURE="${TEMPERATURE:-1.0}"

if [[ "$RL_MODE" == "nothink_fast" ]]; then
    SEQ_LEN="${SEQ_LEN:-8192}"
    MAX_COMPLETION_TOKENS="${MAX_COMPLETION_TOKENS:-2048}"
    JUDGE_SEQ_LEN="${JUDGE_SEQ_LEN:-8192}"
    TMPL="$HUB_ROOT/configs/rl/prelude-9b-rlvr-nothink-smoke.toml.tmpl"
elif [[ "$RL_MODE" == "mixed_v2" ]]; then
    SEQ_LEN="${SEQ_LEN:-32768}"
    MAX_COMPLETION_TOKENS="${MAX_COMPLETION_TOKENS:-32768}"
    JUDGE_SEQ_LEN="${JUDGE_SEQ_LEN:-36864}"
    TMPL="$HUB_ROOT/configs/rl/prelude-9b-rlvr-mixed-v2.toml.tmpl"
else
    SEQ_LEN="${SEQ_LEN:-32768}"
    MAX_COMPLETION_TOKENS="${MAX_COMPLETION_TOKENS:-32768}"
    JUDGE_SEQ_LEN="${JUDGE_SEQ_LEN:-32768}"
    TMPL="$HUB_ROOT/configs/rl/prelude-9b-rlvr-mixed.toml.tmpl"
fi

LR="${LR:-1e-6}"
MIN_LR="${MIN_LR:-1e-7}"
MAX_NORM="${MAX_NORM:-1.0}"
SCHEDULER_TYPE="${SCHEDULER_TYPE:-constant}"
WARMUP_STEPS="${WARMUP_STEPS:-5}"
SEED="${SEED:-42}"
EXCLUDE_TASKS_PATH="${EXCLUDE_TASKS_PATH:-}"
if [[ -n "$EXCLUDE_TASKS_PATH" ]]; then
    EXCLUDE_TASKS_LINE="exclude_tasks_path = \"$EXCLUDE_TASKS_PATH\""
else
    EXCLUDE_TASKS_LINE=""
fi
SAMPLE_MIXER_HEADROOM="${SAMPLE_MIXER_HEADROOM:-1.5}"
SAMPLE_MIXER_SLACK="${SAMPLE_MIXER_SLACK:-0.25}"
KL_TAU="${KL_TAU:-0}"
DPPO_MASK_LOW="${DPPO_MASK_LOW:-0.2}"
DPPO_MASK_HIGH="${DPPO_MASK_HIGH:-0.2}"
ADV_TAU="${ADV_TAU:-1.0}"
MAX_OFF_POLICY_STEPS="${MAX_OFF_POLICY_STEPS:-10}"
LANGUAGE_REWARD_SCOPE="${LANGUAGE_REWARD_SCOPE:-answer}"
LANGUAGE_REWARD_WEIGHT="${LANGUAGE_REWARD_WEIGHT:-0.25}"
EU_LANG_REWARD_WEIGHT="${EU_LANG_REWARD_WEIGHT:-0.30}"
COT_LENGTH_PENALTY_WEIGHT="${COT_LENGTH_PENALTY_WEIGHT:-0.05}"
MAX_STEPS="${MAX_STEPS:-30}"
TRAINER_IMPL="${TRAINER_IMPL:-hf}"
CKPT_INTERVAL="${CKPT_INTERVAL:-10}"
CKPT_KEEP_LAST="${CKPT_KEEP_LAST:-3}"
CKPT_KEEP_INTERVAL="${CKPT_KEEP_INTERVAL:-10}"
CKPT_WEIGHTS_ONLY="${CKPT_WEIGHTS_ONLY:-true}"
RESUME_STEP="${RESUME_STEP:--1}"
OUTPUT_DIR_OVERRIDE="${OUTPUT_DIR_OVERRIDE:-}"
WANDB_PROJECT="${WANDB_PROJECT:-prelude-9b-rl}"
WANDB_SHIM_DIR="${WANDB_SHIM_DIR:-}"
FASTTRACKML_URL="${FASTTRACKML_URL:-}"
FASTTRACKML_EXPERIMENT="${FASTTRACKML_EXPERIMENT:-$WANDB_PROJECT}"
if [[ -n "$WANDB_SHIM_DIR" ]]; then
    WANDB_OFFLINE="${WANDB_OFFLINE:-false}"
else
    WANDB_OFFLINE="${WANDB_OFFLINE:-true}"
fi

INF_PORT_BASE=8000
JUDGE_PORT=8100
BROADCAST_PORT=29501

export PATH="$HOME/.local/bin:/usr/local/bin:$PATH"
UV="$(command -v uv)"

NODES=($(scontrol show hostnames "$SLURM_JOB_NODELIST"))
NUM_NODES="${#NODES[@]}"
[ "$NUM_NODES" -ge 3 ] || { echo "ERROR: need >=3 nodes, got $NUM_NODES"; exit 1; }
TRAIN_NODE="${NODES[0]}"
JUDGE_NODE="${NODES[1]}"
INF_NODES=("${NODES[@]:2}")
NUM_INF_INSTANCES=$(( ${#INF_NODES[@]} * 8 ))

node_ip() {
    srun --nodes=1 --ntasks=1 -w "$1" /usr/sbin/ip -4 addr show "$NET_IFACE" | grep -oP 'inet \K[0-9.]+'
}
TRAIN_NODE_IP=$(node_ip "$TRAIN_NODE")
JUDGE_NODE_IP=$(node_ip "$JUDGE_NODE")
INF_NODE_IPS=()
for NODE in "${INF_NODES[@]}"; do INF_NODE_IPS+=("$(node_ip "$NODE")"); done

JUDGE_URL="http://${JUDGE_NODE_IP}:${JUDGE_PORT}"
INF_URLS=()
for n in "${!INF_NODES[@]}"; do
    for i in $(seq 0 7); do
        INF_URLS+=("http://${INF_NODE_IPS[$n]}:$((INF_PORT_BASE + i))/v1")
    done
done
BASE_URL_TOML="["
for URL in "${INF_URLS[@]}"; do BASE_URL_TOML="${BASE_URL_TOML}\"${URL}\", "; done
BASE_URL_TOML="${BASE_URL_TOML%, }]"

RUN_NAME="${RUN_NAME:-prelude9b-${RL_MODE}-${NUM_NODES}n-bs${BATCH_SIZE}-g${GROUP_SIZE}-mt${MAX_COMPLETION_TOKENS}}"
if [[ -n "$OUTPUT_DIR_OVERRIDE" ]]; then
    OUTPUT_DIR="$OUTPUT_DIR_OVERRIDE"
else
    OUTPUT_DIR="$PRIME_RL_DIR/outputs/${RUN_NAME}-j${SLURM_JOB_ID}"
fi
FULL_RUN_NAME="$(basename "$OUTPUT_DIR")"
mkdir -p "$OUTPUT_DIR/run_default"

JOB_MODEL_DIR="$PRIME_RL_DIR/models/job_${SLURM_JOB_ID}_model"
mkdir -p "$JOB_MODEL_DIR"
for f in "$POLICY_MODEL"/*; do
    [ -f "$f" ] && ln -sf "$f" "$JOB_MODEL_DIR/$(basename "$f")"
done
rm -rf "$JOB_MODEL_DIR/prime"
MODEL="$JOB_MODEL_DIR"

# Render orchestrator TOML from portable template
export BATCH_SIZE GROUP_SIZE MAX_STEPS MAX_OFF_POLICY_STEPS SEQ_LEN OVERSAMPLING_FACTOR \
  SEED EXCLUDE_TASKS_LINE SAMPLE_MIXER_HEADROOM SAMPLE_MIXER_SLACK \
  COT_LENGTH_PENALTY_WEIGHT MODEL BASE_URL_TOML WANDB_PROJECT FULL_RUN_NAME WANDB_OFFLINE \
  TEMPERATURE MAX_COMPLETION_TOKENS CKPT_INTERVAL CKPT_KEEP_LAST RESUME_STEP EN_MATH_DATASET FI_MATH_DATASET \
  EN_IFEVAL_DATASET FI_IFEVAL_DATASET EN_MTIFEVAL_DATASET FI_MTIFEVAL_DATASET LANGUAGE_REWARD_WEIGHT \
  LANGUAGE_REWARD_SCOPE JUDGE_MODEL JUDGE_URL EU31_JUDGE_DATASET EU34_THINK_DATASET EU_LANG_REWARD_WEIGHT \
  SAFETY_CAL_DATASET TRAIN_NODE_IP BROADCAST_PORT NUM_INF_INSTANCES
envsubst < "$TMPL" > "$OUTPUT_DIR/orch_config.toml"

for n in "${!INF_NODES[@]}"; do
    for i in $(seq 0 7); do
        cat > "$OUTPUT_DIR/infer_node_${n}_${i}.toml" << TOMLEOF
enable_fp32_lm_head = false
[model]
name = "$MODEL"
max_model_len = $SEQ_LEN
[parallel]
tp = 1
[server]
port = $((INF_PORT_BASE + i))
[weight_broadcast]
type = "nccl"
TOMLEOF
    done
done

cat > "$OUTPUT_DIR/judge_infer.toml" << TOMLEOF
[model]
name = "$JUDGE_MODEL"
max_model_len = $JUDGE_SEQ_LEN
[parallel]
tp = 1
[server]
port = $JUDGE_PORT
TOMLEOF

cat > "$OUTPUT_DIR/train_config.toml" << TOMLEOF
max_steps = $MAX_STEPS
matmul_precision = "highest"
[model]
name = "$MODEL"
seq_len = $SEQ_LEN
optim_cpu_offload = false
compile = "None"
impl = "$TRAINER_IMPL"
attn = "flash_attention_2"
ep = 1
[model.ac]
freq = 1
[wandb]
project = "$WANDB_PROJECT"
name = "${FULL_RUN_NAME}-trainer"
offline = $WANDB_OFFLINE
[ckpt]
interval = $CKPT_INTERVAL
keep_last = $CKPT_KEEP_LAST
keep_interval = $CKPT_KEEP_INTERVAL
weights_only = $CKPT_WEIGHTS_ONLY
resume_step = $RESUME_STEP
[loss]
type = "default"
kl_tau = $KL_TAU
dppo_mask_low = $DPPO_MASK_LOW
dppo_mask_high = $DPPO_MASK_HIGH
adv_tau = $ADV_TAU
[optim]
lr = $LR
max_norm = $MAX_NORM
[scheduler]
type = "$SCHEDULER_TYPE"
TOMLEOF
if [[ "$SCHEDULER_TYPE" == "cosine" ]]; then
cat >> "$OUTPUT_DIR/train_config.toml" << TOMLEOF
warmup_steps = $WARMUP_STEPS
min_lr = $MIN_LR
TOMLEOF
fi
cat >> "$OUTPUT_DIR/train_config.toml" << TOMLEOF
[weight_broadcast]
type = "nccl"
host = "0.0.0.0"
port = $BROADCAST_PORT
inference_world_size = $NUM_INF_INSTANCES
TOMLEOF

ENV_SETUP="$OUTPUT_DIR/env_setup.sh"
cat > "$ENV_SETUP" << ENVEOF
cd $PRIME_RL_DIR
export PATH="$(dirname "$UV"):\$PATH"
export TRITON_CACHE_DIR=/tmp/triton_\$(hostname)_${SLURM_JOB_ID}
export TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_\$(hostname)_${SLURM_JOB_ID}
export XDG_CACHE_HOME=/tmp/xdg_\$(hostname)_${SLURM_JOB_ID}
export HOME=/tmp/home_\$(hostname)_${SLURM_JOB_ID}
export UV_CACHE_DIR=/tmp/uvcache_\$(hostname)_${SLURM_JOB_ID}
mkdir -p \$TRITON_CACHE_DIR \$TORCHINDUCTOR_CACHE_DIR \$XDG_CACHE_HOME \$HOME \$UV_CACHE_DIR
export UV_PYTHON=$PRIME_RL_DIR/.venv/bin/python3
export PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.5
export RCCL_NET_GDR_LEVEL=2
export NCCL_SOCKET_IFNAME=$NET_IFACE
export GLOO_SOCKET_IFNAME=$NET_IFACE
export PYTHONUNBUFFERED=1
export NLTK_DATA="${NLTK_DATA:-$PRIME_RL_DIR/.venv/nltk_data}"
export FASTTEXT_LID_PATH=$LID_MODEL
ENVEOF
if [[ -n "$WANDB_SHIM_DIR" ]]; then
cat >> "$ENV_SETUP" << ENVEOF
export PYTHONPATH="${WANDB_SHIM_DIR}:\${PYTHONPATH:-}"
export FASTTRACKML_URL="${FASTTRACKML_URL}"
export FASTTRACKML_EXPERIMENT="${FASTTRACKML_EXPERIMENT}"
ENVEOF
fi

SING="$SING_BIN exec $GPU_FLAG --cleanenv --containall"
SING="$SING -B ${SCRATCH_BIND:-/shared_silo/scratch:/shared_silo/scratch:rw}"
SING="$SING -B $HOME:$HOME:ro -B /tmp:/tmp:rw"
[ -f /usr/local/lib/libbnxt_re-rdmav34.so ] && SING="$SING -B /usr/local/lib/libbnxt_re-rdmav34.so:/usr/lib/x86_64-linux-gnu/libibverbs/libbnxt_re-rdmav34.so"
[ -d /usr/share/libdrm ] && SING="$SING -B /usr/share/libdrm:/usr/share/libdrm:ro"
[ -d /opt/amdgpu/share/libdrm ] && SING="$SING -B /opt/amdgpu/share/libdrm:/opt/amdgpu/share/libdrm:ro"
SING="$SING $CONTAINER"

# Fail-fast preflight check inside container under the exact job env_setup.sh
# (catches missing NLTK punkt/punkt_tab under HOME=/tmp, missing LID/datasets,
# pre-shaping group-drop conflicts, monitor-bypass filter bugs, and low disk).
if [[ "${SKIP_PREFLIGHT:-0}" != "1" && -f "$HUB_ROOT/scripts/rl/preflight_rlvr.py" ]]; then
    echo "=== Running RLVR preflight check inside container ==="
    $SING bash -c "
        source $ENV_SETUP
        \$UV_PYTHON $HUB_ROOT/scripts/rl/preflight_rlvr.py \
            --orch-config $OUTPUT_DIR/orch_config.toml \
            --train-config $OUTPUT_DIR/train_config.toml \
            --policy-model $POLICY_MODEL \
            --judge-model $JUDGE_MODEL \
            --output-dir $OUTPUT_DIR \
            ${PREFLIGHT_EXTRA_ARGS:-}
    " || { echo "ERROR: RLVR preflight check failed; aborting launch before inference boot."; exit 1; }
fi

PIDS=()
TRACE_ARCHIVER="$HUB_ROOT/scripts/rl/archive_rl_traces.sh"
archive_traces_final() {
    if [ "${ARCHIVE_TRACES:-1}" != "0" ] && [ -x "$TRACE_ARCHIVER" ]; then
        bash "$TRACE_ARCHIVER" "$OUTPUT_DIR" --final --jobs 4 || true
    fi
}
cleanup() {
    kill "${PIDS[@]}" 2>/dev/null || true
    archive_traces_final
}
trap cleanup EXIT TERM INT

# Periodic background trace archiver (compresses completed steps' effective/traces.jsonl
# into $OUTPUT_DIR/traces_archive/ so per-token traces survive scancel/preemption/cleanup)
if [ "${ARCHIVE_TRACES:-1}" != "0" ] && [ -x "$TRACE_ARCHIVER" ]; then
    (
        while true; do
            sleep "${TRACE_ARCHIVE_INTERVAL:-600}"
            bash "$TRACE_ARCHIVER" "$OUTPUT_DIR" --jobs 2 >> "$OUTPUT_DIR/trace_archiver.log" 2>&1 || true
        done
    ) &
    PIDS+=($!)
fi

for n in "${!INF_NODES[@]}"; do
    srun --nodes=1 --ntasks=1 --nodelist="${INF_NODES[$n]}" --job-name=inference-$n --exclusive \
        $SING bash -c "
            source $ENV_SETUP
            for i in \$(seq 0 7); do
                HIP_VISIBLE_DEVICES=\$i uv run --no-sync inference @ $OUTPUT_DIR/infer_node_${n}_\${i}.toml --parallel.dp 1 --gpu-memory-utilization 0.85 > $OUTPUT_DIR/inference_node_${n}_\${i}.log 2>&1 &
            done
            wait
        " &
    PIDS+=($!)
done

srun --nodes=1 --ntasks=1 --nodelist="$JUDGE_NODE" --job-name=judge --exclusive \
    $SING bash -c "
        source $ENV_SETUP
        export HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
        uv run --no-sync inference @ $OUTPUT_DIR/judge_infer.toml --parallel.dp 8 --gpu-memory-utilization 0.85
    " > "$OUTPUT_DIR/judge_inference.log" 2>&1 &
PIDS+=($!)

for URL in "${INF_URLS[@]}" "$JUDGE_URL/v1"; do
    HEALTH="${URL%/v1}/health"
    for _ in $(seq 1 600); do curl -sf "$HEALTH" &>/dev/null && break; sleep 2; done
    curl -sf "$HEALTH" &>/dev/null || { echo "ERROR: $HEALTH failed"; exit 1; }
done

$SING bash -c "
    source $ENV_SETUP
    export HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
    mkdir -p wandb
    uv run --no-sync orchestrator @ $OUTPUT_DIR/orch_config.toml --output-dir $OUTPUT_DIR/run_default > $OUTPUT_DIR/orchestrator.log 2>&1 &
    ORCH_PID=\$!
    for i in \$(seq 1 120); do [ -f $OUTPUT_DIR/run_default/control/orch.toml ] && break; sleep 1; done
    [ -f $OUTPUT_DIR/run_default/control/orch.toml ] || { kill \$ORCH_PID 2>/dev/null; exit 1; }
    sleep 5
    uv run --no-sync torchrun --standalone --nproc-per-node 8 --log-dir $OUTPUT_DIR/logs/trainer/torchrun -m prime_rl.trainer.rl.train @ $OUTPUT_DIR/train_config.toml --output-dir $OUTPUT_DIR > $OUTPUT_DIR/trainer.log 2>&1
"

# Ensure saved HF weight checkpoints are immediately vLLM/Canary-ready
# (prime-rl saves config.json with dtype=float32, use_cache=false and rewrites pad_token)
python3 - "$OUTPUT_DIR/weights" "$POLICY_MODEL" << 'PYEOF' || true
import json, pathlib, sys
wroot = pathlib.Path(sys.argv[1])
ref = pathlib.Path(sys.argv[2])
ref_cfg = json.loads((ref / "config.json").read_text()) if (ref / "config.json").exists() else {}
if wroot.is_dir():
    for sdir in sorted(wroot.glob("step_*")):
        cfg_p = sdir / "config.json"
        if not cfg_p.exists():
            continue
        d = json.loads(cfg_p.read_text())
        d["use_cache"] = True
        d["dtype"] = ref_cfg.get("dtype", "bfloat16")
        d["torch_dtype"] = ref_cfg.get("torch_dtype", "bfloat16")
        if "bos_token_id" in ref_cfg:
            d["bos_token_id"] = ref_cfg["bos_token_id"]
        if "eos_token_id" in ref_cfg:
            d["eos_token_id"] = ref_cfg["eos_token_id"]
        cfg_p.write_text(json.dumps(d, indent=2) + "\n")
        for fname in ["tokenizer_config.json", "generation_config.json", "special_tokens_map.json"]:
            if (ref / fname).exists():
                (sdir / fname).write_bytes((ref / fname).read_bytes())
PYEOF
chmod -R a+rX "$OUTPUT_DIR/weights" 2>/dev/null || true

archive_traces_final
python3 "$HUB_ROOT/scripts/rl/profile_rl_step_timing.py" "$OUTPUT_DIR" || true
rm -rf "$JOB_MODEL_DIR"
