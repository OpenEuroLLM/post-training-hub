#!/usr/bin/env bash
#SBATCH --job-name=oellm-canary
#SBATCH --account=amd-tw-verification
#SBATCH --partition=amd-tw-verification
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=96
#SBATCH --mem=1024G
#SBATCH --time=02:00:00
#SBATCH --signal=B:TERM@90
#SBATCH --output=/shared_silo/scratch/jonathan.burdge/oellm-posttrain/logs/canary-%x-%j.out
#SBATCH --error=/shared_silo/scratch/jonathan.burdge/oellm-posttrain/logs/canary-%x-%j.err

# =============================================================================
# OpenEuroLLM 1-Node (8 x MI325X) Parallel 7-Benchmark Canary Eval Runner
# =============================================================================
# Strictly targets --account=amd-tw-verification --partition=amd-tw-verification
# (NEVER uses hissu!).
#
# Runs all 7 Canary benchmarks concurrently across the 8 GPUs of a single node
# (~15-20 min total wall-clock) and prints a unified comparison table against
# Base 256k, Marianna SFT v2, Prelude DPO-AD, and Gemma-4-12B:
#
#   GPU 0      : #1 OELLM-Hallucination (10 EU langs, default + thinking + Gemma-4-31B judge)
#   GPU 1 + 2  : #3 FLORES+ 35L bpb (~35s on GPU 1) -> #2 SimpleQA Verified EU-8
#                (GPU 1 candidate /no_think + GPU 2 Qwen3.6-35B-A3B verifier)
#   GPU 3      : #4 WMT24++ EU 15L (/no_think, 30 pairs)
#   GPU 4      : #5 EUROPA (/no_think + /think, 36 langs deterministic)
#   GPU 5      : #6a IFBench (ifbench_test) via lighteval (~14-18 min)
#   GPU 6      : #7a HumanEval+ (~4m) -> #6b Multi-IF EN (~10m) via lighteval (~14 min)
#   GPU 7      : #7b AIME25 (epochs=8, ~7m) -> #6c Multi-IF FR (~10m) via lighteval (~17 min)
#
# Usage (either positional args or env vars):
#   sbatch run_canary_eval.sbatch /path/to/checkpoint exp1b-r03-clean-500m
#   MODEL_PATH=/path/to/ckpt RUN_TAG=exp2a-silo-500m sbatch --export=ALL run_canary_eval.sbatch
#
# Optional env overrides:
#   REASONING_MODE=hybrid|nothink   (default: hybrid; use nothink for pure /no_think pilots)
#   OUT_ROOT=/shared_silo/scratch/jonathan.burdge/oellm-posttrain-eval/runs/canary
#   IMG_STD=/shared_silo/scratch/containers/vllm-dev_nightly_main_20260514_20260515.sif
#   IMG_G4=/shared_silo/scratch/containers/vllm-openai-rocm-nightly-3f5a1e1733200760169ff31ebe60a271072b199e.sif
# =============================================================================

set -euo pipefail

MODEL_PATH="${1:-${MODEL_PATH:-}}"
RUN_TAG="${2:-${RUN_TAG:-}}"
if [[ -z "${MODEL_PATH}" || -z "${RUN_TAG}" ]]; then
  echo "Usage: sbatch $0 <MODEL_PATH> <RUN_TAG>  (or pass MODEL_PATH=... RUN_TAG=... via --export=ALL)" >&2
  exit 2
fi
if [[ ! -d "${MODEL_PATH}" ]]; then
  echo "ERROR: MODEL_PATH directory not found: ${MODEL_PATH}" >&2
  exit 1
fi

REASONING_MODE="${REASONING_MODE:-hybrid}"
VALIDATOR="${VALIDATOR:-/shared_silo/scratch/jonathan.burdge/oellm-posttrain/scripts/validate_checkpoint_metadata.py}"
if [[ -f "${VALIDATOR}" ]]; then
  echo "=== Pre-eval checkpoint metadata safety check (${MODEL_PATH}) ==="
  python3 "${VALIDATOR}" --stage chat --reasoning-mode "${REASONING_MODE}" "${MODEL_PATH}"
fi
WS="${EVAL_WS:-/shared_silo/scratch/jonathan.burdge/oellm-posttrain-eval}"
SUITE="${WS}/suite"
SUITE_PY="${SUITE}/.venv/bin/python"
CLIENT_PY="${CLIENT_PY:-/shared_silo/scratch/jonathan.burdge/faroese/client-env/bin/python}"
EVALS_DIR="${EVALS_DIR:-/shared_silo/scratch/shared/tw-dashboard/evals}"
LIGHTEVAL_RUNTIME="$(readlink -f "${LIGHTEVAL_RUNTIME:-/shared_silo/scratch/shared/tw-dashboard/lighteval-runtime}")"
LIGHTEVAL_VENV="${LIGHTEVAL_VENV:-/shared_silo/scratch/shared/tw-dashboard/lighteval_multilingual_venv}"
RENDER_SCRIPT="${RENDER_SCRIPT:-/shared_silo/scratch/jonathan.burdge/oellm-posttrain/scripts/render_canary_table.py}"

IMG_STD="${IMG_STD:-/shared_silo/scratch/containers/vllm-dev_nightly_main_20260514_20260515.sif}"
IMG_G4="${IMG_G4:-/shared_silo/scratch/containers/vllm-openai-rocm-nightly-3f5a1e1733200760169ff31ebe60a271072b199e.sif}"
JUDGE_GEMMA4="${JUDGE_GEMMA4:-/shared_silo/scratch/models/gemma-4-31B-it}"
JUDGE_QWEN36="${JUDGE_QWEN36:-/shared_silo/scratch/models/Qwen3.6-35B-A3B}"

OUT_ROOT="${OUT_ROOT:-${WS}/runs/canary}"
OUT="${OUT_ROOT}/${RUN_TAG}"
CORPUS_JSON="${CORPUS_JSON:-${WS}/runs/suite/bpb_eu/_corpus_35langs.json}"
mkdir -p "${OUT}/logs" "${OUT}/hallucination" "${OUT}/bpb_eu" "${OUT}/simpleqa_verified_eu" \
  "${OUT}/wmt24pp_eu" "${OUT}/europa" \
  "${OUT}/lighteval_ifbench_test" "${OUT}/lighteval_multiif-en" "${OUT}/lighteval_multiif-fr" \
  "${OUT}/lighteval_humaneval_plus" "${OUT}/lighteval_aime25"

export HF_HOME="${WS}/hf_cache"
# Allow lighteval lanes to download & cache public eval datasets (evalplus, aime_2025, IFBench, Multi-IF)
# once into ${WS}/hf_cache; local-corpus lanes (bpb, wmt, simpleqa, hallucination) stay offline.
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-0}"
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-0}"
SKIP_EXISTING="${SKIP_EXISTING:-0}"

# Resolve 8 allocated GPU IDs cleanly (never mix ROCR_VISIBLE_DEVICES + HIP_VISIBLE_DEVICES!)
RAW_VIS="${HIP_VISIBLE_DEVICES:-${ROCR_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}}"
IFS=',' read -r -a GPUS <<< "${RAW_VIS}"
if (( ${#GPUS[@]} < 8 )); then
  echo "WARNING: Expected 8 GPUs, found ${#GPUS[@]} (${RAW_VIS}); wrapping indices." >&2
  for idx in $(seq 0 7); do
    GPUS[$idx]="${GPUS[$((idx % ${#GPUS[@]}))]}"
  done
fi

# Dynamically allocate 16 guaranteed-free localhost TCP ports so no lane ever hits EADDRINUSE
read -r -a FREE_PORTS <<< "$(python3 -c '
import socket
socks, ports = [], []
for _ in range(16):
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    ports.append(str(s.getsockname()[1]))
    socks.append(s)
for s in socks:
    s.close()
print(" ".join(ports))
')"
PORT_SQA_CAND="${FREE_PORTS[0]}"
PORT_SQA_JUDGE="${FREE_PORTS[1]}"
PORT_WMT="${FREE_PORTS[2]}"
PORT_EUROPA="${FREE_PORTS[3]}"
PORT_IF1="${FREE_PORTS[4]}"
PORT_IF1_INT="${FREE_PORTS[5]}"
PORT_IF2="${FREE_PORTS[6]}"
PORT_IF2_INT="${FREE_PORTS[7]}"
PORT_IF3="${FREE_PORTS[8]}"
PORT_IF3_INT="${FREE_PORTS[9]}"
PORT_HE="${FREE_PORTS[10]}"
PORT_HE_INT="${FREE_PORTS[11]}"
PORT_AIME="${FREE_PORTS[12]}"
PORT_AIME_INT="${FREE_PORTS[13]}"

THINK_VLLM_EXTRA=""
THINK_LE_EXTRA=""
if [[ "${REASONING_MODE}" == "hybrid" ]]; then
  THINK_VLLM_EXTRA="--reasoning-parser qwen3"
  THINK_LE_EXTRA='--remove-reasoning-tags --reasoning-tags "[(\"<think>\", \"</think>\")]"'
fi

echo "=================================================================="
echo "OpenEuroLLM 7-Benchmark 1-Node Canary Eval"
echo "  Job ID:         ${SLURM_JOB_ID:-local}"
echo "  Partition:      ${SLURM_JOB_PARTITION:-local} (Account: amd-tw-verification)"
echo "  Node:           $(hostname)"
echo "  Model:          ${MODEL_PATH}"
echo "  Run Tag:        ${RUN_TAG}"
echo "  Reasoning Mode: ${REASONING_MODE}"
echo "  GPUs:           ${GPUS[*]}"
echo "  Output Dir:     ${OUT}"
echo "  Start (UTC):    $(date -u +%FT%TZ)"
echo "=================================================================="

# Ensure canonical 35-language FLORES+/Bouquet corpus exists once before parallel lanes
if [[ ! -s "${CORPUS_JSON}" ]]; then
  echo "[prep] Materializing canonical 35L FLORES+ corpus -> ${CORPUS_JSON}"
  mkdir -p "$(dirname "${CORPUS_JSON}")"
  "${SUITE_PY}" "${SUITE}/runners/run_bpb_eval.py" --export-corpus "${CORPUS_JSON}"
fi

# Helper: start a single-GPU vLLM OpenAI server cleanly without ROCR double-masking
start_vllm() {
  local gpu="$1" port="$2" served_name="$3" mpath="$4" img="$5" maxlen="$6" extra="$7" logfile="$8"
  local tag="canary-${SLURM_JOB_ID:-0}-g${gpu}-p${port}"
  # shellcheck disable=SC2086
  env -u ROCR_VISIBLE_DEVICES -u CUDA_VISIBLE_DEVICES \
    apptainer exec --cleanenv --rocm \
      -B /shared_silo/scratch:/shared_silo/scratch:rw \
      -B /usr/share/libdrm:/usr/share/libdrm:ro \
      --env HIP_VISIBLE_DEVICES="${gpu}" \
      --env HF_HOME="${WS}/hf_cache" \
      --env HF_HUB_OFFLINE=1 \
      --env VLLM_NO_USAGE_STATS=1 \
      --env VLLM_ROCM_USE_AITER=0 \
      --env TOKENIZERS_PARALLELISM=false \
      --env TRITON_CACHE_DIR="/tmp/${tag}-triton" \
      --env TORCHINDUCTOR_CACHE_DIR="/tmp/${tag}-inductor" \
      "${img}" python3 -m vllm.entrypoints.openai.api_server \
        --model "${mpath}" \
        --served-model-name "${served_name}" \
        --host 127.0.0.1 \
        --port "${port}" \
        --dtype bfloat16 \
        --tensor-parallel-size 1 \
        --gpu-memory-utilization 0.85 \
        --max-model-len "${maxlen}" \
        --max-num-seqs 64 \
        ${extra} \
        > "${logfile}" 2>&1 &
  echo "$!"
}

wait_vllm() {
  local pid="$1" port="$2" name="$3" logfile="$4"
  for i in $(seq 1 240); do
    if ! kill -0 "${pid}" 2>/dev/null; then
      echo "ERROR: vLLM [${name}] exited early! Tail of ${logfile}:" >&2
      tail -n 30 "${logfile}" >&2 || true
      return 1
    fi
    if curl -sf "http://127.0.0.1:${port}/v1/models" >/dev/null 2>&1; then
      echo "[${name}] vLLM ready on :${port} after $((i * 2))s."
      return 0
    fi
    sleep 2
  done
  echo "ERROR: vLLM [${name}] timed out on :${port}" >&2
  return 1
}

# Helper: run a lighteval inspect-ai task on a dedicated GPU inside IMG_STD
run_lighteval_lane() {
  local gpu="$1" port="$2" vllm_internal="$3" task="$4" epochs="$5" maxtok="$6" maxlen="$7" outdir="$8" extra_pypath="${9:-}"
  if [[ "${SKIP_EXISTING}" == "1" ]] && compgen -G "${outdir}/*.eval" >/dev/null 2>&1; then
    echo "[skip] ${task} already has .eval in ${outdir}"
    return 0
  fi
  local lane_tag="le-${SLURM_JOB_ID:-0}-${task//[:|,]/_}-g${gpu}"
  local api_key="canary-${SLURM_JOB_ID:-0}-${gpu}"
  local vllm_log="${outdir}/vllm.log"
  local vllm_extra_args=""
  if [[ "${REASONING_MODE}" == "hybrid" ]]; then
    vllm_extra_args="--reasoning-parser qwen3"
  fi

  env -u ROCR_VISIBLE_DEVICES -u CUDA_VISIBLE_DEVICES \
    apptainer exec --cleanenv --rocm \
      -B /shared_silo/scratch:/shared_silo/scratch:rw \
      -B /usr/share/libdrm:/usr/share/libdrm:ro \
      --env HIP_VISIBLE_DEVICES="${gpu}" \
      --env HF_HOME="${WS}/hf_cache" \
      --env HF_HUB_OFFLINE=0 \
      --env HF_DATASETS_OFFLINE=0 \
      --env VLLM_ROCM_USE_AITER=0 \
      --env VLLM_TARGET_DEVICE=rocm \
      --env TOKENIZERS_PARALLELISM=false \
      --env PYTHONDONTWRITEBYTECODE=1 \
      --env XDG_CACHE_HOME="/tmp/${lane_tag}-xdg" \
      --env TRITON_CACHE_DIR="/tmp/${lane_tag}-triton" \
      --env TORCHINDUCTOR_CACHE_DIR="/tmp/${lane_tag}-inductor" \
      --env VLLM_CACHE_ROOT="/tmp/${lane_tag}-vllm" \
      --env INSPECT_LOG_BUFFER=10 \
      --env INSPECT_HTTP_REQUEST_TIMEOUT=3600 \
      --env LIGHTEVAL_RUNTIME="${LIGHTEVAL_RUNTIME}" \
      --env LIGHTEVAL_VENV="${LIGHTEVAL_VENV}" \
      --env EVALS_DIR="${EVALS_DIR}" \
      --env MODEL="${MODEL_PATH}" \
      --env TASK="${task}" \
      --env VLLM_API_KEY="${api_key}" \
      --env VLLM_BASE_URL="http://127.0.0.1:${port}/v1" \
      --env PYTHONPATH="${extra_pypath:+${extra_pypath}:}${EVALS_DIR}:${LIGHTEVAL_RUNTIME}:${LIGHTEVAL_VENV}/lib/python3.12/site-packages" \
      "${IMG_STD}" bash -lc "
        set -euo pipefail
        mkdir -p /tmp/${lane_tag}-xdg /tmp/${lane_tag}-triton /tmp/${lane_tag}-inductor /tmp/${lane_tag}-vllm
        env -u PYTHONPATH PYTHONNOUSERSITE=1 VLLM_PORT=${vllm_internal} VLLM_API_KEY=${api_key} \
          vllm serve \"${MODEL_PATH}\" \
            --host 127.0.0.1 --port ${port} --served-model-name \"${MODEL_PATH}\" \
            --api-key \"${api_key}\" --dtype bfloat16 --gpu-memory-utilization 0.85 \
            --max-model-len ${maxlen} ${vllm_extra_args} > \"${vllm_log}\" 2>&1 &
        VPID=\$!
        trap \"kill \${VPID} 2>/dev/null || true; wait \${VPID} 2>/dev/null || true\" EXIT
        for _ in \$(seq 1 240); do
          kill -0 \$VPID 2>/dev/null || { tail -n 30 \"${vllm_log}\" >&2; exit 1; }
          curl -sf -H \"Authorization: Bearer ${api_key}\" \"http://127.0.0.1:${port}/v1/models\" >/dev/null 2>&1 && break
          sleep 2
        done
        ML_FLAG=\"\"
        [[ -d \"${LIGHTEVAL_RUNTIME}/lighteval/tasks/multilingual\" ]] && ML_FLAG=\"--load-tasks-multilingual\"
        python3 -u \"${EVALS_DIR}/lighteval_with_hooks_preemptible.py\" \
          eval \"vllm/${MODEL_PATH}\" \"${task}\" \
          \${ML_FLAG} \
          --log-dir \"${outdir}\" \
          --max-connections 32 \
          --timeout 1800 \
          --retry-on-error 2 \
          --temperature 0.6 \
          --top-p 0.95 \
          --epochs ${epochs} \
          --max-tokens ${maxtok}
      "
}

LANE_PIDS=()
LANE_NAMES=()
launch_lane() {
  local name="$1"
  shift
  (
    set -euo pipefail
    "$@"
  ) > "${OUT}/logs/lane_${name}.log" 2>&1 &
  LANE_PIDS+=("$!")
  LANE_NAMES+=("${name}")
  echo "[dispatch] Launched lane '${name}' (pid=$!)"
}

# -----------------------------------------------------------------------------
# Lane 0 (GPU 0): #1 OELLM-Hallucination (10 EU langs, default + thinking + judge)
# -----------------------------------------------------------------------------
lane_hallucination() {
  local gpu="${GPUS[0]}"
  local repo="${WS}/repos/oellm-hallucination"
  local hdir="${OUT}/hallucination"
  if [[ "${SKIP_EXISTING}" == "1" && -s "${hdir}/report.json" ]]; then
    echo "[skip] OELLM-Hallucination already exists at ${hdir}/report.json"
    return 0
  fi
  local modes="default thinking"
  [[ "${REASONING_MODE}" == "nothink" ]] && modes="default"

  run_hpy() {
    env -u ROCR_VISIBLE_DEVICES -u CUDA_VISIBLE_DEVICES \
      apptainer exec --cleanenv --rocm \
        -B /shared_silo/scratch:/shared_silo/scratch:rw \
        -B /usr/share/libdrm:/usr/share/libdrm:ro \
        --env HIP_VISIBLE_DEVICES="${gpu}" \
        --env HF_HOME="${WS}/hf_cache" \
        --env HF_HUB_OFFLINE=1 \
        --env VLLM_NO_USAGE_STATS=1 \
        --env VLLM_ROCM_USE_AITER=0 \
        --env TOKENIZERS_PARALLELISM=false \
        --env TRITON_CACHE_DIR="/tmp/canary-halu-triton-${SLURM_JOB_ID:-0}" \
        --env TORCHINDUCTOR_CACHE_DIR="/tmp/canary-halu-inductor-${SLURM_JOB_ID:-0}" \
        "${IMG_G4}" python3 "$@"
  }

  # shellcheck disable=SC2086
  run_hpy "${repo}/benchmark/generate.py" \
    --questions "${repo}/data/questions.jsonl" \
    --model "${MODEL_PATH}" \
    --modes ${modes} \
    --tp 1 \
    --out "${hdir}/answers.jsonl"

  run_hpy "${repo}/benchmark/judge.py" \
    --answers "${hdir}/answers.jsonl" \
    --judge "${JUDGE_GEMMA4}" \
    --tp 1 \
    --out "${hdir}/judged.jsonl"

  run_hpy "${repo}/benchmark/score.py" \
    "${hdir}/judged.jsonl" \
    --names "${RUN_TAG}" \
    --by-language \
    --json "${hdir}/report.json"
}

# -----------------------------------------------------------------------------
# Lane 1+2 (GPU 1 + GPU 2): #3 FLORES+ 35L bpb (~35s) -> #2 SimpleQA EU-8
# -----------------------------------------------------------------------------
lane_bpb_and_simpleqa() {
  local gpu_cand="${GPUS[1]}"
  local gpu_judge="${GPUS[2]}"

  # Step A: FLORES+ 35L bpb on GPU 1 (~35s)
  if [[ "${SKIP_EXISTING}" == "1" && -s "${OUT}/bpb_eu/result.json" ]]; then
    echo "[skip] FLORES+ 35L bpb already exists at ${OUT}/bpb_eu/result.json"
  else
    env -u ROCR_VISIBLE_DEVICES -u CUDA_VISIBLE_DEVICES \
      apptainer exec --cleanenv --rocm \
        -B /shared_silo/scratch:/shared_silo/scratch:rw \
        -B /usr/share/libdrm:/usr/share/libdrm:ro \
        --env HIP_VISIBLE_DEVICES="${gpu_cand}" \
        --env HF_HOME="${WS}/hf_cache" \
        --env HF_HUB_OFFLINE=1 \
        --env HF_DATASETS_OFFLINE=1 \
        --env VLLM_ROCM_USE_AITER=0 \
        --env TOKENIZERS_PARALLELISM=false \
        --env TRITON_CACHE_DIR="/tmp/canary-bpb-triton-${SLURM_JOB_ID:-0}" \
        --env TORCHINDUCTOR_CACHE_DIR="/tmp/canary-bpb-inductor-${SLURM_JOB_ID:-0}" \
        "${IMG_STD}" python3 "${SUITE}/runners/run_bpb_eval.py" \
          --corpus-json "${CORPUS_JSON}" \
          --model-tag "${RUN_TAG}" \
          --model-path "${MODEL_PATH}" \
          --out-dir "${OUT}/bpb_eu" \
          --langs all \
          --window-size 2048 \
          --backend auto
  fi

  # Step B: SimpleQA Verified EU-8 (GPU 1 candidate /no_think + GPU 2 Qwen3.6-35B-A3B judge)
  if [[ "${SKIP_EXISTING}" == "1" && -s "${OUT}/simpleqa_verified_eu/result.json" ]]; then
    echo "[skip] SimpleQA Verified EU-8 already exists at ${OUT}/simpleqa_verified_eu/result.json"
    return 0
  fi
  local pid_c pid_j
  pid_c=$(start_vllm "${gpu_cand}" "${PORT_SQA_CAND}" "${RUN_TAG}" "${MODEL_PATH}" "${IMG_STD}" 16384 "" "${OUT}/simpleqa_verified_eu/cand_vllm.log")
  pid_j=$(start_vllm "${gpu_judge}" "${PORT_SQA_JUDGE}" "qwen3.6-35b-a3b" "${JUDGE_QWEN36}" "${IMG_STD}" 32768 "--reasoning-parser qwen3" "${OUT}/simpleqa_verified_eu/judge_vllm.log")
  trap "kill ${pid_c} ${pid_j} 2>/dev/null || true; wait ${pid_c} ${pid_j} 2>/dev/null || true" EXIT

  wait_vllm "${pid_c}" "${PORT_SQA_CAND}" "sqa-cand" "${OUT}/simpleqa_verified_eu/cand_vllm.log"
  wait_vllm "${pid_j}" "${PORT_SQA_JUDGE}" "sqa-judge" "${OUT}/simpleqa_verified_eu/judge_vllm.log"

  PYTHONPATH="${SUITE}/runners" "${SUITE_PY}" "${SUITE}/runners/run_simpleqa.py" \
    --api-base "http://127.0.0.1:${PORT_SQA_CAND}/v1" \
    --model "${RUN_TAG}" \
    --mode nothink \
    --judge-api-base "http://127.0.0.1:${PORT_SQA_JUDGE}/v1" \
    --judge-model "qwen3.6-35b-a3b" \
    --extra-body '{"chat_template_kwargs": {"enable_thinking": false}}' \
    --langs en,ces,dan,deu,fra,ita,nld,pol,spa \
    --max-per-lang 200 \
    --max-tokens 1024 \
    --out-dir "${OUT}/simpleqa_verified_eu"
}

# -----------------------------------------------------------------------------
# Lane 3 (GPU 3): #4 WMT24++ EU 15L (/no_think)
# -----------------------------------------------------------------------------
lane_wmt24pp() {
  if [[ "${SKIP_EXISTING}" == "1" && -s "${OUT}/wmt24pp_eu/result.json" ]]; then
    echo "[skip] WMT24++ EU 15L already exists at ${OUT}/wmt24pp_eu/result.json"
    return 0
  fi
  local gpu="${GPUS[3]}"
  local pid_w
  pid_w=$(start_vllm "${gpu}" "${PORT_WMT}" "${RUN_TAG}" "${MODEL_PATH}" "${IMG_STD}" 16384 "" "${OUT}/wmt24pp_eu/vllm.log")
  trap "kill ${pid_w} 2>/dev/null || true; wait ${pid_w} 2>/dev/null || true" EXIT
  wait_vllm "${pid_w}" "${PORT_WMT}" "wmt24pp" "${OUT}/wmt24pp_eu/vllm.log"

  PYTHONPATH="${SUITE}/runners" "${SUITE_PY}" "${SUITE}/runners/run_mt_eval.py" \
    --api-base "http://127.0.0.1:${PORT_WMT}/v1" \
    --model "${RUN_TAG}" \
    --mode nothink \
    --extra-body '{"chat_template_kwargs": {"enable_thinking": false}}' \
    --max-per-pair 200 \
    --max-tokens 1024 \
    --out-dir "${OUT}/wmt24pp_eu"
}

# -----------------------------------------------------------------------------
# Lane 4 (GPU 4): #5 EUROPA (/no_think + /think, 36 langs deterministic)
# -----------------------------------------------------------------------------
lane_europa() {
  if [[ "${SKIP_EXISTING}" == "1" && -s "${OUT}/europa/default.json" ]] && \
     { [[ "${REASONING_MODE}" != "hybrid" ]] || [[ -s "${OUT}/europa/think.json" ]]; }; then
    echo "[skip] EUROPA already exists in ${OUT}/europa"
    return 0
  fi
  local gpu="${GPUS[4]}"
  local repo="${WS}/repos/europa-reasoning"
  local pid_e
  pid_e=$(start_vllm "${gpu}" "${PORT_EUROPA}" "${RUN_TAG}" "${MODEL_PATH}" "${IMG_STD}" 16384 "${THINK_VLLM_EXTRA} --seed 17" "${OUT}/europa/vllm.log")
  trap "kill ${pid_e} 2>/dev/null || true; wait ${pid_e} 2>/dev/null || true" EXIT
  wait_vllm "${pid_e}" "${PORT_EUROPA}" "europa" "${OUT}/europa/vllm.log"

  export OPENAI_API_KEY=local
  cd "${repo}"
  if [[ "${SKIP_EXISTING}" != "1" || ! -s "${OUT}/europa/default.json" ]]; then
    PYTHONPATH=src "${CLIENT_PY}" -c "from europa_reasoning.cli import main; main()" \
      run --backend openai-compatible --base-url "http://127.0.0.1:${PORT_EUROPA}/v1" --model "${RUN_TAG}" \
      --no-think --temperature 0.0 --workers 32 --timeout 180 \
      --domain quantitative_reasoning --domain logical_reasoning --domain reasoning_robustness \
      --output "${OUT}/europa/default.json"
  fi

  if [[ "${REASONING_MODE}" == "hybrid" ]] && [[ "${SKIP_EXISTING}" != "1" || ! -s "${OUT}/europa/think.json" ]]; then
    PYTHONPATH=src "${CLIENT_PY}" -c "from europa_reasoning.cli import main; main()" \
      run --backend openai-compatible --base-url "http://127.0.0.1:${PORT_EUROPA}/v1" --model "${RUN_TAG}" \
      --think --reasoning-tokens 8192 --temperature 0.6 --workers 32 --timeout 300 \
      --domain quantitative_reasoning --domain logical_reasoning --domain reasoning_robustness \
      --output "${OUT}/europa/think.json"
  fi
}

# -----------------------------------------------------------------------------
# Lane 5 (GPU 5): #6a IFBench (balanced across GPUs 5/6/7 for ~18 min total wall-clock)
# -----------------------------------------------------------------------------
lane_if_multiif() {
  local gpu="${GPUS[5]}"
  run_lighteval_lane "${gpu}" "${PORT_IF1}" "${PORT_IF1_INT}" "ifbench_test" 1 16384 32768 "${OUT}/lighteval_ifbench_test" "${WS}/scripts/pypatch"
}

# -----------------------------------------------------------------------------
# Lane 6 (GPU 6): #7a HumanEval+ (~4m) -> #6b Multi-IF EN (~10m)
# -----------------------------------------------------------------------------
lane_humaneval() {
  local gpu="${GPUS[6]}"
  run_lighteval_lane "${gpu}" "${PORT_HE}" "${PORT_HE_INT}" "humaneval_plus" 1 16384 32768 "${OUT}/lighteval_humaneval_plus"
  run_lighteval_lane "${gpu}" "${PORT_IF2}" "${PORT_IF2_INT}" "multiif-en" 1 8192 24576 "${OUT}/lighteval_multiif-en"
}

# -----------------------------------------------------------------------------
# Lane 7 (GPU 7): #7b AIME25 (epochs=8, ~7m) -> #6c Multi-IF FR (~10m)
# -----------------------------------------------------------------------------
lane_aime25() {
  local gpu="${GPUS[7]}"
  run_lighteval_lane "${gpu}" "${PORT_AIME}" "${PORT_AIME_INT}" "aime25" 8 32768 40960 "${OUT}/lighteval_aime25"
  run_lighteval_lane "${gpu}" "${PORT_IF3}" "${PORT_IF3_INT}" "multiif-fr" 1 8192 24576 "${OUT}/lighteval_multiif-fr"
}

# Dispatch all 7 lanes concurrently across GPUs 0-7
launch_lane "0_hallucination"    lane_hallucination
launch_lane "12_bpb_simpleqa"    lane_bpb_and_simpleqa
launch_lane "3_wmt24pp"          lane_wmt24pp
launch_lane "4_europa"           lane_europa
launch_lane "5_if_multiif"       lane_if_multiif
launch_lane "6_humaneval_plus"   lane_humaneval
launch_lane "7_aime25"           lane_aime25

# Wait for all lanes and record exit status (do not abort summary if one lane fails)
FAILED=0
for idx in "${!LANE_PIDS[@]}"; do
  pid="${LANE_PIDS[$idx]}"
  name="${LANE_NAMES[$idx]}"
  if wait "${pid}"; then
    echo "[done] Lane '${name}' SUCCEEDED at $(date -u +%FT%TZ)"
  else
    rc=$?
    echo "[FAIL] Lane '${name}' FAILED (rc=${rc}) — see ${OUT}/logs/lane_${name}.log" >&2
    FAILED=$((FAILED + 1))
  fi
done

echo ""
echo "=== Rendering Unified Canary Comparison Table ==="
"${SUITE_PY}" "${RENDER_SCRIPT}" \
  --run-dir "${OUT}" \
  --run-tag "${RUN_TAG}" \
  --model-path "${MODEL_PATH}"

echo "=== Canary Eval Complete at $(date -u +%FT%TZ) (failed_lanes=${FAILED}) ==="
exit "${FAILED}"
