#!/usr/bin/env bash
#SBATCH --job-name=forget-traj
#SBATCH --account=amd-tw-verification
#SBATCH --partition=amd-tw-verification
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=160G
#SBATCH --time=02:00:00
#SBATCH --signal=B:TERM@90
#SBATCH --output=/shared_silo/scratch/jonathan.burdge/oellm-posttrain-eval/logs/forget-%x-%j.out
#SBATCH --error=/shared_silo/scratch/jonathan.burdge/oellm-posttrain-eval/logs/forget-%x-%j.err
set -euo pipefail

# ==============================================================================
# Forgetting Onset Trajectory Sweep (Intermediate SFT Checkpoints — 1-GPU Clean)
# ==============================================================================
# Strictly runs 1-GPU jobs on --account=amd-tw-verification --partition=amd-tw-verification
# so every job slips into fragmented idle GPUs without touching 8-GPU training nodes.
#
# Zero /shared_silo weight bloat:
#   - Downloads each HF revision into node-local /tmp/forget_traj_${SLURM_JOB_ID}/...
#   - Runs harness-matched bpb_eu, wmt24pp_eu, and (optionally) SimpleQA candidate gen
#   - Immediately deletes the /tmp weights after every checkpoint
#   - If TASKS includes "sqa", launches Qwen3.6-35B-A3B ONCE at the end on the same
#     1 GPU and runs unmodified suite/runners/run_simpleqa.py (which uses cached
#     cand_traces.jsonl) to grade all checkpoints in ~1-2 minutes total!
#
# Required env:
#   CKPT_SPECS : comma-separated list of "track|repo_id|revision"
#   TASKS      : comma-separated subset of "bpb,mt,sqa" (default: "bpb,mt")
# ==============================================================================

WS=/shared_silo/scratch/jonathan.burdge/oellm-posttrain-eval
SUITE="$WS/suite"
PY="$SUITE/.venv/bin/python"
IMG="/shared_silo/scratch/containers/vllm-dev_nightly_main_20260514_20260515.sif"
NOTHINK_TPL="$WS/models/prelude-dpo-ad-nothink/chat_template.jinja"
CORPUS_JSON="$WS/runs/suite/bpb_eu/_corpus_35langs.json"
JUDGE_PATH="/shared_silo/scratch/models/Qwen3.6-35B-A3B"
JUDGE_NAME="qwen3.6-35b-a3b"
OUT_ROOT="$WS/runs/forgetting_curve"

CKPT_SPECS="${CKPT_SPECS:?CKPT_SPECS required (track|repo|rev,...)}"
TASKS="${TASKS:-bpb,mt}"

TMP_BASE="/tmp/forget_traj_${SLURM_JOB_ID}"
mkdir -p "$TMP_BASE" "$OUT_ROOT"

export HF_HOME="$WS/hf_cache"
HF_AUTH_TOKEN=""
if [[ -s "$WS/.cache/huggingface/token" ]]; then
  HF_AUTH_TOKEN="$(cat "$WS/.cache/huggingface/token")"
elif [[ -s "$HOME/.cache/huggingface/token" ]]; then
  HF_AUTH_TOKEN="$(cat "$HOME/.cache/huggingface/token")"
fi

has_task() {
  [[ ",$TASKS," == *",$1,"* ]]
}

free_port() {
  "$PY" -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1]); s.close()'
}

SERVER_PID=""
stop_server() {
  if [[ -n "$SERVER_PID" ]]; then
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
    SERVER_PID=""
  fi
}

cleanup() {
  stop_server
  rm -rf "$TMP_BASE" "/tmp/forget-triton-${SLURM_JOB_ID}"* "/tmp/forget-inductor-${SLURM_JOB_ID}"* 2>/dev/null || true
}
trap cleanup EXIT TERM INT

wait_vllm() {
  local port="$1" name="$2" logfile="$3"
  for i in $(seq 1 240); do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      echo "ERROR: vLLM [$name] died! Tail:" >&2
      tail -n 40 "$logfile" >&2
      exit 1
    fi
    if curl -sf "http://127.0.0.1:${port}/v1/models" >/dev/null 2>&1; then
      echo "vLLM [$name] ready on :${port} after $((i * 2))s."
      return 0
    fi
    sleep 2
  done
  echo "ERROR: vLLM [$name] never ready on :${port}. Tail:" >&2
  tail -n 40 "$logfile" >&2
  exit 1
}

IFS=',' read -r -a SPEC_LIST <<< "$CKPT_SPECS"
SQA_TO_GRADE=()

# ==============================================================================
# Phase 1: Per-checkpoint download -> bpb_eu -> wmt24pp_eu -> sqa_cand -> rm -rf
# ==============================================================================
for spec in "${SPEC_LIST[@]}"; do
  IFS='|' read -r TRACK REPO REV <<< "$spec"
  CKPT_TAG="${TRACK}_${REV}"
  CKPT_OUT="$OUT_ROOT/$TRACK/$REV"
  mkdir -p "$CKPT_OUT"

  NEED_BPB=0;     has_task "bpb" && [[ ! -s "$CKPT_OUT/bpb_eu/result.json" ]] && NEED_BPB=1
  NEED_MT=0;      has_task "mt"  && [[ ! -s "$CKPT_OUT/wmt24pp_eu/result.json" ]] && NEED_MT=1
  NEED_SQA_RES=0; has_task "sqa" && [[ ! -s "$CKPT_OUT/simpleqa_verified_eu/result.json" ]] && NEED_SQA_RES=1
  NEED_SQA_GEN=0
  if (( NEED_SQA_RES == 1 )); then
    SQA_TO_GRADE+=("$spec")
    CACHED_N=0
    if [[ -s "$CKPT_OUT/simpleqa_verified_eu/cand_traces.jsonl" ]]; then
      CACHED_N=$(wc -l < "$CKPT_OUT/simpleqa_verified_eu/cand_traces.jsonl" || echo 0)
    fi
    if (( CACHED_N < 1200 )); then
      NEED_SQA_GEN=1
    fi
  fi

  if (( NEED_BPB == 0 && NEED_MT == 0 && NEED_SQA_GEN == 0 )); then
    echo "=== SKIP PHASE 1 [$CKPT_TAG]: bpb/mt/sqa_gen already complete ==="
    continue
  fi

  CKPT_TMP="$TMP_BASE/${TRACK}_${REV}"
  DL_DIR="$CKPT_TMP/model"
  DL_CACHE="$CKPT_TMP/hf_cache"
  mkdir -p "$DL_DIR" "$DL_CACHE"

  echo "=================================================================="
  echo "=== [1/4] Downloading $REPO @ $REV -> $DL_DIR ==="
  echo "=================================================================="
  HF_HOME="$DL_CACHE" HF_TOKEN="$HF_AUTH_TOKEN" HUGGING_FACE_HUB_TOKEN="$HF_AUTH_TOKEN" \
  HF_XET_HIGH_PERFORMANCE=1 HF_HUB_OFFLINE=0 \
  "$PY" - "$REPO" "$REV" "$DL_DIR" "$CKPT_OUT/meta.json" << 'PYEOF'
import json, sys, time
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download

repo, rev, dl_dir, meta_path = sys.argv[1:5]
t0 = time.time()
api = HfApi()
info = api.model_info(repo, revision=rev)
snapshot_download(repo_id=repo, revision=rev, local_dir=dl_dir, max_workers=8)
elapsed = round(time.time() - t0, 1)
meta = {
    "repo_id": repo,
    "revision": rev,
    "commit_sha": info.sha,
    "download_sec": elapsed,
}
Path(meta_path).write_text(json.dumps(meta, indent=2), encoding="utf-8")
print(f"Downloaded {repo}@{rev} (sha={info.sha[:12]}) in {elapsed}s", flush=True)
PYEOF

  # bpb_eu (35L FLORES+ & Bouquet, ~35s)
  if (( NEED_BPB == 1 )); then
    echo "=== [2/4] Running bpb_eu [$CKPT_TAG] ==="
    mkdir -p "$CKPT_OUT/bpb_eu"
    apptainer exec --cleanenv --rocm \
      -B /shared_silo/scratch:/shared_silo/scratch:rw \
      -B /usr/share/libdrm:/usr/share/libdrm:ro \
      -B /tmp:/tmp:rw \
      --env HF_HOME="$WS/hf_cache" \
      --env HF_HUB_OFFLINE=1 \
      --env HF_DATASETS_OFFLINE=1 \
      --env VLLM_ROCM_USE_AITER=0 \
      --env TOKENIZERS_PARALLELISM=false \
      --env TRITON_CACHE_DIR="/tmp/forget-triton-${SLURM_JOB_ID}-bpb" \
      --env TORCHINDUCTOR_CACHE_DIR="/tmp/forget-inductor-${SLURM_JOB_ID}-bpb" \
      "$IMG" python3 "$SUITE/runners/run_bpb_eval.py" \
        --corpus-json "$CORPUS_JSON" \
        --model-tag "$CKPT_TAG" \
        --model-path "$DL_DIR" \
        --out-dir "$CKPT_OUT/bpb_eu" \
        --langs all \
        --window-size 2048 \
        --backend auto
  fi

  # vLLM server for wmt24pp_eu and/or SimpleQA candidate generation
  if (( NEED_MT == 1 || NEED_SQA_GEN == 1 )); then
    CAND_PORT="$(free_port)"
    VLLM_LOG="$CKPT_OUT/vllm_cand_${SLURM_JOB_ID}.log"
    echo "=== [3/4] Launching vLLM [$CKPT_TAG/nothink] on :$CAND_PORT ==="
    apptainer exec --cleanenv --rocm \
      -B /shared_silo/scratch:/shared_silo/scratch:rw \
      -B /usr/share/libdrm:/usr/share/libdrm:ro \
      -B /tmp:/tmp:rw \
      --env HF_HOME="$WS/hf_cache" \
      --env HF_HUB_OFFLINE=1 \
      --env VLLM_ROCM_USE_AITER=0 \
      --env TOKENIZERS_PARALLELISM=false \
      --env TRITON_CACHE_DIR="/tmp/forget-triton-${SLURM_JOB_ID}-cand" \
      --env TORCHINDUCTOR_CACHE_DIR="/tmp/forget-inductor-${SLURM_JOB_ID}-cand" \
      "$IMG" python3 -m vllm.entrypoints.openai.api_server \
        --model "$DL_DIR" \
        --served-model-name "$CKPT_TAG" \
        --chat-template "$NOTHINK_TPL" \
        --host 127.0.0.1 \
        --port "$CAND_PORT" \
        --dtype bfloat16 \
        --tensor-parallel-size 1 \
        --gpu-memory-utilization 0.85 \
        --max-model-len 16384 \
        --max-num-seqs 64 \
        > "$VLLM_LOG" 2>&1 &
    SERVER_PID=$!
    wait_vllm "$CAND_PORT" "$CKPT_TAG" "$VLLM_LOG"

    if (( NEED_MT == 1 )); then
      echo "=== Running WMT24++ EU 15L [$CKPT_TAG] ==="
      mkdir -p "$CKPT_OUT/wmt24pp_eu"
      HF_HOME="$WS/hf_cache" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
      PYTHONPATH="$SUITE/runners" "$PY" "$SUITE/runners/run_mt_eval.py" \
        --api-base "http://127.0.0.1:${CAND_PORT}/v1" \
        --model "$CKPT_TAG" \
        --mode nothink \
        --out-dir "$CKPT_OUT/wmt24pp_eu" \
        --max-per-pair 200 \
        --max-tokens 1024
    fi

    if (( NEED_SQA_GEN == 1 )); then
      echo "=== Generating SimpleQA Verified EU-9 candidate traces [$CKPT_TAG] ==="
      mkdir -p "$CKPT_OUT/simpleqa_verified_eu"
      HF_HOME="$WS/hf_cache" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
      PYTHONPATH="$SUITE/runners" "$PY" - "http://127.0.0.1:${CAND_PORT}/v1" "$CKPT_TAG" "$CKPT_OUT/simpleqa_verified_eu" << 'PYEOF'
import asyncio, sys
from pathlib import Path
from datasets import load_dataset
from openai import AsyncOpenAI
from common import batch_chat_complete
from run_simpleqa import build_cand_prompt

api_base, model, out_dir = sys.argv[1], sys.argv[2], Path(sys.argv[3])
langs = ["en", "ces", "dan", "deu", "fra", "ita", "nld", "pol", "spa"]
max_per_lang = 200
all_items = []
for lang in langs:
    if lang == "en":
        ds = load_dataset("google/simpleqa-verified", "simpleqa_verified", split="eval")
        if len(ds) > max_per_lang:
            ds = ds.select(range(max_per_lang))
        for idx, row in enumerate(ds):
            all_items.append({
                "id": f"en:{row.get('original_index', idx)}",
                "lang": "en",
                "question": row["problem"],
                "gold": str(row["answer"]),
                "aliases": [],
            })
    else:
        ds = load_dataset("ellamind/simpleqa-verified-multilingual", lang, split="eval")
        if len(ds) > max_per_lang:
            ds = ds.select(range(max_per_lang))
        for idx, row in enumerate(ds):
            aliases = row.get("answer_aliases") or []
            if isinstance(aliases, str):
                aliases = [aliases] if aliases.strip() else []
            all_items.append({
                "id": f"{lang}:{row.get('id', idx)}",
                "lang": lang,
                "question": row["question"],
                "gold": str(row["answer"]),
                "aliases": [str(a) for a in aliases if a],
            })

async def main():
    client = AsyncOpenAI(base_url=api_base, api_key="dummy", timeout=600.0)
    await batch_chat_complete(
        client,
        model=model,
        items=all_items,
        build_messages=build_cand_prompt,
        max_tokens=1024,
        temperature=0.0,
        concurrency=32,
        extra_body=None,
        cache_path=out_dir / "cand_traces.jsonl",
    )
    print(f"Generated {len(all_items)} SimpleQA candidate traces for {model}", flush=True)

asyncio.run(main())
PYEOF
    fi

    stop_server
    sleep 3
  fi

  echo "=== [4/4] Cleaning /tmp weights for [$CKPT_TAG]: $CKPT_TMP ==="
  rm -rf "$CKPT_TMP"
done

# ==============================================================================
# Phase 2 (only if TASKS includes "sqa"): Single-GPU Qwen3.6-35B-A3B grading
# ==============================================================================
if (( ${#SQA_TO_GRADE[@]} > 0 )); then
  JUDGE_PORT="$(free_port)"
  JUDGE_LOG="$WS/logs/forget-judge-${SLURM_JOB_ID}.log"
  echo "=================================================================="
  echo "=== Phase 2: Launching Judge [$JUDGE_NAME] on :$JUDGE_PORT for ${#SQA_TO_GRADE[@]} ckpts ==="
  echo "=================================================================="
  apptainer exec --cleanenv --rocm \
    -B /shared_silo/scratch:/shared_silo/scratch:rw \
    -B /usr/share/libdrm:/usr/share/libdrm:ro \
    -B /tmp:/tmp:rw \
    --env HF_HOME="$WS/hf_cache" \
    --env HF_HUB_OFFLINE=1 \
    --env VLLM_ROCM_USE_AITER=0 \
    --env TOKENIZERS_PARALLELISM=false \
    --env TRITON_CACHE_DIR="/tmp/forget-triton-${SLURM_JOB_ID}-judge" \
    --env TORCHINDUCTOR_CACHE_DIR="/tmp/forget-inductor-${SLURM_JOB_ID}-judge" \
    "$IMG" python3 -m vllm.entrypoints.openai.api_server \
      --model "$JUDGE_PATH" \
      --served-model-name "$JUDGE_NAME" \
      --host 127.0.0.1 \
      --port "$JUDGE_PORT" \
      --dtype bfloat16 \
      --tensor-parallel-size 1 \
      --gpu-memory-utilization 0.85 \
      --max-model-len 32768 \
      --max-num-seqs 64 \
      --reasoning-parser qwen3 \
      > "$JUDGE_LOG" 2>&1 &
  SERVER_PID=$!
  wait_vllm "$JUDGE_PORT" "$JUDGE_NAME" "$JUDGE_LOG"

  for spec in "${SQA_TO_GRADE[@]}"; do
    IFS='|' read -r TRACK REPO REV <<< "$spec"
    CKPT_TAG="${TRACK}_${REV}"
    SQA_OUT="$OUT_ROOT/$TRACK/$REV/simpleqa_verified_eu"
    if [[ -s "$SQA_OUT/result.json" ]]; then
      continue
    fi
    echo "=== Grading SimpleQA [$CKPT_TAG] via unmodified run_simpleqa.py ==="
    HF_HOME="$WS/hf_cache" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
    PYTHONPATH="$SUITE/runners" "$PY" "$SUITE/runners/run_simpleqa.py" \
      --api-base "http://127.0.0.1:9/v1" \
      --model "$CKPT_TAG" \
      --judge-api-base "http://127.0.0.1:${JUDGE_PORT}/v1" \
      --judge-model "$JUDGE_NAME" \
      --mode nothink \
      --out-dir "$SQA_OUT" \
      --langs en,ces,dan,deu,fra,ita,nld,pol,spa \
      --max-per-lang 200 \
      --max-tokens 1024
  done

  stop_server
fi

echo "=== ALL FORGETTING TRAJECTORY SPECS COMPLETE (TASKS=$TASKS) ==="
