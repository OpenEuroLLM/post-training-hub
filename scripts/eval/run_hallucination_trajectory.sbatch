#!/usr/bin/env bash
#SBATCH --job-name=halu-traj
#SBATCH --account=amd-tw-verification
#SBATCH --partition=amd-tw-verification
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=192G
#SBATCH --time=01:30:00
#SBATCH --signal=B:TERM@90
#SBATCH --output=/shared_silo/scratch/jonathan.burdge/oellm-posttrain-eval/logs/forget-%x-%j.out
#SBATCH --error=/shared_silo/scratch/jonathan.burdge/oellm-posttrain-eval/logs/forget-%x-%j.err
set -euo pipefail

# Runs OELLM-Hallucination (10 EU langs, default /no_think mode, gemma-4-31B-it judge)
# strictly on 1 GPU, downloading intermediate HF checkpoints into node-local /tmp
# and deleting them immediately after answer generation (zero /shared_silo weight bloat).
#
# Required env:
#   CKPT_SPECS : comma-separated "name|source_type|repo_or_path|rev_or_dash|out_dir"
#                source_type = "hf" (download repo@rev to /tmp) or "local" (use local path)

WS=/shared_silo/scratch/jonathan.burdge/oellm-posttrain-eval
SUITE="$WS/suite"
PY="$SUITE/.venv/bin/python"
REPO="$WS/repos/oellm-hallucination"
Q="$REPO/data/questions.jsonl"
IMG_G4=/shared_silo/scratch/containers/vllm-openai-rocm-nightly-3f5a1e1733200760169ff31ebe60a271072b199e.sif
JUDGE=/shared_silo/scratch/models/gemma-4-31B-it

CKPT_SPECS="${CKPT_SPECS:?CKPT_SPECS required}"
TMP_BASE="/tmp/halu_traj_${SLURM_JOB_ID}"
mkdir -p "$TMP_BASE"

HF_AUTH_TOKEN=""
if [[ -s "$WS/.cache/huggingface/token" ]]; then
  HF_AUTH_TOKEN="$(cat "$WS/.cache/huggingface/token")"
elif [[ -s "$HOME/.cache/huggingface/token" ]]; then
  HF_AUTH_TOKEN="$(cat "$HOME/.cache/huggingface/token")"
fi

cleanup() {
  rm -rf "$TMP_BASE" "/tmp/halu-triton-${SLURM_JOB_ID}"* "/tmp/halu-inductor-${SLURM_JOB_ID}"* 2>/dev/null || true
}
trap cleanup EXIT TERM INT

run_g4_py() {
  apptainer exec --cleanenv --rocm \
    -B /shared_silo/scratch:/shared_silo/scratch:rw \
    -B /usr/share/libdrm:/usr/share/libdrm:ro \
    -B /tmp:/tmp:rw \
    --env HF_HOME="$WS/hf_cache" \
    --env HF_HUB_OFFLINE=1 \
    --env VLLM_NO_USAGE_STATS=1 \
    --env VLLM_ROCM_USE_AITER=0 \
    --env TOKENIZERS_PARALLELISM=false \
    --env TRITON_CACHE_DIR="/tmp/halu-triton-${SLURM_JOB_ID}" \
    --env TORCHINDUCTOR_CACHE_DIR="/tmp/halu-inductor-${SLURM_JOB_ID}" \
    "$IMG_G4" python3 "$@"
}

IFS=',' read -r -a SPECS <<< "$CKPT_SPECS"
TO_JUDGE_NAMES=()
TO_JUDGE_DIRS=()

for spec in "${SPECS[@]}"; do
  IFS='|' read -r NAME SRC TARGET REV OUT_DIR <<< "$spec"
  mkdir -p "$OUT_DIR"
  if [[ -s "$OUT_DIR/judged.jsonl" && -s "$OUT_DIR/report.json" ]]; then
    echo "=== SKIP [$NAME]: already judged & scored ==="
    continue
  fi

  if [[ ! -s "$OUT_DIR/answers.jsonl" ]]; then
    MODEL_PATH="$TARGET"
    CKPT_TMP=""
    if [[ "$SRC" == "hf" ]]; then
      CKPT_TMP="$TMP_BASE/$NAME"
      MODEL_PATH="$CKPT_TMP/model"
      DL_CACHE="$CKPT_TMP/hf_cache"
      mkdir -p "$MODEL_PATH" "$DL_CACHE"
      echo "=== Downloading $TARGET @ $REV -> $MODEL_PATH ==="
      HF_HOME="$DL_CACHE" HF_TOKEN="$HF_AUTH_TOKEN" HUGGING_FACE_HUB_TOKEN="$HF_AUTH_TOKEN" \
      HF_XET_HIGH_PERFORMANCE=1 HF_HUB_OFFLINE=0 \
      "$PY" - "$TARGET" "$REV" "$MODEL_PATH" << 'PYEOF'
import sys, time
from huggingface_hub import snapshot_download
repo, rev, dst = sys.argv[1:4]
t0 = time.time()
snapshot_download(repo_id=repo, revision=rev, local_dir=dst, max_workers=8)
print(f"Downloaded {repo}@{rev} in {time.time()-t0:.1f}s", flush=True)
PYEOF
    fi

    echo "=== Generating OELLM-Hallucination answers (default /no_think) for [$NAME] ==="
    run_g4_py "$REPO/benchmark/generate.py" \
      --questions "$Q" \
      --model "$MODEL_PATH" \
      --modes default \
      --tp 1 \
      --out "$OUT_DIR/answers.jsonl"

    if [[ -n "$CKPT_TMP" ]]; then
      echo "=== Deleting /tmp weights: $CKPT_TMP ==="
      rm -rf "$CKPT_TMP"
    fi
  fi

  TO_JUDGE_NAMES+=("$NAME")
  TO_JUDGE_DIRS+=("$OUT_DIR")
done

if (( ${#TO_JUDGE_NAMES[@]} > 0 )); then
  COMBINED_ANS="$TMP_BASE/combined_answers.jsonl"
  COMBINED_JDG="$TMP_BASE/combined_judged.jsonl"
  "$PY" - "$COMBINED_ANS" "${TO_JUDGE_NAMES[@]}" "--" "${TO_JUDGE_DIRS[@]}" << 'PYEOF'
import json, sys
out_path = sys.argv[1]
sep = sys.argv.index("--")
names = sys.argv[2:sep]
dirs = sys.argv[sep+1:]
with open(out_path, "w", encoding="utf-8") as fout:
    for name, d in zip(names, dirs):
        for line in open(f"{d}/answers.jsonl", encoding="utf-8"):
            if line.strip():
                fout.write(json.dumps({**json.loads(line), "run": name}, ensure_ascii=False) + "\n")
print(f"Combined {len(names)} models into {out_path}", flush=True)
PYEOF

  echo "=== Judging ${#TO_JUDGE_NAMES[@]} models with gemma-4-31B-it (tp=1) ==="
  run_g4_py "$REPO/benchmark/judge.py" \
    --answers "$COMBINED_ANS" \
    --judge "$JUDGE" \
    --tp 1 \
    --out "$COMBINED_JDG"

  "$PY" - "$COMBINED_JDG" "${TO_JUDGE_NAMES[@]}" "--" "${TO_JUDGE_DIRS[@]}" << 'PYEOF'
import collections, json, sys
jdg_path = sys.argv[1]
sep = sys.argv.index("--")
names = sys.argv[2:sep]
dirs = sys.argv[sep+1:]
dir_by_name = dict(zip(names, dirs))
by = collections.defaultdict(list)
for line in open(jdg_path, encoding="utf-8"):
    if line.strip():
        by[json.loads(line)["run"]].append(line)
for name, d in dir_by_name.items():
    with open(f"{d}/judged.jsonl", "w", encoding="utf-8") as f:
        f.writelines(by[name])
    print(f"Wrote {len(by[name])} judged rows -> {d}/judged.jsonl", flush=True)
PYEOF

  for idx in "${!TO_JUDGE_NAMES[@]}"; do
    NAME="${TO_JUDGE_NAMES[$idx]}"
    OUT_DIR="${TO_JUDGE_DIRS[$idx]}"
    echo "=== Scoring [$NAME] ==="
    run_g4_py "$REPO/benchmark/score.py" \
      "$OUT_DIR/judged.jsonl" \
      --names "$NAME" \
      --by-language \
      --json "$OUT_DIR/report.json"
  done
fi

echo "=== DONE OELLM-HALLUCINATION TRAJECTORY BATCH ==="
