#!/usr/bin/env bash
#SBATCH --job-name=merge-trio-safe
#SBATCH --account=amd-tw-verification
#SBATCH --partition=amd-tw-verification
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=192G
#SBATCH --time=00:30:00
#SBATCH --output=/shared_silo/scratch/jonathan.burdge/oellm-posttrain/logs/%x-%j.out
#SBATCH --error=/shared_silo/scratch/jonathan.burdge/oellm-posttrain/logs/%x-%j.err
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MERGE_PY="${MERGE_PY:-${SCRIPT_DIR}/merge_bf16_linear.py}"
if [[ ! -f "${MERGE_PY}" && -n "${HUB_ROOT:-}" ]]; then
  MERGE_PY="${HUB_ROOT}/scripts/stage2/merge_bf16_linear.py"
fi

IMG_STD="${IMG_STD:-/shared_silo/scratch/containers/vllm-dev_nightly_main_20260514_20260515.sif}"
BASE_FS="${BASE_FS:-/shared_silo/scratch/jonathan.burdge/oellm-posttrain/outputs_sft/full_scale}"
OUT_DIR="${OUT_DIR:-$BASE_FS/prelude-sft-v3-s2-merge-trio-safe/final_clean}"
BRANCH="${BRANCH:-s2-merge-trio-safe-55-25-20}"
UPLOAD_HF="${UPLOAD_HF:-0}"
REPLACE_EXISTING="${REPLACE_EXISTING:-0}"

EXTRA_FLAGS=()
if [[ "${REPLACE_EXISTING}" == "1" ]]; then
  EXTRA_FLAGS+=(--replace-existing)
fi

apptainer exec --bind /shared_silo:/shared_silo "$IMG_STD" \
  python3 "$MERGE_PY" --base-fs "$BASE_FS" --out-dir "$OUT_DIR" "${EXTRA_FLAGS[@]}"

chmod -R a+rX "$OUT_DIR"
if [ "$UPLOAD_HF" = "1" ]; then
  HF_TOK="${HF_TOKEN:-$(cat "${HF_HOME:-$HOME/.cache/huggingface}/token")}"
  apptainer exec --bind /shared_silo:/shared_silo --env HF_TOKEN="$HF_TOK" "$IMG_STD" python3 - "$OUT_DIR" "$BRANCH" << "PY"
import os, sys
from huggingface_hub import HfApi
api = HfApi(token=os.environ["HF_TOKEN"])
api.create_branch(repo_id="openeurollm/prelude-9b-sft-v3", branch=sys.argv[2], repo_type="model", exist_ok=True)
api.upload_folder(
    folder_path=sys.argv[1],
    repo_id="openeurollm/prelude-9b-sft-v3",
    revision=sys.argv[2],
    repo_type="model",
    ignore_patterns=["merge_manifest.json"],
    commit_message=f"Upload 3-way CPU BF16 merge {sys.argv[2]}",
)
print("Uploaded Trio to HF!", flush=True)
PY
else
  echo "UPLOAD_HF=0: skipping HuggingFace upload (merged model written to $OUT_DIR)."
fi
