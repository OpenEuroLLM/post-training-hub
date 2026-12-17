#!/usr/bin/env bash
set -euo pipefail
repo_root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
if [[ $# -ne 1 ]]; then
  echo "Usage: scripts/qualify_native_campaign.sh /path/to/pinned/post-training" >&2
  exit 2
fi
export PRELUDE_NATIVE_CHECKOUT
PRELUDE_NATIVE_CHECKOUT=$(CDPATH= cd -- "$1" && pwd)
export PYTHONPATH="$repo_root/src${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES=""
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
cd -- "$repo_root"
mkdir -p .hub/native-campaign-qualification
uv run --project "$repo_root/qualification" --locked python -m pytest \
  qualification/native -q --no-cov \
  --junitxml=.hub/native-campaign-qualification/tests.xml
