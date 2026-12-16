#!/usr/bin/env bash
set -euo pipefail
repo_root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
if [[ $# -gt 1 || ( $# -eq 1 && "$1" != "--download" ) ]]; then
  echo "Usage: scripts/qualify_prelude.sh [--download]" >&2
  exit 2
fi
export PRELUDE_CONSUMER_DOWNLOAD=0
if [[ $# -eq 1 ]]; then export PRELUDE_CONSUMER_DOWNLOAD=1; fi
export PYTHONPATH="$repo_root/src${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES=""
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
cd -- "$repo_root"
uv run --project "$repo_root/qualification" --locked python -m pytest qualification/tests -q --no-cov
