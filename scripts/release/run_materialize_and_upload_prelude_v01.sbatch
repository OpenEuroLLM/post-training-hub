#!/usr/bin/env bash
#SBATCH --job-name=mat-prelude-v01
#SBATCH --account=amd-tw-verification
#SBATCH --partition=amd-tw-verification
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --output=/shared_silo/scratch/jonathan.burdge/oellm-posttrain/logs/mat-prelude-v01-%j.out
#SBATCH --error=/shared_silo/scratch/jonathan.burdge/oellm-posttrain/logs/mat-prelude-v01-%j.err

set -euo pipefail

PY="/shared_silo/scratch/jonathan.burdge/oellm-posttrain-eval/suite/.venv/bin/python"
SCRIPT="${SCRIPT_PATH:-/shared_silo/scratch/jonathan.burdge/oellm-posttrain/scripts/materialize_prelude_v01_datasets.py}"

if [[ $# -eq 0 ]]; then
  set -- --materialize --upload --upload-model --workers 16
fi
echo "=== Materializing & Uploading OpenEuroLLM/prelude-v0.1 ($(date -u +%Y-%m-%dT%H:%M:%SZ)) ==="
"$PY" "$SCRIPT" "$@"
echo "=== Complete ($(date -u +%Y-%m-%dT%H:%M:%SZ)) ==="
