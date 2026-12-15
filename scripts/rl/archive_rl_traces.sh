#!/usr/bin/env bash
# Automatically compress and preserve per-token RLVR effective traces (traces.jsonl)
# plus run configs & logs into <OUTPUT_DIR>/traces_archive/ (~4-6 GB per 150-step run).
#
# Usage:
#   archive_rl_traces.sh <OUTPUT_DIR> [--final] [--include-all] [--jobs N]
#
# Safe to run both periodically while a job is live (skips the newest step directory
# unless --final is passed) and at job exit. Atomic .tmp -> final rename prevents
# partial archives if interrupted.
set -euo pipefail

if [ $# -lt 1 ]; then
    echo "Usage: $0 <OUTPUT_DIR> [--final] [--include-all] [--jobs N]" >&2
    exit 1
fi

OUTPUT_DIR="$1"
shift

FINAL=0
INCLUDE_ALL=0
JOBS=4

while [ $# -gt 0 ]; do
    case "$1" in
        --final) FINAL=1 ;;
        --include-all) INCLUDE_ALL=1 ;;
        --jobs) JOBS="${2:?missing value for --jobs}"; shift ;;
        *) echo "Unknown arg: $1" >&2; exit 2 ;;
    esac
    shift
done

ROLLOUT_ROOT="$OUTPUT_DIR/run_default/rollouts"
ARCHIVE_DIR="$OUTPUT_DIR/traces_archive"
mkdir -p "$ARCHIVE_DIR"

# Always refresh small metadata & log snapshots
for fname in orch_config.toml train_config.toml env_setup.sh orchestrator.log trainer.log; do
    if [ -f "$OUTPUT_DIR/$fname" ]; then
        cp -f "$OUTPUT_DIR/$fname" "$ARCHIVE_DIR/$fname" 2>/dev/null || true
    fi
done

if [ ! -d "$ROLLOUT_ROOT" ]; then
    echo "[archive_rl_traces] No rollout dir yet at $ROLLOUT_ROOT"
    exit 0
fi

# Prefer pigz / zstd if available, fallback to gzip -1 (fast, ~4-5x compression on JSONL)
if command -v pigz >/dev/null 2>&1; then
    COMP_CMD="pigz -1 -c"
    EXT="jsonl.gz"
elif command -v zstd >/dev/null 2>&1; then
    COMP_CMD="zstd -q -3 -c"
    EXT="jsonl.zst"
else
    COMP_CMD="gzip -1 -c"
    EXT="jsonl.gz"
fi

# Find step numbers sorted numerically
mapfile -t STEP_NUMS < <(
    find "$ROLLOUT_ROOT" -maxdepth 1 -mindepth 1 -type d -name 'step_*' -printf '%f\n' \
    | sed 's/^step_//' | grep -E '^[0-9]+$' | sort -n
)

if [ "${#STEP_NUMS[@]}" -eq 0 ]; then
    echo "[archive_rl_traces] No step_* dirs yet in $ROLLOUT_ROOT"
    exit 0
fi

MAX_STEP="${STEP_NUMS[-1]}"
SPLITS=("effective")
if [ "$INCLUDE_ALL" -eq 1 ]; then
    SPLITS+=("all")
fi

# Build list of pending (src, dst) pairs
TASKS=()
for s in "${STEP_NUMS[@]}"; do
    # While live, skip the newest step so we never read a partially written file
    if [ "$FINAL" -eq 0 ] && [ "$s" = "$MAX_STEP" ]; then
        continue
    fi
    for sp in "${SPLITS[@]}"; do
        src="$ROLLOUT_ROOT/step_${s}/train/${sp}/traces.jsonl"
        dst="$ARCHIVE_DIR/step_$(printf '%04d' "$s")_${sp}.${EXT}"
        if [ -f "$src" ] && [ ! -f "$dst" ]; then
            TASKS+=("$src|$dst")
        fi
    done
done

if [ "${#TASKS[@]}" -eq 0 ]; then
    echo "[archive_rl_traces] Up to date ($ARCHIVE_DIR: $(du -sh "$ARCHIVE_DIR" | awk '{print $1}'))"
    exit 0
fi

export COMP_CMD
printf '%s\n' "${TASKS[@]}" | xargs -P "$JOBS" -I {} bash -c '
    pair="$1"
    src="${pair%%|*}"
    dst="${pair#*|}"
    tmp="${dst}.tmp.$$"
    if $COMP_CMD "$src" > "$tmp" 2>/dev/null; then
        mv -f "$tmp" "$dst"
    else
        rm -f "$tmp"
        exit 1
    fi
' _ {}

chmod -R a+rX "$ARCHIVE_DIR" 2>/dev/null || true
echo "[archive_rl_traces] Archived ${#TASKS[@]} file(s) -> $ARCHIVE_DIR (total $(du -sh "$ARCHIVE_DIR" | awk '{print $1}'))"
