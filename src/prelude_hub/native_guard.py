"""Retained worker shell: shared run ownership lasts through native launch exit."""

WORKER_GUARD = r'''#!/bin/bash
set -u
lock=$1 pointer=$2 execution=$3 nodes=$4
shift 4
decimal() { case "$1" in ''|*[!0-9]*|0[0-9]*) return 1;; esac; }
# The claim and native child must observe the same resolved restart identity.
worker_restart=${SLURM_RESTART_COUNT:-0}
for value in "${SLURM_JOB_ID-}" "${SLURM_STEP_ID-}" "${SLURM_NODEID-}" \
  "${SLURM_PROCID-}" "${SLURM_LOCALID-}" "${SLURM_STEP_NUM_NODES-}" \
  "${SLURM_STEP_NUM_TASKS-}" "$worker_restart" "$nodes"; do
  decimal "$value" || exit 76
done
[ -z "${SLURM_HET_SIZE-}" ] && [ "$SLURM_STEP_NUM_NODES" = "$nodes" ] \
  && [ "$SLURM_STEP_NUM_TASKS" = "$nodes" ] \
  && [ "$SLURM_NODEID" -lt "$nodes" ] && [ "$SLURM_PROCID" = "$SLURM_NODEID" ] \
  && [ "$SLURM_LOCALID" = 0 ] || exit 76
case "${SLURMD_NODENAME-}" in ''|*[!A-Za-z0-9_.-]*) exit 76;; esac
[ "${execution%/*}" = "${lock%/*}" ] && [ -d "$execution" ] \
  && [ ! -L "$execution" ] && [ -f "$lock" ] && [ ! -L "$lock" ] || exit 76
exec 9<"$lock" || exit 76
flock --shared --nonblock --conflict-exit-code 73 9 || exit 73
[ "$(cat -- "$pointer")" = "${execution##*/}" ] || exit 75
[ ! -e "$execution/collected.json" ] || exit 75
export SLURM_RESTART_COUNT="$worker_restart" || exit 76
step="$SLURM_JOB_ID.$SLURM_STEP_ID.r$worker_restart"
ln -sT -- "$step" "$execution/claimed-step" 2>/dev/null || :
[ -L "$execution/claimed-step" ] \
  && [ "$(readlink -- "$execution/claimed-step")" = "$step" ] || exit 74
claim="$execution/claimed-node-$SLURM_NODEID"
mkdir -- "$claim" || exit 74
printf '%s\n' "$step" "$SLURM_NODEID" "$SLURMD_NODENAME" "$(hostname)" \
  > "$claim/start.pending" && mv -- "$claim/start.pending" "$claim/start" || exit 1
child= stopping=0
terminate() { stopping=1; [ -z "$child" ] || kill -TERM "$child" 2>/dev/null || :; }
trap terminate TERM INT HUP
[ "$stopping" = 0 ] || exit 143
"$@" 9<&- & child=$!
[ "$stopping" = 0 ] || terminate
while :; do
  wait "$child"; result=$?
  kill -0 "$child" 2>/dev/null || break
done
printf '%s\n' "$result" > "$claim/exit.pending" \
  && mv -- "$claim/exit.pending" "$claim/exit" || exit 1
exit "$result"
'''
