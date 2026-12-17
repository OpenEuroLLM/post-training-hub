# Review: worker shared-lease (SH) contract for multi-node launch

## Verdict

**Direction: approve.** Per-worker SH leases with EX-only prepare and collect are the right primitive. A controller-only EX lock is unsound, and a per-worker EX lock cannot admit N nodes.

**Contract as written: not yet sufficient.** The flock lease is only a liveness exclusion. It has no memory, it can be released before every writer is gone, and it has a pre-acquisition gap. Correctness must therefore rest on durable per-attempt state:

1. A node claim exists.
2. The attempt must be collected, with a terminal-step receipt, or explicitly abandoned.
3. Only then may the attempt be superseded.

The symlink step binding and per-node `mkdir` claims are the right atomic primitives. They need the fixes below.

## Comparison: controller-only EX vs worker SH

| | Controller-only EX around `srun` | Worker SH per node (proposed) |
|---|---|---|
| Lease holder | Login-node controller | Each executing node |
| Controller dies, workers live | **Lease lost.** Prepare or collect can run against live writers. Fatal. | Lease retained. Correct. |
| Symmetry | Yes | Yes, node0 not special |
| Gap before workers acquire | None while controller lives | **Gap exists.** Closed by durable claims (B6), optionally by controller SH. |
| Lease ends before descendants | n/a | **Hole (B2).** Closed by receipt gating plus a guard that holds the lock fd itself. |
| Detects split or duplicate steps | No | Only with claims (B3–B5) |

**Optional defense in depth:** the controller can also hold SH (not EX) on its own fd from before `srun` until `srun` returns. It must close that fd before taking EX for collection. flock conflicts between two open file descriptions even within one process, so holding both would self-deadlock. This closes the start gap and the premature-collection gap while the controller lives. It is not required once B6 is in place.

## Blockers and minimal fixes

### B1. Exit-code classification is unsound

- util-linux `flock` exits with `EX_CANTCREAT` = 73 when it cannot open or create the lock file. That collides with `--conflict-exit-code 73`.
- Native tools can return the sysexits codes 73–76 themselves.
- `srun` returns one aggregate code, not per-node codes.

**Fix:** classify by markers, not exit codes.
- Attempt `not_started` if and only if zero `claimed-node-*` directories exist.
- Any claimed node with a missing or nonzero `exit` record means `failed`.
- Exit codes 73–76 become informational only.
- The guard must **not** `exec` the launcher. It runs the launcher as a child and records `rc` atomically in the node's claim directory.

### B2. Lease lifetime ends with the flock parent, not the workload

- Slurm's SIGTERM (from scancel, timelimit, or kill-on-bad-exit) kills `flock(1)` immediately.
- Python and Accelerate children typically drop the inherited lock fd, because `subprocess` uses `close_fds=True` by default.
- Ranks may keep writing checkpoints during KillWait after the lock is released.
- `srun` may also return before slurmstepd has drained the cgroup.

**Fix:**
- The guard opens the lock on fd 9 itself, launches the child with `9<&-`, traps TERM/INT/HUP and forwards them, and waits until the child is reaped.
- The receipt is valid only when **both** hold: `srun` has returned, and `sacct` shows the bound step terminal (End set). Slurm reports step completion only after the proctrack cgroup is drained or the node is marked unkillable.
- Require `proctrack/cgroup` as a site qualification item.

### B3. `ln -s` without `-T` follows an existing destination

If `claimed-step` already exists as a directory, or a symlink to one, GNU `ln` creates the link *inside* it.

**Fix:**
- Use `ln -sT -- "$KEY" "$EXEC/claimed-step"`.
- Then require `[ -L … ]` and an exact `readlink` match.
- Treat "absent after `ln` failure" as an error, not as "reused".

### B4. The step key is not unique across requeue

A requeued job keeps its `SLURM_JOB_ID` and restarts step IDs at 0. After a partial claim:
- node0 gets 74,
- node1's `mkdir` succeeds,
- node1 writes into a possibly collected attempt.

**Fix:**
- Use `KEY=$JOB.$STEP.r${SLURM_RESTART_COUNT:-0}`.
- Reject heterogeneous jobs (`SLURM_HET_SIZE` set).
- The guard refuses with 75 if `EXEC/collected` or `EXEC/abandoned` exists. This is checked under SH, before claiming.

### B5. The topology check is incomplete

With `--ntasks=2N` and block distribution, node0 passes and node1 fails, so node0's claim is burnt.

**Fix:** also require:
- `SLURM_STEP_NUM_TASKS == N`
- `SLURM_STEP_TASKS_PER_NODE == "1(xN)"`

Record `SLURMD_NODENAME` and `hostname` in the claim. The collector matches these against `sacct` NodeList for the step.

### B6. Prepare can supersede an attempt with live or unexplained claims

The pointer check stops late workers. It does not stop a prepare from orphaning:
- a node0 that already started (cumulative native outputs), or
- workers whose lease was released early (B2).

**Fix:**
- Prepare, under EX, refuses if the current EXEC has any `claimed-node-*` and neither `collected` nor `abandoned`.
- Add an `abandon` operation under EX. It requires `sacct`-terminal evidence for the `claimed-step` key, or no `claimed-step` at all. It writes `abandoned` and never makes the attempt's outputs resumable.
- This gives a safe recovery path after controller death.

### B7. The receipt is not bound to the claims

**Fix:** the collector, under EX, requires all of the following:
- receipt key equals `readlink claimed-step`;
- node-claim set equals exactly {0..N-1}, with nothing outside that range;
- each claim has a `start` record with matching key and distinct hosts equal to the step NodeList;
- each claim has `exit` = 0;
- `srun` rc = 0 and `sacct` ExitCode `0:0`.

Anything else is `failed` or `incomplete`. In every case the collector writes `collected` with a pinned report. That report states `release=false`, native outputs cumulative, runtime/model provenance unknown.

### B8. Lock and pointer hygiene

- The lock file is pre-created once. It is never recreated, renamed, or deleted; a new inode means split locking.
- The guard opens the lock without `O_CREAT` and rejects it if it is a symlink.
- Read-only status commands take no lock, or SH. EX holders cause spurious nonblock 73 failures.
- `EXEC` must equal `$ROOT/$ATT`, where `ATT` is a plain basename with no `/`.
- The pointer is read only after SH is held.

## Minimal guard

POSIX `sh`, util-linux `flock`, GNU coreutils. Invoke it directly; do not wrap it in `flock(1)`.

```sh
srun --nodes=N --ntasks=N --ntasks-per-node=1 --kill-on-bad-exit=1 \
  guard.sh LOCK PTR ROOT ATT N bash launch.sh ARGS...
```

```sh
#!/bin/sh
set -u
LOCK=$1 PTR=$2 ROOT=$3 ATT=$4 N=$5; shift 5; EXEC=$ROOT/$ATT
isdec(){ case $1 in ''|*[!0-9]*|0?*) return 1;; esac; }
for v in "${SLURM_JOB_ID-}" "${SLURM_STEP_ID-}" "${SLURM_NODEID-}" "${SLURM_PROCID-}" \
         "${SLURM_LOCALID-}" "${SLURM_STEP_NUM_NODES-}" "${SLURM_STEP_NUM_TASKS-}" \
         "${SLURM_RESTART_COUNT:-0}" "$N"; do isdec "$v" || exit 76; done
[ -z "${SLURM_HET_SIZE-}" ] && [ "$SLURM_STEP_NUM_NODES" = "$N" ] && [ "$SLURM_STEP_NUM_TASKS" = "$N" ] \
  && [ "${SLURM_STEP_TASKS_PER_NODE-}" = "1(x$N)" ] && [ "$SLURM_NODEID" -lt "$N" ] \
  && [ "$SLURM_PROCID" = "$SLURM_NODEID" ] && [ "$SLURM_LOCALID" = 0 ] || exit 76
case $ATT in ''|*/*|.|..) exit 76;; esac
[ -f "$LOCK" ] && [ ! -L "$LOCK" ] || exit 76
exec 9<"$LOCK"
flock -s -n -E 73 9 || exit 73                       # SH held by this shell
[ "$(cat -- "$PTR")" = "$ATT" ] || exit 75
[ ! -e "$EXEC/collected" ] && [ ! -e "$EXEC/abandoned" ] || exit 75
KEY=$SLURM_JOB_ID.$SLURM_STEP_ID.r${SLURM_RESTART_COUNT:-0}
ln -sT -- "$KEY" "$EXEC/claimed-step" 2>/dev/null
[ -L "$EXEC/claimed-step" ] && [ "$(readlink -- "$EXEC/claimed-step")" = "$KEY" ] || exit 74
C=$EXEC/claimed-node-$SLURM_NODEID
mkdir -- "$C" || exit 74                             # durable claim; from here: never not_started
printf 'key=%s\nnode=%s\nhost=%s\n' "$KEY" "${SLURMD_NODENAME-}" "$(hostname)" >"$C/start.tmp" \
  && mv -- "$C/start.tmp" "$C/start" || exit 1
"$@" 9<&- & pid=$!
trap 'kill -TERM "$pid" 2>/dev/null' TERM INT HUP
while :; do wait "$pid"; rc=$?; kill -0 "$pid" 2>/dev/null || break; done
printf '%s\n' "$rc" >"$C/exit.tmp" && mv -- "$C/exit.tmp" "$C/exit"
exit "$rc"
```

The `wait` loop is deliberate. A trap interrupts `wait` with a code above 128 while the child is still alive, so the guard keeps waiting. A zombie child still passes `kill -0`, so the loop runs once more to reap it and collect the real `rc`.

## Are the atomic symlink plus per-node claims enough?

They are enough for **mutual exclusion of steps and nodes within one attempt**. Symlink and `mkdir` creation are single, EEXIST-atomic metadata operations on Lustre. They are **not** enough for completion or supersession safety. That additionally requires:
- B4: requeue-safe key plus the `collected`/`abandoned` check;
- B6: claims block supersession;
- B7: receipt bound to the claims;
- B1: marker-based classification.

## Tests to add

1. A native launcher that returns 73, 74, 75 or 76: it must be classified `failed`.
2. Lock file missing or unreadable: flock's 73 is classified `not_started` only because no claim exists.
3. scancel during checkpoint write while a collector or prepare waits for EX: EX is not granted to resume or supersede before `sacct` shows the step terminal.
4. Requeue with a partial prior claim: the restart key mismatches and the attempt is refused.
5. `claimed-step` pre-created as a directory, or as a symlink to a directory.
6. `--ntasks=2N` with block distribution.
7. A receipt for a different step or restart.
8. Prepare while claims exist without `collected`: refused. Then `abandon` followed by prepare: allowed.
9. A launcher that leaves orphaned children (`setsid` or `nohup`): EX is held off until the step is terminal.
10. Lock file replaced by a new inode: detected, or documented as forbidden.
11. If controller SH is adopted: a collector in the same process while the controller SH fd is still open must fail, not hang.

Out of scope, and correctly labelled as site qualification: Lustre client eviction dropping flocks of a still-running node, and forged receipts.