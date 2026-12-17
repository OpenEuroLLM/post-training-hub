# Native worker ownership and terminal-step review

Opus 5.5 high [reviewed the proposed contract](native-multinode-opus-findings.md)
and approved shared worker locks as the direction, with the corrections below.
Its later implementation review reached the fixed eight-minute timeout without
returning text. [Review metadata and source hashes](native-multinode-review.json)
retain both outcomes; this is not an implementation approval.

| Finding | Implemented response |
| --- | --- |
| B1: exit-code collisions | New workers record their start and actual native exit separately. Native exits 73–76 are failures after a claim; the collector does not interpret them as proof that training never started. Historical readers retain their original semantics. |
| B2: signals and surviving descendants | The shell owns the shared lock descriptor, forwards signals and waits for its native child. The child closes that descriptor. Resume additionally requires a terminal scheduler observation with an end time and qualified process tracking. |
| B3: symbolic-link destination semantics | Atomic step binding uses `ln -sT`; directory and symlink-to-directory destinations fail without writes inside them. |
| B4: requeue and closed attempts | Step identity includes the Slurm restart count. A collected attempt rejects later workers even if its current-attempt pointer has not advanced. |
| B5: topology | Every worker requires matching step node/task counts, node/global rank and local rank zero. The shared execution adapter also validates complete, distinct node observations. This avoids depending on a particular compressed tasks-per-node string format. |
| B6: premature supersession | Existing exclusive preparation requires the current parent's pinned collection and terminal-step verification. Failed terminal collections unlock a new attempt. Missing accounting cannot do so. No new abandon command is introduced. |
| B7: completion evidence | Completion requires matching step/restart and hosts, every node's start and zero exit, zero process and scheduler status, and the existing native config/source/checkpoint checks. Raw bounded node records are copied and pinned in the collection. |
| B8: lock and pointer hygiene | The worker opens the pre-created lock without creating it and rejects symbolic links. The current pointer is checked while holding the shared lock. Hub operations never replace or remove run locks; users must not do so. |

Collection publishes its continuation marker atomically. An interrupted marker
publication retains the report and can be retried with a new collection path.
An unknown worker-guard version fails explicitly instead of using legacy rules.

Local tests exercise actual shell processes, filesystem locks, controller loss,
TERM handling while a child remains active, duplicate steps/nodes, stale and
requeued workers, absent ranks, malformed node evidence, receipt mismatch,
delayed accounting and interrupted marker publication. Native training is
replaced only at the process boundary in these cases. Separate CPU integration
uses the real pinned producer and actual trainer/collator preparation.

Actual two-node GPU qualification is pending. LUMI work is paused at the user's
request. The first planned hardware case is **two physical nodes with one GCD
per node**; eight GCDs per node is a later, separate scale test. Existing one-node
GPU evidence belongs to its original revisions and does not qualify this guard.

One recovery interface remains to be supplied: after losing the controller
process, a maintained adapter must reconstruct the terminal observation from
retained job/step/restart records without inventing a missing `srun` result.
The current live-controller API observes terminal state explicitly, and the
collector stays closed to resume until it receives valid evidence. These
integrity checks do not authenticate fabricated receipts or prove behavior under
Lustre client eviction or unqualified scheduler process tracking.
