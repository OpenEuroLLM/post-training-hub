# Next LUMI qualification

The user explicitly resumed remote work on 17 December after the offline pause.
Refresh live state before using the retained inputs below. This is a prepared
runbook, not a claim that multi-node LUMI execution has passed. One controller
owns allocation and cleanup; parallel reviewers must not reserve resources.

The owned one-node job `24586432` was released: Slurm accounting reports
`CANCELLED by 10019314`, elapsed `00:34:59`, one node, and the final queue query
returned no rows. No two-node job was requested. Existing evidence stays in the
owned task directory; the local evidence copy is incomplete because transfer
stopped with remote work.

## Resume from retained evidence

1. Refresh the branch, its tests and unresolved review findings. Keep the exact
   source commit for the candidate being qualified. Review the
   [native integration findings](NATIVE_INTEGRATION.md); do not treat the earlier
   `fc6d92c` eight-rank result as qualification of later guard/receipt changes.
2. Refresh SSH reachability, project/account, queue rules, available images and
   allocation ownership. The last verified account was `project_462001516`.
   `dev-g` allowed up to three hours and one submitted job per user; its partition
   node limit was 32. These are retained observations, not current availability.
3. Verify the scheduler's accounting fields, UTC timestamp handling and
   `proctrack/cgroup` configuration before relying on terminal-step certificates.
   Exercise one failed step and delayed-accounting handling; observation retries
   must never relaunch training.
4. Finish the tiny trained-checkpoint-to-native-evaluation check. The modern
   evaluation image lacks `lm_eval`; a pinned, read-only **gzip** SquashFS overlay
   imports the qualified HF evaluator successfully. The attempted zstd overlay
   was rejected by the installed Singularity parser. Keep the build script,
   package manifest and overlay digest with the site runtime. No remote venv is
   needed. A local CPU continuation can also exercise this inference boundary.

## Two physical nodes

Start with two nodes and one allocated MI250 compute die per node, one task per
node, seven CPUs and 64 GiB per task/node, and a bounded development allocation.
This tests cross-host launch and collectives with lower resource use than two
full GPU nodes. A later sixteen-rank or large-model throughput comparison is a
separate qualification.

Use the frozen tiny synthetic campaign and the same native producer interface.
Set native site topology to two nodes and one GPU per node, and scientific
effective batch size to two. Keep source/model/tokenizer/data/template identities
pinned. Collect actual node and rank identities and a bounded collective result;
a single host launching two ranks cannot pass this test.

Run prepare → exact authored command → checkpoint → bounded interruption →
terminal scheduler observation → collection → explicit continuation → native
optimizer-state resume verification on both ranks → final checkpoint and
independent load/forward/roundtrip → evaluation. Retain failed attempts. Verify
that a duplicate attempt or concurrent writer is rejected, controller loss does
not release live workers' ownership, and missing node/terminal evidence blocks
continuation.

The native launcher owns the container and distributed ranks; the shared Slurm
adapter owns the outer step. Scheduler/site settings must not enter the authored
scientific recipe. Inspect the interconnect and effective communication settings
on the allocated workers instead of guessing settings from another cluster.

Release only the owned allocation after the bounded checks, verify its terminal
state and absence from the queue, then publish a sanitized result with exact
source/runtime pins and the remaining qualification limits.
