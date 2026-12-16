# Maintaining parallel releases

This is a CPU reference implementation with a local POSIX repository. It supplies
working contracts and tests for the next deployment; it does not qualify a
particular consortium storage system or cluster. Human daily workflows live in
[WORKFLOWS.md](WORKFLOWS.md). This document records the maintenance rules behind
those workflows.

## Ownership without a central registry

Keep each model release's authored choices under `models/<line>/<release>/`.
Use separate experiment files for independent questions and Git branches or
worktrees for simultaneous edits. Share recipes and adapter code through normal
review. Adding a release does not edit a global catalog or copy a pipeline.
Registered model, recipe and suite definitions retain the authored configuration
and its digest; experiments refer to the resulting immutable artifacts.

Use one explicit retained state location per team or campaign. The default
`.hub/` is convenient for local work; `--state` selects a different repository.
Artifact identity is independent of that location. A worktree shares runtime
artifacts only when it selects the same state directory. The filesystem needs
atomic directory rename, fsync and cross-process flock semantics. Test those on
the actual shared mount before treating it as qualified storage. A local passing
test does not prove NFS or object-store behavior.

Workers get unique attempt directories; publication does not hold the decision
lock. Concurrent creation of identical artifacts converges on the same verified
content. Independent checkpoints have independent consumption histories.
Recommendations are scoped by model line, release and task; updating one requires
its expected prior decision. A conflict asks the contributor to read the new
history, never silently overwrites a colleague's choice.

## Stable contracts and deliberate upgrades

The artifact envelope remains version 1. Locks, preparation, evaluations and
review packets retain version 1 readers alongside version 2; reports retain
versions 1 and 2 alongside current version 3. Readers reject unsupported versions
instead of guessing. An adapter declares a versioned contract,
implementation identity and configuration. The scientific lock also pins code
and dependencies. Preserve the checkout and environment lock used by an accepted
campaign; use that checkout to resume it. A new implementation needs a new freeze.
Editing high-level documentation does not change the scientific code digest.

When introducing a schema version, first add a reader and fixtures covering all
retained supported versions, then an explicit conversion that writes new linked
artifacts. Never rewrite old manifests or pretend a converted artifact has the
original identity. Publish the conversion's field mapping, unsupported cases and
rollback route with the release. Keep old readers runnable for retained campaigns;
removing a reader is a separate deprecation decision. The synthetic compatibility
corpus from `7fc6822` exercises retained readers. There is no blanket conversion:
missing native configuration, metric captures or allocation evidence cannot be
invented to upgrade an old run. Reports disclose those gaps.

Keep framework adapters small. Change the trainer or evaluator through constructor
injection and qualification tests, not a second orchestration stack. Execution
sites remain separate from scientific locks: a cluster move creates a new site
binding and receipt. See [ADAPTERS.md](ADAPTERS.md).

## Retention and capacity

Retain source snapshots, selected membership, preparation receipts, complete
checkpoint ancestry, raw evaluation attempts and all recommendation decisions.
Back up the entire artifact repository and recommendation pointers together.
Restore to a separate state directory and run `hub verify` on accepted decisions
before using the copy. Keep restricted source bytes and credentials outside Git.
There is no automatic garbage collection or silent pruning in this reference.

The filesystem implementation scans small manifests for discovery; artifact
bodies are verified when consumed. Prefix resolution and status are linear in
artifact count. This is an explicit scale boundary, not an assertion of an
unlimited catalog. Before adopting one repository for a large production team,
measure discovery latency, bytes per campaign, concurrent publication and
recovery on the intended storage. A future index must be rebuildable entirely
from immutable manifests, preserve these interfaces, and never become a second
source of truth. Separate state roots already provide a simple way to bound
unrelated campaigns without changing their identities.

## Change qualification

`make check` runs offline parsing, property, fault, concurrency and sandbox tests
with complete statement/branch coverage. `scripts/qualify_prelude.sh` separately
checks the actual pinned Prelude tokenizer and upstream TRL collator on CPU.
After changing commands, recovery hints or contracts, replay the agent scenarios
with fresh sessions; compare decision checks, tool counts and failure causes.
Use the recorded scenario, evaluator and application digests to distinguish a
better interface from an easier test. Do not count a player's success message as
evidence. [AGENT_STORIES.md](AGENT_STORIES.md) describes the isolated runner.

GPU execution, real Slurm/Apptainer, distributed checkpoint commitment, evaluation
framework runtime overrides and durable remote retention each require their own
qualification receipts before they can support real release decisions. CPU
simulation remains visible through every descendant artifact.
