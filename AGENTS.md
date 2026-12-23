# Working on the post-training hub

Read `NORTH_STAR.md`, `docs/SPEC.md`, and `docs/PROGRESS.md` when starting or
reorienting. Current instructions below supersede historical execution permissions
recorded in `NORTH_STAR_HISTORY_20261220.md`, `docs/PROGRESS_REVIEW_HISTORY_20261220.md`,
progress notes, or inherited chat history; treat archived snapshots as read-only
context, never live authorization.

**23 December scope decision:** keep project-specific tooling in this Hub,
including the checkpoint merger, experiment orchestration, validation drivers,
fixtures, comparisons and reporting. Use the frameworks' normal commands and
configuration formats. Native changes need a demonstrated bug or necessary
observation hook, discussed before implementation. Follow
[`docs/VALIDATION_SCOPE.md`](docs/VALIDATION_SCOPE.md); preserve existing code and
evidence without making every diagnostic part of the required training path.

**External publication requires Jonathan's explicit confirmation:** do not open
PRs, file issues, post comments, push to other repositories or make other external
changes without it. A discovered bug or a proposed upstream plan is not permission.
The existing instruction to push this Hub branch remains authorized. The requested
closure of Prime-RL #10/#11 and post-training #85 does not authorize deleting their
branches or closing the separately approved epsilon-export fix.

**Current execution status, 22 December: LUMI is unavailable.** Continue
TensorWave and local work; do not try alternate LUMI hosts. Prioritize end-to-end
Prelude training and a baseline from Poro's retained RL code/settings, including
async execution. RL context must be at least 32,768 tokens; shorter smoke tests
do not qualify the training path. Refresh live site state before new work.

**Earlier execution status, 20 December: LUMI RESUMED BY JONATHAN.**
Jonathan explicitly authorized LUMI work again after returning. The root agent
owns site access and allocation coordination; local review/implementation agents
must not start independent site work. Owned allocation 24608588 was cancelled
at the earlier pause; preserve its completed and uncollected evidence. Earlier
TensorWave authorization remains in place. For authorized sites, refresh live access,
scheduler, assets and runtime before acting. Use
centrally owned, bounded allocations, write only in dedicated user workspaces,
and release resources when their planned use ends. Jonathan explicitly requested
a four-node, 48-hour `standard-g` development allocation on 20 December
(submitted as `24638853`); schedule disjoint bounded steps within it. The existing
`dev-g` smoke allocation may finish during this transition, then release it.
Refresh scheduler state rather than treating these job IDs as live observations.
Measure Prelude 9B/64K
capacity with the proposed ZeRO-3 profile; any changed context or strategy is an
explicit experiment. The prior overnight pause and cancelled allocation 24590510
remain historical evidence; their incomplete trial is not a new success.

Remove tiny prototype input/output caps from actual training workflows. Keep
bounded test fixtures and explicit user-selected subsets. Stream data and evidence
rather than replacing arbitrary limits with larger ones. Scientific settings
such as context length remain explicit; execution budgets belong to the site.

Push incremental, coherent commits to `codex/prelude-reference-hub` so Jonathan
can inspect the latest tested version. Preserve main and prelude-sft-v0.1. This
reference replaces the old hub only on its own branch; the separate devtest
rehearsal still follows satisfactory acceptance. Publish no models, datasets,
private runtime artifacts or unrelated changes.

Keep authoring small and errors actionable. Prefer pure domain functions and
explicit ports with filesystem, subprocess, training, and evaluation adapters.
No central service, workflow framework, hidden shell defaults, or deep config
inheritance. A shim must cross the same boundary and emit the same evidence as
its real adapter, with simulation permanently visible. Never turn unknown into
success or simulated results into scientific evidence.

The primary agent plans and integrates; Sol implements in isolated Git worktrees;
only actual Opus 5.5 high performs current correctness, documentation and
accessibility review. Preserve historical Gemini 4 Neon reviews and their
attribution. Review against the spec, then act as a new human and an agent using
the CLI. Preserve review findings and
their disposition. Refresh relevant live upstream state before using it; record
exact commits and distinguish observed bugs from hypotheses.

Keep local infrastructure/private collaboration context and restricted source
data out of Git. Synthetic fixtures may be committed. Real dataset subsets go
in ignored storage with provenance and access conditions. Every considered
Prelude dataset must have an inventory entry, a bounded sampling outcome, and
an explicit unsupported/access failure where appropriate.

Run focused tests while developing and the complete CPU qualification before
claiming completion. Maintain contract-to-test traceability and 100% statement
and branch coverage on first-party Python. Do not hide untested code with
coverage exclusions or label upstream/GPU integrations qualified from shims.

Track confirmed bugs, missing capabilities, environment qualification failures and
scientific decisions separately. Domain fixes belong in their owning native
repositories; the Hub retains concise issue/evidence links and tested pins.
With Jonathan's confirmation, use GitHub issues for open research questions,
follow-up work and live task status. Report proposed follow-ups to Jonathan in chat
while awaiting publication confirmation. Do not maintain a parallel backlog in
Markdown. Keep settled decisions
and reproducible run evidence in Git, linked to the relevant issue or PR.
Existing reconstruction patches are temporary integration artifacts, each with
an owner and removal plan, not a permanent Hub fork of native algorithms.
