# Working on the post-training hub

Read `NORTH_STAR.md`, `docs/SPEC.md`, and `docs/PROGRESS.md` when starting or
reorienting. Current instructions below supersede historical execution permissions
recorded in progress notes or inherited chat history.

**Current execution status, 17 December evening: LOCAL WORK ONLY.** Jonathan
stopped LUMI for the night. Owned allocation 24590510 is cancelled and the queue
is empty. His later request is to prepare locally for a full real-scale Prelude
training test **in the morning**; it does not restart LUMI tonight. No SSH probes,
allocations or GPU work until he explicitly resumes it. Retain the interrupted
new-interface trial as incomplete.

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

Use parallel implementation/review agents with separate file ownership or Git
worktrees. Review against the spec, then act as a new human and an agent using
the CLI. Include Opus 5.5 high and Gemini 4 Neon high reviews. Preserve review
findings and their disposition. Refresh relevant live upstream state before
using it; record exact commits and distinguish observed bugs from hypotheses.

Keep local infrastructure/private collaboration context and restricted source
data out of Git. Synthetic fixtures may be committed. Real dataset subsets go
in ignored storage with provenance and access conditions. Every considered
Prelude dataset must have an inventory entry, a bounded sampling outcome, and
an explicit unsupported/access failure where appropriate.

Run focused tests while developing and the complete CPU qualification before
claiming completion. Maintain contract-to-test traceability and 100% statement
and branch coverage on first-party Python. Do not hide untested code with
coverage exclusions or label upstream/GPU integrations qualified from shims.
