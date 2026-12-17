# Working on the post-training hub

Delivery update, 17 December: push incremental, coherent commits to
`codex/prelude-reference-hub` as work proceeds so the user can inspect the latest
version. This supersedes waiting for final acceptance before updating that
branch. Keep qualification status honest; preserve main and prelude-sft-v0.1.
The separate devtest rehearsal still follows satisfactory acceptance.
The user subsequently authorized beginning LUMI testing now, including one owned
allocation under project 1516 and writes only in a dedicated subdirectory of the
existing user scratch home. See NORTH_STAR.md for the updated sequencing.
The later explicit request also authorizes a two-node LUMI training allocation
after the one-node path is solid. Keep at most one owned allocation active;
the earlier single-node restriction does not apply to this next qualification.
Current authorization, 17 December: the user explicitly resumed LUMI work.
Refresh live access, site state and prepared inputs, then qualify two physical
nodes with bounded training and retained evidence. Keep allocation ownership
centralized and at most one owned allocation active; release it after testing.

Read `NORTH_STAR.md`, `docs/SPEC.md`, and `docs/PROGRESS.md` when starting or
reorienting. This reference was developed independently and replaces the old hub
on its own branch. The initial CPU-only restriction was superseded on 17 December
2026: the user explicitly authorized reserving one TensorWave node through Slurm
and using actual GPUs to qualify the workflow. Keep that work within one owned
allocation, use bounded datasets and release resources when finished. Do not
alter other users' jobs or download full datasets. TensorWave-specific settings
belong in a separate execution-site template; LUMI is the next intended site.
The user subsequently authorized a new replacement branch pushed to
OpenEuroLLM/post-training-hub after full workflow acceptance; preserve main and
prelude-sft-v0.1. No artifact/dataset/model uploads or unrelated publication.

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
