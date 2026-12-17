# Execution architecture review, 17 December 2026

Opus 5.5 high and Gemini 4 Neon high independently reviewed a captured source
snapshot from `d4833d2731268bef17ae36045ba79066fda6b663`. Both completed through
their native clients. Opus assessed correctness and ownership boundaries;
Gemini assessed architecture and the human entry documents. These were static
reviews with supplied source, without scheduler execution or new test runs.

The source manifest SHA256 is
`4b7754c0f227641b934a1978f8217e53a0a8e7222f8644dd872c546f93a63cb4`.
Original prompts, outputs and provider metadata remain in retained private review
evidence. The coordinator checked findings against the live code and existing
tests before recording these dispositions. This record covers architecture;
the separate checkpoint-verification optimization has its own review.

Both reviewers recommend retaining one shared Slurm backend with explicit site
bindings and avoiding per-cluster subclasses or a workflow framework.
[EXECUTION_ARCHITECTURE.md](../EXECUTION_ARCHITECTURE.md) records the boundary and
distinguishes the existing implementation from proposed small cleanups. No LUMI
behavior was observed or qualified by this work.

| Finding | Disposition |
|---|---|
| Backend selection and site serialization are duplicated across training and observational evaluation. | Accepted. Documented one small composition helper and centralized serialization as the next cleanup; no Python refactor in this docs change. Existing site identities must remain compatible. |
| The legacy batch-rendering shim differs from the real allocation step renderer. | Confirmed distinction; narrowed the reviewer's proposed remedy. Existing `tests/test_execution_gpu_slurm.py` already executes the real backend and renderer using fake `scontrol`, `srun` and `scancel`. Keep that as the production-boundary regression suite. A wholesale shim rewrite is not required by this review. |
| Loss of the controller can outlive its in-memory process registry. | Accepted as a recovery limitation. A durable pending-step record and step-specific reconciliation are a possible future remedy, not implemented or validated here. Existing scheduler time limits and step-only cancellation remain; missing receipts never mean success. |
| A future real framework would require services to change their current native-checkpoint binding. | Accepted as a future pressure. Defer capability machinery until a second real implementation provides concrete requirements. |
| Controller client paths, host/container environment, mount syntax and GPU observation conventions can differ between sites. | Accepted as discovery questions. No claim that a particular difference exists on LUMI. Keep the current site gate and make only demonstrated changes to the shared backend. |
| `ADAPTERS.md` says all real adapters are rejected and all Python commands bind the controller interpreter. | Fixed. The document now distinguishes simulated interpreter binding from worker resolution and describes the explicit real GPU adapters. |
| `COLLABORATION.md` says no CLI operation uses GPUs or submits real scheduler work, and does not distinguish reusable templates from private filled bindings. | Fixed. The local handoff boundary is separate from opt-in real steps, and private bindings stay outside Git. |
| Observational wrappers hardcode `simulation: true` while their worker bundle may be real. | Rejected as a defect in this scope. Validators deliberately retain outer synthetic/workflow scope and independently validate the producer's simulation flag; GPU execution does not establish scientific evidence. Changing this flag would require an explicit evidence-contract change. |
| Small receipt details, such as backend naming from job identifiers and inline logs, may become awkward as the system grows. | Retained as nonblocking maintenance observations. No speculative storage or process framework added. |

Gemini's editorial judgment is to put the researcher command loop before one-time
site/model setup in the GPU guide, move qualification-harness internals and detailed
status tables to maintainer references, and give the README one qualification-status
link. It also recommends shortening the README's concept explanations and moving
sample-count/audit details out of the entry path. These edits are now applied in README.md and GPU_WORKFLOW.md. The bounded
qualification harness remains in qualification/gpu/README.md, optional WP3
packaging details are in ADAPTERS.md, and the entry guides link to PROGRESS.md
for current results instead of repeating commit-specific status tables.

The docs change was checked against the source and existing scheduler contract
tests, and `git diff --check` passed. It changes no worker, scientific identity,
execution behavior or qualification outcome.
