# Execution sites and application boundaries

Decision, 17 December 2026: keep one shared Slurm execution adapter, configured
through explicit site bindings. TensorWave and a future LUMI binding use the same
scientific workflow and worker interfaces. This decision does not qualify a site;
LUMI work follows reliable current TensorWave and agent acceptance. See
[GPU_WORKFLOW.md](GPU_WORKFLOW.md) for usage and [PROGRESS.md](PROGRESS.md) for
qualification status.

## Ownership

The ports and service-layer lessons of *Architecture Patterns with Python* apply
at the boundaries where behavior changes. The hub needs ordinary Python
composition and versioned data contracts, without a workflow framework or a
registry of cluster subclasses.

| Concern | Owner and representation | What is pinned |
|---|---|---|
| Data, supervision, model, recipe and evaluation protocol | Authored scientific config resolved by planning and freezing | Immutable scientific lock and its dependencies |
| Training/evaluation behavior and numerical runtime | Framework adapter, its descriptor, and model runtime | Versioned implementation, command/script identity, exact worker packages, dtype, model/tokenizer/template content |
| Scheduler, placement and worker environment | `Site`: work/storage roots, resource defaults, partition/account/QoS, modules, container/binds and environment | Site identity in run requests and execution receipts; outside the scientific lock |
| Existing allocation | Explicit runtime `--allocation` | Observed scheduler ownership, allocation and step identity in receipts |
| Worker invocation | Adapter constructs `JobSpec` | Argv, attempt directory, explicit environment, resources, timeout, inputs and output contract |
| Launch, wait and cancellation | `ExecutionBackend.run(JobSpec)`; one `SlurmAllocationBackend` | Submitted/effective command, scheduler observations, exit state and logs |
| Acceptance and publication | Application service plus artifact store | Independently validated immutable results; failed attempts remain inspectable |

Moving retained files changes their locators, not their identities. Moving sites
with the same pinned adapter and numerical runtime preserves a scientific lock.
Changing worker packages, model bytes, dtype or scientific configuration requires
new scientific identity; placing a different environment in a container does not
make that change disappear. Container paths are operational locators, and a site
template alone is never proof of reproducible image contents or numerical behavior.

Site resource values are defaults. A worker's required device count and resources
belong in its job request; the backend checks the resolved request against the
actual allocation. Parent-allocation capacity and observed step resources remain
separate facts. The artifact store is selected by `--state`; `Site.storage_root`
currently records a site binding and does not relocate that store automatically.

## Current implementation and the next small change

`execution.py` already contains the scheduler-independent `JobSpec` port and the
shared allocation backend. Dispatch uses scheduler kinds (`local`, `slurm-shim`,
`slurm`), never cluster names. The real backend validates one owned running node,
checks step identity, and cancels only its own step. Allocation creation and release
remain the caller's responsibility.

Backend construction is still duplicated in `Hub.run` and `observation.evaluate`;
the command adapters construct the local/shim fallback. The next small code cleanup
is one composition helper that selects a backend from `(site, allocation_id)` and
passes it through the existing port. Centralize site serialization alongside it,
preserving existing site identities and the rule that absent optional defaults do
not change old identities. These are planned cleanups, not new public interfaces
implemented by this document.

Keep the existing render-only batch script and CPU `slurm-shim` behavior stable.
They are not qualification of the allocation backend. Its offline contract tests
already execute the production `render_slurm_step` script with fake scheduler
commands, including allocation observations and cancellation. Add new site-neutral
behavior and regression cases at that boundary, avoiding duplicate fixes to two
launch paths. Only extract shared rendering helpers when a concrete repeated
change needs them.

The in-memory process registry is not durable orchestration. Controller death can
leave a step running until scheduler cleanup or its time limit; safe reconciliation
must identify the owned step before cancellation. Do not turn an absent terminal
receipt into success or launch repeated retries without inspecting the allocation.

## Developing another site or worker

Keep the daily researcher loop stable: inspect, vary one choice, plan, freeze,
run/resume/fork, evaluate, compare and hand off verified evidence. Site setup is a
separate maintainer task; commit reusable templates and reproducible image/overlay
recipes, while filled private bindings remain outside Git.

For a second site, first discover its existing project images, client tools,
accounting and filesystem conventions. Use a container plus reproducible overlay
when appropriate. Controller Slurm-client environment, container launch paths,
mount syntax and GPU observation conventions are specific portability questions
to verify after the current acceptance gate. Extend the single adapter only for
demonstrated differences; do not anticipate them with arbitrary shell hooks,
per-cluster pipelines, a scheduler dialect hierarchy or multi-node support.

A second real training framework may expose a separate pressure: services currently
bind native checkpoints through the GPU adapter. Introduce explicit capabilities
only when another implementation demonstrates a different contract. The
`simulation` flag describes evidence; it is not a durable framework type system.

Changes to configuration or receipt meaning need explicit schema/adapter versions,
compatibility fixtures and a migration or rejection path. Keep filesystem
publication and short recommendation updates as the existing transaction
boundaries; a generic unit-of-work abstraction around a long GPU job would not make
the scheduler and artifact store atomic. Focused CPU contract tests protect these
boundaries, while bounded live site runs and independent evidence verification
establish their actual qualification.
