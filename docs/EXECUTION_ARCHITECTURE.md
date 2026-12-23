# Execution sites and application boundaries

Decision, 17 December 2026: keep one shared Slurm execution adapter, configured
through explicit site bindings. TensorWave and LUMI bindings use the same
scientific workflow and worker interfaces. A site template does not qualify a runtime. See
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

Site resource values are defaults. `nodes` defaults to one; `cpus`, `gpus` and
`memory_mb` describe each node. A worker's required device count and resources
belong in its job request; the backend checks the resolved request against the
actual allocation. Parent-allocation capacity and observed step resources remain
separate facts. The artifact store is selected by `--state`; `Site.storage_root`
currently records a site binding and does not relocate that store automatically.

Shared `Site` configurations can add read-only container overlays:

```yaml
container: /shared/containers/evaluation.sif
container_overlays:
  - /shared/containers/eval-overlay-gzip.squashfs:ro
```

Use absolute cluster paths with an explicit `:ro` suffix. Both Slurm launch paths
pass each overlay to Apptainer or Singularity in the listed order. Paths need not
exist on the authoring machine; the runtime checks them on the worker. Nonempty
overlays contribute to site identity, including their order; omitting the field
preserves existing identities. Retain image and overlay content hashes with
runtime qualification, since a path alone cannot identify its contents. This
field belongs to the shared `Site` schema; native SFT execution bindings do not
yet expose overlays.

## Current implementation and the next small change

`execution.py` already contains the scheduler-independent `JobSpec` port and the
shared allocation backend. Dispatch uses scheduler kinds (`local`, `slurm-shim`,
`slurm`), never cluster names. The real backend validates an owned running allocation,
starts one task per requested node, checks each node's step identity, and cancels
only its own step. Multi-node behavior has local process-boundary tests; actual
execution across two HPC nodes remains pending. Allocation creation and release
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

## Multiple nodes and terminal evidence

Use the same site and job contracts for multiple nodes:

```yaml
resources:
  nodes: 2
  cpus: 7
  gpus: 1
  memory_mb: 65536
```

This starts one task on each of two nodes, each with seven CPUs, one GPU and the
specified memory request. A native training launcher may start several GPU ranks
inside each task. The execution adapter does not start a second Accelerate,
DeepSpeed or container layer around a producer-owned launcher.

The adapter expands the allocated hostnames and retains a separate observation
for every worker. It rejects missing workers, duplicate physical hosts, mixed
steps or restart generations, wrong rank placement and mismatched resources.
GPU identifiers are local to each node; GPU `0` on two hosts counts as two
allocated devices. Requested capacity is never substituted for observed capacity.
Existing one-node receipt shapes and omitted-default site identities remain
compatible. CPU shims and the render-only batch helper remain single-node;
multi-node contract tests execute the real step script under a fake scheduler.

`backend.wait(job_id)` observes process completion. A native continuation that
needs proof that remote workers have drained then calls
`backend.terminal_step(job_id)`. That read-only operation retains exact step
accounting, expanded hostnames and process-tracking configuration, and returns a
versioned terminal certificate. It does not mutate the earlier process receipt.

`backend.wait_terminal_step(job_id)` adds a bounded accounting observation window:
60 seconds with 2-second intervals by default, with each control command capped
by the remaining time. Prime-RL run and postrun use this method. It only retries
empty accounting or an exact, otherwise verified step whose end time is absent
or state is still `RUNNING`/`COMPLETING`. Malformed records, command failures,
identity/resource disagreement and unqualified process tracking fail immediately.
Every attempt keeps command argv/status/stdout/stderr in its own directory;
the enclosing observation record retains the unchanged process receipt and all
attempt outcomes. A command timeout that exhausts this shared window means
observation expiry; a command failure before the deadline is permanent. Expiry
leaves terminal validation incomplete even if accounting already reports a
terminal state, and retains runtime failure attribution.
The observation window is separate from worker execution time; reserve it and
the remaining evidence work in the controller's allocation margin.

Later `terminal_from_receipt` observation is diagnostic only. It never clears
Hub `failure.json` or re-admits a failed attempt. A failed training run still
requires a fresh preparation; a failed postrun requires a fresh output directory.
For a diagnostic observation, use the original profile/site, its controller
environment, the allocation identity in the saved process receipt, and a fresh
output directory under that site's work root:

```python
import json
from pathlib import Path
from prelude_hub.execution import Site, SlurmAllocationBackend

profile_path = Path("/retained/runtime-profile.json")
profile = json.loads(profile_path.read_text())
site = Site.from_dict(profile["site"], base=profile_path.parent)
receipt = json.loads(Path("/retained/receipt.json").read_text())
backend = SlurmAllocationBackend(
    site, receipt["scheduler"]["allocation_id"],
    controller_environment=profile["controller_environment"],
)
terminal = backend.terminal_from_receipt(
    receipt, site.work_root / "fresh-diagnostic-observation",
)
```

Missing or delayed accounting is not success: retain the process result and retry
**the observation**, without relaunching the worker. The current certificate
profile requires `proctrack/cgroup`; another process-tracking mechanism needs its
own lifecycle qualification. Native collection additionally checks per-node
start/exit records and its attempt identity. Scheduler observations establish
lifecycle facts, not model quality or full numerical equivalence.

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
per-cluster pipelines or a scheduler dialect hierarchy.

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
