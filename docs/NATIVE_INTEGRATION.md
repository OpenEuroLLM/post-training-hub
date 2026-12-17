# Native training integration

The campaign front door delegates preparation, configuration validation, source
freezing and launch rendering to `OpenEuroLLM/post-training`. The native launcher
owns the container and Accelerate/DeepSpeed/FSDP processes. The site adapter owns
the outer scheduler step and its observed execution record.

Scientific settings live in
[`models/prelude/next/configs/sft-native.yaml`](../models/prelude/next/configs/sft-native.yaml).
The adjacent training plan names that file and the producer revision. Native
configuration remains native; `campaign check` checks references, and the actual
producer validates its schema during preparation. The bounded adapter binds
model/tokenizer paths and the sole weight-1 dataset from the binding file; it
rejects competing input-path/dataset/template fields in the scientific recipe
instead of silently replacing them.

## Prepare and run

Copy [`examples/bindings/prelude-local.yaml`](../examples/bindings/prelude-local.yaml)
outside Git. Version 2 adds a `site_config` pointing to a native YAML containing
only `container` and `slurm` settings. See the
[LUMI example](../clusters/lumi-native.yaml.example). The image and environment
file must exist locally, as must the model, tokenizer and conversational subset.
Run preparation in a Python environment with the producer's CPU dependencies;
`native_python` can name another absolute interpreter path. No scheduler job or
model download is started by preparation. Set `simulation: true` in bindings for
synthetic fixtures; resumed handoffs preserve that marker. Omitting it leaves
source classification unknown.
Use paths without spaces or shell metacharacters: the pinned native shell
renderer cannot safely represent those yet. Preparation returns resolved paths.

```bash
uv run hub campaign prepare models/prelude/next/campaign.yaml \
  --bindings /path/to/private/bindings.yaml --output /path/to/new-handoff
```

The handoff retains the request, prepared rows, token/mask reference, resolved
native config and an attempt-specific `native-launch/launch.sh` and `launch.env`.
`command.json` describes the native command and its separate working directory.
Execute it through one owned scheduler step with the declared node count,
**one task per node**, and the declared GPUs per node. The retained worker guard
holds a shared run lock on every node while its native launcher runs; preparation
and collection take that lock exclusively. Keep the guard and use a single
container/Accelerate launcher. Qualify shared-filesystem locking on each site.
Each node may enter an attempt once, and every node must belong to the same
scheduler step and restart. A newer continuation invalidates old queued commands.

The current input adapter retains the 1–100 conversation / 2 MB subset limit.
Native batch sizes, packing and one-node multi-GPU strategies are accepted by
the producer; each runtime/strategy still needs its own qualification. The
multi-node guard and scheduler integration currently have local subprocess and
fake-scheduler tests. Actual two-node LUMI qualification is pending; LUMI work
is paused until the user resumes it.

## Resume and collect

For an interrupted native run, prepare a new handoff with `continuation: resume`
and `resume_handoff: /path/to/latest-handoff` in the bindings. Keep the authored
recipe, input assets, asset locations and site unchanged. The producer validates continuation
against its frozen configuration and decides which complete checkpoint to load.
The original handoff and each attempt's launch/environment bytes remain retained.

The current attempt owns the native run directory across all its worker nodes.
Never delete or replace its lock or generated claim files. Increasing checkpoint
counters alone does not prove correct optimizer-state restoration; use the native
resume checks in qualification.

After each attempt stops, collect before resuming:

```bash
uv run hub campaign collect /path/to/handoff --output /path/to/new-collection \
  --execution-receipt /path/to/attempt-process-result.json
```

The controller's version 3 process result binds the handoff, run, exit code and
terminal scheduler observation. After `backend.wait(job_id)`, call
`backend.terminal_step(job_id)` and retain its observation as `scheduler` in the
process result. This explicitly checks the step's end, exit status, restart,
hosts and qualified `proctrack/cgroup` setting. If accounting is delayed, repeat
the observation; do not launch the job again.

Collection compares that observation with each node's recorded start and exit.
All nodes and the step must complete successfully before it reports completion.
Missing terminal evidence cannot unlock a continuation. A terminal failed-step
collection does unlock a new attempt, preserving the failure. Retain the full
scheduler receipt and observations alongside the compact process result.
User-authored receipts provide integrity checks, not authenticated proof.

Run outputs are cumulative, while process and node evidence identify this
attempt. Old run-level receipts are ignored for version 2. Collection holds the
run lock while hashing its outputs, so finish it before queueing the continuation.
Older handoffs remain readable; the new guarded profile requires terminal-step
evidence for resume. The earlier one-node GPU results remain attached to their
original code revisions.

## Pending upstream changes

The adapter exports the clean pinned upstream source and applies the packaged
[`post-training-native-handoff.patch`](../src/prelude_hub/integration_patches/post-training-native-handoff.patch).
The original checkout is unchanged. The patch, exported source and exact frozen
source executed by the producer are hashed and cross-checked in the handoff.
Collection reports any frozen-source mismatch. This is an explicit local integration patch, not a
claim that these features have merged upstream.

The patch adds pinned external templates; an optional preparation reference
checked against the actual native trainer dataset and TRL collator before any
update; selectable Singularity/Apptainer and CUDA/ROCm flags; explicit plain DDP
selection; and per-attempt native launch directories. Native preprocessing checks
preserve the declared assistant-prefix policy, including packed example boundaries.
See [upstream gaps](UPSTREAM_GAPS.md) for ownership and disposition.

CPU qualification invokes the actual upstream preparer and constructs a tiny
native SFTTrainer with unpacked and packed multilingual/tool fixtures. It checks
exact tokens, masks and labels without performing optimizer updates. Site and
distributed runtime evidence remains separate from this CPU check.
