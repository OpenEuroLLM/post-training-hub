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
Execute it through an owned single-node scheduler step with **one task** and its
declared GPU count. The command holds a per-run `flock` lease across native
execution; preparation and collection use the same lock. Do not remove that
wrapper or add another container or Accelerate launcher. Qualify filesystem
locking on each site before relying on concurrent use.
Each command is single-use; a newer prepared continuation invalidates older
queued commands. Exit codes 73–75 record an ownership or attempt refusal.

The current input adapter retains the 1–100 conversation / 2 MB subset limit.
Native batch sizes, packing and one-node multi-GPU strategies are accepted by
the producer; each runtime/strategy still needs its own qualification. Multi-node
execution is outside the current public lease profile.

## Resume and collect

For an interrupted native run, prepare a new handoff with `continuation: resume`
and `resume_handoff: /path/to/latest-handoff` in the bindings. Keep the authored
recipe, input assets, asset locations and site unchanged. The producer validates continuation
against its frozen configuration and decides which complete checkpoint to load.
The original handoff and each attempt's launch/environment bytes remain retained.

Only one active execution attempt may own a native run directory. The prepared
command and preparation/collection locks enforce this on a qualified filesystem.
Upstream preparation itself is not a distributed lease service. Increasing checkpoint counters alone does not prove
correct optimizer-state restoration. Use the native resume checks in qualification.

After each attempt stops, collect before resuming:

```bash
uv run hub campaign collect /path/to/handoff --output /path/to/new-collection \
  --execution-receipt /path/to/attempt-process-result.json
```

The controller's process result binds the handoff ID, run directory and actual
exit code. Retain its scheduler records alongside it. Missing process evidence
leaves collection partial; a user-authored success value is not authenticated
proof. A successful collection with process evidence unlocks preparation of the
next attempt, including after failure or refusal. Collection retains cumulative
run outputs and names the attempt separately; old run-level receipts are ignored
for version 2. Collecting holds the run lock while hashing its outputs, so finish
collection before queueing the continuation. Existing version 1 handoffs and
their collector remain readable.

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
