# Native training integration

Both `hub sft` (the standalone default) and `hub campaign` (the existing campaign entrypoint) delegate preparation, configuration validation, source freezing, and launch rendering to the same `OpenEuroLLM/post-training` native service. The native launcher owns the container and Accelerate/DeepSpeed/FSDP processes; the site adapter owns the outer scheduler step and its observed execution record.

For everyday work, use [`./hub sft run`](../models/prelude/next/README.md) with
an existing allocation and private [cluster profile](CLUSTER_SETUP.md). It owns
the steps described below, including retained process and scheduler receipts.
`status` shows saved progress and live log paths; `finish` retries accounting and
collection without retraining; `resume` creates a new attempt using the frozen
parent. The remaining sections describe the advanced handoff protocol.

## Authored inputs

For the standalone SFT path, a run directory (for example [`models/prelude/next/sft/baseline/`](../models/prelude/next/sft/baseline/run.yaml)) contains three self-contained sibling files with no extra `training_plan` wrapper:

- [`run.yaml`](../models/prelude/next/sft/baseline/run.yaml): `schema_version: 1`, `kind: sft_run`, `name`, `model` ref, `owner` repository/revision, and `native_config` ref. References must stay within the run directory.
- [`model.yaml`](../models/prelude/next/sft/baseline/model.yaml): base model, tokenizer, and chat template pins.
- [`train.yaml`](../models/prelude/next/sft/baseline/train.yaml): native `OpenEuroLLM/post-training` YAML (currently a two-step SFT recipe).

`hub sft check` validates these three files without bindings, downloads, or runtime state. During preparation, the native producer validates its own schema and defaults. The adapter binds model/tokenizer paths and the sole weight-1 dataset from the binding file, rejecting competing input-path/dataset/template fields in the scientific recipe instead of silently replacing them.

The legacy [`models/prelude/next/campaign.yaml`](../models/prelude/next/campaign.yaml) entrypoint and its [`configs/sft-native.yaml`](../models/prelude/next/configs/sft-native.yaml) remain supported unchanged through `hub campaign check/prepare/collect`.

## Prepare and run

Copy [`examples/bindings/prelude-local.yaml`](../examples/bindings/prelude-local.yaml) outside Git. Version 2 bindings are unchanged and include `site_config` pointing to a native YAML containing only `container` and `slurm` settings (see the [LUMI example](../clusters/lumi-native.yaml.example)). The image, environment file, model, tokenizer, and conversational data must exist locally: `.jsonl`, or for native TRL, `.parquet` / `*.sources.json` and its listed members.

Run preparation in a Python environment with the producer's CPU dependencies (`native_python` can name another absolute interpreter path). Preparation does not start scheduler jobs or download assets. Set `simulation: true` in bindings for synthetic fixtures; resumed handoffs preserve that marker (omitting it leaves source classification unknown). Use paths without spaces or shell metacharacters, as the pinned native shell renderer cannot safely represent them yet.

```bash
uv run hub sft prepare models/prelude/next/sft/baseline/run.yaml \
  --bindings /path/to/private/bindings.yaml \
  --output /path/to/fresh-handoff
```

(`hub campaign prepare models/prelude/next/campaign.yaml ...` calls the same service.)

The handoff retains the request, prepared rows, token/mask reference, input hashes, resolved native config, and an attempt-specific `native-launch/launch.sh` and `launch.env`. `command.json` records the exact `argv` and separate `cwd` execution contract.

Execute that command through one owned scheduler step with the declared node count, **one task per node**, and the declared GPUs per node. The retained worker guard holds a shared run lock on every node while its native launcher runs; preparation and collection take that lock exclusively. Keep the guard and use a single container/Accelerate launcher. Qualify shared-filesystem locking on each site. Each node may enter an attempt once, and every node must belong to the same scheduler step and restart. A newer continuation invalidates old queued commands.

The native input adapter streams JSONL, canonical records, assistant-prefix exports and exact token/mask references. It has no fixed source-byte or row-count ceiling. A disk-backed index preserves global row identity and duplicate-ID checks. The version 2 preparation reference names a pinned JSONL sidecar; the native consumer compares exact token/mask sequences and duplicate multiplicities on disk before updates. Multi-assistant/tool supervision is preserved; context length remains a scientific setting. Legacy inline references remain readable. Native batch sizes, packing, and one-node multi-GPU strategies are accepted by the producer; each runtime/strategy still needs its own qualification. The [bounded two-node LUMI trial](../qualification/lumi/two_node/RESULTS.md) passed actual native training, interruption/continuation, checkpoint checks and native evaluation. A separate two-host shim test qualified shared locks and duplicate rejection. Full-corpus/release readiness, large-model performance and exact RNG/sampler restoration remain separate.

## Local checkpoint content pins

Remote models keep the existing schema-1 `model.yaml` repository/revision
contract. A local training export may instead use model schema 2:

```yaml
schema_version: 2
kind: model
checkpoint:
  inventory_sha256: sha256:<64 lowercase hexadecimal characters>
tokenizer:
  repository: <tokenizer repository>
  revision: <immutable 40-character revision>
chat_template:
  repository: <template repository>
  revision: <immutable 40-character revision>
  path: <repository-relative template file>
  sha256: <64 lowercase hexadecimal characters>
```

`inventory_sha256` is `digest(campaign._inventory(export_directory))`: SHA256
of canonical JSON mapping every relative file path to its byte count and SHA256.
Use an accepted, immutable inference export as the directory, and keep its path
in private bindings as `model_path`. Both native TRL and Megatron preparation
verify the complete inventory before data preparation and reject symlinks inside
the export. The bound root may use a site alias, which is resolved first. A changed, added or removed
file requires a new descriptor pin and fresh run; uploading the model or inventing
a remote revision is unnecessary. This identifies serialized bytes and does not
qualify model loadability, configuration fidelity or checkpoint ancestry.
See the [v3 authoring example](../models/prelude/next/sft/2026-12-22-v3-repeat/README.md)
for the exact inventory command and independent cooldown-parent bindings.

## Resume and collect

A **run** owns its native configuration and inputs; an **attempt** is one execution.

For an interrupted native run, collect the stopped attempt first, then prepare a fresh handoff with `continuation: resume` and `resume_handoff: /path/to/latest-handoff` in the bindings. Keep the standalone run's three files, input assets, asset locations, and site unchanged. Resume checks those authored files and the pinned data, model, producer, integration patch and site; changes to external campaign notes do not block it. If you change scientific settings or start from a new weights parent, create a new run instead.

The producer validates continuation against its frozen configuration and decides which complete checkpoint to load. The original handoff and each attempt's launch/environment bytes remain retained. The current attempt owns the native run directory across all its worker nodes—never delete or replace its lock or generated claim files. Increasing checkpoint counters alone does not prove correct optimizer-state restoration; actual native runtime restoration is qualified separately.

After each attempt terminates, collect before resuming:

```bash
uv run hub sft collect /path/to/fresh-handoff \
  --output /path/to/fresh-evidence \
  --execution-receipt /path/to/attempt-process-result.json
```

(`hub campaign collect` calls the same collector. Collected checkpoints are evaluated independently by `oellm-eval`; `hub campaign collect-eval` remains supported.)

The controller's version 3 process result binds the handoff, run, exit code, and terminal scheduler observation. After `backend.wait(job_id)`, call `backend.terminal_step(job_id)` and retain its observation as `scheduler` in the process result. This explicitly checks the step's end, exit status, restart, hosts, and qualified `proctrack/cgroup` setting. If accounting is delayed, repeat the observation; do not launch the job again.

For an epoch recipe (`training.max_steps: null`), collection joins the final
Trainer checkpoint's resolved positive `max_steps` to its `global_step`, verifies
its `num_train_epochs` and final epoch against the authored epoch budget, and
requires the final training metric epoch to agree. Missing or earlier Trainer
state remains partial even when an inference export exists. This adds no data
consumption or resume qualification claim; fixed-step completion is unchanged.

Collection compares that observation with each node's recorded start and exit. All nodes and the step must complete successfully before it reports completion. Missing terminal evidence cannot unlock a continuation. A terminal failed-step collection does unlock a new attempt, preserving the failure. Retain the full scheduler receipt and observations alongside the compact process result. User-authored receipts provide integrity checks, not authenticated proof.

Run outputs are cumulative, while process and node evidence identify this attempt. Old run-level receipts are ignored for version 2. Collection holds the run lock while hashing its outputs, so finish it before queueing the continuation. Older handoffs remain readable; the new guarded profile requires terminal-step evidence for resume. Earlier one-node GPU results remain attached to their original code revisions.

## Pending upstream changes

The adapter exports the clean pinned upstream source and applies the packaged [`post-training-native-handoff.patch`](../src/prelude_hub/integration_patches/post-training-native-handoff.patch). The original checkout is unchanged. The patch, exported source, and exact frozen source executed by the producer are hashed and cross-checked in the handoff. Collection reports any frozen-source mismatch. This is an explicit local integration patch, not a claim that these features have merged upstream.

The patch adds pinned external templates; an optional preparation reference checked against the actual native trainer dataset and TRL collator before any update; selectable Singularity/Apptainer and CUDA/ROCm flags; explicit plain DDP selection; and per-attempt native launch directories. Native preprocessing checks preserve the declared assistant-prefix policy, including packed example boundaries. See [upstream gaps](UPSTREAM_GAPS.md) for ownership and disposition.

CPU qualification invokes the actual upstream preparer and constructs a tiny native `SFTTrainer` with unpacked and packed multilingual/tool fixtures, checking exact tokens, masks, and labels without performing optimizer updates. Site and distributed runtime evidence remains separate from this CPU check.

## Evidence at training scale

Training collection schema 2 retains the complete native control files and logs
without a file-count or byte-size cutoff. Checkpoint summaries omit inline
`trainer_state.log_history`; `trainer_history` holds its entry count and final
entry, while `trainer_state_file` names the complete raw state relative to its
originating collection with its byte count and SHA-256. Existing schema 1
collections remain readable by evaluation. JSONL evaluation samples and Trainer
histories are parsed incrementally; memory still depends on the largest record
and non-history state metadata. A compact summary never replaces the raw evidence.

Status is a saved-result query: it checks metadata and collection identity without
rehashing whole datasets. Run, resume and unfinished collection verify payloads
at their execution boundaries. Step durations use the explicit native site wall
time, with no separate five-/ten-minute or 24-hour hub ceiling. Small fixtures
remain qualification inputs, not a training-admission policy.

## Optional native communication check

The [communication CLI](SFT_COMMUNICATION.md) reconstructs six native workers from
[`megatron-prelude-communication.json`](../src/prelude_hub/integration_patches/megatron-prelude-communication.json).
Four helpers are copied unchanged from the authenticated training handoff; the
separate addition patch supplies only `prelude_sft_communication.py` and
`prelude_communication_runtime.py`, matching native commit
`91aaf187d1bc6069238247f6c9b57145dfe2ed36`. All six blobs and patch bytes are pinned.
Parent verification preserves the native inventory's confined source symlinks
and excludes the mutable `run` tree before traversal.
The original training producer `6249c348d864012cd33dde23f62f658cf7667bda`, training
owner `74d1dcff4bd53ba33b0f2747f9c12c0e809eaf60` and historical handoff patch remain
unchanged. The native correction accepts the shared adapter's flat single-node
receipt without fabricating multinode fields; terminal identity/outcome and
resource validation retain their native ordering.

Native SFT maintainers own these workers; Jonathan Burdge owns the temporary Hub
integration. Remove the reconstruction patch when a released native producer
packages the workers, retaining old pins for existing checks. Native algorithm
changes belong in the owner repository. Local CPU contract validation does not
qualify the new front door on a real site or transfer earlier runtime acceptance
to this source revision.

## Frozen original-occurrence thinking conditioning

Enabled thinking conditioning uses the offline freezer from the pinned native
producer exported with the packaged local integration patch (not yet merged upstream).
It applies the native source transform to retained raw original rows, excludes empty
transformed messages, and samples reasoning occurrences with the historical policy
(`round(count * (1-p))`, `Random(data.seed).sample`). The supported handoff represents
one dataset entry; ordinary native multi-entry sampling still uses seed + entry index.
This happens **before assistant-prefix expansion**, length filtering, weighting and
shuffle. Every prefix variant inherits its original occurrence's realized `think`,
`no_think` or omitted instruction. Duplicate original IDs are never deduplicated.

The handoff retains pinned identity and decision JSONL files and a conditioning
manifest with source, policy, counts and native helper pins. Hub rendering checks
Jinja target offsets independently of tokenizer masks with those exact kwargs.
Native loading verifies ordered inheritance before filtering, then the existing
trainer/collator check requires the exact rendered token/mask/label population,
including packing boundaries. Resume and collection retain the same frozen evidence.
Enabled conditioning permits the pinned external template only on this verified
path, after a system-prompt probe proves that think/no_think and omission render
distinctly with the native instruction behavior. Native verification also re-derives
the seeded sample from retained original-row classes and checks its counts. Disabled conditioning retains the previous handoff representation.

The preserved claim is original-row conditioning choice, **not historical exposure
equivalence**: assistant-prefix expansion still differs from full-conversation SFT.
A canonical occurrence dropped by the native transform stops preparation for source
reconciliation. The same OpenAI/Dolci canonical adapters consume JSONL and the native materialized
Parquet/sharded inputs described below. CPU checks do not qualify site runtime or FSDP2.

## Ordered Parquet and JSONL inputs

The native TRL `train_data` binding accepts an existing `.jsonl` file, a single
`.parquet` file, or an explicit ordered `*.sources.json` manifest. Single JSONL
keeps its original bytes and existing identities. Parquet and manifest inputs
use the pinned native producer's `scripts/materialize_sft_source.py`; this is part
of the retained local integration patch, not yet upstream. Megatron inputs remain
JSONL through their existing adapter.

Build a manifest from an explicit member list in the verified original order.
Member names must be normalized relative POSIX paths, without a leading `./`:

```bash
uv run python -B - /private/stage1 part-000.parquet part-001.parquet <<'PY'
import sys
from pathlib import Path
from prelude_hub.identity import canonical_json
from prelude_hub.pinned_files import file_entry
root = Path(sys.argv[1])
members = []
for name in sys.argv[2:]:
    path = root / name
    assert path.suffix.lower() in {".parquet", ".jsonl"}
    members.append({"path": name, "format": path.suffix.lower()[1:], "pin": file_entry(path)})
(root / "stage1.sources.json").write_bytes(canonical_json({
    "schema_version": 1, "kind": "native_sft_source_members", "members": members,
}) + b"\n")
PY
```

Set `train_data` to that manifest. Paths are relative to its directory, with no
traversal or symlinks. Every listed occurrence has a byte count and SHA256 pin.
The producer reads the list exactly as authored; it never globs, sorts, deduplicates
or adds repeats. An intentionally repeated member remains a separate occurrence.
The existing source policy still determines how original IDs and metadata are
retained; the materialized v3 policies preserve repeated IDs as metadata.

The native materializer hashes each opened member and checks that its file identity
and metadata remain stable through decoding. Parquet uses bounded record batches;
JSONL streams records. Nested mapping order is preserved, since tool JSON key
order can change rendered tokens. Parquet uses its decoded Arrow types and null
fields: Arrow maps become lists of pairs, struct nulls remain present, and index
columns remain row keys. Non-JSON-native values such as bytes, timestamps and
decimals fail serialization instead of being coerced.
It emits all decoded original rows to retained `source.jsonl`
before canonicalization, native thinking classification or prefix expansion.
The whole ordered list is one original dataset-entry population, so conditioning
uses its single configured seed without resetting at shard boundaries.

`source-input-manifest.json` retains the exact authored manifest bytes (or a
producer-generated one-member manifest for a single Parquet file).
`source-ingestion.json` binds those bytes, the normalized source pin, native source
pins, member order and counts. Its one-based, stop-exclusive global row intervals
map each original ordinal back to a member occurrence and local row; an empty
member has an empty interval. Canonical source identity binds both normalized
source bytes and current manifest bytes. Preparation, resume and collection retain
and verify both controls, including order and repeated members even when changed
controls would decode to identical source rows. Original shard payloads need not
be copied into the handoff: their verified pins and decoded source are retained.

This is local container decoding, not source acquisition from Hugging Face or an
admission decision. Tiny fixtures and actual CPU native token/mask/collator checks
do not establish full-corpus equivalence, data admission or site readiness; no
optimizer updates or packed-attention/GPU qualification are included.

The [source-bound review](reviews/native-source-materialization-20261222.json)
records the decoder, ordered tool-rendering regressions and actual native CPU
checks, including the corrected conditioned-record spool. Older conditioned
handoffs whose tool mappings were key-sorted can fail resume identity checks
after this correction; prepare a new run rather than altering the old receipt.
