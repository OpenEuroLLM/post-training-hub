# Selecting an SFT implementation

TRL remains the default and the maintained SFT execution path. An existing run
does not need to change. In version 1 or 2 `run.yaml`, `implementation` is optional
and defaults to `post-training-trl`; `owner` is required and must match that
implementation's exact pinned revision. To make the TRL choice explicit:

```yaml
implementation: post-training-trl
owner:
  repository: OpenEuroLLM/post-training
  revision: dc94ffcd228bf504d74449dfb1d77ea52f2870c2
```

`implementation: megatron-prelude` selects the specific retained Prelude source
composition below. Its reviewed thin prepare/collect adapter is available through
`sft prepare` and `sft run` for explicit exploration. **Native Megatron resume is
unsupported.** Four-GPU training and repeated serialized-export checks have passed
on TensorWave MI325X with synthetic inputs up to
[65,536 tokens](../qualification/tensorwave/megatron-pp1-dense64-export-readback-20261223.json).
This establishes fixture capacity; full runtime and release qualification remain
open, as reflected in the static capability fields below. The selector never
substitutes another implementation.

```yaml
implementation: megatron-prelude
owner:
  repository: LumiOpen/model-factory-projects
  revision: 74d1dcff4bd53ba33b0f2747f9c12c0e809eaf60
```

To inspect the resolved implementation, owner, source composition and capability
boundary, run `sft check` from an installed Hub environment. For example, check the
TRL walkthrough:

```bash
uv run hub sft check models/prelude/next/sft/2026-12-18-release-continuation --json
```

`check` success means authored references and the currently enforced static
constraints passed; it does not mean that the native runtime, data, model or
release is qualified. For **both** implementations, static resolution reports
`preparation_supported: true`, `runtime_qualified: false` and
`release_eligible: false`; `sft check` also reports `ready_for_training: false` and
`ready_for_release: false`. Runtime and release status require separate
qualification evidence. For Megatron, `runtime_qualified` and `release_eligible`
also remain false in preparations and collections.

The [TRL packed-input diagnostic](../qualification/trl/lumi-packed-isolation-v3-20261222.json)
passes on the full released Prelude model with BF16, default Flash Attention and
Liger on one LUMI GCD. Changing document A preserves B-only loss and the retained
comparison tensors under isolated boundaries; removing the boundary produces a
detectable change. All 399 trainable parameter tensors have finite gradient
summaries, but cross-condition parameter comparisons cover only selected Q/V
rows at layers 0, 18 and 35. The ledger records the exact native source, runtime,
model and input contract. This is a two-document diagnostic without optimizer
updates, not general packing, distributed training or performance qualification.
The separate [Megatron packed fixture](../qualification/megatron/lumi-packed-structural-v7-20261222.json)
uses TP1/PP4/CP1; these results are not a matched speed comparison. PP1 remains
the preferred candidate for ordinary-producer qualification and benchmarks.

## Host controller and installed worker environment

The standard-library `sft run` controller reads JSON bindings/site files and
requires exactly one native owner path key: `post_training_checkout` or
`megatron_checkout`. Neither key or both keys cause `SFT_EXECUTION` before an
attempt is created; checkout availability is checked later by the worker.
The configured worker reads the YAML-authored run, verifies its exact
implementation/owner and requires it to match that route before snapshotting or
native preparation. Mismatches retain a failed worker attempt; they never fall
back to another implementation. Unknown implementations, wrong owner revisions,
unsupported Megatron arguments and authored/binding implementation mismatches report
`SFT_IMPLEMENTATION`.

The usual `./hub sft run` command uses system Python 3.11+ on the host and performs
YAML loading, preparation and collection inside its configured container worker.
Advanced `sft check`, `sft prepare` and `sft collect` execute directly in the
invoking Hub environment (`uv run hub ...` or `python -m prelude_hub ...`).
During local `sft prepare`, that environment parses the YAML run, builds canonical
examples and imports the tokenizer before starting the native producer subprocess.
Setting `native_python` in the bindings JSON selects the Python executable for
that later subprocess; it does not supply or change the invoking Hub/tokenizer
environment. Install compatible tokenizer dependencies there before local
preparation. See the [CLI reference](REFERENCE.md) for `prepare` and `collect` flags.

## Native recipe, implementation and site

Keep scientific parameters in the native recipe referenced by `native_config`.
TRL uses its existing native YAML. The Megatron candidate uses a mapping with
`megatron_args`, the native CLI argument list retained in
[`proposed-control.json`](../qualification/megatron/proposed-control.json).
Hub does not translate TRL configuration into Megatron parameters, rewrite an
optimizer setting, or infer checkpoint architecture from an HF template.

The named implementation binds that recipe to its specific source and adapter.
Site bindings remain responsible for local assets, container, runtime environment,
output paths, placement and execution budget. The present Megatron recipe keeps
`TOKENIZER_DIRECTORY`, `FROZEN_COMMON_ROWS_JSONL` and
`IDENTIFIED_CONVERTED_CHECKPOINT` as explicit binding placeholders. The native
preparer produces and verifies the corresponding assets before replacing
them. A separate model-specific fork requires another explicit adapter identity;
the generic name `megatron` is not accepted.

For `megatron-prelude`, `sft check` enforces the recipe constraints below. Recipe
shape errors use `INVALID_CONFIG` or `INVALID_FIELDS`; unsupported argument values
use `SFT_IMPLEMENTATION`:

- `native_config` contains only `megatron_args`, a nonempty list of nonempty
  strings. Use separate `"--flag", "value"` entries; `--flag=value` and repeated
  `--` options are rejected.
- Set explicit positive `--tensor-model-parallel-size`,
  `--pipeline-model-parallel-size` and `--context-parallel-size`. Native preparation
  validates these against the selected device world and the authored micro/global
  batch, and records effective data parallelism and gradient accumulation.
  Required vocabulary pairs remain `--vocab-size 262145` and
  `--make-vocab-size-divisible-by 1`; layouts that change the padded vocabulary
  remain unsupported.
- Set `--seq-length` to an explicit positive integer. `sft check` rejects missing
  or malformed context lengths before preparation.
- Required boundary and loss flags are `--packed-sft`,
  `--calculate-per-token-loss`, `--reset-position-ids` and `--reset-attention-mask`.
- Preserve the exact placeholder pairs `--tokenizer-model TOKENIZER_DIRECTORY`,
  `--data-path FROZEN_COMMON_ROWS_JSONL` and
  `--load IDENTIFIED_CONVERTED_CHECKPOINT`.
- Omit site-owned output/cache/log flags: `--save`, `--data-cache-path`,
  `--tensorboard-dir` and `--log-dir`.

## Megatron bindings and execution contract

The isolated adapter reuses binding schema 2 and the existing `container`/`slurm`
site document. In place of `post_training_checkout`, its bindings require
`megatron_checkout`, `megatron_source_archive`, `megatron_checkpoint`,
`megatron_checkpoint_receipt` and `bridge_checkout`, plus an explicit
`master_port`, alongside the shared paths `model_path`, `tokenizer_path`,
`train_data`, `chat_template`, `output_root` and `site_config`.

Site `container.bind_mounts` accepts absolute paths, `source:target` pairs and
explicit `source:target:ro` mounts for read-only runtime overlays. The shared
Apptainer/Singularity launcher preserves the declared mode; other modifiers are
unsupported. Keep overlay files pinned as part of the selected environment.

`model_path` supplies the HF parent and conversion reference. Every bound
safetensors weight shard must match the actual native
parent receipt's `source_weight_shards`; missing, extra or changed shards fail
before publishing the handoff. The joined parent identity is retained;
tokenizer/data/template/output/site paths keep their established meanings.
The site specifies node and per-node device counts. The shared site runner starts
one container worker per selected training node; native workers own Torchrun and
Megatron arguments. Preparation and collection stay on one node with one device.
Site Python overlays remain explicit in the environment file.

For Megatron tensor or context parallelism greater than one, the pinned native
validator also requires `export CUDA_DEVICE_MAX_CONNECTIONS=1` in that site
environment file, including on LUMI's ROCm runtime. Set it before preparation
and retain it for training; a shell-only change after preparation is not part
of the frozen environment. The [historical CP comparison](../qualification/megatron/CONTEXT_PARALLEL_COMPARISON_20261222.md)
records the failed preparation that exposed this requirement and the other
differences from Prelude context extension.

For multiple nodes, native workers retain each observed Slurm rank and hostname,
agree on rank zero's actual step hostname and the bound `master_port`, and retain
separate immutable launch/process records. Rendezvous waiting is bounded by the
site wall-time budget. Collection joins every native rank to the shared scheduler
worker and terminal observations. Missing, duplicate, failed or changed followers
cannot qualify success. Existing frozen one-node attempts keep their original
workers and receipt format.

New native launches put child working files in `run/work` for one node or
`run/nodes/<rank>/work` for multiple nodes and retain that directory in their
launch/process records. Relative logs and crash cores stay outside frozen source,
so failed training can be collected without weakening source verification.
Frozen older attempts retain their original workers and evidence.

Two-node and 65,536-token runs are explicit experiments. Increasing devices can
change data parallelism and accumulation even when native recipe arguments are
unchanged. Context parallelism, recomputation and layout changes require their
own semantic and GPU qualification. CPU process tests do not establish 64K fit,
distributed GPU behavior, performance or resume support.

Preparation uses the same canonical examples and effective template as TRL.
Only the exported tools transport is decoded, preserving tool dictionary order
because the template renders that order. Every native row must match the
canonical IDs, shifted labels/masks, padding and explicit boundaries. Native
validation separately runs the actual parser, tokenizer and dataset builder.
The Hub compares and retains evidence; native code owns packing and training.

Native collection joins the original process and terminal step, exports only
the expected saved iteration, and requires Bridge's raw saved-configuration
audit. The actual saved native tokenizer and effective template are retained;
an HF reference cannot substitute a different tokenizer. Simulation remains
true/false/unknown through parent, preparation, execution and export. Megatron
bindings accept explicit `simulation: true` or `simulation: false`; omission
means unknown. String/integer aliases and explicit null are rejected. TRL's
existing true-or-omitted binding contract stays unchanged. Collection retains
the original handoff manifest, common preparation/examples, raw and prepared
rows, source policy/records/provenance when present, effective template, recipe
and native-parent join, checking all copied content pins. Its output must stay
outside the handoff, native preparation and bound model/tokenizer directories.
CPU preparations and synthetic controller tests do not establish GPU training,
loss normalization or export qualification.

Temporary patches are packaged beside the adapter, with their hashes checked
before application. Remove them when their native owners expose the same
reviewed contract at an adopted immutable revision:

| Patch | Native owner and reviewed source |
| --- | --- |
| `megatron-prelude-handoff.patch` | LumiOpen/model-factory-projects; worker changes on `74d1dcf`, retaining mutable-working-directory guards plus the [native packed-boundary correction](reviews/native-packed-pp-boundaries-20261222.json); [composite source identity](../qualification/megatron/packed-boundary-integration-20261222.json) |
| `megatron-bridge-config-audit.patch` | Megatron-Bridge; auditor through `0c63f9f` on `f6c7a06` |
| `megatron-bridge-optional-modelopt.patch` | Megatron-Bridge; retained optional-import correction identified above |

Patch content identities are fixed in `sft_megatron.PATCHES`. Native worker tests
and domain algorithms remain in their owning repositories; these patches are
temporary integration packaging, with no upstream publication implied.

### Ownership invariants and open qualification gates

The retained adapter delegates streaming preparation, source freezing, launch,
checkpoint collection and inference export to its native producer. That describes
the existing implementation, not a requirement to add further experiment tooling
to the native repository; new work follows the [scope decision](VALIDATION_SCOPE.md).
Reuse the actual tokenizer, vendor packer, `pretrain_gpt.py` and Bridge, keeping
optimizer and model algorithms there.
The preparation receipt must preserve source identities, token/mask row identities,
binding identities and the fully resolved native arguments. Collection needs
original process evidence, saved checkpoint metadata and tensor/config export
verification. A collector must never manufacture completion from a directory
name or a successful source-level check.

The native preparer accepts explicit layouts whose device world and batch divide
correctly; GPU qualification applies to each tested layout. The initial LUMI
structural diagnostic used TP1/PP4/CP1. The preferred PP1 candidate now fits
synthetic 65,536-token single-conversation inputs on four TensorWave MI325X GPUs
at TP1/PP1/CP4/DP1 with full uniform one-layer recomputation. PP1 fit on LUMI,
multi-document isolation and a matched throughput comparison remain open.
Preserve all 262,145 embedding/head rows with divisor 1. TP>1 needs a
native vocabulary/softmax solution and new qualification; silent vocabulary
padding changes the loss. Require explicit packed-row attention boundaries,
shifted assistant/EOS/tool masks, zero padding loss and global supervised-token
normalization (`--calculate-per-token-loss`). The native preparer must reject
overlong or empty-objective rows, dropped tokenizer errors, legacy EOS-inferred
packing and unsupported multi-conversation packing. A configured flag alone does
not establish these properties; inspect actual prepared rows and actual trainer
inputs/loss denominators.

The [dense 64K comparison](../qualification/tensorwave/trl-dense64-pp1-comparison-20261223.json)
retains three real GPU updates in both frameworks, each covering 524,288 synthetic
input tokens. TRL's saved checkpoint and export tensors agree; two exports of the
same Megatron checkpoint agree and have finite tensors. These capacity and
serialized-export checks do not establish forward/gradient parity, distributed
loss-normalization equivalence, optimizer/RNG recovery, full checkpoint-key
consumption or multi-document isolation. Comparative performance and LUMI 64K
qualification remain open; `simulation: true` and the static capability flags
are unchanged.

## Exact retained source identities

| Component | Immutable identity |
| --- | --- |
| Vendoring owner | `LumiOpen/model-factory-projects@74d1dcff4bd53ba33b0f2747f9c12c0e809eaf60` |
| Private fork provenance | `luomajouni/NVIDIA-Megatron-LM@8d68724001ab4bf1cf000248dd8fe277ac3c4991`, plus retained uncommitted tokenizer changes |
| Reconstructable public base | `NVIDIA/Megatron-LM@6c910959b27df154d7adbba80f041bd73ed24260` |
| Vendor patch | `workflows/third_party/sft-megatron/fork.patch`, SHA-256 `93979f1426ebf85e8183de2474a28e207fd72f87fc27849c08a9984c93d03c02` |
| Vendor packer | `workflows/third_party/sft-megatron/pack_sft_data.py`, SHA-256 `fe5bb60426fbb1bd6a88f654a146e0ea41825b4a3fae52531da0e3d8f5c2bf47` |
| Converter | `jmokoistinen/Megatron-Bridge@f6c7a064ce97964c8874fdf646b83ca5d4823b62` |
| Optional ModelOpt import correction | SHA-256 `2b7256c102f88f5e628df10e91765e84714c5e176097b5758c8a29866ce290f5` |

The private fork revision alone does **not** reproduce the tested source. Its
vendor `PROVENANCE` records an unpushed commit and dirty tokenizer changes. The
base plus vendor patch supplies the reproducible content identity. The vendor
packer likewise includes uncommitted changes from
`luomajouni/context-extension-scripts@1f2bfb954814b5785b7fcb7615b41d0fbb5106cc`;
its content hash matters in addition to that historical revision. The name
`megatron-prelude` is an implementation ID, not a claim that a repository with
that name exists.

The retained LUMI controls used image
`laif-rocm-6.4.4-pytorch-2.9.1-te-2.4.0-fa-2.8.0-triton-3.2.0.sif`, SHA-256
`f979d25e6918aefe0abc4915d371b3592bf9003995f651cb379c9b00add45716`, with Python
overlay archive SHA-256
`17da7aaf99d8e0cb92db91eaaf7c4d5c612ab9c50322768d02fc6c6e161aad8a`.
The successful bounded LUMI training control also required the explicit
TransformerEngine BF16 weight-gradient workaround at
`e5930091c15984f8061aea8cc7aa923e30a762ed`, patch SHA-256
`46b0f0d377c26242c7d520323d51053c83d9301bfa540f3d581168c0159159b0`.
These identify prior evidence; a matching file name never qualifies a newly
bound runtime. See [provenance](../qualification/megatron/provenance.json),
[paired LUMI control](../qualification/megatron/lumi-training-control-20261220.json)
and [checkpoint readback](../qualification/megatron/lumi-trained-checkpoint-readback-20261220.json).
