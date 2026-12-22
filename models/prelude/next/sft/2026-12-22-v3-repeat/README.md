# 2026-12-22 Prelude v3 repeat authoring

Four independent TRL run descriptions recover the historical v3 scientific
settings for a new experiment. **They are unbound and cannot be launched yet.**
Missing actual parent inventory pins deliberately fail `sft check`; no remote
repository or fabricated revision is needed for a locally trained export. This is neither a claim
of exact historical reconstruction nor a choice to substitute the existing
ZeRO-3 Stage 1 derivative for v3.

Each directory owns its ordinary schema-2 `run.yaml`, native `train.yaml`,
`model.yaml` and source policy. This page only links the stages; it supplies no
overrides, automatic parent selection or execution framework. The historical
[v0.1 record](../../../v0.1/README.md) remains unchanged.

| Run | Required starting weights | Native stopping policy | Context | Seed | Merge contribution |
|---|---|---|---:|---:|---:|
| [Stage 1](stage1/run.yaml) | Identified historical base candidate | One epoch; historical observation 5,572 steps | 65,536 | 42 | Parent of all cooldowns |
| [Safety](safety/run.yaml) | Exact accepted final Stage 1 export | One epoch; historical observation 545 steps | 32,768 | 205 | 55% |
| [Short-think](short-think/run.yaml) | The same final Stage 1 export | One epoch; historical observation 532 steps | 32,768 | 204 | 25% |
| [Long-context](long-context/run.yaml) | The same final Stage 1 export | One epoch; historical observation 242 steps | 65,536 | 205 | 20% |
| [Trio merge](merge/README.md) | Three identified final cooldown exports | Native FP32 accumulation, BF16 output | — | — | 100% |

The cooldowns branch independently. Short-think must not start from safety,
long-context must not start from short-think, and none may resolve an implicit
“latest” checkpoint. Each cooldown starts fresh optimizer state from the common
Stage 1 inference export. Resume applies only within one interrupted stage, using
that stage's exact full-state checkpoint and unchanged inputs/topology.

## Recovered settings and explicit differences

The native scientific sections are copied from the archived
[`s1-23b-fp5.yaml`](../../../v0.1/configs/s1-23b-fp5.yaml),
[`s2-2s-safe.yaml`](../../../v0.1/configs/s2-2s-safe.yaml),
[`s2-4-short-think.yaml`](../../../v0.1/configs/s2-4-short-think.yaml) and
[`s2-lc-specialist.yaml`](../../../v0.1/configs/s2-lc-specialist.yaml).
[Provenance](PROVENANCE.json) pins those inputs and enumerates the binding-field
removals. No historical observed step count has replaced `num_train_epochs: 1`.

All stages retain BF16 TRL, FSDP2 FULL_SHARD, microbatch 1/effective batch 64,
packing, FA2/Liger, nonreentrant checkpointing with `early_stop: false`, AdamW
(.9/.95, epsilon 1e-8, zero weight decay), and thinking conditioning with .5
default-mode omission. Stage 1 retains LR 2e-5 → 4e-6 and 3% warmup; cooldowns
retain 4e-6 → 1e-6 and 5% warmup. Data process counts, stage-specific seeds,
logging are preserved. The new cooldowns explicitly change historical
`save_strategy: 'no'` to `steps`, with `save_steps: 50`, retaining periodic
Trainer checkpoints for interruption recovery plus the native final checkpoint
when the final step is not a multiple of 50. This changes the checkpoint policy,
not the training hyperparameters. Historical archives remain untouched. Native
full-state restoration and runtime compatibility still require their own evidence.

The existing Hub adapter owns model/data/template paths and the generated run
name, so those fields move out of `train.yaml`; `prefetch_assets: false` is added
for offline preparation. The supported current native owner is
`OpenEuroLLM/post-training@dc94ffcd228bf504d74449dfb1d77ea52f2870c2`, while the
historical owner was `491f3a402f610a92889f396e8c5dac6115e4a5ce`. The current adapter
also expands assistant prefixes and derives an annotated template. These source
and supervision differences require explicit assessment; identical training
hyperparameters do not establish identical computation or data exposure.

The existing [ZeRO-3 scale candidate](../prelude-v01-scale/README.md) remains a
separate alternative. Do not copy its disabled thinking conditioning, fixed
5,572-step horizon or `early_stop: true` into this recovery silently. If selected,
record each change and preserve this recovered configuration for comparison.

## Explicit runnable prefix controls

Each stage also has `run-prefix-control.yaml` and `train-prefix-control.yaml`.
These use the existing tested assistant-prefix preparation contract and set
`thinking_conditioning.enable: false`; every other setting matches the primary
stage, including the 50-update cooldown recovery cadence. They are separately
named experiments and do not satisfy the required historical thinking-conditioned
repeat. Use their explicit descriptor after pinning the actual parent assets:

```bash
./hub sft run models/prelude/next/sft/2026-12-22-v3-repeat/stage1/run-prefix-control.yaml \
  --bindings /private/stage1-site.json --allocation JOB_ID
```

The required primary recipes retain enabled thinking conditioning and its .5
omission probability. They need a producer-owned frozen-conditioning interface:
`src/post_training/methods/sft.py::_with_thinking_instructions` classifies the
whole expanded dataset, then selects `round(reasoning_count * (1-p))` examples
with `random.Random(data.seed).sample`. The loader currently selects only
messages/tools before invoking that method, so authored `chat_template_kwargs`
would be discarded. The current native backend also requires the named
`data.chat_template: qwen3` for conditioning, while the adapter binds an external
template path; the enabled recipes fail that native validation before training.
Hub `native_data.prepare_data` and
`consumer.iter_prelude_examples` currently make their exact token/mask reference
before these native decisions. A correct fix must freeze the producer's realized
choices, preserve them through the loader, and independently rerender and verify
the reference and native collator with those choices. It spans the native
preparation/SFT/loader owner and the Hub consumer adapter; no native source or
integration pin is changed by these local authoring contracts. No check is
removed, and an enabled primary recipe must not be launched through the current
fixed-reference adapter until that gap is resolved.

## Parent, data and execution bindings still needed

1. **Stage 1 base:** identify the immutable model and full tensor inventory.
   `stage1/model.yaml` uses a local inventory pin, initially null. The historical
   repository name was `openeurollm/prelude-anneal300b-256k-rope20m-cont`. The later observed `90cf5a0` snapshot matches historical local
   config metadata, not proven original weight ancestry. The separately pinned
   `prelude-base@d179f87` is not automatically equivalent. Preserve the documented
   [RMSNorm epsilon discrepancy](../../../../../qualification/prime_rl/lumi/PRETRAINING_CONTRACT_20261218.md)
   rather than changing released semantics silently.
2. **Cooldown parent:** all three `model.yaml` files use the same accepted Stage 1
   export's complete inventory digest. The model schema-2 contract hashes every
   relative filename, byte count and SHA256; native preparation checks the bound
   directory against it before preparing data. Keep the digest null until the
   actual export exists and passes its separate tensor/config/tokenizer audit.
   No upload to Hugging Face or made-up Git revision is needed. Resume still
   requires unchanged authored bytes, content inventories and bindings.
3. **Tokenizer/template:** the files preserve the reviewed tokenizer
   `94bae05cf351c4feb435d6a73c2aa8edfd88ae04` and historical Qwen template
   `491f3a4`/SHA `9c0479e87a6a3445c3b2a0c11827a3fa2604175874f297aca9efa92101a8cd56`.
   Bind actual bytes and retain the effective preparation template. A new export's
   annotated training template is not automatically suitable for unannotated HF
   assistant-mask consumers; see [PT-13](../../../../../docs/UPSTREAM_GAPS.md).
4. **Stage 1 mix:** bind the full selected corpus, source revisions, membership,
   duplicate multiplicity and disposition. Published Phase 1 has 8,089,478 SFT
   rows and omits the historical 378,875 FinePDFs prose rows (~1.20B tokens).
   Reproduce or explicitly change that component and its loss policy. Use
   [realized accounting](../../../v0.1/reports/stage1-accounting.yaml), not planned
   mixture shares or the two-row continuation, to describe historical membership.
5. **Cooldown data:** bind immutable materialized datasets
   `OpenEuroLLM/prelude-v0.1-phase-2-S2-2s-safe`,
   `OpenEuroLLM/prelude-v0.1-phase-2-S2-4-short-think` and
   `OpenEuroLLM/prelude-v0.1-phase-2-S2-LC-specialist`, respectively. Recover actual
   revisions and shard identities; archived stage-level hashes are not fabricated
   HF revision pins. Materialized data preserves historical builder quirks that
   current cleaner regeneration may change. The copied `source.yaml` is the
   existing Dolci boundary, reviewed on a small Phase 1 sample; validate it against
   each full stage before preparation. Preserve tools, source metadata and rejected
   rows. Resolve prose, over-context targets and thinking conditioning explicitly.
6. **Each site:** supply a separate existing schema-2 binding file and site profile
   for each stage. Bind `post_training_checkout`, `model_path`, `tokenizer_path`,
   `chat_template`, `train_data`, `output_root` and `site_config`; keep actual image,
   environment, topology and stage budget in the site profile. No account, private
   path, allocation or container tag is embedded in these scientific configs.

## Existing adapter boundaries before launch

Null checkpoint inventory pins intentionally block the ordinary static check:

```bash
uv run hub sft check models/prelude/next/sft/2026-12-22-v3-repeat/stage1 --json
```

After actual parent identities are bound, static success still does not resolve
these recorded execution boundaries:

- Epoch collection now uses the final complete Trainer checkpoint's own
  `max_steps`, `global_step`, `num_train_epochs` and `epoch`, joined to the
  authored epoch budget and final metric epoch. The existing process, native
  source and guarded-worker gates still apply. No historical step count is used
  as the target; fixed-step runs retain their existing behavior.
- Cooldowns now save Trainer state every 50 updates and at the final update,
  including when the one-epoch horizon is not a multiple of 50.
- Current prefix expansion and native stochastic thinking conditioning must
  agree with the exact token/mask reference. One epoch of expanded inputs is not
  automatically the historical epoch. Native preparation must preserve the
  chosen policy; no masking check should be disabled to force agreement.
- Current public prepare repeats full-dataset exact verification on every rank.
  Measure preprocessing and verification cost using existing native paths before
  allocating a long segment; the proposed model-free prepared-data service is
  not implemented and is not required merely to review these configs.
- The recorded dense 64K capacity results used ZeRO-3. They do not qualify this
  recovered FSDP2 configuration on either current site. Validate only the relevant
  changed runtime/layout scope before use, retaining the original evidence.

To obtain the actual local content pin, run this in the installed Hub environment
against the accepted export directory:

```bash
python -B - /private/accepted-export <<'PY'
import sys
from pathlib import Path
from prelude_hub.campaign import _inventory
from prelude_hub.identity import digest
print(digest(_inventory(Path(sys.argv[1]).resolve())))
PY
```

Copy the returned `sha256:…` into `checkpoint.inventory_sha256`. Bind the
same directory as `model_path`; for the cooldowns use the same digest in all
three descriptors. Hashing pins bytes; it does not perform checkpoint admission
or establish the original historical ancestry.

Once those decisions and bindings are concrete, the existing command is:

```bash
./hub sft run models/prelude/next/sft/2026-12-22-v3-repeat/stage1/run.yaml \
  --bindings /private/stage1-site.json --allocation JOB_ID
```

Run each cooldown independently through the same command with its own descriptor
and bindings after the shared Stage 1 export is accepted. Collect its actual
native result and tensor/config/tokenizer audit before naming a
[merge input](merge/README.md). This page authorizes no download, launch, merge,
release or replacement of historical evidence.
