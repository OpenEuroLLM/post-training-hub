# Comparison contract

[Current status and next step](README.md) · [Pins and hashes](provenance.json)

## Supervision and frozen inputs

The released Prelude template supervises assistants after the last user query.
The continuation template instead follows each assistant's `supervise` flag.
Our authored multiturn example has 10 supervised tokens under the released
rule and 13 under the continuation rule. These are separate scientific choices;
the first control uses the released rule.

The [CPU probe](cpu_mask_probe.py) tests six authored cases with each template:
single turn, system/Unicode, multiple turns, reasoning, tools, and selective
supervision. It asserts decoded supervised spans against hand-written expected
text, then compares the actual native tokenizer, TRL collator and shifted labels.
The continuation multiturn expectation explicitly follows its template rule; the
released rule intentionally excludes the earlier answer. These are policy-specific
expectations, not an independently reconstructed historical training trace.
Assistant bodies, reasoning, tool calls and their stops are supervised; role
headers, user/tool/system text and the terminal newline are excluded.

Stock Megatron `default` supervises every token and does not pass tool schemas
to rendering. Its `qwen3p5-tools` format also differs, including terminal newline
supervision. The proposed [generation-mask patch](generation-mask.patch) adds an
explicit format that uses the tokenizer's template and existing native mask
method. The probe verifies the pinned source hashes and the exact patch result.
The patch is useful for preparation; the first GPU control reads frozen tokens.

The [raw CPU result](cpu-mask-conformance-20261218.json) is the probe's unchanged
output. It includes input tokens, masks, decoded spans, positions and hashes.
The original released tokenizer was fetched at its pinned revision and matches
the continuation tokenizer JSON byte for byte.

## Shift and attention boundaries

Both engines receive S=512 input tokens. Megatron storage has S+1 tokens: the
extra trailing token is PAD with mask zero. TRL appends an ignored final target.
Every row starts with mask zero and has at least one supervised token.

The probe executes the native dataset's single-span explicit-boundary branch on the exact
frozen rows, asserting `[0,512]` boundaries, positions `0..511`, input IDs,
shifted labels and masks. Both [released](common-rows-released.jsonl) and
[continuation](common-rows-continuation.jsonl) fixtures contain 16 identified rows
in fixed order, enough for two global batches. Every source conversation fits;
there is no truncation. Padding remains inside this single causal span and has
no loss. The actual trainer must report the same sample IDs and global token
counts; the native argument check selects a train-only split and sequential
sampler. The [actual CPU SFTTrainer check](cpu-trainer-conformance-20261218.json) uses
`train_sampling_strategy="sequential"`, forbids rerendering, and verifies every
prepared row and real dataloader label. Token rows repeat, so real distributed
training must log dataset indices rather than infer sample identity from tokens.

Legacy EOD-based packing is unsuitable here: Prelude chat EOS 4 occurs at turn
boundaries. Choosing packer separator 2 alone leaves training EOD 4 unchanged.
The native legacy packer also silently truncates an overlong prompt to a row
with no supervised tokens, and its worker catches tokenization errors and
returns `None`. Preparation must report dropped/truncated records and reject
empty objectives. These observations do not qualify multi-conversation or CP
packing; the aligned packer has not been exercised.

## Loss and optimizer

Megatron's default averages per-microbatch means. `--calculate-per-token-loss`
instead accumulates loss sums and divides gradients by the global DP+CP
supervised-token count. It requires summed gradient collectives.
TRL's corresponding path uses `num_items_in_batch` and
`average_tokens_across_devices=True`. The [native CPU loss control](cpu-loss-conformance-20261218.json)
shows why unequal answer lengths matter: mean-of-means 2.0 versus token mean 2.5.
The initial actual TRL run retained global supervised denominators 122 and 124 on
every rank, with input/label equality independently checked. Its contemporary
LUMI native attempt reached backward but failed in the TE weight-gradient GEMM
before an update. Later [TensorWave](tensorwave-training-control-20261219.json)
and [LUMI](lumi-training-control-20261220.json) controls completed 32 updates in
both engines; LUMI native used the explicit BF16 weight-gradient fallback.
Those execution results do not establish full-model gradient equivalence.

The later [two-rank CPU gradient check](GRADIENTS.md) executes the pinned native
loss/schedule/finalizer and TRL loss functions with a toy model and explicit Gloo
collective adapters. Global-token modes match every gradient element and the first
SGD update; mean-of-means, two erroneous DP scaling controls and ignored native
masking fail against that objective and match their own analytic controls. This closes
the scalar-only check's mathematical gap without qualifying native GPU collectives,
Trainer/Accelerate backward, ZeRO or pipeline/context parallelism.

The [proposed control](proposed-control.json) fixes AdamW betas/epsilon, constant
LR, clipping and zero weight decay in both engines. Liger starts disabled.
Megatron's native argument validation selects BF16 parameters with FP32 main
gradients and accumulation/reduction. Compare actual optimizer groups, reduction
dtypes, pre-clip gradient norms, fixed gradient tensor subsets and updates before
interpreting timings. Two Adam steps can hide scalar gradient-normalization errors.
The actual DeepSpeed optimizer reports FP32 communication and accumulation
dtype attributes. This is an observed runtime property, not proof of gradient
equivalence with the native backend. Native backward now completes in the scoped
controls above; mapped full-model gradients and numerical equivalence remain open.

## Vocabulary and model computation

Keep all 262,145 original embedding and untied head rows, including PAD 262144.
The PAD class remains in the softmax even though padding positions have no loss.
Native Bridge and tokenizer construction preserve this vocabulary at TP1 with
divisor 1 and no padding. Runtime embedding/head shapes must also match.

Bridge's column mapping cannot divide 262145 evenly over TP2/4/8. Native CE does
not exclude invented vocabulary rows; the CPU control demonstrates that adding
a zero logit changes loss. TP>1 needs an explicit native padding/masking change
and qualification. The initial control uses pipeline/data parallelism instead.

Native Bridge's config-only check matches Prelude's GQA, head dimension, Q/K
normalization, untied embeddings and full vocabulary. Preserve RMSNorm epsilon
`1e-6` and default non-interleaved RoPE with base `20000000`. Historical pretraining
used epsilon `1e-5`; that discrepancy is a separate experiment, not a metadata
repair. Actual LUMI forward execution checked all145 norm-module epsilons and all399
converted weight tensors. Runtime HF SDPA and TE FlashAttention outputs differ;
the retained result qualifies execution and exact conversion, not numerical parity.

First verify every HF→Megatron→HF tensor exactly, then compare fixed-input logits
and model losses at TP1/PP1. Only then compare the two eight-GCD update layouts.
The prepared GPU probe records differences without inventing a numerical pass
threshold. Establish the scoped tolerances before claiming parity.
