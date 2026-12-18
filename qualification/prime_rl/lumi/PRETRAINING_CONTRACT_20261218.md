# Prelude pretraining and runtime compatibility

**The retained 256K Prelude training arguments use RMSNorm epsilon `1e-5`;
its corresponding local HF export declares `1e-6`.** The local export config
is byte-identical to the published historical HF config. This discrepancy
predates Prime-RL. It needs a conversion-history investigation, but does not
justify changing the released SFT checkpoint or explain the current
trainer/sampler parity failures by itself.

This audit used saved arguments, TensorBoard events, small HF control files and
source code. It loaded no model weights and ran no GPU work. The
[machine-readable record](pretraining-contract-20261218.json) retains immutable
references, hashes, extracted values and inspection limits. Raw historical
metadata stays in the private evidence archive.

## What changed along the recorded history

| Evidence | RMSNorm epsilon | RoPE theta | What it establishes |
| --- | ---: | ---: | --- |
| [Early pretraining argument dump](https://github.com/OpenEuroLLM/Taskboard/issues/308#issuecomment-4707932706) | `1e-5` | 100,000 | Posted actual training arguments, including BF16, Q/K normalization and `fp32_residual_connection=False`. |
| HF base, pre-anneal [`cfd208a`](https://huggingface.co/openeurollm/prelude-base/blob/cfd208a204dad51e1959d81d7a57e1d21b860ce2/config.json) | `1e-5` | 100,000 | Exported configuration. |
| HF base, post-anneal [`87fcd6e`](https://huggingface.co/openeurollm/prelude-base/blob/87fcd6ea1c131b38ae795661d49126f910ea5ff8/config.json) | `1e-5` | 100,000 | Exported configuration. |
| Saved 256K/20M continuation, checkpoint 500 | `1e-5` | 20,000,000 | Checkpoint arguments, independently corroborated by that run's TensorBoard argument events. |
| Local HF `prelude-anneal300b-256k-rope20m-cont/iter_0500`, and HF [`90cf5a0`](https://huggingface.co/openeurollm/prelude-anneal300b-256k-rope20m-cont/blob/90cf5a0583fb538d9064a8abbc5ed0769b6ef181/config.json) | `1e-6` | 20,000,000 | Byte-identical configuration files. |
| Campaign-pinned base [`d179f87`](https://huggingface.co/openeurollm/prelude-base/blob/d179f87eaad5cb96ac74d94fb9ef1ce40de5cee6/config.json) | `1e-6` | 20,000,000 | Configuration consumed by the captured campaign. |
| Released Prelude v0.1 [`facb28d`](https://huggingface.co/openeurollm/prelude-sft-v0.1/blob/facb28df6367b7b60da08343903be29f6905f744/config.json) | `1e-6` | 20,000,000 | Released SFT convention; current HF runtime also resolves these values. |

The [evaluation notebook's explicit mapping](https://github.com/OpenEuroLLM/notebooks/blob/be38d1655337988fb57b4eb8e60acbd7da9a7c72/prelude-evals-pre-post-annealing/export_results.py#L34)
identifies the local HF export directory, model repository and iteration. The
checkpoint metadata and TensorBoard log are retained under that named training
run, and the local HF config hash matches the published artifact exactly.
We have **not** recovered an immutable conversion receipt or compared source and
exported weights. This establishes the recorded configuration discrepancy,
not complete proof of the transformation that produced those weights.

The saved checkpoint `common.pt` is a 41,639-byte ZIP with no tensor storage
members. Its argument values were read with static pickle opcode inspection,
without unpickling. Its SHA256 is
`8c4ebcf82e1e8194933653df80e55b733a4f07e53f73afe76e511ff0398550b5`.
The independent TensorBoard file for job 22095287 has SHA256
`aed146ddbf934cc33e81705635dbbcdb0f04e10a51250fef9895b6a778648047`.
Both record epsilon `1e-5`. The matching local/published HF config has SHA256
`12d8286a76614532e3e4e90269e847028da3cb039ab59939820ec62ee79adcec`.

## Architecture and numerical conventions

The saved continuation arguments describe 36 layers, hidden width 4096, FFN
width 12288, 32 query heads, 8 KV groups and head width 128. They enable Q/K
RMSNorm, disable linear/QKV biases, keep embeddings and the output head untied,
and set both attention and hidden dropout to zero. These match the corresponding
HF architecture declarations. Epsilon is the concrete discrepancy found here.

The continuation records BF16 parameters, Transformer Engine,
`fp32_residual_connection=False`, TP2/PP2/CP16, and noninterleaved RoPE over the
whole head. Its theta is 20M, interpolation is absent, and RoPE scaling is off
with factor 1.0. The saved `attention_softmax_in_fp32=False` differs from the
early argument dump; this flag alone does not establish the executed Transformer
Engine softmax's accumulation precision.

| Path | Residual and normalization evidence |
| --- | --- |
| Retained Megatron source | Bias/dropout/add casts the residual to the branch output dtype and returns their sum before the next normalization. Together with BF16 and the saved residual flag, this is consistent with a rounded BF16 residual reaching the norm. Historical GPU instructions and the exact executed source/container closure remain unverified. |
| Current Prime HF Qwen3 source | Adds the residual in the hidden dtype, then RMSNorm upcasts that rounded sum. CPU inspection through the frozen runtime resolves Q/K norm weights of width 128 and epsilon `1e-6`, plus final norm epsilon `1e-6`. |
| Current vLLM IR definition | `fused_add_rms_norm` adds BF16 operands in FP32, normalizes the unrounded sum, and separately stores a BF16 residual. The contiguous ROCm wrapper can instead dispatch to compiled `_C.fused_add_rms_norm`; its actual per-call dispatch and cast order were not observed. |

This source comparison identifies a useful diagnostic, not a preferred fix.
Compare the pre-add hidden state, pre-add residual, returned residual and norm
output separately. A returned BF16 residual does not necessarily identify the
values used to calculate that norm's variance.

The actual frozen Prime CPU inspection used Torch 2.11/ROCm 7.2 and Transformers
5.6.2. Both installed HF and vLLM Qwen3 apply per-head Q/K normalization before
RoPE. The HF module resolves default RoPE, theta 20M, FP32 inverse frequencies
and scaling 1.0. vLLM's theta helper fills an absent value; it does not overwrite
this checkpoint's theta. Matching formulas still leave kernel rounding open.

The corrected SFT trace used a different stack: Transformers 5.3, TRL 0.29,
Liger 0.7 and Torch 2.9.1/ROCm 7.2.4, with ZeRO-3 on eight ranks. It observed
Liger's Qwen3 forward and an HF Qwen3 attention module with BF16 parameters.
Flash Attention 2 was configured; the executed attention kernel was not
observed. The released and corrected SFT saved configs agree on the architecture,
epsilon and RoPE fields. Equal config JSON does not establish equal computation
across these stacks.

## Conversion and sequence boundaries still to check

The retained Bridge utility constructs conversion inputs from a selected HF
config and a templated `run_config.yaml`. Its Qwen3 bridge reads epsilon from
the HF config. This makes the exact selected templates relevant, but the
historical invocation has not been recovered; generic Qwen3 defaults are not
evidence of which template was used for Prelude.

[Known converter fixes](https://github.com/OpenEuroLLM/megatron-to-hf/blob/56b94d50c1ad9952214d7e2f7e6db96df4512337/src/convert_checkpoint.py) preserve the untied output head and tokenizer sidecars,
and mirror nested RoPE theta for Transformers 4 compatibility. These are useful
review checks, not proof that any one affected this checkpoint. The present
converter checkout is also not an authenticated historical execution pin.

The 300B continuation records `packed_pretrain=True` and both reset flags false.
Do not interpret those flags as proof of cross-document attention: packed THD
boundaries need their own source/runtime check. Likewise, the later 10T context
extension report does not establish this earlier run's BOS/EOD behavior. The
original base convention uses BOS 1, EOS 2 and PAD 262144; the released SFT's
chat delimiters and EOS 4 are a later contract. Audit rendered token sequences,
positions, masks and loss targets separately from backbone settings.

## Follow-up decision

Preserve released SFT semantics in the baseline. Ask the pretraining/conversion
owners to establish the intended epsilon and recover the exact export inputs.
If a correction is proposed, test it as a separately identified experiment on
the appropriate checkpoint, with fixed-token comparisons and evaluation. Do not
relabel it as a metadata-only repair or silently modify historical SFT/RL runs.

For the current Prime parity failure, observe actual GPU kernel dispatch and
precision boundaries before selecting a numerical change. This audit changes
no model settings, tolerances, release gates or qualification results.
