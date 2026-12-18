# Released Prelude → SFT → evaluation on TensorWave

The released Prelude v0.1 checkpoint completed four native SFT updates on eight
MI325X GPUs, public collection, independent export verification, checkpoint
readback and paired native evaluation. The development selection rules retained
the released parent. This qualifies the bounded workflow; it does not recommend
a new model or qualify the complete SFT–RL pipeline.

The run used the same two reviewed Phase 1 rows and low learning rate (`1e-7`) as
the [LUMI continuation](../../lumi/release_continuation/RESULTS.md). Actual training
sequences were 441 and 2,021 tokens, below the authored 65,536-token ceiling.
Across eight ranks and four updates, the traces captured 39,392 input tokens and
36,192 supervised tokens. These rows remain experiment-only, and unclassified
training ancestry remains `null`.

Both step-2 and step-4 inference exports contain all 399 expected tensors
(9,093,567,488 elements), exactly equal to independently reconstructed same-step
FP32 ZeRO master weights cast to BF16. The final trainer checkpoint also passed
a BF16/SDPA forward and exact save/reload comparison on a 64-token prefix. This
readback does not test full-context execution or optimizer, RNG and sampler
recovery.

| Native task | Released parent | SFT step 4 |
|---|---:|---:|
| Belebele English | 15 / 16 | 15 / 16 |
| Belebele Finnish | 14 / 16 | 13 / 16 |
| Global-MMLU-Lite English | 10 / 16 | 10 / 16 |
| Global-MMLU-Lite German | 10 / 16 | 9 / 16 |

All 128 likelihood items completed with zero infrastructure loss. Four generation
probes per candidate—one AIME question and three WMT translations—also completed
and were graded. Both AIME answers hit the 128-token limit before an answer and
remain incorrect. The three-translation mean sentence chrF++ was 65.32 for the
parent and 70.94 for the continuation. These selected diagnostics are too small
to support a quality claim. Neither selection policy recommends promotion; both
selection reports reproduce exactly on the CPU development host.

## What changed across sites

All eight published parent-model files match byte for byte, as do the retained
64 likelihood prompt/choice groups and four generation inputs. The two local
model-directory identities differ only because the older LUMI directory also
contains its download receipt; that receipt is outside the TensorWave asset.
The generation protocol and population identities match.

For this identical parent, all 64 likelihood answer choices and correctness
outcomes agree. Only 80 of 256 individual choice scores are exactly equal; the
mean absolute score difference is 0.04801 and the maximum is 0.25. Three generated
token sequences match exactly. The Finnish translation diverges after seven
shared tokens: LUMI stops at eight tokens, while TensorWave continues to 58.
Matching aggregate accuracy therefore does not establish numerical equivalence.

Hardware, native evaluation source, PyTorch, Transformers and vLLM versions
all differ. The observations do not isolate one cause. The independently trained
SFT exports also differ by site, so their score differences are not presented as
a comparison of identical model computation. See the
[cross-site measurements](cross-site-parent.json).

## Runtime and evidence

Training used pinned `OpenEuroLLM/post-training@dc94ffcd`, resident ZeRO-3 and
Liger. The observed training allocator peaks across ranks were 27.74 GiB
allocated and 31.58 GiB reserved. The training scheduler step took 234 seconds;
the public prepare/train/collect call took 546.59 seconds. Export auditing and
readback were separate steps. These short-run measurements include startup and
checkpoint work and are not steady-state throughput estimates.

Native evaluation used `OpenEuroLLM/oellm-eval@f4efa25c` in a separately pinned
ROCm vLLM image and completed in 430.38 seconds. Its frozen prelaunch runtime
status is preserved; the new GPU outcome is recorded separately. The SFT runtime
verification retains 25 generated DeepSpeed HIP files as an explicit composition
change, alongside the earlier verifier failures.

The [qualification ledger](qualification.json) records exact source, asset,
container, runtime, export and evidence identities. The private 73,064,929-byte
control archive contains 2,842 independently hash-verified files, including raw
scores, logs and setup failures. Bulk tensors remain in the dedicated cluster
workspace. Prime-RL compatibility and the complete training–RL–reevaluation chain
remain separate unfinished work.
