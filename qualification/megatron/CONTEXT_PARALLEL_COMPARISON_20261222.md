# Prelude Context-Parallel Comparison

Our current short SFT diagnostic uses a substantially different layout from the historical Prelude 256K continuation (`prelude-anneal300b-256k-rope20m-cont`, iteration 500). The historical run relied on tensor and sequence parallelism, wider context parallelism, and full activation recomputation. Its completion does not qualify our PP4 layout, kernel dispatch, or runtime behavior.

## Configuration comparison

Historical settings come from saved iteration-500 checkpoint arguments and step-0 TensorBoard records. Current defaults come from the validated CP1 512-token diagnostic.

| Setting | Historical 256K continuation | Current SFT diagnostic |
| --- | --- | --- |
| Devices | 512 GCDs / 64 LUMI nodes | 16 GCDs / 2 nodes |
| TP / PP / CP / DP | 2 / 2 / 16 / 8 | CP1: 1 / 4 / 1 / 4; planned CP4: 1 / 4 / 4 / 1 |
| Sequence length | 262,144 | 512 |
| Micro / global batch | 1 / 32 | 1 / 8 |
| Sequence parallelism | Enabled | Disabled |
| Activation recomputation | Full, uniform (18 layers/block) | None |
| CP communication | `p2p` | `p2p` (validated CP1) |
| Fusions (RoPE, softmax, dropout) | Disabled (grad-accum also off) | Enabled (grad-accum off) |
| Reset position IDs / attn mask | Disabled | Enabled |
| Input packing | Pretraining documents | One SFT conversation per sequence |

- **CP4 status:** Preparation resolved the CP4 layout but stopped before training because `CUDA_DEVICE_MAX_CONNECTIONS=1` was unset. Keep that failed attempt intact and record the fix in a fresh site variant.
- **64K capacity planning:** Keep the short correctness control separate from a tuned 64K run. Historical full recomputation is a useful baseline, but its 18-layer block cannot be copied directly to our four-stage pipeline (9 layers per stage), and changing fusion settings requires fresh validation. Matching configuration flags does not establish kernel dispatch or throughput.

## Document isolation and pipeline boundaries

Assistant loss masking and cross-document attention isolation are separate checks. The reset flags alone do not establish document isolation in packed THD attention. Because the current diagnostic carries only one span (`cu_seqlens=[0,512]`), it cannot test attention between packed documents.

In the [Poro 3 SFT fork](https://github.com/OpenEuroLLM/NVIDIA-Megatron-LM/tree/93e725b73a306b549edbea494e43f911a523c284), the [middle pipeline-stage path](https://github.com/OpenEuroLLM/NVIDIA-Megatron-LM/blob/93e725b73a306b549edbea494e43f911a523c284/pretrain_gpt.py#L184) omits padded sequence-boundary metadata that the first and last stages retain:

- **Reproduced on CPU:** A CPU regression reproduces the omission in both the identical retained vendor source and the refreshed Poro 3 source. It executes the native batch-construction body with distributed helpers isolated; it does not execute CP partitioning or distributed attention.
- **Current status:** The [native correction](../../docs/reviews/native-packed-pp-boundaries-20261222.json) now forwards both padded boundary vectors. It is packaged for new Hub preparations, with four corrected-source CPU checks passing. GPU attention-isolation effects have not been measured; existing frozen CP attempts keep their original source.
- **Historical scope:** Historical PP2 had no middle stages and never exercised this path. No historical training failure or attention leakage is inferred here.

Before qualifying our PP4 packed layout, verify the corrected boundary path and isolation through the native GPU data/attention path under each supported parallel layout:

- Cover unequal document lengths with CP padding, document-local position IDs, and shifted labels/EOS.
- Run an intervention check: change document A while holding document B fixed, then verify that B's scores and B-only gradients do not change.
- Include a positive leakage control confirming the test fails when boundaries are missing.
- Run equivalent isolation checks for TRL under its selected packing mode.

## Evidence limits

- **Pinned record:** Retained hashes and argument snapshots are recorded in the [configuration record](context-parallel-comparison-20261222.json).
- **Historical provenance:** The original historical launch scripts are unreadable by our account. Today's clean checkout does not identify the historical container image or exact executed source.
- **Separate campaigns:** Do not conflate this earlier 256K continuation with the later 10T/9.5T campaign described in the November 2026 report (whose LUMI 32K stage used TP2/PP2/CP8/DP16).
- **No performance claim:** Neither comparison qualifies runtime behavior or provides a TRL–Megatron performance result.
