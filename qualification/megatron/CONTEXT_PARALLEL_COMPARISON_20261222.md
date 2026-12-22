# Prelude Context-Parallel Comparison

TRL remains our current SFT path, with Megatron evaluated as an alternative. Our short Megatron SFT diagnostic uses a substantially different layout from the historical Prelude 256K continuation (`prelude-anneal300b-256k-rope20m-cont`, iteration 500), which relied on tensor and sequence parallelism, wider context parallelism, and full activation recomputation. That historical run does not qualify our PP4 layout, kernel dispatch, or runtime behavior.

## Configuration comparison

Historical settings come from saved iteration-500 checkpoint arguments and step-0 TensorBoard records. Current settings reflect our 512-token diagnostic across CP1 and CP4.

| Setting | Historical 256K continuation | Current SFT diagnostic |
| --- | --- | --- |
| Devices | 512 GCDs / 64 LUMI nodes | 16 GCDs / 2 nodes |
| TP / PP / CP / DP | 2 / 2 / 16 / 8 | CP1: 1 / 4 / 1 / 4; CP4 (v3): 1 / 4 / 4 / 1 |
| Sequence length | 262,144 | 512 |
| Micro / global batch | 1 / 32 | 1 / 8 |
| Sequence parallelism | Enabled | Disabled |
| Activation recomputation | Full, uniform (18 layers/block) | None |
| CP communication | `p2p` | `p2p` (exercised in CP4; CP1 has no inter-rank CP traffic) |
| Fusions (RoPE, softmax, dropout) | Disabled (grad-accum also off) | Enabled (grad-accum off) |
| Reset position IDs / attn mask | Disabled | Enabled |
| Input packing | Pretraining documents | One SFT conversation per sequence |

- **CP4 status:** A fresh v3 CP4 run (`TP1/PP4/CP4/DP1`, 2 nodes) completed 3 updates on 512-token repeated single-span input and passed the original loss-scaling and dispatch audit ([CP4 v3 objective and dispatch record](lumi-cp4-v3-objective-dispatch-20261222.json)). Its [independently audited finite serialized readback](lumi-cp4-v3-serialized-finite-readback-20261222.json) (3,183 checks across 123 metadata files) matches all 399 tensors across two exports (333 changed from parent, 66 unchanged), passing all 1,197 finiteness observations and 117 saved-configuration checks per export. Scope is limited to serialized finite readback of this original single-span v3 variant only—not forward/gradient parity, corrected packed-document isolation, optimizer/RNG recovery, 64K capacity, performance, or release qualification. The initial failed CP4 attempt (stopped before training with `CUDA_DEVICE_MAX_CONNECTIONS=1` unset) remains preserved alongside it, and earlier CP1 runs do not exercise or qualify inter-rank CP communication.
- **64K capacity planning:** Keep the short correctness control separate from a tuned 64K run. Historical full recomputation is a useful baseline, but its 18-layer block cannot be copied directly to our four-stage pipeline (9 layers per stage), and changing fusion settings requires fresh validation. Matching configuration flags does not establish kernel dispatch or throughput.

## Document isolation and pipeline boundaries

Assistant loss masking and cross-document attention isolation are separate checks. Reset flags alone do not establish document isolation in packed THD attention, and the 512-token single-span diagnostic (`cu_seqlens=[0,512]`) cannot test attention across packed documents.

In the [Poro 3 SFT fork](https://github.com/OpenEuroLLM/NVIDIA-Megatron-LM/tree/93e725b73a306b549edbea494e43f911a523c284), the [middle pipeline-stage path](https://github.com/OpenEuroLLM/NVIDIA-Megatron-LM/blob/93e725b73a306b549edbea494e43f911a523c284/pretrain_gpt.py#L184) omits padded sequence-boundary metadata that the first and last stages retain:

- **CPU reproduction and native fix:** A CPU regression reproduces the omission in both the retained vendor source and the refreshed Poro 3 source (running the native batch-construction body with distributed helpers isolated, without CP partitioning or distributed attention). The [native correction](../../docs/reviews/native-packed-pp-boundaries-20261222.json) forwards both padded boundary vectors, with four corrected-source CPU checks passing. Existing frozen CP runs retain their original source.
- **PP4/CP1 GPU probe (`.162` / `.171`):** Testing the corrected middle-stage source with two unequal real lengths (203 and 179 tokens) inside 256-token physical blocks first hit an attention backend rejection (`24638853.162`): TE `2.4.0+51e3bf61` / FA `2.8.0.post2` rejects `thd` inputs with padding between sequences, leaving all backends unavailable ([packed backend rejection record](lumi-packed-backend-rejection-20261222.json)). A separate attempt (`24638853.171`) stopped on a native validation lifecycle assertion. Both prior failures remain distinct from the later physical-span runs and yield no numerical isolation result.
- **Packed PP4/CP1 diagnostic:** Packed PP4/CP1 attention masking is not qualified yet. In the earlier evidence-only run ([v5 observation](lumi-packed-v5-observation-20261222.json)), the merged case again aborted on a native gradient-norm overflow even though every gradient value remained finite; the enormous gradients are already present at the embedding output before embedding backward and concentrate in early positions of real document A, with padding gradients much smaller. The underlying cause remains unresolved, original guards and exact-zero gates held unchanged, and the incomplete negative control leaves cross-document isolation undetermined. Later uninstrumented qualification remains required, and TRL stays our current SFT path with its selected-packing check kept separate. The [v4 record](lumi-packed-v4-observation-20261222.json) preserves the earlier failure and reduction-overflow evidence.
- **Synthetic fixture check:** A read-only [static row check](lumi-packed-parent-rows-20261222.json) found that the original synthetic diagnostic began with 13 unused special tokens carrying near-zero embeddings, and retained initial live-weight hashes confirm those same rows were present in the native model. This helps explain why the synthetic negative control may be pathological, but because the check ran no new model pass, the full failure mechanism remains unproven and the original failure still stands. The separate ordinary-text result below preserves those original gates; packing remains unqualified.
- **Ordinary-text diagnostic:** Our [ordinary-text diagnostic](lumi-packed-ordinary-v6-20261222.json) showed clear progress: all six cases produced finite values, and with document isolation on, changing one document left the other’s outputs and gradients completely unchanged. Merging documents shifted outputs as expected, but repeat gradient noise failed our strict exact-zero check, leaving the overall check undetermined. This variation may reflect ordinary non-determinism rather than a bug, and the earlier v5 failure remains separate and unresolved. Production packing stays unqualified. We will test a separately preregistered structural-isolation protocol; this run remains rejected.
- **Historical scope:** Historical PP2 had no middle stages and never exercised this path. No historical training failure or attention leakage is claimed.

Before qualifying a packed PP4 Megatron layout, verify the corrected boundary path and isolation through the native GPU data and attention path under each supported parallel layout, preserving the fixture and zero tolerances:

- Cover unequal document lengths with CP padding, document-local position IDs, and shifted labels/EOS.
- Run an intervention check: perturb document A while holding document B fixed, and verify that B's scores and B-only gradients do not change.
- Include a positive leakage control confirming the check fails when boundaries are missing.
- Run equivalent isolation checks for TRL under its selected packing mode (tracked separately from Megatron qualification).

## Evidence limits

- **Pinned record:** Retained hashes and argument snapshots are recorded in the [configuration record](context-parallel-comparison-20261222.json) the [packed v5 observation ledger](lumi-packed-v5-observation-20261222.json), and the [static row check](lumi-packed-parent-rows-20261222.json).
- **Historical provenance:** The original historical launch scripts are unreadable by our account, and today's clean checkout does not identify the historical container image or exact executed source.
- **Separate campaigns:** Do not conflate this earlier 256K continuation with the later 10T/9.5T campaign in the November 2026 report (whose LUMI 32K stage used TP2/PP2/CP8/DP16).
- **No performance claim:** Neither comparison qualifies runtime behavior or provides a TRL–Megatron performance result.
