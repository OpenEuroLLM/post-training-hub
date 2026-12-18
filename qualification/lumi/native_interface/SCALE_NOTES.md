# Evidence needed for Prelude at scale

These are source-review findings against `OpenEuroLLM/post-training@dc94ffcd228bf504d74449dfb1d77ea52f2870c2`, not observed GPU failures.

The public-interface trial verifies interrupted training, same-topology continuation, completed workers and checkpoint lineage. The short postflight verifies a separately loadable HF checkpoint. Neither establishes 64K capacity, throughput or cross-site parity.

## Record every rank at the native boundary

Keep this optional instrumentation in the training producer or its qualification patch, with one JSONL stream per rank. The hub should retain and compare the observations.

- Record hostname, global/local rank, visible-device mapping, device name and total memory. Record the pinned image and exact torch, ROCm, Transformers, Accelerate, DeepSpeed, FlashAttention and Liger versions.
- Observe the actual batch entering loss computation: sequence lengths, supervised-token counts, and packed position-reset counts. A configured context limit alone is not evidence of a full 65,536-token batch. Require at least one full-length training batch on every rank for the capacity result.
- Record allocated and reserved memory peaks separately across model load, forward/backward/optimizer, checkpoint save and resume. Include free/total device memory at phase boundaries: PyTorch peaks omit non-PyTorch allocations. Avoid gathering full tensors or inserting barriers solely for telemetry.
- Record elapsed load, training-step, checkpoint-save and restore times, including failed stages. State whether the patched FlashAttention/Liger path actually ran. TRL 0.29 already requests `skip_logits` when Liger is enabled; observe the installed runtime rather than adding a second loss implementation.

The existing `GpuMemoryCallback` logs rank 0 only and resets peaks at training start and each log. It intentionally excludes model-load memory, so its output cannot establish the largest rank's peak or load/save headroom. Native resume fingerprints also convert local tensors to FP64 for aggregate statistics; measure that path's peak before using it at scale.

## Qualify the export path before a full run

`InferenceCheckpointCallback` has a collective state-dict gather for FSDP, but its other path calls `model.save_pretrained` on rank 0. There is no explicit DeepSpeed ZeRO-3 gather. The full scale recipe enables this callback every 1,000 steps and at the final step; treat that path as unqualified until the native producer handles or demonstrates correct ZeRO export.

The startup/capacity/distributed probes disable this separate callback. Their Trainer-managed full checkpoints are a different save path, with the proposed ZeRO configuration requesting 16-bit model gathering. Load and roundtrip those actual weights before evaluation. A successful full-checkpoint export does not qualify the separate 1,000-step inference callback.

For evaluation on both sites, use the same frozen native task subset, policy, generation settings and identified HF model export. Retain per-item generations, failures and runtime identities. Matching short-probe logits or a tiny evaluation is workflow evidence; it cannot substitute for complete Taskboard coverage or a scientific equivalence decision.
