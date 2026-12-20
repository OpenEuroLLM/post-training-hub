# TensorWave Matched Control Results (2026-12-19)

Both TRL and native Megatron completed a 32-update matched training control on one TensorWave node (8× MI325 GPUs) with clean terminal execution. Each run trained the released 9.09B Prelude checkpoint in BF16 on the same 16 frozen synthetic pretokenized rows (context length 512, global batch 8). These rows are diagnostic fixtures rather than training-corpus samples.

TRL remains the current Prelude SFT stack. Both training loops completed on MI325, giving an initial 512-token timing and memory comparison; it is not a production benchmark or adoption decision.

## Measured control summary

Both runs used the same 32-update schedule: 2 diagnostic updates, 10 warmup updates, and 20 measured updates. Per-update wall time is the **MAX** across all 8 ranks, and the table reports the median of those 20 maxima.

| Metric | TRL | Native Megatron |
| --- | --- | --- |
| Parallelism | ZeRO-3 / DP8 | TP1 / PP4 / DP2 |
| Measured window | 20 updates (after 2 diag + 10 warmup) | 20 updates (after 2 diag + 10 warmup) |
| Median max-rank step time | **0.674 s** | **0.449 s** |
| Peak allocated memory per GPU (measured window) | **29.54 GiB** | **35.58 GiB** |

In this window, the TRL-to-native step-time ratio is **1.50×**. Exact unrounded measurements, attempt records, and artifact hashes are recorded in [tensorwave-training-control-20261219.json](tensorwave-training-control-20261219.json).

## What these numbers establish

- **Clean execution on eight MI325 GPUs:** Both stacks completed 32 updates from the same released weights on the same frozen fixtures, with actual masks and loss denominators verified.
- **Relative step speed and memory in a short diagnostic:** Native Megatron ran about 1.50× faster per update than TRL on 512-token inputs while using ~6 GiB more peak memory per GPU.
- **Timing-scope caveat:** The two timers do not wrap identical metric work. Native step timing includes reduced-loss metric work, while TRL excludes later Trainer logging and loss gathering.

The trained native checkpoint also passed [readback](TRAINED_READBACK.md): two fresh reloads and exports produced matching tensors and model configuration, with finite weights and changes from the parent checkpoint. Optimizer/RNG resume and forward evaluation remain separate checks.

## What remains open

- **Numerical and gradient parity:** Both remain unqualified. Across six prior forward test cases (97 scored targets), the maximum target log-probability difference between native Megatron and HF was **0.312**. Mapped gradient parity has not been qualified.
- **Scale, steady-state performance, and quality:** A 32-update, 512-token fixture run does not establish steady-state throughput, a production performance ranking, training quality, or 64K context scaling.

## Earlier failed attempts

Two earlier runtime failures — concurrent AITER cache initialization and a TRL ZeRO-3 observer error — are preserved as failed attempts in the ledger; the corrected runs completed cleanly.

An earlier trained-checkpoint export also failed because embedding-sharing metadata was missing from the loaded native config. The fix checks that native saved arguments, HF config, Bridge, and the loaded model agree before adding only that absent config field, leaving defaults and weights unchanged.

## Procedures and related records

- **Control procedure and audit commands:** [MATCHED_CONTROL.md](MATCHED_CONTROL.md)
- **Trained-checkpoint readback workflow:** [TRAINED_READBACK.md](TRAINED_READBACK.md)
- **Detailed evidence ledger:** [tensorwave-training-control-20261219.json](tensorwave-training-control-20261219.json)
- **Historical LUMI runs (separate; testing resumed 20 December):** [RESULTS.md](RESULTS.md) and [AUDIT.md](AUDIT.md)
