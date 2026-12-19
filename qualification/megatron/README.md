# Prelude SFT: TRL vs. Megatron

TRL is the current SFT path for the released 9.09B Prelude checkpoint. This work evaluates native Megatron as an alternative; no adoption decision has been made.

## Current status

- **Verified:** CPU masking and actual dataloader checks pass. HF↔Megatron conversion preserves all 399 tensors byte for byte, including the physical 262,145 vocabulary and 145 RMSNorm epsilons (`1e-6`). Native checkpoint save, reload, and export also pass byte-exact verification.
- **TRL control complete:** An eight-GCD control run finished four updates and final HF export. The two measured 512-token steps took **1.62 s** each with **29.54 GiB** peak allocated memory per GCD.
- **Open numerical delta:** All six forward test cases run, with a maximum target log-probability delta of `0.281` against HF. Numerical parity is not yet qualified.
- **Native training blocked:** The eight-GCD Megatron control reshards, loads data, and completes forward, then fails in the first backward pass on a ROCm/TE `hipBLASLt` GEMM error in the MLP down-projection weight gradient (not the odd vocabulary or LM head). Native training speed and 64K support remain unmeasured.

## Eight-GCD control setup

Both paths use the same released checkpoint, frozen pre-tokenized rows (one conversation per row), and global supervised-token mean loss, keeping all 262,145 vocabulary rows intact:

| Setting | TRL | Megatron |
| --- | --- | --- |
| Parallelism | ZeRO-3, DP8 | TP1, PP4, DP2 (distributed optimizer) |
| Context / global batch | 512 / 8 | 512 / 8 |
| Microbatch / accumulation | 1 / 1 | 1 / 4 pipeline microbatches |
| Optimizer | AdamW, constant LR, no weight decay | Same (runtime binding pending) |
| Precision / attention | BF16, SDPA, Liger off | BF16 |

This short 512-token control verifies execution behavior; it is not a steady-state throughput or quality benchmark.

## Documentation

- [AUDIT.md](AUDIT.md) — local log verification and the exact restart boundary while LUMI is paused
- [RESULTS.md](RESULTS.md) — LUMI run outcomes, TRL timing/memory details, and the native GEMM blocker
- [COMPARISON.md](COMPARISON.md) — scientific choices and comparison contract
- [GRADIENTS.md](GRADIENTS.md) — two-rank CPU normalization check and deliberate scaling failures
- [RUNTIME.md](RUNTIME.md) — commands and environment setup for the next allocation
- [REVIEW.md](REVIEW.md) — independent review outcomes
- [provenance.json](provenance.json) — exact versions, commits, and artifact hashes
