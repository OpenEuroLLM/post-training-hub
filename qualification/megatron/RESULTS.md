# LUMI control results (18 December)

These runs evaluate native Megatron against the current TRL SFT path using the released 9.09B Prelude HF checkpoint and its declared RMSNorm epsilon (`1e-6`). They do not claim equivalence with historical pretraining records, which declare `1e-5`.

## Summary

| Check | Outcome |
| --- | --- |
| Masking & data loading | Passed: 12 CPU mask cases, native dataset builder (32 samples), and TRL dataloader (16 rows) pass exact token/label checks |
| HF → Megatron → HF | Passed: all 399 tensors match byte for byte; 262,145 physical vocab and 145 norm epsilons (`1e-6`) preserved |
| Forward comparison | Executed 6 cases; max target log-probability delta is `0.281` vs. HF (no parity tolerance qualified) |
| Native checkpoint cycle | Passed: save, reload, and export match all 399 tensors and scientific config on independent CPU verification (kept distinct from an earlier timed-out GPU verification attempt) |
| TRL 8-GCD control | Completed: 4 updates and final HF export; 8-rank tokens, labels, and global denominators (122, 124) verified |
| Native 8-GCD control | Blocked: initialized, resharded to TP1/PP4/DP2, loaded data, and passed forward; failed in first backward before an update |

## TRL eight-GCD control

The control ran with ZeRO-3 (DP8), context length 512, microbatch 1, global batch 8, BF16, SDPA, Liger off, and communication overlap off on frozen pre-tokenized rows.

- **Step time (last 2 of 4 steps, max across 8 ranks):** `1.61974 s` and `1.62052 s`
- **Maximum allocated memory per GCD:** `31,714,776,064` bytes (`29.54 GiB`) per GCD
- **Scope:** Timing excludes initialization, batch retrieval, and final HF export, while retaining native TRL entropy and token-accuracy computation. Two short steps establish execution behavior, not steady-state throughput or model quality.

Full per-rank observations, gradient norms, runtime dtypes, and trace hashes are in [lumi-trl-training-control-20261218.json](lumi-trl-training-control-20261218.json). The final HF export completed, though it has not been reloaded or evaluated here.

## Native Megatron blocker

The native run fails on the first backward pass—before any optimizer update—in the MLP down-projection weight-gradient (`wgrad`) GEMM, ruling out the 262,145 vocabulary or LM head as the cause.

- **Stack:** `TE 2.4+51e3bf61` on ROCm `6.4.4`
- **Error:** No `hipBLASLt` algorithm found for BF16 inputs `[512, 1, 12288]` and `[512, 4096]` (NT layout), FP32 output `[4096, 12288]`, 32 MiB workspace
- **Status:** Both final pipeline ranks fail identically. No workaround altering gradient fusion, dtype, or vocabulary has been applied.

A compatible kernel path is required before native training performance or quality can be measured. Exact shapes, strides, and options are preserved in [lumi-native-training-failure-20261218.json](lumi-native-training-failure-20261218.json).

The [isolated diagnostic](WGRAD.md) reproduced the TE failure on one MI250X GCD.
An explicit rocBLAS call with the same BF16 inputs and FP32 gradients passed
overwrite and accumulation checks against all 50,331,648 CPU FP32 reference
elements (maximum absolute error `1.073e-6`). This identifies a working kernel
alternative; no framework dispatch change or full-model training fix is qualified.

## Run notes

- **Checkpoint verification:** Earlier attempts resolved an overlong multiprocessing socket path (fixed with a short node-local `TMPDIR`) and an unconditional ModelOpt import during BF16 reload. The subsequent GPU reload/export run timed out during verification; a separate CPU run completed all 399 tensor and config checks, and both records are kept distinct.
- **Native training:** The first attempt required an explicit evaluation interval (`4`, despite zero eval iterations). The second surfaced the `hipBLASLt` failure, and a third observation-only run captured the exact GEMM signature with all scientific settings unchanged.

See [README.md](README.md) for the overview, [COMPARISON.md](COMPARISON.md) for the comparison contract, [RUNTIME.md](RUNTIME.md) for reproduction commands, [REVIEW.md](REVIEW.md) for review outcomes, and [provenance.json](provenance.json) for pinned revisions.
