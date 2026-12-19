# Prelude SFT: TRL vs. Megatron

TRL is the current SFT stack for the released 9.09B Prelude checkpoint. This directory evaluates native Megatron as an alternative; no adoption decision has been made.

## Current status (2026-12-19)

- **TensorWave matched control complete:** Both TRL (ZeRO-3 / DP8) and native Megatron (TP1 / PP4 / DP2) completed 32 updates on one 8× MI325 node with clean terminal execution, using the same released checkpoint and 16 frozen 512-token synthetic rows. Across the 20 measured updates, median max-rank step time was **0.674 s** for TRL (**29.54 GiB** peak allocated per GPU) and **0.449 s** for native Megatron (**35.58 GiB** peak allocated per GPU) — roughly **1.50×** faster per step on native in this short diagnostic, with slightly different timing scopes. See [TENSORWAVE.md](TENSORWAVE.md).
- **Trained-checkpoint readback passed:** Two fresh reloads and exports of the trained native checkpoint passed the checks for matching tensors and configuration, finite weights, and changes from the parent checkpoint. Optimizer/RNG resume and forward parity remain separate checks.
- **Still unqualified:** Numerical parity remains open (prior six forward cases / 97 scored targets showed a maximum target log-probability difference of **0.312** against HF). Mapped gradient parity, steady-state throughput, model quality, and 64K context scaling are also unqualified.
- **Foundational checks complete:** Base HF↔Megatron weight conversion and checkpoint roundtrip preserve all 399 tensors byte for byte. Actual training masks and loss denominators were also verified.

## Documentation

### TensorWave evaluation and workflows

- [TENSORWAVE.md](TENSORWAVE.md) — 8× MI325 matched control results, what they establish, and what remains open
- [MATCHED_CONTROL.md](MATCHED_CONTROL.md) — procedure and auditing steps for the matched TRL/Megatron control
- [TRAINED_READBACK.md](TRAINED_READBACK.md) — repeatable HF export check for a trained native checkpoint
- [ACTIVATIONS.md](ACTIVATIONS.md) — single-MI325X forward activation localization (exact through layer-0 input; first compared non-exact boundary at `layer.0.q_proj`; [evidence](tensorwave-forward-localization-20261219.json))
- [tensorwave-training-control-20261219.json](tensorwave-training-control-20261219.json) — compact evidence ledger (exact metrics, attempts, hashes, and source pins)

### Shared design and baseline checks

- [COMPARISON.md](COMPARISON.md) — scientific choices and comparison contract
- [GRADIENTS.md](GRADIENTS.md) — two-rank CPU loss-normalization checks
- [REVIEW.md](REVIEW.md) — independent review notes
- [provenance.json](provenance.json) — baseline versions and artifact hashes

### Historical LUMI records (paused)

LUMI work is strictly paused and kept separate from the TensorWave runs above. Earlier 8-GCD LUMI runs finished a 4-update TRL control while native Megatron hit a ROCm/TE `hipBLASLt` backward GEMM error. Those historical outcomes and environment notes are preserved in [RESULTS.md](RESULTS.md), [AUDIT.md](AUDIT.md), and [RUNTIME.md](RUNTIME.md).
