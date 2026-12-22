# Prelude SFT: TRL vs. Megatron

TRL is the current SFT stack for the released 9.09B Prelude checkpoint. This directory evaluates native Megatron as an alternative; no adoption decision has been made.

## Fresh LUMI comparison (2026-12-22)

Both stacks completed 32 BF16 updates and exported their trained checkpoints on
one eight-GCD node. With native gradient accumulation fusion disabled, both
output heads changed, every audited tensor was finite, and all 117 saved-config
checks passed. The [reviewed evidence](lumi-matched32-fusion-off-20261222.json)
retains the exact inputs, timing scope, losses and export checks.

| Stack | Parallelism | Median measured update (s) |
| --- | --- | --- |
| TRL | ZeRO-3 / DP8 | 1.598 |
| Native Megatron | TP1 / PP4 / DP2 | 1.006 |

These are short **512-token** measurements with different timing
scopes. The 1.588 ratio is descriptive; numerical parity, steady-state throughput
and 64K performance remain open. The first two diagnostic losses differ by
about 0.66% and 0.62%. The older fused-gradient timings below remain historical
evidence, with their original failures and limitations preserved.

## LUMI corrected-provider check (2026-12-21)

The [HIP6 operator and forward audit](lumi-target-abi-operator-forward-20261221.json)
passes all declared exact attention identities with the corrected provider and
reproduces the original provider's failures. All six Prelude forward cases are
finite, and tracing preserves the saved baseline outputs and losses exactly while
observing the actual TE-to-FA Python route. HF/native outputs remain different;
no full-model passing tolerance was declared. For the first case, embedding and
layer-0 input are exact, with the first observed difference after native fused
input normalization/QKV projection, before attention. Gradient/update comparison
and mathematical equivalence remain unqualified.

## TensorWave status (2026-12-19)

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

### LUMI matched control (2026-12-20)

**Use these numbers as historical execution timings only.** A [later review](lumi-training-timing-applicability-20261221.json) found the same container and fused-gradient settings as the failing APEX path, plus 256 `No valid solution found!` warnings in the native run. The historical run did not record head gradients or the loaded APEX binary, so its exact impact remains unproven. A meaningful speed comparison needs a working output-head path and new correctness checks.

Both TRL and native Megatron completed an audited 32-update matched training control on one LUMI node (eight MI250X GCDs) with clean scheduler termination. TRL remains the current Prelude SFT stack; native Megatron remains an alternative under evaluation.

Both runs used the same container image, released Prelude 9.09B checkpoint, and 16 frozen synthetic pretokenized rows (512-token context, global batch 8, BF16) on a 2/10/20 schedule (2 diagnostic, 10 warmup, 20 measured updates).

| Stack | Parallelism | Median step time (s) | Max peak allocated memory (GiB) |
| --- | --- | --- | --- |
| TRL | ZeRO-3 / DP8 | 1.583 | 29.54 |
| Native Megatron | TP1 / PP4 / DP2 | 0.946 | 35.58 |

Step time is the median across the 20 measured updates of the cross-rank **MAX** update duration; memory is the maximum allocator-reported peak allocated GiB across measured ranks and steps (not total or reserved device memory). The TRL-to-native step-time ratio in this short control is **1.67×**; this is not a production speedup or adoption result, and framework timing scopes differ.

Native execution used the explicit, pinned BF16-to-FP32 weight-gradient rocBLAS dispatch workaround owned by ROCm/TransformerEngine; see [WGRAD.md](WGRAD.md), [MATCHED_CONTROL.md](MATCHED_CONTROL.md), and [TRAINED_READBACK.md](TRAINED_READBACK.md) for workaround mechanics, control/audit procedures, and checkpoint readback.

See the [paired evidence](lumi-training-control-20261220.json) for exact pins, measured updates and independent review.

**Trained-checkpoint readback passed:** With the [known Bridge correction](bridge-readback-known-fix-20261220.json), two fresh iteration-32 exports match on all 399 tensors; 354 changed from the parent and all finiteness checks passed. The [independent ledger](lumi-trained-checkpoint-readback-20261220.json) retains the first failed attempt and the successful retry’s exact scope.

**Open gates:** Numerical and mapped-gradient parity, complete native checkpoint-key consumption and optimizer/RNG resume remain unresolved. This short 512-token control supports no conclusion on steady-state throughput, training quality, 64K-context training, or inference. Historical LUMI failure records and environment notes remain in [RESULTS.md](RESULTS.md), [AUDIT.md](AUDIT.md), and [RUNTIME.md](RUNTIME.md).
