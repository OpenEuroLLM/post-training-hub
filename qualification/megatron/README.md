# Comparing Prelude SFT in TRL and Megatron

This evaluates Megatron as an alternative to the current TRL SFT path.

The CPU token/mask and native loss-reduction checks pass. The actual LUMI run preserves
all 399 Prelude tensors byte for byte through conversion and HF-format disk
readback. All six forward cases run, with measurable HF/Megatron differences:
maximum target log-probability delta 0.281. **Numerical parity is not qualified.**
Native checkpoint save/reload also preserves every tensor and the scientific
configuration. Eight-GCD training is being tested; Megatron 64K training remains
unmeasured.

Three choices make the first comparison straightforward:

- Start with the released Prelude template's supervision. The stock Megatron chat formats differ;
  a small opt-in preparation patch passes all 12 authored cases. The control consumes frozen
  token rows, so it does not use the patch or render conversations again.
- Start with one conversation per row and global per-token loss. This avoids
  treating chat stops as document boundaries or weighting short answers more.
- Keep all 262,145 vocabulary rows, including PAD. TP1 preserves them without
  introducing extra logits into the softmax.

The next step is this bounded eight-GCD engineering control, including
first-update gradient checks:

| Setting | TRL | Megatron |
|---|---|---|
| Checkpoint and data | Same identified Prelude export and frozen rows | Same |
| Parallelism | ZeRO-3, DP8 | TP1, PP4, DP2; distributed optimizer |
| Context / global batch | 512 / 8 | 512 / 8 |
| Microbatch / accumulation | 1 / 1 | 1 / 4 pipeline microbatches |
| Loss | Global supervised-token mean | Same |
| Planned optimizer | AdamW, constant LR; no weight decay | Same; runtime binding pending |
| Rendering / packing | Already tokenized; one conversation per row | Same |
| Liger | Off for the first control | Not used |

See the [runtime commands](RUNTIME.md) to prepare the next allocation,
[comparison contract](COMPARISON.md) for the scientific choices, and
[review outcomes](REVIEW.md) for the independent checks. Exact versions and hashes
are in [provenance.json](provenance.json).
