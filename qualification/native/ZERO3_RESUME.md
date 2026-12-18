# Resident ZeRO-3 resume verification

The native integration now inspects ZeRO-3's resident master partitions before
unwrapping the optimizer. DeepSpeed clears its base optimizer's `param_groups`
between steps and after checkpoint serialization. The original callback followed
those empty groups and wrote `[]` on every rank of an actual Prelude 9B run.
The qualification harness refused those records; they remain invalid evidence.

DeepSpeed's own `_set_fp32_optimizer_param_groups` associates flat subgroups with
base optimizer groups. The corrected callback follows that same association
without mutating it or calling `state_dict`. For each subgroup it records:

- Original parameter names, IDs, shapes, local partition sizes, padding and
  partition count, together with subgroup and optimizer-group identities.
- FP32 master and low-precision model shard statistics and dtypes.
- Every associated base optimizer state, including moments and step counters,
  plus tensor shapes/dtypes and optimizer-group settings.

All shard values contribute to float64 sums and squared sums. Chunking bounds
temporary memory; it does not sample the weights. These are aggregate
fingerprints with relative tolerance `1e-9` and no absolute tolerance floor for
the ZeRO-3 representation, **not byte-exact proofs**.
They do not verify in-memory scheduler, RNG or sampler restoration.

The extension supports resident, non-offloaded ZeRO-3 optimizer state. Missing,
empty, offloaded, swapped or unrecognized state fails explicitly. The ordinary
DDP/FSDP path retains its existing representation; empty saved and loaded lists
can no longer compare successfully. Old empty records cannot be upgraded by
inventing evidence after the fact: qualify a newly saved checkpoint from the
new pinned producer.

## Evidence and next gate

The actual TensorWave checkpoint schema was read with `torch.load(...,
mmap=True)` without loading a GPU model: two FP32 subgroups, 1,002,476,160 and
134,219,776 elements, mapped to one optimizer group; each had FP32 Adam moments
and step 16. This confirms the storage contract, not successful restoration.

The native CPU tests serialize and reload real AdamW state into distinct master
objects, clear the groups as DeepSpeed does, and verify both weights and state.
Corruption checks cover master/model values, moments, steps, layout, dtypes,
settings and added state. Original callback regressions also pass. The existing
full native qualification command applies the shipped production and test
patches to pinned source; the focused native tests are `test_resume_check.py`
and `test_zero3_resume_check.py`.

Actual ZeRO-3 save → fresh-process load → verification → next update remains a
runtime gate until a new candidate completes it. Keep the saved checkpoint,
rank fingerprints, logs and producer pin together. See
[zero3-resume-results.json](zero3-resume-results.json) for the CPU evidence and
review record.

Opus 5.5 high found no blocking defect in subgroup/state association. Its review
led to five additional checks: local verification errors join the per-rank
failure reduction; tiny moment changes cannot disappear below an absolute
tolerance floor; orphan state is rejected; equal-sized subgroups are tested with
swapped state; and mismatch messages identify the differing metadata keys.
The same tests reject fresh, initialized optimizer state when it substitutes for
restored moments. Live distributed verification remains the next gate.
