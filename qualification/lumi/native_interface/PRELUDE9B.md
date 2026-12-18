# Prelude 9B on LUMI: Qualification Results (2026-12-18)

Real Prelude 9B dense 65,536-token training succeeded on two LUMI nodes (16 GCDs) using resident DeepSpeed ZeRO-3, BF16, FlashAttention 2, and Liger, including native checkpoint 2 → 4 continuation and a short checkpoint readback. All runs used synthetic data and bounded schedules; this qualification is not release-eligible and does not establish end-to-end production readiness. See [README.md](README.md) for the workflow guide and the [compact qualification ledger](../../../docs/qualifications/lumi-prelude9b-20261218.json) for exact version pins and artifact digests.

## What worked

- **Two-node dense 64K training and recovery:** Across 2 nodes (16 GCDs) on 65,536-token examples (65,517 supervised assistant tokens), training resumed from checkpoint 2 to step 4 via canonical-path public finish/resume/status continuation while leaving source and parent artifacts unchanged. Across all 16 ranks during resumed training only, per-rank memory peaked at 43,282,514,432 allocated bytes (~40.3 GiB) and 46,225,424,384 reserved bytes (~43.1 GiB).
- **Backward-pass fix:** Setting `gradient_checkpointing_kwargs.early_stop=true` resolved the retained first-backward failure involving released ZeRO-3 parameter shapes. Disabling Liger alone did not resolve it.
- **Short checkpoint readback:** The final step-4 checkpoint loaded on 1 GPU with SDPA and BF16 on a 64-token prefix, producing finite forward outputs and exact roundtrip logits. This is a short integrity check, not 64K inference.
- **Separate one-node trials:** A one-node (8 GCD) startup run completed 16 steps and a separate 2-item diagnostic evaluation (not model-quality evidence). A separate one-node sparse 64K run completed 6 steps with 15 supervised tokens per example; it is not evidence for dense one-node training.

## Caveats and retained failures

- **Checkpoint boundary:** The parent dense run observed 3 loss batches per rank, but only checkpoint 2 was committed; the extra batch was not committed.
- **Resume guarantees:** Native continuation verified aggregate weight and optimizer fingerprints across all 16 ranks within native tolerances. It does not claim exact RNG, sampler, or in-memory scheduler restoration.
- **Retained harness failure:** An initial recovery controller rejected a scratch-path alias after checkpoint 2 was saved. That harness failure is retained separately from the successful canonical-path public continuation.
- **Skipped dense evaluation:** Final evaluation of the dense step-4 checkpoint was not run because only ~178 seconds remained in the allocation.

## What remains unqualified

Full datasets and training schedules, periodic inference exports, cross-site numerical parity, and Prime RL remain unqualified. The LUMI allocation ended cleanly at its scheduled boundary, and an empty queue was observed afterward.
