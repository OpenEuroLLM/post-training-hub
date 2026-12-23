# Checkpoint-3 to step-4 recovery

`trainer.resume.toml` and `orchestrator.resume.toml` preserve the original planned
continuation: explicit `ckpt.resume_step = 3`, `max_steps = 4`, and the same
model, data, optimizer settings, native output tree and topology. Only site path
prefixes have become binding placeholders. The five initial-role configs and
these two continuation configs have their original pre-substitution byte pins
in `PROVENANCE.json`; those hashes do not identify the templates or your
newly bound copies. Preserve your own config hashes and native effective dumps.

**A later native recovery completed on TensorWave.** It loaded checkpoint 3,
completed update 4 and saved the next checkpoint/export; trainer and orchestrator
exited zero and supervised cleanup completed. All 399 saved Adam counters
advanced 3→4, optimizer groups stayed unchanged, and scheduler/progress changes
matched the native step. The [separate receipt](../../../../../qualification/prime_rl/tensorwave/native-step4-resume-readback-eval-20261223.json)
retains the original failed run unchanged. This scoped result does not establish
complete resident model/optimizer tensor equality or deterministic replay.

The 16 shipped samples were English math, including three useful 32K sequences.
Mean sampled-action K3 `0.000428306` exceeds the practical `~0.0001` aim;
maximum log-probability error `0.374171` exceeds `0.2`. The short HF readback
passed and the 64-item evaluation scored 49 correct versus the SFT parent's 50;
neither establishes numerical parity or learning gain.

Before a recovery experiment, establish stopped-process
ownership and complete checkpoint state, preserve the original attempt and
logs, and choose an adequate fresh allocation. Inspect native checkpoint and
transport behavior at the exact pinned source; do not delete checkpoints or
silently consume stale future batches. Keep the original output relationship:
trainer `native/trainer`, orchestrator `native/trainer/run_default`. Merely
binding a fresh empty output tree cannot restore the old checkpoint.

The observed recovery preserved the whole old orchestrator output, packed
rollouts, logs and W&B trees before launch, then supplied an independent copy of
orchestrator progress 3. Full before/after hashes confirmed the original trainer
checkpoint 3 and HF export 3 were unchanged. Stock startup deletes the active
packed-rollout directory and can overwrite active orchestrator progress; preserve
the originals before reusing this layout.

Use the resume copies already bound in the original `$WORK/config`, verified
against the config hashes retained at preparation time. Do not rerun the start
binding snippet against that populated work tree: it deliberately refuses an
existing config directory or native output tree.

The planned inner commands use the same ordinary role entrypoints and three
inference configs in `OPERATOR.md`, with `orchestrator.resume.toml` and
`trainer.resume.toml` replacing the start configs and Torchrun rendezvous ID
`merged-stock-resume`. Require the new orchestrator control to identify
`resume_step = 3` before starting the trainer. Retain fresh role logs separately.

The completed recovery attempt used 1,800 seconds plus a separate 300-second cleanup
reserve, replacing the original planned 600-second run budget without changing
science or completion rules. Startup policy-v3 broadcast, both inference update
responses and dispatch labels were retained. RNG/data cursors were not saved.

Use retained arrays for token counts: this update contained 227,107 tokens,
including 225,059 loss tokens, with no padding. Native saved progress increased
by 262,144 because its first-microbatch estimate overcounts variable lengths;
its sample increment of two counts local microbatches. The estimate also affects
throughput/MFU reporting, so the recovery receipt makes no performance claim.
