# Retained 3+1 recovery plan — unverified

`trainer.resume.toml` and `orchestrator.resume.toml` preserve the original planned
continuation: explicit `ckpt.resume_step = 3`, `max_steps = 4`, and the same
model, data, optimizer settings, native output tree and topology. Only site path
prefixes have become binding placeholders. The five initial-role configs and
these two continuation configs have their original pre-substitution byte pins
in `PROVENANCE.json`; those hashes do not identify the templates or your
newly bound copies. Preserve your own config hashes and native effective dumps.

**No recovery was executed for this trial.** The initial trainer finished three
updates, but orchestration/cleanup failed and the old allocation ended. Metadata
and checkpoint presence do not establish optimizer restoration or admit this
failed attempt to the ordinary Hub recovery/postrun route.

Before a recovery experiment, establish stopped-process
ownership and complete checkpoint state, preserve the original attempt and
logs, and choose an adequate fresh allocation. Inspect native checkpoint and
transport behavior at the exact pinned source; do not delete checkpoints or
silently consume stale future batches. Keep the original output relationship:
trainer `native/trainer`, orchestrator `native/trainer/run_default`. Merely
binding a fresh empty output tree cannot restore the old checkpoint.

Use the resume copies already bound in the original `$WORK/config`, verified
against the config hashes retained at preparation time. Do not rerun the start
binding snippet against that populated work tree: it deliberately refuses an
existing config directory or native output tree.

The planned inner commands use the same ordinary role entrypoints and three
inference configs in `OPERATOR.md`, with `orchestrator.resume.toml` and
`trainer.resume.toml` replacing the start configs and Torchrun rendezvous ID
`merged-stock-resume`. Require the new orchestrator control to identify
`resume_step = 3` before starting the trainer. Retain fresh role logs separately.

Acceptance would require actual restored model/optimizer state, startup policy
reload, completed update 4 and export, and clean per-role shutdown. None is
claimed by these templates. RNG/data cursor restoration and exact asynchronous
trajectory replay need their own evidence. The original planned resume budget
was 600 seconds plus 300 seconds for cleanup; budgets can change explicitly,
while scientific context and settings remain fixed.
