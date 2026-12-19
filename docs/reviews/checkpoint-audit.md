# Native checkpoint audit review

The [native CPU auditor](../../integrations/prime-rl/CHECKPOINT_AUDIT.md) at
`bdee993` passes source, reconstruction and CPU checks. Its exact
source and evidence hashes are in the [pin](../../integrations/prime-rl/CHECKPOINT_AUDIT_PIN.json).
The hub retains the integration; Prime-RL owns the implementation.

Review reproduced an important false acceptance in the earlier helper: a finite
model tensor and matching export could pass even when that tensor was absent
from the optimizer's parameter groups and saved state. The correction requires
exact model-to-optimizer membership. Persistent buffers and frozen saved tensors
are explicitly unsupported rather than guessed from missing optimizer state.
Opus 5.5 high completed review and accepted this narrow correction.

All 64 CPU tests pass, including real two-process Gloo/DTensor checkpoint
reconstruction, missing and overlapping saved chunks, nonfinite tensors, byte
differences, omitted optimizer state and failed CLI reports. Independent review
reran those same tests and both actual CLI entrypoints from an exported source
snapshot. These are overlapping checks, not 128 distinct cases. The retained
patch reconstructs the exact native Git tree. A formatting and import-order
follow-up makes the code pass native Ruff checks; both helper implementation
ASTs remain unchanged. Packaging adds no runtime dependencies.

This supports the artifact-identity and training-state checks in SPEC N01 and
T04. It does not establish optimizer restoration, successful native shutdown,
trainer/sampler parity or a qualified release. The validation runtime is CPU
PyTorch 2.10; execution against actual site checkpoints remains unqualified.
