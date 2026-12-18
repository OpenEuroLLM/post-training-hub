# Prepared Prime-RL runtime candidate

Candidate `df06bf8` unifies the reviewed combined-run preparer with the optional ordinary RL observer and attention diagnostic on Prime-RL base `b277914`. Earlier runtime work on `b277914` omitted the preparer; this build restores it cleanly.

## Apply the patch

Apply [prepared-runtime.patch](prepared-runtime.patch) **once** to a clean upstream `bd555379` checkout (see [PREPARED_RUNTIME_PIN.json](PREPARED_RUNTIME_PIN.json) for full commit and tree hashes). Do not stack separate preparer, observer, or attention patches on top.

The newly combined code and tests are byte-identical to their reviewed components. The only merge resolution was keeping both sections in `skills/configs/SKILL.md`.

## Everyday use

The `prepare_rl` CLI is unchanged—follow the [combined-run preparation guide](COMBINED_PREPARATION.md). Both the [ordinary RL observer](ORDINARY_RL_OBSERVATION.md) and the [attention diagnostic](ATTENTION_DIAGNOSTIC.md) stay off by default and are not required for daily runs.

## Current status

This candidate is under runtime qualification; it is not an upstream merge or deployment release:

- **Verified:** 247 focused native CPU tests pass.
- **Authoring:** Fresh Terra/Luna trials pass mechanical and narrative review; [the ledger](../../docs/reviews/prime-combined-authoring.md) retains Luna’s instruction-compliance caveats.
- **TensorWave:** Actual frozen-container preflight, tiny GPU hook checks, full-model capture and all 32 native attention replays pass. Direct captured outputs differ at layer 0 despite matching inputs. A socket-path failure was corrected in the site binding and remains in the ledger. Real selected-data loading and reward-unit checks also pass.
- **Qualification:** Full-model numerical gates remain failed, historical pins are preserved, and LUMI stays paused until explicitly resumed. See the [TensorWave ledger](../../qualification/prime_rl/tensorwave/README.md).
