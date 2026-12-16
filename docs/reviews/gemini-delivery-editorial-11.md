# Gemini delivery editorial review 11

### Editorial recommendation

- **`README.md`, `docs/WORKFLOWS.md`, `docs/COLLABORATION.md` — No change.**
  - All three guides already teach passing the lock IDs printed by `hub freeze` (`lock:<baseline-prefix>`, `lock:<treatment-prefix>`) and never introduce `--arm`. Mentioning `--arm` or adding a `LOCK_ARM_MISMATCH` troubleshooting bullet would add noise to the happy path when the CLI `--help` and error message now explain the rule at the exact moment a user needs it.
  - Keeping `scripts/qualify_checkout.py` out of `README.md` preserves `README.md` as a researcher quick-start rather than a maintainer checklist.
- **`docs/TEST_MATRIX.md` — Add one maintainer sentence** at the end of `## Portable review handoff` (after line 89, where fresh-repo handoff verification is already covered):

  > For opt-in maintainer qualification, `scripts/qualify_checkout.py --output NEW_DIRECTORY` runs the 32-command public-CLI author/reviewer journey in fresh local clones with separate locked offline environments and checks metrics and report-byte equivalence without modifying the source checkout or pushing/uploading.

---

### CLI recovery ergonomics assessment (`src/prelude_hub/cli.py`)

**What works well**
- **Fail-closed before side effects:** Conflicting `--arm` is rejected before `hub.run` creates `.hub/work` or records an attempt, eliminating silent baseline reruns without polluting runtime state.
- **Clear cause and benign redundancy:** `LOCK_ARM_MISMATCH` pinpoints the resolved `lock_id`, states plainly that the lock fixes its arm, and still permits a redundant matching `--arm` (`hub run lock:<treatment> --arm treatment`).
- **Actionable two-path recovery:** Both `--help` and the error hint cleanly distinguish lock IDs (arm fixed) from experiment YAML paths (`--arm` selects the arm, defaulting to `baseline`) and give concrete next commands.

**Minor non-blocking observations**
- **One-step recovery in busy stores:** In a large multi-release store, bare `hub inspect --kind lock` can return many locks. Since the handler already loaded the lock payload (`spec_digest`, `arm`), a small future polish would be to include the matching sibling lock ID directly in the hint when a unique sibling exists for the same `spec_digest` and current `implementation_identity()` (falling back to `hub inspect --kind lock` otherwise). Not necessary to block on—the current hint is already clear and accurate.
- **Mistyped YAML paths:** `hub run nonexistent.yaml --arm treatment` falls through `Path(reference).is_file()` into `hub.resolve(reference, "lock")` and reports an unknown lock rather than a missing file. That matches existing `hub run` behavior without `--arm`, so there is no regression.
