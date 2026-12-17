# Standalone SFT implementation review

The standalone interface in `148c403` gives a run its own small descriptor,
model pins and native YAML. It calls the same preparation and collection
services as the existing campaign interface. Existing receipt formats and
campaign commands remain supported.

Opus 5.5 high reviewed the implementation twice. The follow-up found no remaining
correctness blocker and required confirmation of the final native failure test
and broader regression results before qualification. Those checks passed:
260 targeted and 196 core/service/CLI checks, followed by all five actual-native
CPU cases on the source and test files recorded in the
[native qualification ledger](../qualifications/standalone-sft-native.json).
The complete frozen first-party suite is recorded separately from these checks.

## Findings and decisions

| Finding | Resolution |
| --- | --- |
| The first integration test reconstructed the standalone recipe from the campaign, leaving the actual shipped example untested. | The native cases now copy the shipped standalone directory, including its model pins. Only explicit CPU dtype, length and packing overrides are applied. |
| `sft check` accepted configurations outside the adapter's supported contract until local bindings were supplied. | A shared early check verifies method/backend, required mappings, offline settings and ownership of input/site fields. The native producer still owns its scientific schema. |
| Parsing and hashing authored files in separate reads could retain mismatched evidence during an edit. | Both standalone and campaign loaders now parse and hash one retained byte buffer. Controlled edit tests verify that parsed settings and pins describe the same snapshot. |
| Missing files, directories and internal symlinks needed explicit error coverage. | Structured error cases cover these inputs; standalone references stay inside the run directory and reject internal symlinks. |
| Copying a directory might be confused with recovery or a new identity scheme. | Copying alone selects neither behavior. Fresh preparation creates a new run; explicit resume requires the original authored bytes, inputs, site and prior handoff. No path-derived identity or cross-entrypoint resume was introduced. |
| Failure testing needed to inspect remaining runtime state. | The actual native parser rejects an unknown setting and retains failed preparation. The output root contains only an unheld ownership lock, with no run, execution directory or current-attempt pointer. Nonblocking reacquisition verifies the lock was released. |

The first remaining-state assertion incorrectly required an empty output root
and failed on the intentionally persistent ownership lock. That failed result
is retained in the ledger. The corrected assertion tests the ownership contract;
it does not delete the lock or hide the original failure. The final five-case
run passed against the committed test file.

The native cases exercise actual producer preparation and SFTTrainer/collator
construction for packed and unpacked multilingual/tool fixtures, preserving all
five assistant targets. Collection and continuation preparation use explicit
synthetic process evidence. They do not launch the generated command, perform an
optimizer update, or qualify full-state recovery, a container or a GPU site.

## Scoped residuals

- The same-byte snapshot correction covers **authored run/campaign inputs**.
  Bindings and site configuration still have separate parsing and pinning reads;
  extending the snapshot helper to those inputs is a follow-up. No stronger
  concurrent-edit guarantee is claimed for those files.
- Existing `campaign check` preserves its earlier validation behavior; both
  preparation routes enforce the same adapter contract, and standalone
  `sft check` performs it early.
- The standalone model document is intentionally self-contained. It can diverge
  from a different campaign's model document; sharing those files is not an
  implicit inheritance mechanism.

Gemini 4 Neon authored the revised human entry points and collaboration guide.
The [design review](stage-composition.md) records its editorial choices and the
decision to keep higher-level composition as optional campaign notes.
