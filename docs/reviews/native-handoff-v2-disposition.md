# Native handoff correctness review

Opus 5.5 high reviewed the producer-owned integration on 17 December 2026.
The [original findings](native-handoff-v2-opus-findings.md) remain unchanged.
The source snapshot was based on hub `10af0d40`, including native integration
`8a52db7c`; the producer was pinned to `dc94ffcd`.

| Finding | Disposition |
| --- | --- |
| B1: exported source differs from the executed frozen copy | Preparation now compares both inventories and retains the exact frozen source. Collection reports a match or mismatch; mismatched-source history cannot resume. Native workers disable bytecode writes. |
| B2: reused, stale or sibling attempts | The existing run lock now encloses an atomic single-use claim and current-attempt check. Only a collected current parent can prepare its continuation. A stopped failure or refusal can continue in a new handoff. |
| B3: resume references older assets | Resume requires unchanged asset locations, frozen code/config and identical prepared inputs. Checks run before and after native preparation. |
| B4: native shell rendering | Reject paths and interpolated site/launcher settings containing unsupported spaces or shell metacharacters. The site environment file remains explicitly authored executable site configuration. General quoting support belongs upstream. |
| B5: process receipt ambiguity | Version 2 accepts explicit attempt receipts only; it ignores old run-level receipts. Reports include continuation/parent identity and cumulative-output scope. Guard refusal codes are distinct from ordinary failures. |
| R1: symlinked parent normalization | Preparation returns resolved paths, which are also used by the native renderer. |
| R2: inherited Python import shadowing | Producer commands set their own source path and disable user-site packages. A real integration case injects a shadow package and verifies correct source use. |
| R3: applying inside a Git checkout | Producer command environment limits Git parent discovery. The real integration case prepares under a nested Git worktree and verifies frozen patched source. |
| R4: redundant run-level launch | Per-attempt native preparation removes the initial run-level launch pair. Users execute the retained command, preserving its guard. |
| R5: missing GPU count | The binding fails early with an actionable positive-integer requirement. |
| R6: nested output | Preparation rejects handoffs inside the native run directory. |

The example's GPU/batch mismatch, busy message and blank-line row count are
corrected. The guide explains that collection holds the run lock, and that the
execution adapter takes its resources from the retained command. Site settings
are still pinned together: changing account, partition or wall time currently
requires a fresh campaign. Separating allocation-only overrides is an upstream
interface decision, not an implemented capability.

Validation includes focused hub coverage, native producer tests, actual upstream
CPU preparation and actual SFTTrainer/collator construction. The additional
integration cases exercise resume preparation, nested Git parents and an
inherited shadowing Python path. No CPU case claims GPU updates or full-state
restore. Live LUMI evidence is retained separately for its exact code and image.

LUMI testing independently found that collection's final source verification
rejected valid zero-byte Python package files. Commit `5f34af3` fixes source
verification without relaxing checkpoint weight checks. The failed harness run
and later corrected runs remain distinct evidence.
