# Native campaign handoff review — 17 December 2026

Two independent Opus 5.5 high source reviews examined immutable snapshots of the
maintained Prelude campaign, CLI, tests, and pinned upstream consumer. Each was
bounded to eight minutes; both returned normally without retries. The reviewer
ran no tests. CPU qualification and subprocess tests are separate evidence.

The first review required a worker-side supervision check before presenting the
handoff as usable. The second found that check substantively addressed and
required two smaller corrections: set offline flags before importing
Transformers, and align the human instructions with immutable prepared files and
the explicit Accelerate configuration. Post-review corrections are attributed
below; neither original review is relabeled as an unconditional approval.

## Findings and disposition

| Finding | Disposition |
|---|---|
| Preparation checked masks, but launch could load a changed tokenizer or render different masks. | Launch verifies tokenizer inventory and bytes, then compares every worker-rendered input ID and assistant mask with the pinned preparation before invoking native training. Mutation and semantic-drift subprocess tests cover refusal. |
| The guide allowed editing generated configuration and omitted the explicit Accelerate profile. | Commit `ea1b391` directs users to edit authored YAML, prepare a new handoff, and use the exact recorded command and working directory. Independently checked after the second review. |
| The new worker check imported Transformers before upstream enabled offline mode. | Commit `5c70536` sets Hugging Face offline flags before third-party imports and disables external logging. A fresh subprocess with inherited flags removed confirms the actual cached Hub constant is true. Independently checked after the second review. |
| Unicode `splitlines()` rejected valid multilingual JSONL containing U+2028, U+2029 or U+0085. | Parse LF-delimited bytes; test the Unicode separators and retain one source row. |
| Native settings failed only after entering the worker. | Reject unsupported keys, malformed scalar types, invalid enums, nonfinite learning rates and unsupported launch profiles during campaign checks. |
| The launcher was re-executed by multiprocessing child imports. | A tested `__main__` guard encloses the launcher. |
| Tracked-clean Git status missed untracked import shadows. | Preparation and launch reject untracked checkout changes. Later commit `779bedf` also rejects hidden index flags and ignored importable files outside ordinary interpreter caches; these additional defenses were independently inspected after the Opus snapshot. |
| Ambient Accelerate defaults, duplicate launches and silently replaced authored settings could change the intended execution. | Use an explicit hashed Accelerate configuration, unique run scope, persistent ownership lock and existing-output refusal. Unsupported authored settings are rejected. |

The real upstream CPU probe found another defect before the second review:
heterogeneous message fields became Arrow JSON values that TRL could not
truncate. The exporter now pads message fields consistently and verifies that
this changes neither token IDs nor masks. The qualification exercises actual TRL
preprocessing, rather than relying only on the exporter's own rendering check.

## Evidence scope

The separately executed native qualification uses post-training
`dc94ffcd228bf504d74449dfb1d77ea52f2870c2`: its configuration loader, tokenizer,
data loader, SFT filter, actual TRL preprocessing and collator preserve all five
expected assistant targets. A tiny random model supplies the Trainer interface;
there is no forward or training step and no bound Prelude model loading.
Reproduce with [the native qualification script](../../scripts/qualify_native_campaign.sh)
and its [retained-input instructions](../../qualification/native/README.md).
The observed JUnit receipt reports one passing test, no skips or failures:
`sha256:0f79f9a0478aa4b6321ba16a38b61b91625af94d8689b4c70e452318c1daffd6`.

The final focused suite passed **90 tests**, with **100% of 192 statements and
34 branches** in the campaign module. It covers the emitted launcher in separate processes: generated-input
changes, extra arguments, tokenizer drift, changed worker rendering, concurrent
ownership, reused output, hidden index flags, import shadows and early offline
initialization. Its scope is
the new handoff and its guards; these are not a fresh whole-repository or live
agent acceptance matrix. Retained test log:
`sha256:1113e4a75652ac13be001e6e9601091eb990460c19b7916a0b0ff79ace8d8cf2`;
coverage JSON:
`sha256:43e26c66c30a3957aa0314986b20545cd5f8a7a6e58cf440686bb92324e308c5`.

## Retained review identities

| Review | Snapshot manifest | Original result |
|---|---|---|
| First, 11:47–11:51 UTC | `sha256:a4e787f91062dcd1ca3cd0243ce8fd70e6dd9052889dfe7823836b080963cf9e` | `sha256:2ed2bd93bf027c3fd62f31e9222dba9c91baeb993eab18e4efa8eff3a463fbde` |
| Second, 11:55–11:57 UTC, source `4bdea4b` | `sha256:f4e72cf7c17a3c0729fac28aa20a7370d6d6b8814ceb1973bfe879f997e5f0df` | `sha256:cf8fb5c0d486fa2a94935283e18a4cd9e1d0e307e753ee8574568f38331e81f3` |

The first snapshot includes uncommitted implementation relative to `3bb3cd6`;
its manifest hashes identify the exact reviewed bytes. Raw prompts, source
snapshots, model responses and timing metadata remain in retained private review
storage. Later changes must not be attributed to unseen Opus-reviewed bytes.

## Remaining boundaries

- Model files are inventoried at preparation; they are not authenticated against
  a remote repository or rehashed at launch. Tokenizer files are checked again.
- Runtime checks render JSON rows. The actual Arrow/TRL consumer is separately
  qualified on the pinned CPU stack; arbitrary worker package versions need
  their own qualification. Native GPU launch and shared-filesystem locking have
  not been qualified by these checks.
- `one-assistant-prefix@1` removes reasoning from earlier assistant turns,
  including earlier tool-call turns. This is the existing fixed policy. Any
  scientific change needs a new adapter contract and a reasoning-bearing tool
  trajectory fixture; it is not an unannounced adjustment to this handoff.
- The generated launcher requires Python 3.11 or later. Model/tokenizer
  directories must contain regular retained files; ordinary Hugging Face cache
  snapshots with symlinked blobs need materialization.
- Dataset admission, canonical evaluation, release QA, native resume,
  multi-device execution and LUMI remain separately qualified work. The command
  retains `runtime_qualified: false` and `release_eligible: false`.
