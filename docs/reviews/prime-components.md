# Prime-RL component preparation review

The preparer belongs to the native `prime-rl-configs` package. The hub carries an
explicit [pinned patch](../../integrations/prime-rl/README.md), not another RL
configuration schema or process supervisor.

Opus 5.5 high reviewed the initial implementation and a revised snapshot. Both
reviews returned successfully. The follow-up accepted the documented scope and
previous fixes, with one remaining condition: call the native W&B pairing
validator. That condition is implemented and covered by asymmetric-component tests.

| Finding | Disposition |
|---|---|
| Automatic latest-checkpoint selection (`resume_step=-1`) may resume reused output. | Preserve the historical native setting; retain it in the report and explain its behavior. Preparation validates configuration only. Launch-state validation and guarded execution remain pending. |
| Unbounded `max_steps` can be omitted from serialized TOML. | Report JSON null, including explicit native `"None"`; test both forms. |
| Effective serialization may change native semantics. | Reload emitted TOML with the actual component classes and compare resolved models before writing. Refuse drift. |
| Shared component invariants need native checks. | Reuse native checkpoint, tokenizer, output-directory and W&B validators. Check model, sequence/horizon and NCCL settings without constructing combined `RLConfig`. |
| Trainer and orchestrator output directories differ natively. | Trainer uses `run/`, orchestrator uses `run/run_default/`; validate their relationship. This was found by inspecting the native shared validator during the review fixes. |
| Host equality is inappropriate for NCCL. | Preserve distinct listen/connect hosts; compare port, timeout, world size and transfer format. |
| Binding errors and unsafe string substitution. | Replace complete parsed string leaves and serialize TOML; reject duplicate JSON keys, unresolved/unused bindings and placeholder keys. No shell expansion. |
| A preparation report cannot identify actual later execution. | Record module hash/package versions and bind the patch through `upstream.json`. Document CLI/environment overrides and input/runtime identity as separate checks. |
| Private output / existing data. | Create a new owner-only bundle directory; refuse existing paths or symlinks. Write the report last; retain incomplete directories after I/O failure. |

The preparer deliberately requires equal trainer/orchestrator model names and
sequence limits, stricter than native special cases. It does not inspect models,
datasets, exclusion cursors or inference servers. These bounds are in the native
guide and emitted report. Historical code and runtime repairs are separate from
whether a recipe parses on the pinned current integration.

Final focused result: **48 tests**, **115 statements and 50 branches at 100%**.
The native sampler/think-format regression selection passed **16 existing tests**;
the hub's actual-native qualification passed **five cases** covering the four
complete recipes and sampler resume/fork behavior. These are CPU results with
synthetic path bindings, not GPU execution or historical scientific reproduction.
