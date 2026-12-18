# Framework handoff review, 18 December 2026

Opus 5.5 at high effort reviewed the contract and native helper independently.
Its completed review identified three blockers; all have regression tests now.
A separate code reviewer reproduced two arithmetic/unknown-value false passes.
The first Opus attempt exhausted its output budget in thinking and produced no
review; it is not counted as approval. This review covers the local contract and
serializer, with no GPU or historical-pretraining qualification.

| Finding | Disposition |
| --- | --- |
| Capture could substitute a different execution boundary | The request pins both execution scopes; a downgrade is changed/unqualified. CLI output shows actual scopes. |
| Vocabulary removal broke gradient alignment or hid unaffected gradients | Compare the common named coordinates. Declared affected rows/scores remain changed; unrelated gradient defects still fail. |
| A case could lack numerical evidence | Every named case must appear in every requested metric, including nested case names. |
| Finite tolerances could overflow to infinity | Reject nonfinite effective limits. Overflowed differences produce a failed coordinate rather than a pass. |
| One headline status hid incompleteness | Retain all applicable statuses alongside the headline and detailed findings. |
| Placeholder precision strings counted as known | Reject explicit unknown/unobserved/not-assessed/unavailable/unsupported/N/A sentinels. |
| Historical request could contain a current-control anchor | Intentionally retain as incomplete: it records an unresolved historical-evidence gap and cannot qualify. An incomplete retrospective need not pretend its missing source exists. |
| Duplicate JSON keys were collapsed | The CLI rejects them before comparison. |
| Native ignored labels and tensor divisors were awkward | Document unmasked actual continuation IDs plus native loss mask; never invent tokens. Accept scalar-tensor divisors. |
| Flattened gradient indices hid shape | Native helper emits multidimensional indices, including scalar coordinates. |
| Other intentional representation changes | Document dtype/tying transforms as outside this exact-identity contract; no silent acceptance. |
| Checkpoint identity semantics unclear | Document immutable artifact/load-receipt identity separately from actual logical tensors and historical global step. Rename the counter to `updates_during_probe`. |
| CPU replay could be mistaken for independent framework execution | Explicitly label it a serialization-boundary test using one actual CPU result in two synthetic captures. Native source/patch pins remain separate from the test. Epsilon regression was already present. |

Validation after these changes: **100 checker tests**, **18 native tensor tests**,
and **one pinned-patch CPU integration test** pass. The checker and native helper
both have **100% statement and branch coverage** in their focused suites. Ruff
checks pass. Full-project and GPU qualification are separate evidence.

The native helper stays opt-in and is not installed into ordinary training.
Historical runtime recovery, native hooks, logical distributed-gradient
reconstruction and reviewed numerical limits remain necessary before real use.

## User-path follow-up

Exercising the real CLI with synthetic epsilon-change and unknown-source records
found that the summary hid the failing field and historical/current scope. The
summary now names scope, simulation and issue fields, with exact values retained
in the report. Three CLI regressions bring the checker suite to **103 tests**,
still at 100% statement and branch coverage. Unknown historical origins and
missing current-control source captures remain incomplete; no historical
qualification was added.
