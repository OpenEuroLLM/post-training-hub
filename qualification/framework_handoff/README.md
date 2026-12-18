# Did the checkpoint survive the framework handoff?

This check compares a pretraining checkpoint with its converted SFT model before
an optimizer update. It checks weights and model settings exactly, then compares
observed inputs, forward scores, loss and gradients within named numerical
limits. The native frameworks produce the observations; the hub checks them.
It does not select a training backend. TRL remains the current SFT implementation.

```bash
python3 qualification/framework_handoff/check.py \
  --request request.json --source source.json --destination destination.json \
  --output new-report.json
```

The output is `passed`, `failed`, `changed` or `incomplete`. Exit codes are 0 for
a scoped pass, 1 for an unqualified result and 2 for malformed inputs. An omitted
capture remains incomplete. Existing output files are never replaced.
`statuses` retains every applicable outcome beneath the headline status.
The CLI summary identifies scope, simulation, and the fields needing attention;
the report retains exact expected and observed values.

## What to capture

Freeze and review `request.json` before collecting observations. The executable
example is [`test_check.fixture()`](test_check.py); all its records are synthetic.
The request names the source and destination checkpoint, runtime, producer and
capture-code identities; the conversion receipt; the expected full logical
weight inventory and model conventions; exact case inputs; and numerical limits.
Each capture binds that request by its canonical JSON SHA-256. Editing a limit,
runtime, source or case requires another request and new captures.

`comparison_basis: controlled_forward_and_backward_probe` means both frameworks
execute the same deliberately chosen probe. It does **not** require the original
pretraining supervision policy to equal SFT assistant-only supervision. Actual
stage-policy correctness needs separate rendering/masking tests; every report
states `training_policy_alignment: not_assessed`. The request pins each role's
`execution_scope`; a model diagnostic cannot silently replace a training-boundary
capture. The CLI summary includes both actual execution scopes.

| Check | Required evidence |
| --- | --- |
| Source and conversion | Original checkpoint and historical runtime record; conversion code/configuration and input/output receipt |
| Every logical tensor | Name, shape, dtype and exact contiguous bytes after conversion to the same logical layout |
| Model conventions | Architecture, full vocabulary including added rows, RoPE, actual module epsilons, precision, embedding tying and attention conventions |
| Actual batch | Input IDs, already shifted target IDs, positions, supervision mask, resolved attention relation and actual reduction divisor |
| Forward, loss and gradients | Named coordinates and finite values from both executions; unchanged weights before/after; zero updates during the probe; explicit absolute and relative limits |

The checker requires the full expected tensor inventory, independently obtained
from the source. An identical partial inventory is not evidence of completeness.
Use the existing [HF roundtrip verifier](../megatron/verify_hf_roundtrip.py) for
serialized conversion QA; retain its full receipt with the request. Do not infer
original pretraining ancestry from that receipt.

Intentional vocabulary transformations need an explicit `conversion_transform`:
`vocabulary_row_selection`, a mapping-receipt hash, affected logical tensor names
and a description. Such a comparison remains `changed` and unqualified. A source
with 262,272 rows and a destination with 262,145 rows may reflect removal of padding
rows; the checker does not label that declared change a conversion bug. It also
does not verify the row mapping or dismiss its effect on the softmax denominator.
Unrelated differences, including epsilon changes, still fail their invariants.
The numerical report compares common coordinates even when vocabulary rows are
removed: affected gradients and vocabulary-normalized loss/scores stay changed;
unaffected gradient defects still fail. Other intentional transforms, such as
dtype casts or embedding tying, need a separate explicit control and are not
qualified by this identity-conversion contract.

Numerical limits apply to every named coordinate:
`abs(destination - source) <= atol + rtol * abs(source)`.
Every named case must have forward, loss and gradient coordinates. The report
retains scope, captured content hashes, execution boundaries and
failed coordinates. It verifies capture/request consistency, not when a tolerance
was approved: retain the reviewed request commit or review record separately.
These content checks detect mismatched records; they are not execution attestation.

A pass covers the named samples and coordinates only. Native-model diagnostic
observations are labeled separately from observations of the native training
loop. Distributed gradients must be reconstructed in the named logical layout,
unscaled and captured before clipping. Local shard samples cannot substitute.
The explicit attention matrix is for bounded diagnostic cases; it does not change
production dataset or context limits. Packing, padding, tools, EOS supervision and
unequal-token loss reductions need representative cases of their own.

## Native observation helper

[`NATIVE_PIN.json`](NATIVE_PIN.json) pins a small addition owned by
`OpenEuroLLM/post-training`, retained as [`native-observation.patch`](native-observation.patch).
It provides two opt-in functions:

- `logical_tensor_inventory(state)` hashes a complete logical state one tensor
  at a time, including BF16 tensors and scalars.
- `observe_case(...)` serializes actual tensors at the native loss/backward
  boundary. Targets are already shifted, attention is the actual resolved
  allowed relation, and the divisor is the actual reduction divisor.

Provide actual unmasked continuation token IDs as `target_ids`; use `loss_mask`
for native `-100` ignored-label selection. Never invent replacement tokens. If
those IDs were not retained, the capture is incomplete. The helper accepts a
native scalar-tensor divisor and names gradient elements with multidimensional
indices, so transposition cannot hide behind identical flattened coordinates.

Checkpoint identities refer to the immutable artifact content manifest named in
the request and load receipt. They are not paths, steps or hashes of a newly
reserialized directory. Keep that manifest identity before/after the probe and
observe the loaded logical tensor inventory independently. The source and
converted destination can have different artifact hashes. `updates_during_probe`
counts updates in this diagnostic, not the historical checkpoint's global step.

The helper runs no model, training loop, conversion or collective and has no hub
imports. It does not reconstruct sharded state or supply historical ancestry.
It is not wired into normal training: a framework-specific capture must collect
these observations and the loaded-weight/runtime/semantic records. Existing
aggregate `QualificationTrace` records alone cannot fill this contract.

```bash
# Contract faults: stdlib checker and pytest only.
.venv/bin/python -m pytest -q qualification/framework_handoff/test_check.py
# Replay the pinned native helper with real CPU forward/loss/backward tensors.
qualification/.venv/bin/python -m pytest -q qualification/framework_handoff/test_native.py
```

## Prelude evidence today

Historical pretraining records declare epsilon **1e-5**; the corresponding
released HF model declares **1e-6**. That is a failed exact semantic invariant,
with both original values preserved. Any experiment changing the released value
must be separately named. The
[pretraining audit](../prime_rl/lumi/PRETRAINING_CONTRACT_20261218.md) retains the
source evidence and unresolved conversion questions.

The current HF → Megatron → HF roundtrip passes all 399 tensors, and six current
HF/Megatron forward cases were measured. Neither reconstructs the historical
pretraining execution. The numerical forward comparison is not qualified.
See the [comparison evidence](../megatron/COMPARISON.md). This new contract and
its CPU tests add no historical or GPU qualification, and do not explain the
cause of historical RL performance differences.
