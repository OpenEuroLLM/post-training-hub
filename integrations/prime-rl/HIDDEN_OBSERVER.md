# Observe final normalization during parity diagnosis

This optional native Prime-RL extension records final-normalization inputs and
outputs so a failed trainer/sampler comparison can be investigated. It preserves
the model's tensors, gradients, return values and random state. It changes no
training precision, model setting or parity tolerance.

Apply [hidden-observer.patch](hidden-observer.patch) to native `c6fd7af`, after
the [FP32-head extension](FP32_HEAD.md). It recreates native `0289f72` exactly.
[HIDDEN_OBSERVER_PIN.json](HIDDEN_OBSERVER_PIN.json) records full source, tree,
patch, archive and validation identities. In an existing native parity request,
set:

```json
"capture_hidden_vectors": true
```

The default is off. Observation requires an eager sampler with compilation mode
NONE, an uncompiled trainer, explicit token positions and `model.model.norm`.
Use a serial, controlled probe: copying all final-normalization rows to CPU adds
synchronization, I/O and storage. A failed or cancelled capture requires a fresh
isolated process; out-of-band model forwards fail when no request is bound.

Each forward writes a JSON record and a hashed safetensors file under
`hidden/<phase>/trainer-<rank>/` or
`hidden/<phase>/sampler-<rank>/generation-<load>/`. Records retain:

- The acknowledged checkpoint, policy version, plan and exact journal
  forward-start receipt; sampler case/mode or trainer step/microstep.
- Token IDs and absolute positions, the pre-add norm input, optional residual,
  normalized output and separately returned residual.
- Original shapes, strides, contiguity, dtypes and devices in `source_layout`.
  Saved arrays are contiguous CPU copies; their layout does not describe the
  original operands or prove which kernel executed.

Compare the input row at target position minus one. Retain repeated forwards and
cache suffixes separately, and reject missing or ambiguous identities, ranks and
targets. A returned BF16 residual does not establish the precision used inside
normalization. Captures alone do not qualify trainer/sampler numerical agreement.

The final source passes **67 focused CPU tests** for hook equivalence, request
binding, all-worker acknowledgments, stale-load invalidation, cleanup and original
layout preservation. Opus 5.5 high and a separate agent reviewed the lifecycle;
the pending-cleanup request guard and a real journal-to-worker context test
address their findings. A first review exhausted its response budget and is
recorded as incomplete.

The earlier frozen `63e050d` source passed the tiny MI250X hook probe: exact HF
logits/gradients/RNG and explicit native-provider input/output checks. The
[probe script](hidden-observer-gpu-smoke.py) is retained for repeat execution in
the pinned native GPU environment. Its provider is forced only for the probe.
Baseline logits/gradients/RNG were asserted during execution, not retained for
independent offline numerical replay. The later `0289f72` context/layout
extension has separate identity and CPU evidence; this integration pin does not
claim its full-model GPU qualification. Follow the
[LUMI normalization evidence](../../qualification/prime_rl/lumi/NORM_ARITHMETIC_20261218.md)
for the independently verified tiny results and their limits.
