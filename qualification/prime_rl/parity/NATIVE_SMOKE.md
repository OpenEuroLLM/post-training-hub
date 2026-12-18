# Run a trainer/sampler agreement check

The native runner compares fixed continuations on checkpoint A, reloads checkpoint
B in the same sampler, then scores new rollouts from B through the trainer. It
builds the capture plan, retains resolved native settings, and owns cleanup of its
processes. It does not acquire an allocation.

Apply `native-smoke.patch` after the capture patch. The exact base, resulting
commit and tree are in [NATIVE_SMOKE_PIN.json](NATIVE_SMOKE_PIN.json). The native
module is `prime_rl.utils.parity_smoke`:

```bash
python -m prime_rl.utils.parity_smoke --request /private/request.json --output /private/new-smoke
uv run python -m qualification.prime_rl.parity.collect /private/new-smoke/plan.json /private/new-smoke/journals --output /private/new-bundle
uv run python -m qualification.prime_rl.parity.check /private/new-bundle/bundle.json --output /private/new-report.json
```

Run the first command in the qualified site runtime. Run collection and checking
from this hub checkout. `--prepare-only` validates inputs without starting GPUs.
A `captured` runner result means the native processes finished; the checker's
separate result determines numerical agreement.

The request supplies two HF checkpoints, a tokenizer, native trainer/inference
TOML templates, disjoint trainer/sampler device lists, authored probe text, the
site/runtime identity, an execution budget and reviewed tolerances. Native unit
tests contain the complete request example. Device numbers are logical indices
within inherited `ROCR_VISIBLE_DEVICES`. Inputs are copied into isolated read-only
snapshots; each attempt needs a fresh output directory.

The initial scope is one ROCm node, HF FSDP with CP1/EP1, eager execution and
filesystem weight updates. Every probe prompt must exceed half the configured
context while leaving room for the continuation; this gives one sequence per
packed bin. The probe count must be a multiple of trainer ranks. Each phase uses
a fresh trainer at zero learning rate and captures its forward pass before the
optimizer step. This is not a claim that post-step weights remain byte-identical.

CPU tests cover native configuration and transport, failure cleanup, immutable
inputs and scheduler device scoping. They do not qualify GPU numerical behavior.
Runtime metadata is declared provenance, and load acknowledgments do not
authenticate live tensor bytes. Retain these limits with each measured result.
