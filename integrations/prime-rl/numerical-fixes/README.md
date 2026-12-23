# Narrow Prelude numerical fixes

This patch reconstructs two local backports on historical Prelude Prime-RL:
[#4474](https://github.com/PrimeIntellect-ai/prime-rl/pull/4474) retains FP32
standard-head logits from low-precision operands;
[#3696](https://github.com/PrimeIntellect-ai/prime-rl/pull/3696) selects eligible
tokens before loss arithmetic and bounds importance weights and diagnostics.
The older DPPO directional gates remain intact. The patch includes focused tests
and documentation, without the broader diagnostic integration branches.
[Provenance](provenance.json) records upstream attribution, local commits,
submodule pins, patch checksum and the exact resulting Git tree.

Use a fresh checkout at the pinned base. Set `PATCH` to this Hub checkout's
absolute patch path before running the native Git commands:

```bash
PATCH=/absolute/path/to/post-training-hub/integrations/prime-rl/numerical-fixes/prelude-numerical-fixes.patch
git clone --no-checkout https://github.com/LumiOpen/prime-rl.git prime-rl-numerical
cd prime-rl-numerical
git checkout --detach bd555379e81a793870e87e2dfaff4bba43da90fc
git submodule update --init --recursive
git apply --check --index "$PATCH"
git apply --index "$PATCH"
git write-tree
```

The final command must print `950ac0943efafe69520c95d4fe548149e33bbe02`.
The patch reproduces the full tracked source of local candidate `1a380732`;
that commit need not exist on the remote. Submodule commits are unchanged.
Install dependencies using the native project's `uv` instructions and the
selected runtime; this source package does not select a container or recipe.

The head-only candidate (`c7bb8678`) separately passed 17 tiny unit controls on
TensorWave (13 CPU and four GPU cases). The combined candidate (`1a380732`)
passed 44 focused CPU checks (35 GPU cases skipped) plus independent
loss/gradient comparisons. Its later [scoped TensorWave GPU receipt](../../../qualification/prime_rl/tensorwave/prelude-numerical-fixes-units-20261223.json)
records 31 GPU-selected native loss cases and 17 head cases (four GPU cases),
with no failures, errors or skips in those selections on one MI325X. The loss
selection used the `gpu` pytest marker; the CPU-only loss/config cases were not
rerun in this GPU step. These are unit controls. Full-model
execution, optimizer updates and 32K/FSDP trainer–sampler agreement remain
untested and unqualified by this package. Raw exported scores and importance
ratios remain unclipped; bounded training metrics do not establish numerical
agreement.

Use the [native TOML engineering recipe](../../../models/prelude/next/rl/2026-12-23-merged-sft-engineering/README.md)
and [validation scope](../../../docs/VALIDATION_SCOPE.md) for the training workflow.
That recipe retains its recorded stock `499fb3d` source; adopting this patch is a
separately pinned experiment. Existing recipe/source pins and failed evidence are
unchanged. This package does not publish the native commits or claim release
qualification. Replace it when an adopted, qualified native revision includes
equivalent fixes.
