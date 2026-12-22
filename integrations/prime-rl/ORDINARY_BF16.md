# Ordinary BF16 native source

Use this source with the [seven-update recipe](../../models/prelude/next/rl/2026-12-21-ordinary-bf16-ifeval/README.md)
and the [prepare → run → postrun guide](../../docs/PRIME_RL_POSTRUN.md).
Prime-RL owns configuration, execution, reload controls and numerical code.
These are temporary reconstruction patches, owned by the native integration;
replace them with a reviewed published native revision when available.

## Reconstruct one of the executed source trees

Set `HUB` to this Hub checkout's absolute path. Start a new native checkout;
do not apply historical Hub overlays as well. The first patch includes their
required changes. It reconstructs the actual LUMI ordinary source. The second
small patch adds gfx942 support and reconstructs the actual TensorWave source.
[ORDINARY_BF16_PIN.json](ORDINARY_BF16_PIN.json) records checksums, trees and scope.

```bash
git clone https://github.com/LumiOpen/prime-rl.git prime-rl-ordinary
cd prime-rl-ordinary
git checkout --detach bd555379e81a793870e87e2dfaff4bba43da90fc
git apply --index "$HUB/integrations/prime-rl/ordinary-bf16.patch"
test "$(git write-tree)" = c5995f2b0be73f8bd8434c86d7f9b2fcff83ec8c
```

For the TensorWave/gfx942 source, continue in that checkout:

```bash
git apply --index "$HUB/integrations/prime-rl/ordinary-bf16-gfx942.patch"
test "$(git write-tree)" = d5cf00ffcb0f5af7572c8876dd9b796f978c6b27
```

For the **CPU-tested managed-services candidate**, apply one further patch
after the gfx942 patch. This adds an optional judge and multiple policy replicas
to native component preparation and execution:

```bash
git apply --index "$HUB/integrations/prime-rl/managed-services.patch"
test "$(git write-tree)" = a7ccbd3510ff4a3e6fcd3dae941665fbae811a48
```

This candidate has [producer/Hub compatibility evidence](../../docs/reviews/prime-rl-services-20261222.json).
Its new service layouts still need GPU validation; NCCL weight transfer and
resume remain unsupported in this prepared route.

For observed multi-turn rollouts, apply `tokenflow.patch` after that candidate.
It checks each response against its prompt and follows native truncation and
packing without changing the training arrays:

```bash
git apply --index "$HUB/integrations/prime-rl/tokenflow.patch"
test "$(git write-tree)" = f7a60cfafaadf727ba7a310d2990c92063aad535
```

The [CPU review](../../docs/reviews/prime-rl-tokenflow-20261222.json) includes
initial rows from all nine retained RL arms with synthetic responses. It does
not qualify their reward execution or GPU behavior.

For the **CPU-tested NCCL component candidate**, apply `nccl.patch` after
`tokenflow.patch`:

```bash
git apply --index "$HUB/integrations/prime-rl/nccl.patch"
test "$(git write-tree)" = 14d7445b6edf355c1df315e1eea7cacb1c0573f5
```

The native `configs/prelude/run3-services/nccl-policy-test/` example authors
five updates, one trainer rank and two isolated policy receivers. Native
preparation validates `plan.nccl`; native completion verifies transfer and
sample journals. Hub retains their transfer inventories and trainer references
separately from filesystem checkpoint contents. See the
[metadata review](../../docs/reviews/prime-rl-nccl-handoff-20261222.json).
The compatibility check prepares and decodes that example without executing it.
Its separate two-step CPU lifecycle fixture retains two transfers (startup and
trained), ten files and four joined samples, of which two are attributed to the
trained transfer. It does not execute the five-update training recipe.
This adds source support only: actual NCCL/GPU ordering, provider reinstallation,
numerical parity, transfer overhead and the in-flight sample schedule still
need qualification. Existing filesystem run evidence does not qualify NCCL.
The schema-1 combined route and optimizer resume remain unsupported for this
candidate. Use canonical absolute preparation/output paths; before increasing
trainer ranks, ensure the process-group timeout covers drain and receiver
readiness budgets. In retained provenance, `simulation: null` means unknown
lineage, `false` means explicitly attested non-simulated lineage, and `true`
means simulated lineage. These states remain distinct from execution flags and
GPU qualification. Native parent inventories bind provenance file bytes;
completion records cannot add lineage assertions absent from the prepared
parent record. CPU protocol fixtures do not establish a completed native
training run.

For the separate **NCCL services recipe**, apply `nccl-services.patch` after
`nccl.patch`. This adds configuration and documentation; runtime code is unchanged:

```bash
git apply --index "$HUB/integrations/prime-rl/nccl-services.patch"
test "$(git write-tree)" = 5443d6c96a094d300b3a27e5ac2df8701ad19da2
```

The native `configs/prelude/run3-services/nccl-services-test/` example authors
five updates with four trainer ranks, two isolated policy receivers on one host,
and a TP1/DP1 judge on another host. The current launcher requires three distinct
physical hosts assigned four GPUs each: twelve reserved, seven used (4/2/1).
Trainer and policy roles cannot share a host in this launcher. The observed step
must select exactly those three hosts with four assigned devices each.
The [recipe review](../../docs/reviews/prime-rl-nccl-services-recipe-20261222.json)
records CPU preparation, decoding and placement checks. Actual Prelude 9B memory
fit, co-hosted receiver transport, judge capacity and numerical behavior still
require runtime qualification. The policy-only and services examples are separate
qualification inputs; small-model success does not qualify Prelude 9B services.

For the separate **native recovery candidate**, apply `recovery.patch` after
`nccl-services.patch`:

```bash
git apply --index "$HUB/integrations/prime-rl/recovery.patch"
test "$(git write-tree)" = c0c610f7e2cd4ac95fce35a4a98df29d0595e799
```

This reconstructs native commit `788a046f9cf7f31d478757fc0c332114876d0485`.
The native owner implements fixed-roster checkpoint capture, explicit stopped-step
sealing and full-state restore, including rank-local Progress/RNG and a frozen
judge. The Hub delegates preparation in its bounded runtime stage and preserves
the opaque native evidence. See the [resume guide](../../docs/PRIME_RL_POSTRUN.md).
The original `f8f614c` five-update example remains unchanged. This patch does not
include the separate judge concurrency experiment. Native four-rank CPU checks
and Hub handoff checks do not establish GPU/site/model-fit qualification.

For the **reviewed recovery follow-ups**, apply `recovery-readiness.patch` next:

```bash
git apply --index "$HUB/integrations/prime-rl/recovery-readiness.patch"
test "$(git write-tree)" = 163d062bf6310efab1fcc0990c6fdfa672fc4ef8
```

This reconstructs native `5db85f20`: exclusion files are validated before launch,
failed workers coordinate cleanup before returning, and optional judge profiles
and worker identity are available. The [retained review and CPU evidence](../../qualification/prime_rl/lumi/nccl-services-failure-and-recovery-readiness-20261222.json)
describe the tested scope. The subsequent LUMI training and planned-stop outcomes
are unknown during the access interruption. These fixes do not establish GPU
recovery or support for component recovery on a single node.

For **single-node component recovery**, apply `single-node-recovery.patch` next:

```bash
git apply --index "$HUB/integrations/prime-rl/single-node-recovery.patch"
test "$(git write-tree)" = ef01540f9b21765b12a51568e0b2aaac011aa758
```

This reconstructs native `0c309b3b`. A native `single_node` deployment assigns
separate GPU slices to the trainer, policy servers and optional judge under one
supervisor. Preparation, launch and explicit-step resume use the same commands
as separated deployments. Source and recovery topology must remain fixed across
capture and restore; snapshots from an earlier native source cannot migrate to
this one. The [integration review](../../docs/reviews/prime-rl-single-node-recovery-20261222.json)
covers CPU preparation, lifecycle and four-rank full-state recovery. GPU model
fit, NCCL transfer, actual serving and site recovery remain unqualified.

For **new experiments with the reviewed validation fixes**, optionally apply
`recovery-validation.patch` after the nine-patch source above:

```bash
git apply --index "$HUB/integrations/prime-rl/recovery-validation.patch"
test "$(git write-tree)" = 5efbf739fa91632f3b40345aadb4dc70fc92c179
```

This adds [bounded environment startup and cleanup](https://github.com/OpenEuroLLM/post-training-hub/issues/5),
[warmup/recovery artifact audits](https://github.com/OpenEuroLLM/post-training-hub/issues/6),
and [correct monitor/enforcement ordering](https://github.com/OpenEuroLLM/post-training-hub/issues/7).
See the [CPU integration review](../../docs/reviews/prime-rl-recovery-validation-20261222.json)
for the tested scope. Filtering changes which rollouts train; this is a corrected
repeat. Prepare a new run with this source; its config producer identity differs.
Keep existing `0c309` snapshots unchanged and resume them with their original
source. The patch does not migrate frozen runs or establish GPU qualification.

To **check rollout yield before training**, optionally add the native tool after
`recovery-validation.patch`:

```bash
git apply --index "$HUB/integrations/prime-rl/cohort-yield.patch"
test "$(git write-tree)" = 3e33d8f13465cbe076d7bae84b2d29535b28c8d8
```

This reconstructs `6de9871c`. Follow `docs/cohort-yield.md` in that native checkout
to screen selected arms or require complete batches through the authored mixer.
The tool uses native sampling, GRPO and filters, without a trainer or weight
updates. Keep its receipts with the pinned datasets, serving configuration and
runtime evidence: the standalone command does not hash external dataset contents
or installed environment dependencies.

The [review](../../docs/reviews/prime-rl-cohort-yield-20261222.json) covers source
and CPU checks. The config producer is unchanged from `9d831865`, but runtime
source identity changes. Prepare a fresh experiment; preserve existing frozen
runs and recovery source. Actual rollout and batch acceptance is tracked in
[issue #8](https://github.com/OpenEuroLLM/post-training-hub/issues/8).

Owner and removal plan remain those in `ORDINARY_BF16_PIN.json`: replace the
reconstruction stack with a published owner-native revision after review and
matching qualification. Recovery algorithms stay in Prime-RL.

Initialize the pinned native dependencies, including their version tags:

```bash
git -c url.https://github.com/.insteadOf=git@github.com: submodule update --init --recursive
git -C deps/pydantic-config fetch --tags
git -C deps/renderers fetch --tags
git -C deps/verifiers fetch --tags
git -C deps/research-environments fetch --tags
```

The superproject gitlinks and JSON pin give the exact four dependency commits.
Retain the selected tree identity with the installation. `git HEAD` still names
the public base because reconstruction stages changes without inventing a new
upstream commit. Native preparation inventories the actual source bytes.

## Install into an operator-owned runtime

The site operator supplies the ROCm image, Python/dependency environment and
compiled attention provider described in [the operator setup](OPERATOR_BF16.md).
The native `uv.lock` is a dependency recipe, not a portable replacement for the
executed LUMI or TensorWave images. Do not resolve generic CUDA wheels into a
ROCm image or modify a shared environment.

In a **new operator-owned environment** with the selected ROCm dependency stack,
install wheels from the reconstructed checkout without replacing that stack.
Use non-editable installs so the environment has package/version metadata and
entrypoints without `.pth` references back to a mutable checkout. Here
`RUNTIME_PYTHON` is the Python path inside that environment/container:

```bash
uv pip install --python "$RUNTIME_PYTHON" --no-deps packages/prime-rl-configs . \
  deps/pydantic-config deps/renderers deps/verifiers \
  envs/dolci_ifeval_env envs/language_reward envs/repetition_env envs/rubric_judge_env
uv run --no-project --python "$RUNTIME_PYTHON" python -m prime_rl.utils.prepare_rl --help
uv run --no-project --python "$RUNTIME_PYTHON" python -m prime_rl.utils.prepare_components --help
```

Install any other environment packages selected by your recipe from the pinned
native dependency trees. Install the retained evaluation source and its runtime
separately using [oellm-eval integration](../oellm-eval/README.md) and the
[retention timeout pin](../oellm-eval/RETENTION_TIMEOUT.md). Pack the completed
environment, including installed wheel metadata, into the dependency overlay
(or immutable image) referenced by the runtime profile before pinning its hash.
After installation, create a new export at its final shared path. Run from the
reconstructed checkout with `NATIVE_EXPORT` set to that absolute path:

```bash
mkdir "$NATIVE_EXPORT"
git archive "$(git write-tree)" | tar -x -C "$NATIVE_EXPORT"
for dependency in pydantic-config renderers verifiers research-environments; do
  mkdir -p "$NATIVE_EXPORT/deps/$dependency"
  git -C "deps/$dependency" archive HEAD | tar -x -C "$NATIVE_EXPORT/deps/$dependency"
done
chmod -R a-w "$NATIVE_EXPORT"
```

The runtime example places these exported native/config, dependency and env
source directories on `PYTHONPATH`, all inside the inventoried native root.
Package metadata still comes from the installed wheels. Freeze this export
before capturing role receipts or generating the profile. Make the completed
Hub, evaluation and provider exports read-only too, and use `-B` or
`PYTHONDONTWRITEBYTECODE=1` when importing them. Freeze installed package
versions, source exports, image and overlay bytes in the runtime profile.
`git archive` honours export attributes; the pinned native trees have no
`.gitattributes` rules, and dependency exports are inventoried separately.
Do not inventory a
changing Git checkout, build directory or editable installation. Likewise use
an immutable Hub source export matching the controller commit and an immutable
evaluation source export; keep operator work and outputs outside those trees.

## What these sources establish

| Source | Actual ordinary execution |
| --- | --- |
| `8c51050679166356e6cc607cc7d640669d875310` | LUMI schema 2: two four-GPU trainer hosts and one policy/coordinator host; [postrun evidence](../../docs/reviews/bf16-three-node-postrun-20261221.json) |
| `e53f624e1e73a75088caaa29812d31212245d22b` | TensorWave schema 1: four trainer GPUs and one sampler GPU on one host; [postrun evidence](../../docs/reviews/tensorwave-bf16-postrun-20261221.json) |

Both ran seven nonzero-learning-rate updates with context 2048, batch 32/group 8,
BF16 compute and FP32 optimization/reduction. Their parent checkpoints, hardware,
images, providers and role profiles differ. Source reconstruction does not extend
their evidence to a new setup. The later `cc29eee` parity diagnostic is a separate
source/schedule and is not selected here. These recipes establish no 64K, efficient
serving, learning-quality, release or arbitrary-layout qualification.

For a focused CPU interface check, use an isolated CPU environment containing
the reconstructed native/config packages, their dependencies, pytest and the
Hub source (`prelude_hub`) and `tomli_w`. From the Hub checkout, run:

```bash
PYTHONPATH="$HUB/src" uv run --no-project --offline --python "$CPU_TEST_PYTHON" python -B -m pytest \
  qualification/prime_rl/test_ordinary_bf16_setup.py --confcutdir=qualification/prime_rl
```

Set `CPU_TEST_PYTHON` to that isolated CPU environment's interpreter and keep
`uv` on `PATH` for the module-CLI test. The suite prepares both supplied recipes with an inert synthetic parent,
checks the real native-to-Hub schema-2 handoff, and rejects stale sampler settings
and invalid role bindings. It never starts training or loads a model.
