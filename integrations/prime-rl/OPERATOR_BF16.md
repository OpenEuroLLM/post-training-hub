# Operator handoff for ordinary BF16

Supply the experiment author with **`paths.json` and `runtime.json`**, plus the
selected native checkout and an existing allocation. The author then uses the
normal [prepare → run → postrun loop](../../docs/PRIME_RL_POSTRUN.md). `paths.json`
binds assets and freshly observed native BF16 hashes. `runtime.json` binds the
Hub's execution adapter, immutable sources, image/overlay and resource budgets.
They have different purposes and are not interchangeable.

`HUB_PYTHON` is the host interpreter with the Hub's Python dependencies.
`RUNTIME_PYTHON` is the native interpreter inside the provisioned container
(the example uses `/opt/venv/bin/python`). Run native preparation and binding
commands inside that container, with the same absolute parent/shared paths
mounted. Run the Hub CLI in its controller environment.

Before invoking `uv` on a controller or assigned worker host, choose a writable
private scratch workspace outside the source exports and configure its cache:

```bash
OPERATOR_WORK=/absolute/shared/work
mkdir -p "$OPERATOR_WORK/uv-cache"
export UV_NO_CACHE=1 UV_CACHE_DIR="$OPERATOR_WORK/uv-cache"
```

Host `uv` evaluates its cache before starting a container; setting cache variables
only inside the container does not cover that invocation. Keep these host
settings for the operator commands below. The supplied Hub entrypoint and runtime
profile start their host Python directly and do not require a host `uv` wrapper.

This is an operator procedure for a new setup. The examples are deliberately
unbound: personal paths, restricted data, binary providers and credentials are
not distributed. Replacing a path is not evidence that its new target is qualified.

## 1. Provision the selected runtime and assets

Reconstruct [the native source](ORDINARY_BF16.md). Use an explicitly identified
ROCm image and dependency overlay with working PyTorch, vLLM, Transformers and
the selected native dependency packages. The actual site images/package facts
are recorded with each [LUMI](../../docs/reviews/bf16-three-node-postrun-20261221.json)
and [TensorWave](../../docs/reviews/tensorwave-bf16-postrun-20261221.json) run;
they are separate installations, not interchangeable image tags. Retain the
image SHA-256, Python bytes, installed package inventory and source exports.
An operator who cannot access those images must provision and qualify a new
stack; these instructions do not claim to rebuild the complete historical image.

Provide an immutable local HF parent, the reviewed four-row English IFEval
`save_to_disk` dataset, the language-ID model `lid.176.bin`, and NLTK
`punkt_tab` English/Finnish assets. Obtain restricted data through its approved
source and record provenance and access conditions. The public recipe contains
no real rows. Provision the separate retained 64-item development evaluation
source with the native evaluator. Changing parent/data is an explicit experiment.

## 2. Build the pinned compiled FA2 provider

The ordinary runs used FlashAttention `a8aa52b1ab3e9ca574c8a33b3f35afc017ffa2e2`
with CK `e8709c24f403173ad21a2da907d1347957e324fb` and the BF16 early-clobber
correction from [ROCm PR 9516](https://github.com/ROCm/rocm-libraries/pull/9516),
commit `c4634cfddbc511e36cf3fc611e8fe85731bf85ed`. The retained minimal
[patch](fa2-bf16-early-clobber.patch) is SHA-256
`3dc2f41befb017f8b7939111f4aace56ea988d6399bd1dfb37f86d4d18d895f7`.
Its native owner is ROCm/CK; remove this temporary integration artifact when a
qualified provider release contains that correction.

In a new build directory, fetch the two public archives and verify their bytes:

```bash
curl -fL https://github.com/ROCm/flash-attention/archive/a8aa52b1ab3e9ca574c8a33b3f35afc017ffa2e2.tar.gz -o flash-attention.tar.gz
curl -fL https://github.com/ROCm/composable_kernel/archive/e8709c24f403173ad21a2da907d1347957e324fb.tar.gz -o composable-kernel.tar.gz
sha256sum -c <<'PINS'
e06c229e24ad61bcb31eea9446a5e6484cd8b3b5d10d90b0f8f48cc2b0d4c431  flash-attention.tar.gz
864d36d962144d3e7896427fef8261189e2623df866c43e481bdd26a86460f45  composable-kernel.tar.gz
PINS
tar -xzf flash-attention.tar.gz
tar -xzf composable-kernel.tar.gz
mv flash-attention-a8aa52b1ab3e9ca574c8a33b3f35afc017ffa2e2 source
rmdir source/csrc/composable_kernel
mv composable_kernel-e8709c24f403173ad21a2da907d1347957e324fb source/csrc/composable_kernel
cd source
patch --batch --fuzz=0 -p1 -i "$HUB/integrations/prime-rl/fa2-bf16-early-clobber.patch"
```

Build **inside the intended ROCm image** with its matching compiler and Python.
Set `BF16_GPU_ARCH=gfx90a` for MI250X or `gfx942` for MI325X, and set `MAX_JOBS`
from allocated CPU/memory. The retained builds selected head dimension 128;
these are not general-purpose attention wheels.

```bash
export BUILD_TARGET=rocm FLASH_ATTENTION_FORCE_BUILD=TRUE
: "${BF16_GPU_ARCH:?Set gfx90a or gfx942}"
: "${MAX_JOBS:?Set concurrency from the allocated CPU and memory budget}"
export MAX_JOBS
export FLASH_ATTENTION_SKIP_CUDA_BUILD=FALSE FLASH_ATTENTION_SKIP_CK_BUILD=FALSE
export FLASH_ATTENTION_TRITON_AMD_ENABLE=FALSE
export GPU_ARCHS="$BF16_GPU_ARCH" PYTORCH_ROCM_ARCH="$BF16_GPU_ARCH"
export OPT_DIM=128 CK_TILE_FLOAT_TO_BFLOAT16_DEFAULT=3 FLASH_ATTN_LOCAL_VERSION=ckrnefixed
unset FLASH_ATTENTION_FORCE_CXX11_ABI
uv run --no-project --offline --python "$RUNTIME_PYTHON" python setup.py bdist_wheel --dist-dir ../wheels
uv pip install --python "$RUNTIME_PYTHON" --no-deps --target ../flash-provider ../wheels/*.whl
```

Put the new absolute `flash-provider` directory first in the role's `PYTHONPATH`.
Retain source, build options/log, wheel hash, provider `.so` hash and interface
hash. Binaries depend on the image/compiler and architecture: measure their
actual bytes rather than copying an old binary hash. Run native operator and
model/reload/rollout checks in that environment before claiming numerical coverage.
The native `docs/native_bf16.md` describes the supported controls and limits.

## 3. Capture actual roles and bind the recipe

In fresh processes on the intended GPU workers, use the same installed sources,
environment and device assignment as each training role. Run the script below
once with `--role trainer` and once with `--role sampler`, selecting distinct
output paths. Supply the hashes measured from the chosen provider and interface.
It delegates to native `runtime_pin()` and `compiled_provider_receipt()` and
applies the sampler's pre-import skinny-GEMM disable. It observes no model or
training result. For multiple trainer hosts, capture each host and confirm that
the exact trainer runtime/provider dictionaries agree; keep all observations.

```bash
sha256sum "$PROVIDER_DIR"/flash_attn_2_cuda*.so \
  "$PROVIDER_DIR"/flash_attn/flash_attn_interface.py
```

Capture through the **training container prefix you will use**, not a bare host
Python process. First edit `runtime.edited.json` as in step 4, including the
final `PYTHONPATH`, image/overlay and environment. The supplied recipe role
`env_vars` and that prefix must agree (in particular the network interfaces,
`TRITON_F32_DEFAULT` and `VLLM_FLOAT32_MATMUL_PRECISION`). Preserve the other
keys in native `attention_observer.ENVIRONMENT_KEYS`, including unset values.
If you change role environment settings, reproduce them in capture as well;
native training will reject a differing profile hash.

For example, run this on an already assigned GPU worker. Set `ROLE` to
`trainer` or `sampler`, `CAPTURE_DIR` to a new absolute directory under the
operator work root (for example `/absolute/shared/work/trainer`), and `HUB_EXPORT` to the immutable Hub export mounted in the
container. It uses the container part of your explicit profile and forwards
only the scheduler's existing GPU selectors. It allocates no resources:
This example supports Apptainer/Singularity; another launcher needs its own
documented environment forwarding.

```bash
uv run --no-project --offline --python "$HUB_PYTHON" python - \
  runtime.edited.json "$CAPTURE_DIR" "$HUB_EXPORT" "$ROLE" \
  "$PROVIDER_SHA256" "$INTERFACE_SHA256" <<'PY'
import json, os, subprocess, sys
from pathlib import Path

profile, directory, hub, role, provider, interface = sys.argv[1:]
root = Path(directory)
assert root.is_absolute()
root.mkdir(parents=True, exist_ok=False)
for name in ("home", "tmp", "cache"):
    (root / "runtime" / name).mkdir(parents=True)
prefix = json.loads(Path(profile).read_text())["stages"]["training"]["argv_prefix"]
argv = [value.replace("{stage_directory}", str(root)).replace("{task_directory}", str(root))
        for value in prefix[prefix.index("--") + 1:]]
forward = {name: os.environ[name] for name in
           ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")
           if os.environ.get(name)}
assert forward, "Use an assigned GPU worker with scheduler-provided visibility"
environment = {"PATH": os.defpath, "HOME": str(root / "runtime/home"),
               "TMPDIR": str(root / "runtime/tmp")}
family = "APPTAINERENV_" if Path(argv[0]).name == "apptainer" else "SINGULARITYENV_"
environment.update({family + name: value for name, value in forward.items()})
subprocess.run([*argv, str(Path(hub) / "integrations/prime-rl/capture_native_bf16.py"),
                "--role", role, "--provider-sha256", provider,
                "--interface-sha256", interface, "--output", str(root / "role.json")],
               env=environment, check=True)
PY
```

Edit a copy of the recipe's `paths.example.json` named `assets.json` with the actual asset paths and
network interface names. The four native hash entries are filled from the
observations by this thin adapter to native `recipe_from_receipts`:

```bash
uv run --no-project --offline --python "$RUNTIME_PYTHON" python \
  "$HUB/integrations/prime-rl/native_bf16_bindings.py" \
  --assets assets.json --trainer-receipt /absolute/shared/work/trainer/role.json \
  --sampler-receipt /absolute/shared/work/sampler/role.json --output paths.json
```

The native `prime_rl.utils.native_bf16_recipe` CLI can also generate a matching
TOML fragment from the same receipts. The Hub recipe uses string placeholders
so both combined and standalone native configs consume the same four hashes.
Runtime/source/provider changes require new observations and bindings. No
receipt from a CPU fixture or another role can establish the current GPU facts.

## 4. Pin the operational profile

Copy [runtime.profile.example.json](runtime.profile.example.json) to a private
operator workspace **outside every `source_roots` entry**, and edit its absolute paths, account/partition, interfaces,
stage budgets and observed worker-launcher/container-interpreter hashes. The
example uses Apptainer; use the actual launcher and image/overlay at your site.
The host launcher is checked on each worker and must not also be listed as a
shared file pin. Observe the container Python through that same image/overlay.
The host Python pin requires identical executable bytes on the controller and
workers; check each host when provisioning it. Keep generated profiles, role
receipts, assets bindings and `PREP` outside all inventoried source exports.
The Hub root in this profile is an immutable export of the controller's commit,
not a live checkout with `.git`, ignored output directories or ongoing fetches.

Training resources must match the chosen native deployment: the example has
three tasks/nodes and four assigned GPUs per node for the three-node recipe;
the combined single-node recipe needs `nodes: 1` and `gpus: 5`, as in the actual
TensorWave run. Its native `gpus_per_node: 8` describes the host layout; it does
not require assigning all eight GPUs to this step. CPU/memory/time are operator budgets, not
recipe science. Native component schema 2 requires `site.environment.PRIME_RL_TRAINER_RDZV_PORT`
and training-only `{task_directory}` paths for private per-task caches/home/tmp.
Postrun stages use `{stage_directory}`. Preserve scheduler-provided GPU selectors.
The profile interface values must match `paths.json`. Pick non-conflicting
sampler/router/RPC/rendezvous ports for your owned allocation and retain them in
the native site/component files; the examples are not port reservations.
Place `PREP` under the profile's `site.work_root` at the same absolute path on
all workers, outside the source/parent directories.

List all immutable source exports under `source_roots`, including any dependency
source directories added to `PYTHONPATH`. Include image, overlays, host Python,
tools and other non-source assets under `pinned_files`, using their resolved
regular-file paths (not symlink aliases). Empty map values in the
example are placeholders for inventory generation; they are not acceptable
runtime receipts. Complete source inventories may contain confined symlinks.
The script reuses Hub inventory and profile validation rather than defining a
second profile format. Under `stages`, delete the example's `audit` and
`evaluation` entries for a run-only profile. A postrun profile requires both
`audit` and `evaluation`, plus `readback` when running postrun with readback;
one profile may include both complete workflows. An incomplete postrun group is
rejected even when `training` is present:

```bash
PYTHONPATH="$HUB/src" uv run --no-project --python "$HUB_PYTHON" python \
  "$HUB/integrations/prime-rl/pin_runtime_profile.py" \
  --template runtime.edited.json --output runtime.json
```

Review the generated profile. Hub run/postrun still perform their normal
preflight, source/interpreter checks and real worker observations. Inventory
generation alone proves neither import completeness nor compatible hardware.
Keep build and role observations with the operator handoff. The full
[operational profile contract](POSTRUN.md#operator-operational-profile-runtimejson)
explains the retained evidence and failures.
