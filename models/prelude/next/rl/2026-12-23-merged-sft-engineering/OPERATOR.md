# Operator setup and ordinary native commands

Use an isolated checkout at the full revision in `PROVENANCE.json`, initialized
at its recorded recursive submodule pins. Stock `499fb3d` provides the entrypoints
below; it does **not** provide the later `async_run`, `prepare_rl`, or
`prepare_components` workflows. Keep this recipe separate from those corrected
native derivatives.

The stock `rl` coordinator can launch a policy server, trainer, orchestrator and
reward model, but its single-node config represents one policy deployment.
Two inference GPUs with TP1 become DP2 behind one server, whereas this trial
used two independent TP1 servers and API/RPC ports. That is a different
deployment requiring its own qualification; it is not a drop-in replacement
for the five recorded commands below.

## Stage the source and runtime

Supply the image, read-only dependency overlay, native Python and auxiliary
assets in [runtime-pins.json](runtime-pins.json), preserving their paths inside
the container. The runtime is a prerequisite, not a build recipe. Check actual
imported versions and paths as well as hashes; package versions alone do not
pin the external interpreter or all dependencies. SFT postflight and `lm_eval`
use their separately recorded environment.

Set `NATIVE_SOURCE` to the isolated native checkout. `PYTHONPATH` contains the
following colon-separated paths, followed by the worksheet's
`runtime.dependency_pythonpath` (recorded as `/opt/prime-deps`):

```text
$NATIVE_SOURCE/src
$NATIVE_SOURCE/packages/prime-rl-configs/src
$NATIVE_SOURCE/deps/pydantic-config/src
$NATIVE_SOURCE/deps/renderers
$NATIVE_SOURCE/deps/verifiers
$NATIVE_SOURCE/envs/language_reward
$NATIVE_SOURCE/envs/dolci_ifeval_env
$NATIVE_SOURCE/envs/repetition_env
$NATIVE_SOURCE/envs/rubric_judge_env
```

Those `envs` paths are relative to the native checkout root. The recorded
`math-env` module came from the dependency overlay's `math_env.py`.
Apply the following environment inside the container to all five roles. `WORK`
is the fresh directory chosen in the next section; create its writable socket,
cache and W&B subdirectories before launching any role.

| Variables | Value or operator binding |
|---|---|
| `NLTK_DATA`, `FASTTEXT_LID_PATH` | Worksheet language-resource paths |
| `NCCL_SOCKET_IFNAME`, `GLOO_SOCKET_IFNAME` | Worksheet's site network interface |
| `HF_HUB_OFFLINE`, `HF_DATASETS_OFFLINE`, `TRANSFORMERS_OFFLINE` | `1` |
| `WANDB_MODE`, `WANDB_DIR` | `offline`; fresh `$WORK/wandb` |
| `PYTHONNOUSERSITE`, `PYTHONDONTWRITEBYTECODE` | `1` |
| `PYTHONOPTIMIZE`, `OMP_NUM_THREADS` | `0`; `1` |
| `VLLM_WORKER_MULTIPROC_METHOD`, `USE_HUB_KERNELS` | `spawn`; `NO` |
| `FLASH_ATTENTION_TRITON_AMD_ENABLE`, `TOKENIZERS_PARALLELISM` | `FALSE`; `false` |
| `UV_OFFLINE`, `UV_PYTHON_DOWNLOADS` | `1`; `never` |
| `TMPDIR`, `VLLM_RPC_BASE_PATH` | Same short writable per-attempt socket directory; recorded `/tmp/prime` was bound from the work directory |
| `HF_HOME`, `XDG_CACHE_HOME`, `TORCH_HOME`, `TORCH_EXTENSIONS_DIR`, `TRITON_CACHE_DIR`, `VLLM_CACHE_ROOT`, `MIOPEN_USER_DB_PATH`, `MIOPEN_CUSTOM_CACHE_DIR`, `AMD_COMGR_CACHE_DIR`, `UV_CACHE_DIR` | Writable cache subdirectories under this attempt's `$WORK/runtime/cache`; do not reuse another run's caches |

The recorded inner runtime argv did not configure `VLLM_API_KEY`; the native
client falls back to `EMPTY` when it is unset. If you configure authentication,
make the client and all inference services agree without recording secrets.

## Bind your paths

From the Hub checkout, set `RECIPE` to this directory and choose a fresh absolute
`WORK` directory outside the model and prior attempts. Copy the worksheet:

```bash
RECIPE="$PWD/models/prelude/next/rl/2026-12-23-merged-sft-engineering"
WORK=/absolute/path/to/new-rl-work
mkdir "$WORK"
cp "$RECIPE/bindings.example.json" "$WORK/bindings.json"
```

Edit all five `paths` entries. `RUN_OUTPUT` names this new work directory;
`DATA_MATH_EN` is the directory containing `train.jsonl`, while `DATA_JUDGE`
names its JSONL file. Use the same `POLICY_MODEL` for trainer, tokenizer,
orchestrator and both policies. The judge remains a separate pinned model.
Record your policy's [complete inventory pin](../../sft/2026-12-22-v3-repeat/README.md#model-inventory-pin-and-run-commands)
in `policy_inventory_sha256` as `sha256:<64 lowercase hex digits>`; the
historical parent pin is not a substitute. Fill the runtime paths and placement
worksheet too; the operator applies those values explicitly.

The following CPU-only snippet (host Python 3.11+) substitutes path strings into
copies of the seven native TOMLs. It does not install, launch, qualify or change scientific settings.
The worksheet's runtime/placement sections are instructions for your operator;
they are not consumed by a native preparation API.

```bash
python3 - "$RECIPE" "$WORK/bindings.json" "$WORK/config" <<'PY'
import json, re, sys, tomllib
from pathlib import Path
from string import Template
recipe, bindings, output = map(Path, sys.argv[1:])
b = json.loads(bindings.read_text())
if not re.fullmatch(r"sha256:[0-9a-f]{64}", b["policy_inventory_sha256"] or ""):
    sys.exit("Record your audited policy inventory as sha256:<64 lowercase hex digits>")
if not all(isinstance(v, str) and Path(v).is_absolute() for v in b["paths"].values()):
    sys.exit("Use absolute paths")
if Path(b["paths"]["RUN_OUTPUT"]) != output.parent:
    sys.exit("RUN_OUTPUT must equal WORK, the parent of WORK/config")
if (output.parent / "native").exists():
    sys.exit("Use a fresh WORK directory without a native output tree")
values = {k: json.dumps(v, ensure_ascii=False)[1:-1] for k, v in b["paths"].items()}
output.mkdir(exist_ok=False)
for source in sorted(recipe.glob("*.toml")):
    text = Template(source.read_text()).substitute(values)
    tomllib.loads(text)
    (output / source.name).write_text(text)
print(output)
PY
```

## Check inputs before reserving the training step

Compare the new policy inventory with the recorded worksheet pin. Verify the two
JSONL files against `input-pins.json` and judge files against `runtime-pins.json`.
Keep the source records private. Do not replace missing subsets with arbitrary
downloads. The mathematical and judge loaders must accept the actual files;
raw row count and category eligibility do not establish useful GRPO rewards.

Under the bound `RUNTIME_PYTHON` inside the supplied container, load each TOML
with `tomllib` and the pinned native classes:

- `prime_rl.configs.trainer.TrainerConfig` for `trainer.*`.
- `prime_rl.configs.orchestrator.OrchestratorConfig` for `orchestrator.*`.
- `prime_rl.configs.inference.InferenceConfig` for both policies and the judge.

Use `model_validate` and retain `model_dump(mode="json")` output, checking the
resolved paths, contexts, data arms and ports against your worksheet/TOMLs.
The packaging check used exactly
`TrainerConfig.model_validate(tomllib.loads(path.read_text())).model_dump(mode="json")`
and the corresponding classes for the other roles. These pinned classes inherit
`pydantic_config.BaseConfig`, whose `_none_str_to_none` validator handles the
retained `"None"` TOML sentinels; do not preprocess or drop them yourself.
This is a CPU configuration check; separately exercise native environment loading
under that interpreter without GPU services, retaining actual module paths.

`PROVENANCE.json`'s `recorded_config_pins` identify the original site-bound
bytes, before substitution. They are not the hashes of these templates or of
your bound copies. Packaging validation reconstructed all seven originals by
replacing the five placeholders with their original paths and checked byte and
native effective-config equality. Keep fresh hashes of your bound configs.

Refresh allocation ownership, remaining time and the intended eight GPUs.
Check the worksheet's distinct API/RPC/NCCL/Torchrun ports. The TOMLs retain the
recorded loopback ports; if the site needs different ports, change all matching
native fields and command arguments explicitly and retain that operational diff.
The policy TOMLs also retain `deployment.backend_port = 8100` and the router's
`port = 8000`; those deployment-template fields do not launch listeners through
these standalone single-node inference commands.
Do not change 32,768 policy/trainer context or 49,152 judge context to fit a budget.

## Start five roles in one owned, bounded eight-GPU step

Use allocation-local GPU selectors, not assumed physical IDs. Resolve the
worksheet's role indices through the actual inherited device list. Give each
role its resolved physical device tokens in `ROCR_VISIBLE_DEVICES`, then use
the role-local indices `0` through `n-1` in `HIP_VISIBLE_DEVICES`,
`CUDA_VISIBLE_DEVICES`, and `GPU_DEVICE_ORDINAL`. For example, with the example
inherited list, policy 0 uses `ROCR_VISIBLE_DEVICES=4` and `0` for the other
three selectors; the judge uses `ROCR_VISIBLE_DEVICES=6,7` and `0,1` for the
other three. The CPU orchestrator gets `-1` in all four selectors.

| Role | Recorded allocation-local indices | Native config |
|---|---|---|
| Judge | 6, 7 | `judge.toml` |
| Policy 0 | 4 | `policy-0.toml` |
| Policy 1 | 5 | `policy-1.toml` |
| Orchestrator | CPU | `orchestrator.start.toml` |
| Trainer | 0, 1, 2, 3 | `trainer.start.toml` |

Set `CONFIG="$WORK/config"`, `RUNTIME_PYTHON` and `UV` to the bound absolute
paths. These are the actual **inner role commands**; the site's existing Slurm
step supplies the container, environment, concurrent process ownership, per-role
stdout/stderr and cleanup. Do not run them sequentially in one foreground shell.

**Phase 1: start judge and both policy services concurrently**, each with its
role devices and separate logs.

```bash
"$UV" run --no-project --offline --python "$RUNTIME_PYTHON" "$RUNTIME_PYTHON" -B \
  -m prime_rl.entrypoints.inference @ "$CONFIG/judge.toml"
"$UV" run --no-project --offline --python "$RUNTIME_PYTHON" "$RUNTIME_PYTHON" -B \
  -m prime_rl.entrypoints.inference @ "$CONFIG/policy-0.toml"
"$UV" run --no-project --offline --python "$RUNTIME_PYTHON" "$RUNTIME_PYTHON" -B \
  -m prime_rl.entrypoints.inference @ "$CONFIG/policy-1.toml"
```

Verify `/health` on ports 8242, 8240 and 8241 and each service's model identity.
**Phase 2: start the CPU orchestrator** while those services remain running.

```bash
"$UV" run --no-project --offline --python "$RUNTIME_PYTHON" "$RUNTIME_PYTHON" -B \
  -m prime_rl.entrypoints.orchestrator @ "$CONFIG/orchestrator.start.toml"
```

Wait for the newly written
`$WORK/native/trainer/run_default/control/orch.toml`. Verify its output path and
`resume_step = "None"` for the initial run; preserve the effective control file.
**Phase 3: start the four-rank trainer** while all four other roles remain running.

```bash
"$UV" run --no-project --offline --python "$RUNTIME_PYTHON" "$RUNTIME_PYTHON" -B \
  -m torch.distributed.run --nnodes=1 --nproc_per_node=4 \
  --rdzv_backend=c10d --rdzv_endpoint=127.0.0.1:29542 --rdzv_id=merged-stock-start \
  --module prime_rl.entrypoints.trainer @ "$CONFIG/trainer.start.toml"
```

## Inspect and stop the owned step

Inspect completed steps 1–3, finite losses/gradients, actual sample lengths,
rewards/advantages and the final checkpoint/export. Nonzero training signal
alone does not establish beneficial learning. Stock `499fb3d` can wait for an
extra unshipped batch before final drain. A trainer exit or `STABLE` marker is
not whole-run completion; the recorded trial retained a shutdown failure.

The recorded operator budget was 1,800 seconds with 300 seconds reserved for
cleanup before allocation expiry. These are explicit execution budgets, not
training convergence settings. If a role fails or the budget expires, stop only
this owned step, collect every role's status/logs and confirm its processes and
listeners stopped. Preserve a failed or incomplete result; do not interpret the
three-step trainer target as a guarantee that orchestration exits cleanly.

The stock trainer's BF16 head output is rounded before FP32 conversion; the
policies use an FP32-output head. The earlier matching-head fixed-prefix K3
result does not qualify this pair. Preserve original numerical limits and record
later policy lag separately from the first same-weight batch.
