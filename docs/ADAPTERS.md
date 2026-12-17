# Replacing Training and Evaluation Frameworks

Prelude Hub keeps orchestration (`plan`, `freeze`, `run`, `retry`, `compare`, `review`, `report`) independent of both training/evaluation frameworks and cluster sites:

- **`TrainingAdapter` and `EvaluationAdapter` ports** own framework invocation and runtime receipt emission.
- **`Site`** owns scheduler and placement bindings (`local`, `slurm-shim`, or site YAML) and stays completely outside the adapter descriptor.
- **No shell interpolation:** Command bridges execute explicit `argv` lists with request/result JSON files—never shell strings or central workflow services.

---

## 1. Configure and register frameworks from the CLI

Inspect the exact adapter configuration schema anytime:

```bash
uv run hub inspect --schema adapters
```

An `adapters.yaml` file binds a training bridge, an evaluation bridge, or both:

```yaml
schema_version: 1
training:
  implementation: reference-flat@1
  simulation: true
  command: [python, -m, prelude_hub.worker, train, --native-style, flat]
evaluation:
  implementation: reference-eval@1
  simulation: true
  command: [python, -c, "from prelude_hub.evaluation import worker_main; raise SystemExit(worker_main())"]
```

You can use `adapters.yaml` in two ways:

1. **Single-framework workflow:** Pass `--adapters adapters.yaml` globally to `hub doctor` (which executes a live CPU subprocess probe and retains failure evidence under `.hub/probes/`), `hub freeze`, `hub run`, `hub retry`, and `hub evaluate`.
2. **Controlled framework ablation (`allowed_diffs: [framework]`):** Register each bridge bundle as an immutable artifact, bind both arms in your experiment YAML, and pass the matching `--adapters` file when running each arm:

```bash
# 1. Register both frameworks (returns framework:<prefix> IDs)
uv run hub --workspace "$WS" register framework adapters-flat.yaml
uv run hub --workspace "$WS" register framework adapters-nested.yaml

# 2. In your experiment YAML:
#    baseline.framework: framework:<flat-prefix>
#    treatment.framework: framework:<nested-prefix>
#    allowed_diffs: [framework]

# 3. Plan, freeze, and run each arm with its matching --adapters file
uv run hub --workspace "$WS" plan "$SPEC"
uv run hub --workspace "$WS" freeze "$SPEC"
uv run hub --workspace "$WS" --adapters adapters-flat.yaml run lock:<baseline-prefix> --site local
uv run hub --workspace "$WS" --adapters adapters-nested.yaml run lock:<treatment-prefix> --site local
```

`hub plan` and `hub compare` reject same-descriptor framework A/B experiments (`NO_FRAMEWORK_TREATMENT`), even if two YAML files use different authoring aliases (such as `python` vs. `python3`). If you run a frozen lock with mismatched bridges, `hub run` refuses with `ADAPTER_DRIFT`.

---

## 2. Explicit recipe parameters and native bridge read-back

Register framework-neutral training parameters on a recipe (`hub inspect --schema recipe`, `hub register recipe recipe.yaml`):

```yaml
schema_version: 1
name: reference-sft@1
allow_repetition: true
parameters:
  learning_rate: 0.0001
  micro_batch_size: 1
  gradient_accumulation: 1
  sequence_length: 8192
  packing: false
```

The built-in CPU worker ships two example native translation styles via `python -m prelude_hub.worker train --native-style flat|nested`:
- **`flat`** writes `{lr, batch_size, accumulate, max_length, pack}`.
- **`nested`** writes `{optimizer: {learning_rate}, loader: {micro_batch, accumulation}, tokens: {limit, packing}}`.

Both bridges write a native JSON file (`native-training.json`) and then **independently read back** the effective values from disk rather than echoing submitted inputs. Every v2 training run emits a `configuration_receipt` containing `submitted`, `resolved`, `effective`, `native`, `native_bytes`, `native_digest`, and `bindings` (JSON paths mapping each neutral setting into `native_bytes`), which `hub report` exports into `training_configuration.csv`. Because `bindings` declares the JSON path for each setting, the core v2 receipt format represents arbitrary third frameworks without changing controller validation.

To verify drift detection end to end, configure a deliberately clamping worker (`[python, -m, prelude_hub.worker, train, --native-style, flat, --native-fault, clamp]`): the controller catches the mismatch between frozen settings and native read-back, fails with `CONFIG_EFFECTIVE_MISMATCH`, and retains the failed attempt for inspection.

> **CPU boundary:** Core native-file read-back verifies only the adapter-declared field mapping (`bindings`) and receipt consistency—it does not authenticate how an external engine interprets those fields, nor does it qualify real optimizer math, micro-batching, sequence packing numerics, GPU execution, or convergence.

---

## 3. Minimal bridge contract (`--request PATH --output PATH`)

When the controller invokes a `CommandTrainer` or `CommandEvaluationAdapter`, it appends `--request PATH --output PATH` to your configured `command` `argv`. Your bridge must read the request JSON as data, run its work, and write a verified receipt JSON to `--output`. Never reconstruct missing effective settings from the submitted request—missing or drifted fields fail the controller's import boundary.

### Trainer bridge (`prelude.training@1`)
- **Request JSON (`training_request`):** `schema_version`, `kind`, `attempt_id`, `lock_id`, `lock` (including `steps`, `training_config`, `adapters`, `tokenizer`, `template`), `prepared` (`examples` with `input_ids`/`labels` + `receipt`), `preparation_id`, `granularity` (`row`|`checkpoint`), `parent` (or `null`), `continuation` (`fresh`|`resume`|`fork`), `compatibility`, `fault`, `simulation`.
- **Result JSON (`training_result`):** `schema_version` (`2` when `training_config` is present, else `1`), `kind`, `attempt_id`, `lock_id`, `preparation_id`, `simulation`, `effective` (`{lock, granularity, continuation, unknown_overrides: []}`), `configuration_receipt` (v2), `checkpoint` (with `checkpoint_id` digest, `parents`, `compatibility`, `consumption`, `full_state`), `consumption` (`granularity`, `delivered_occurrences`, `committed_occurrences`, `committed_record_ids`, `committed_steps`, `input_tokens`, `supervised_tokens`), `mask_receipt`, and optional `telemetry`.
- Exact validation lives in `validate_training_result()` (`src/prelude_hub/training.py`); see `src/prelude_hub/worker.py` for the minimal working CPU bridge.

### Evaluator bridge (`prelude.evaluation@1`)
- **Request JSON:** `lock_id`, `checkpoint_id`, `data_build`, `protocol` (complete expanded suite protocol), `simulation`.
- **Result JSON (`eval_bundle`):** `schema_version` (`1` or `2` with `metric_evidence`), `kind`, `bundle_id`, `lock_id`, `checkpoint_id`, `data_build`, `simulation`, `submitted`, `resolved`, `effective` (`protocol`, `checkpoint_id`, `lock_id`, `unknown_overrides: []`, `expected_attempt_ids`, `simulation`, `emitted_by: "runtime"`), `attempts` (every expected `item × sample × (retry + 1)` with `rendered_input`, `raw_output`, `channels: {reasoning, final, tools}`, `token_counts`, `finish_reason`, `status`, `verdict`, `score`, `error`, and `input_hash`/`output_hash`/`view_hash`), `parent_bundle_id`, and `repair`.
- Exact validation lives in `validate_bundle()` (`src/prelude_hub/evaluation.py`).

### Python constructor injection

The CLI uses the exact same constructor injection available directly in Python:

```python
import sys
from prelude_hub.service import Hub
from prelude_hub.training import CommandTrainer
from prelude_hub.evaluation import CommandEvaluationAdapter

hub = Hub(
    workspace,
    trainer=CommandTrainer((sys.executable, "my_train_bridge.py"), simulation=True, adapter_id="my-trainer@1"),
    evaluator=CommandEvaluationAdapter((sys.executable, "my_eval_bridge.py"), simulation=True, adapter_id="my-eval@1"),
)
```

The controller passes defensive copies of frozen inputs and site config and independently re-validates every returned training receipt, evaluation bundle, and execution receipt.

---

## 4. Wrapper pinning, repair scope, and qualification boundary

- **Script path resolution & content hashing:** In `adapters.yaml`, leading `python`/`python3` binds the current CLI's Python executable for simulated adapters. Real adapters retain the literal executable so the worker's site environment, modules or container selects it. Local `.py`/`.sh` paths (or a relative executable with `/`) resolve relative to `adapters.yaml` (never the worker's cwd), preserving executable symlinks, and local `.py`/`.sh` scripts are hashed by file content (`script_sha256`) into the lock.
- **Pin non-script wrappers explicitly:** For module invocations (`-m my_pkg.bridge`), compiled binaries, or container entrypoints, only the `argv` tokens and `implementation` (`name@version`) enter the lock descriptor—so always bump or commit-pin `implementation` (for example `trl-bridge@a1b2c3d`) whenever the underlying bridge changes.
- **Evaluation repair adapters:** Built-in `hub replay` registers CPU fixture adapters only (`fixture-judge-v1/v2`, `fixture-exact-match-v1`/`fixture-score-v2`, `fixture-channel-parser-v1`). Real evaluation frameworks own their own upstream replay/repair bridges.
- **Qualification boundary:** The default CPU workflow uses simulated adapters. The opt-in `transformers-single-gpu@1` trainer and `transformers-greedy-screen@1` evaluator support real workers with explicit runtime pins and an owned Slurm allocation; follow [GPU_WORKFLOW.md](GPU_WORKFLOW.md). Setting `simulation: false` on another bridge does not qualify it. Real worker receipts retain their execution status separately from synthetic ancestry and workflow-only qualification; neither establishes model quality or release eligibility. Current qualification belongs in [PROGRESS.md](PROGRESS.md).


## Upstream WP3 packaging

The GPU configuration helper can bind the separately qualified WP3
`training-data-packer` to its packaging port. Add `--packer-python` (the Python
3.14 environment) and `--packer-source` (a clean, pinned upstream checkout) to
`qualification/gpu/configure.py`; both are optional for the reference GPU trial.
This is a data-packaging adapter independent of the trainer. Keep its source and
runtime pins with the generated bindings, and use the
[qualification controller](../qualification/gpu/README.md) to exercise the selected
packager through the bounded campaign.
