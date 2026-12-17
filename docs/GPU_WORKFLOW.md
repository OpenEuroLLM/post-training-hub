# Running Experiments on GPUs

This guide covers running frozen Prelude Hub experiments on a real single GPU inside an existing Slurm allocation. The offline CPU reference workflow ([**docs/WORKFLOWS.md**](WORKFLOWS.md)) stays intact and remains the default for local development and tests.

> **Qualification boundary:** On TensorWave at commit `a4141c86ee2b5e81d2b3fc6f426941fff907173f`, the bounded tiny-model workflow campaign (all 22 stages, including pinned upstream WP3 packaging) and allocation-bound Slurm probes have passed; the full retained Prelude-9B GPU campaign and broader acceptance remain pending. Nothing in this guide claims model quality, benchmark accuracy, convergence, distributed training, or release eligibility, and future clusters (such as LUMI) remain unqualified until executed. See [`docs/reviews/gpu-integration.md`](reviews/gpu-integration.md) for the sanitized review record.

---

## How the pieces stay separate

1. **CPU controller vs. GPU worker.** Run `hub` and the qualification scripts on a CPU login or controller host using the separately locked controller environment (`qualification/gpu`: Transformers 5.2.0, tokenizers 0.22.2, no `torch`). Training and greedy generation run on the compute node using your GPU container, modules, or worker environment—with exact worker `torch`, `transformers`, and `accelerate` versions pinned in your model runtime.
2. **Existing owned allocation (`--allocation <JOB_ID>`).** The hub attaches `srun` steps to one running single-node allocation you already own. It never runs `sbatch` or `salloc`, and on timeout it cancels only its own step—never your allocation.
3. **Site YAML vs. scientific lock.** Queue/account/QoS, shared paths, GPU/CPU/memory requests, environment variables, modules, and container settings live in a local site YAML **outside Git**. Allocation IDs are passed only at run time. Moving sites never alters a frozen scientific lock.
4. **Real GPU receipts vs. synthetic ancestry.** Actual optimizer steps, native checkpoints, greedy generation, and Slurm step observations record `simulation: false`. Any outer artifact descended from synthetic fixtures or simulated judges stays `simulation: true` permanently, and `workflow` qualification scope never implies scientific model quality.

---

## 1. Set up the CPU controller and site file

Install the locked CPU controller environment once:

```bash
uv sync --project qualification/gpu --locked
```

Inspect the exact GPU and Slurm schemas anytime:

```bash
uv run --project qualification/gpu --locked hub inspect --schema slurm-site
uv run --project qualification/gpu --locked hub inspect --schema gpu-runtime
uv run --project qualification/gpu --locked hub inspect --schema gpu-adapters
uv run --project qualification/gpu --locked hub inspect --schema gpu-model
```

Copy `examples/clusters/tensorwave.yaml` (or start from `hub inspect --schema slurm-site`) to a path **outside** your Git checkout—for example `/shared/your-project/site.yaml`—and fill in your cluster's values:

- Set `scheduler: slurm`, `resources.gpus: 1`, and your site's `partition`, `account`, `qos`, `cpus`, and `memory_mb` (never put an allocation ID in the site file).
- Put `work_root`, `storage_root`, your campaign `--workspace`, and `--state` on shared storage visible to both the controller host and the compute node.
- Configure either `modules` (with an absolute `module_init` path when needed) or an Apptainer image (`container`, `container_options: [--rocm]` or `[--nv]`, and `container_binds` covering every shared root holding your runs, store, tokenizers, models, and checkout).
- Keep `PYTHONPATH` out of `environment:` (the adapter injects it). If you set `environment.PATH` alongside `container:`, keep `/usr/bin:/bin` in `PATH` so the step can still locate `apptainer`.

> **Note on `hub doctor`:** Running `hub --adapters <ADAPTERS_YAML> doctor` verifies only the default CPU reference (`configured_adapters_probed: false`). It never launches or qualifies real GPU workers.

---

## 2. Generate adapter bindings with `configure.py`

Write a pinned `model-runtime.yaml` with `schema_version: 1`, `dtype` (`float32` or `bfloat16`), exact worker `packages` (`torch`, `transformers`, `accelerate` versions observed in your GPU worker environment), and `model`:

```yaml
# /shared/your-project/model-runtime.yaml (example: bounded synthetic model)
schema_version: 1
dtype: float32
packages:
  torch: "<EXACT_WORKER_TORCH_VERSION>"
  transformers: "<EXACT_WORKER_TRANSFORMERS_VERSION>"
  accelerate: "<EXACT_WORKER_ACCELERATE_VERSION>"
model:
  kind: synthetic_gpt2
  vocab_size: 512
  hidden_size: 32
  layers: 1
  heads: 4
```

For retained local weights instead of `synthetic_gpt2`, set `model.kind: local_pretrained` with `path` (local directory), `revision` (40-character commit), and `files` (`sha256` and `bytes` pins for `config.json` and `.safetensors` files). No downloads occur.

Generate the bindings into a **new** directory (no `torch` import, installs, downloads, or Slurm commands):

```bash
# Option A — reference byte tokenizer (self-contained)
uv run --project qualification/gpu --locked python qualification/gpu/configure.py \
  --output /shared/your-project/gpu-bindings \
  --model-runtime /shared/your-project/model-runtime.yaml

# Option B — retained Prelude tokenizer and pinned upstream template
uv run --project qualification/gpu --locked python qualification/gpu/configure.py \
  --output /shared/your-project/gpu-bindings \
  --model-runtime /shared/your-project/model-runtime.yaml \
  --tokenizer /shared/your-project/prelude-tokenizer \
  --prelude-template /shared/your-project/upstream-template.jinja \
  --verify-model-files
```

What `configure.py` handles for you:
- **Worker Python without site leakage:** `--python` defaults to bare `python3`. For real (`simulation: false`) adapters, `hub` leaves literal `python`/`python3` untouched so the worker resolves it through your site's `container`, `modules`, or `environment.PATH` (only simulated CPU adapters bind `python`/`python3` to the controller's `sys.executable`).
- **Template alignment:** With `--tokenizer` and `--prelude-template`, the original tokenizer directory is never modified. `configure.py` saves `upstream-template.jinja` for preparation and generates the transformed `effective-template.jinja` for evaluation so both sides match automatically.
- **Generated files:** `adapters.yaml`, `runtime.yaml`, `tokenizer-manifest.json`, `effective-template.jinja`, `runtime-revision.txt`, `configured.json`, plus `upstream-template.jinja` (Prelude) or `tokenizer/` (reference). `runtime-revision.txt` is derived from your declared exact worker package pins (`declared_exact_worker_package_pins`), not the controller's packages.
- **Optional checks & WP3 packaging:** `--verify-model-files` streams and checks local pretrained weights up front (workers always verify before loading). To also bind the separately qualified Python 3.14 WP3 `training-data-packer` (optional; not required for the reference trial), pass `--packer-python` and `--packer-source` pointing at a clean, pinned checkout.

---

## 3. Run the bounded GPU workflow qualification

With an existing single-node GPU allocation `<JOB_ID>`, run the portable qualification controller into a fresh shared workspace:

```bash
BINDINGS=/shared/your-project/gpu-bindings

uv run --project qualification/gpu --locked python qualification/gpu/qualify.py \
  --workspace /shared/your-project/gpu-qual-run \
  --site /shared/your-project/site.yaml \
  --allocation <JOB_ID> \
  --adapters "$BINDINGS/adapters.yaml" \
  --runtime-revision "$(cat "$BINDINGS/runtime-revision.txt")"
```

Optional flags: `--learning-rate <FLOAT>` (treatment uses half the baseline rate) and `--skip-fork` (explicitly skips the final weights-only fork when retaining another full pretrained checkpoint copy would use too much storage).

**What `qualify.py` executes and retains:**
1. Builds three committed synthetic multilingual/tool conversations, registers the model, two learning-rate recipes, and a three-item greedy workflow screen, then plans and freezes the ablation.
2. Runs a 1-step partial baseline (`--stop-after-steps 1`), exact-resumes its remaining 2 steps (total 3), runs the 3-step treatment, and (unless `--skip-fork`) runs a 3-step weights-only fork from the completed baseline.
3. Runs `compare`, `remaining`, native checkpoint file verification, full artifact closure verification, and `report` export + verification.
4. For closures up to **64 MiB**, prepares, verifies, and independently imports a portable review packet (`review-packet/`). Larger closures record `declared-size-skip` because the current packet exporter buffers files in memory; full local verification still remains recorded in `retained-evidence.json`.
5. Updates `qualification.json` after every stage (preserving failures without overwriting prior workspaces). Exit codes: `0` completed, `1` completed with optional gaps, `2` mandatory workflow failure.

---

## 4. Using ordinary `hub` CLI commands on GPUs

For your own experiments, pass `--adapters "$BINDINGS/adapters.yaml"` consistently from data preparation through `freeze` and `run`, and supply `--site` and `--allocation <JOB_ID>` whenever executing on Slurm:

```bash
HUB="uv run --project qualification/gpu --locked hub --workspace $WS --state $STATE --adapters $BINDINGS/adapters.yaml"
SPEC="$WS/models/<line>/<release>/experiments/<name>.yaml"

# 1. Register model (checkpoint_fixture: gpu-runtime@1), recipe, and suite; prepare data
$HUB register model model.yaml
$HUB register recipe recipe.yaml
$HUB register suite suite.yaml
$HUB materialize data.yaml          # Omit preparation: when using prelude-consumer-preparation@1

# 2. Plan and freeze (commit authored code and YAML before freezing for reviewable work)
$HUB plan "$SPEC"
$HUB freeze "$SPEC"

# 3. Run inside your owned allocation (full run, or partial checkpoint + exact resume)
$HUB --allocation <JOB_ID> run lock:<base> --site "$SITE" --stop-after-steps 1
$HUB --allocation <JOB_ID> run lock:<base> --site "$SITE" --parent ckpt:<partial> --continuation resume
$HUB --allocation <JOB_ID> run lock:<treat> --site "$SITE"

# 4. Retry a failed attempt, fork weights into a new lock, or evaluate a retained checkpoint
$HUB --allocation <JOB_ID> retry run:<failed>                  # Preserves saved site and stop_after_steps
$HUB --allocation <JOB_ID> run lock:<new> --site "$SITE" --parent ckpt:<done> --continuation fork
$HUB --allocation <JOB_ID> evaluate ckpt:<done> --suite suite:<id> --site "$SITE"

# 5. Inspect, compare, verify, and report
$HUB status --outcome failed
$HUB inspect run:<id> --full
$HUB inspect eval:<id> --full
$HUB verify run:<id>
$HUB compare eval:<base> eval:<treat>
$HUB report compare:<cmp> --output /shared/your-project/report
```

**Current single-GPU adapter limits:**
- Recipes must set `micro_batch_size: 1`, `gradient_accumulation: 1`, and `packing: false`; single GPU only, offline local files only.
- Exact `resume` requires the original frozen lock and the exact original `torch`, `transformers`, and `accelerate` versions.
- `hub evaluate` on GPU requires a retained native GPU checkpoint (direct evaluation of registered root `model:` weights or CPU merges is not implemented).
- `hub merge` and `hub replay` remain CPU-simulation-only.

---

## 5. Reading GPU evidence and current trial status

Use `hub inspect run:<id> --full` and `hub inspect eval:<id> --full` (or `--json`) to check both layers of provenance side by side:
- **Inner execution & worker receipts (`simulation: false`):** `run:<id>` retains the full `training` payload (`training.simulation`, `training.checkpoint.simulation`, `training.checkpoint.runtime.device`, and `training.execution.scheduler` / `allocation` for parent allocation checks and per-step CPU/GPU assignment) plus the `evaluation` artifact ID. Inspect that `eval:<id>` separately to read `bundle.simulation` (`false`), `bundle.qualification_scope` (`workflow`), and `bundle.execution`.
- **Outer campaign artifacts (`simulation: true`):** Both `run:<id>` and `eval:<id>` keep top-level `simulation: true` whenever upstream source fixtures or selection judges are synthetic—historical simulation ancestry is never stripped.

| Scope | Current observed status |
|---|---|
| **Slurm allocation backend** | **Passed** on TensorWave at `a4141c86ee2b5e81d2b3fc6f426941fff907173f`: real `srun` step success, forced timeout cancelling only its owned step, and recovery in the same owned allocation. |
| **Tiny Transformer workflow** | **Passed** on TensorWave at `a4141c86ee2b5e81d2b3fc6f426941fff907173f` (all 22 stages, exit `0`): pinned upstream WP3 `lint`/`release`/`merge`, GPU partial-1 + exact resume-2 (total 3), treatment-3, fork-3, real greedy generation, `compare`, `remaining`, native checkpoint and full artifact-closure verification, portable review packet prepare + verify + independent reviewer import, and technical report export + verify (synthetic fixtures/judges keep outer ancestry `simulation: true`; workflow only). |
| **Prelude tokenizer & weights** | CPU controller (`qualification/gpu`, Transformers 5.2.0 / tokenizers 0.22.2) **passed** on the unmodified retained Prelude tokenizer files + pinned upstream template through `configure.py` and `prelude-consumer-preparation@1` on the three GPU fixtures (5 supervised examples, matching evaluator identities, no `torch` import—CPU preparation only). The full retained Prelude-9B GPU campaign on `a4141c86ee2b5e81d2b3fc6f426941fff907173f` has started and is **in progress** (not yet passed). |
| **Broader acceptance & LUMI** | Broader GPU acceptance remains pending. Distributed training and future sites (such as LUMI) remain unqualified until executed. |
