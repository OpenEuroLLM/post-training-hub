# Running bounded experiments on GPUs

This specialist guide covers the hub's bounded single-GPU Slurm execution and
immutable-evidence route (`hub_gpu` inside an existing owned allocation). For the
primary Prelude campaign path (`hub campaign check` / `hub campaign prepare`
handoff to `OpenEuroLLM/post-training`), start with the
[Prelude researcher workflow](WORKFLOWS.md). The offline
[CPU workflow](CPU_WORKFLOW.md) remains available for local development and tests.
Current qualification, remaining acceptance work and site limits are recorded in
[PROGRESS.md](PROGRESS.md) and [GPU_QUALIFICATION.json](GPU_QUALIFICATION.json).

The current GPU adapters (`transformers-single-gpu@1` and `transformers-greedy-screen@1`)
provide a bounded single-GPU execution and evidence-screen route for integration and
artifact-lineage checks; canonical consortium training (`OpenEuroLLM/post-training`,
`oellm-rlvr`) and pinned `oellm-eval` receipt integration
([OpenEuroLLM/Taskboard#464](https://github.com/OpenEuroLLM/Taskboard/issues/464))
are separate domain integrations.

Four pieces stay separate:

- **Controller and worker.** The locked CPU controller prepares inputs and validates
  results; training and generation run in the compute node's GPU environment.
- **Allocation and step.** Pass an existing, owned single-node allocation through
  `--allocation`. The hub launches `srun` steps and cancels only its own step on
  timeout; you create and release the allocation.
- **Science and site.** The scientific lock pins the experiment and numerical
  runtime. A private site YAML binds scheduler, paths, resources and worker
  environment; changing those bindings does not silently change the lock.
- **Execution and scientific evidence.** Real GPU receipts can coexist with
  synthetic data or judgments. Such ancestry stays simulated, and a bounded
  workflow screen does not establish model quality or release eligibility.

## Run an experiment on a configured site

Start here when you have a filled site YAML, a generated adapter-bindings directory,
a shared campaign workspace and state directory, and an owned allocation. For a
new site or model, follow [setup](#set-up-a-site-and-model-runtime) first.

Use the same adapters from data preparation through freezing and execution.
This Bash helper keeps those bindings explicit; replace the example paths and
allocation ID with your own:

```bash
WS=/shared/your-project/campaign
STATE=/shared/your-project/artifacts
SITE=/shared/your-project/site.yaml
BINDINGS=/shared/your-project/gpu-bindings
ALLOCATION=12345

hub_gpu() {
  uv run --project qualification/gpu --locked hub \
    --workspace "$WS" --state "$STATE" --adapters "$BINDINGS/adapters.yaml" "$@"
}
```

Register your model, recipe and suite, then materialize reviewed data as in the
[Prelude researcher workflow](WORKFLOWS.md) (detailed CLI syntax in
[CPU_WORKFLOW.md](CPU_WORKFLOW.md)). GPU models use `checkpoint_fixture: gpu-runtime@1`;
inspect an example with `hub_gpu inspect --schema gpu-model`. When using
`prelude-consumer-preparation@1`, omit the data recipe's `preparation:` field so
that the pinned Prelude preparer owns tokenization and labels.

Commit authored code and YAML before freezing. Substitute the artifact references
printed by each command for the placeholders below:

```bash
SPEC="$WS/models/<line>/<release>/experiments/<name>.yaml"
hub_gpu plan "$SPEC"
hub_gpu freeze "$SPEC"

# Partial baseline, exact resume to its frozen target, then treatment
hub_gpu --allocation "$ALLOCATION" run lock:<base> --site "$SITE" --stop-after-steps 1
hub_gpu --allocation "$ALLOCATION" run lock:<base> --site "$SITE" --parent ckpt:<partial> --continuation resume
hub_gpu --allocation "$ALLOCATION" run lock:<treat> --site "$SITE"

# Inspect and compare the resulting evaluations
hub_gpu inspect run:<id> --full
hub_gpu inspect eval:<id>
hub_gpu inspect eval:<id> --file generation.json
hub_gpu verify run:<id>
hub_gpu compare eval:<base> eval:<treat>
hub_gpu report compare:<cmp> --output /shared/your-project/report
```

For recovery, changed-config work, or an independent evaluation:

```bash
hub_gpu status --outcome failed
hub_gpu --allocation "$ALLOCATION" retry run:<failed>
hub_gpu --allocation "$ALLOCATION" run lock:<new> --site "$SITE" --parent ckpt:<done> --continuation fork
hub_gpu --allocation "$ALLOCATION" evaluate ckpt:<done> --suite suite:<id> --site "$SITE"
```

`retry` preserves the failed attempt's site and partial-step limit; it creates a
new attempt. `resume` requires the original lock and worker package versions;
`fork` starts changed-config work from retained weights. If the controller died,
inspect the allocation for a still-running step before retrying.

The current adapter supports one GPU, offline local weights, `micro_batch_size: 1`,
`gradient_accumulation: 1` and `packing: false`. Independent GPU evaluation requires
a retained native GPU checkpoint; registered root weights and CPU merges are
unsupported. `hub merge` and `hub replay` remain CPU simulation workflows.

To read provenance, inspect the run's `training` receipt and the separate evaluation's
`bundle` (`hub_gpu inspect eval:<id> --full`): their execution, device and scheduler
fields describe the real worker. Ordinary `hub_gpu inspect eval:<id>` lists retained
files and points to `hub_gpu inspect eval:<id> --file generation.json`, which displays
the verified bounded JSON (`traces[].attempt_id`, `input_ids`, `output_ids`) alongside
its file size and `sha256` without requiring direct access to worker paths. The outer
artifact's `simulation` flag preserves synthetic ancestry, while
`qualification_scope: workflow` limits what the evaluation establishes.

## Set up a site and model runtime

Do this once for a site/runtime combination, using shared paths visible to both
the controller and compute node. Run substantial preparation on an appropriate
CPU host or allocation, following your site's login-node policy.

### Install the controller and fill the site file

```bash
uv sync --project qualification/gpu --locked
uv run --project qualification/gpu --locked hub inspect --schema slurm-site
```

Copy [`examples/clusters/tensorwave.yaml`](../examples/clusters/tensorwave.yaml)
to a private path outside Git, such as `/shared/your-project/site.yaml`:

- Set `scheduler: slurm`, `resources.gpus: 1`, and the site's partition, account,
  QoS, CPUs and memory. Pass allocation IDs only at run time.
- Set shared work/storage roots and use shared paths for `--workspace` and `--state`.
  The state flag selects the artifact store; `storage_root` does not relocate it.
- Select the GPU worker environment through modules or an Apptainer image.
  Modules may require an absolute `module_init`; containers use `--rocm` or `--nv`
  and binds covering the runs, store, models, tokenizers and checkout.
- Keep `PYTHONPATH` out of the site environment; the adapter supplies it. If you
  set `PATH` with a container, retain `/usr/bin:/bin` so the host can find Apptainer.

`hub doctor` checks the CPU reference. It does not launch or qualify your GPU worker.

### Pin the model and generate adapter bindings

Write a `model-runtime.yaml` with exact `torch`, `transformers` and `accelerate`
versions observed in the worker environment, a dtype, and the model. Discover its
schema with `hub inspect --schema gpu-runtime`. A tiny workflow model looks like:

```yaml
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

For retained weights, use `model.kind: local_pretrained` with their local `path`,
40-character `revision`, and `files` mapping containing `sha256` and `bytes` pins
for `config.json` and the safetensors weights. The helper does not download models.

Generate bindings in a new directory:

```bash
uv run --project qualification/gpu --locked python qualification/gpu/configure.py \
  --output /shared/your-project/gpu-bindings \
  --model-runtime /shared/your-project/model-runtime.yaml
```

That command uses a reference byte tokenizer. For Prelude, also pass
`--tokenizer /shared/your-project/prelude-tokenizer`,
`--prelude-template /shared/your-project/upstream-template.jinja`, and
`--verify-model-files`. The helper preserves the original tokenizer and produces
matching preparation and evaluation templates. It creates `adapters.yaml`, runtime
and tokenizer pins, and `runtime-revision.txt`; worker `python3` resolves through
your site environment.

A maintainer should then run the [bounded GPU qualification](../qualification/gpu/README.md)
for the chosen configuration. Optional upstream WP3 packaging is described in
[ADAPTERS.md](ADAPTERS.md#upstream-wp3-packaging). Execution ownership and future-site
extension rules are in [EXECUTION_ARCHITECTURE.md](EXECUTION_ARCHITECTURE.md).
