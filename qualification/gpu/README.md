# Bounded GPU workflow qualification

Run the controller from an installed checkout on a CPU login/controller host.
It imports no model framework. The training and generation adapters run inside
one existing, owned single-node allocation. Site and adapter files carry all
cluster paths, container bindings and pinned model/tokenizer locations.

The separate CPU controller environment pins Transformers 5.2.0 and tokenizers
0.22.2 for the unmodified Prelude tokenizer metadata. It does not install torch.
Create it with `uv sync --project qualification/gpu --locked`; use
`uv run --project qualification/gpu --locked python` for the command below.
Every qualification manifest records this environment's lock hash and actual
installed package inventory, separately from worker software pins.

Follow the [GPU setup guide](../../docs/GPU_WORKFLOW.md) to run `configure.py`
against pinned local inputs. It generates `adapters.yaml`, the matching effective
evaluation template, and `runtime-revision.txt` in a new bindings directory.
The revision derives from declared exact worker package pins; workers verify
those pins against their installed versions before accepting execution.

```sh
python qualification/gpu/qualify.py \
  --workspace /shared/project/new-qualification \
  --site /shared/project/site.yaml \
  --allocation 12345 \
  --adapters /shared/project/gpu-bindings/adapters.yaml \
  --runtime-revision "$(cat /shared/project/gpu-bindings/runtime-revision.txt)"
```

For independently configured adapters, obtain the runtime digest in the actual worker environment with
`prelude_hub.gpu_evaluation.runtime_revision()`. Do not calculate it from the
controller's packages. The adapter config must explicitly select `GpuTrainer`,
`GpuEvaluator`, and either Prelude or reference GPU preparation. All input paths
must be available where their adapters execute. No model acquisition occurs here.
The training runtime must also contain `packages` with the exact observed
`torch`, `transformers`, and `accelerate` versions. Those pins are part of the
scientific lock and are checked before loading weights. They are independent of
the evaluation runtime revision.

The campaign builds three committed synthetic multilingual/tool conversations,
registers a model, two learning-rate recipes and a three-item greedy screen,
plans and freezes the ablation, runs a one-step partial baseline, resumes its
remaining two steps, runs the three-step treatment, and forks the completed
baseline for three further steps. `--skip-fork` explicitly omits that last stage
when pretrained checkpoint storage is excessive. `--learning-rate` controls the
baseline; treatment uses half that rate. Other scientific controls are fixed.

`qualification.json` is updated after every stage and preserves failures.
`retained-evidence.json` records the verified local artifact closure and native
file hashes. Review packet generation and independent import are attempted for
closures up to 64 MiB. Larger packets are explicitly skipped because the current
exporter buffers files. Reports are attempted in both cases; unsupported exports
are recorded as gaps and return exit status 1. Mandatory workflow failures return
2 for Hub errors. Existing workspaces and earlier attempts are never overwritten.
The review packet covers the controlled comparison and its required ancestry;
the full local evidence index also retains the additional fork when requested.

Actual optimizer and generation receipts remain `simulation: false`; synthetic
data, simulated selection judgments and outer campaign ancestry retain
`simulation: true`. This qualifies bounded workflow execution, never benchmark
quality, convergence, dataset admission, final release eligibility, distributed
training, packing, or a second execution site.
