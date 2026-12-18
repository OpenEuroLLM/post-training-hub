# Comparing execution environments

For warnings about whether an authored run/site combination has matching reviewed
evidence, use the [runtime qualification registry](REGISTRY.md). The numerical
comparison below measures the named probes independently of that advisory index.

Run the same retained probe in each container, then compare the worker receipts
with an explicit policy:

```bash
uv run python qualification/environment/compare.py \
  /path/to/baseline/gpu-smoke/gpu-smoke.json /path/to/candidate/gpu-smoke/gpu-smoke.json \
  --policy qualification/environment/smoke-policy.json \
  --baseline-journal /path/to/baseline/qualification.json \
  --candidate-journal /path/to/candidate/qualification.json \
  --output /path/to/new-comparison.json
```

The first probe producer is [`../lumi/smoke.py`](../lumi/smoke.py); its small
PyTorch computation can run in another ROCm container exposing one allocated
GPU. The shared execution adapter supplies each site's paths and container
command. Both receipts must retain their image hash, worker hash, runtime
packages, determinism settings and numeric outputs.

A comparison **blocks** when required evidence is missing or code, inputs,
settings or probe coverage differ. It **fails** when numeric drift exceeds the
policy. It **passes** only for the named probes; container, package and device
differences remain in the output. Full receipt and policy hashes make the result
reproducible. Output files are never overwritten.

Start with two independent steps in the same environment. They should reproduce
the probes before comparing different containers. A repeat is labeled
`same_environment_repeat`; comparing a receipt with itself is blocked. Optional
journals bind the worker bytes to the controller's image/source pins and actual
Slurm job/step receipts. Missing journals remain explicitly unverified.

Policy version 2 pins the inputs and checks each output against an independent
float64 matrix reference as well as the other environment. Reported values must
be representable in their declared float32/bfloat16 dtype. Pairwise tolerances
are symmetric: `absolute_error <= atol + rtol * max(abs(a), abs(b))`. Exact
numeric and byte equality are reported separately.

The included tolerances apply to the tiny fixed matrix probes only. The worker's
optimizer/checkpoint roundtrip checks are within one environment; this comparison
does not yet compare full training trajectories. Agree and
retain a policy before using a comparison to make a decision; do not loosen it
after observing a failure and report the changed result as the original check.

Training portability also needs these separate checks:

- Exact tokenizer IDs, chat rendering, assistant masks and prepared dataset
  semantics. The native launcher already verifies worker token/mask parity.
- Model/config loading, bounded forward and backward computation, optimizer
  updates, and checkpoint save/load behavior on the intended dtype and kernels.
- Effective training/evaluation settings and task coverage, including truncation,
  generation stops, scoring resources and failure accounting.
- Distributed behavior and statistical replication when those claims matter.

A smoke comparison does not establish those claims. Current receipts are local
producer evidence, not authenticated attestations. Retain logs and independent
review with the comparison, and keep unknown checks visible.
