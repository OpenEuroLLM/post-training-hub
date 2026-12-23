# Saved model DCP to HF export comparison

`compare_saved_model_export.py` is an optional CPU diagnostic for trusted,
immutable Prime-RL artifacts. Run it in the checkpoint writer's pinned PyTorch
runtime; it imports no native Prime-RL code and needs no model construction,
distributed initialization or GPU.

```bash
python -B qualification/prime_rl/compare_saved_model_export.py \
  --checkpoint /artifacts/checkpoints/step_4/trainer \
  --export /artifacts/weights/step_4 \
  --profile prime-rl-fp32-to-bf16 \
  --expected-tensors 399 \
  --output /artifacts/comparisons/fresh-step4-comparison
```

Paths may be copied artifact directories with arbitrary names. Output must be
fresh and disjoint from both inputs. The optional expected count corroborates a
known model layout; without it, the complete nonempty source model key set must
still equal the complete export key set. A tiny fixture uses the same CLI with
`--expected-tensors 2`.

The sole supported profile requires FP32 `app.model.*` DCP tensors, an explicitly
untied HF `config.json`, and same-name, same-shape BF16 safetensors. It checks saved
chunk bounds, nonoverlap, full coverage and selected storage ranges. A small
`FileSystemReader` subclass decodes each selected raw chunk to check its actual
dtype and full shape before delegating reconstruction to the ordinary PyTorch DCP
partial-load API. This prevents native destination casting or chunk cropping from
hiding a serialized payload that differs from its metadata. Stream transforms are
unsupported by this stock profile. Every source tensor, explicit BF16
cast and export tensor must be finite. Cast bytes must equal export bytes exactly,
including signed zeros. No parameter-name conversion or dtype inference occurs.
The config is recorded verbatim: a declared config dtype of FP32 with serialized
BF16 tensors is retained as evidence rather than silently repaired.

This profile follows Prime-RL
[`499fb3d`](https://github.com/LumiOpen/prime-rl/tree/499fb3ddf18a64432724b13cfafdc3db3f83d589):
`src/prime_rl/trainer/ckpt.py` explicitly requests BF16 from
`gather_weights_on_master`, and `trainer/weights.py` casts before gathering.
Inventory, selective-read and comparison helpers are adapted from the retained
diagnostic at locally retained revision
`8a86a3c028124283ff096e79b0009f63b7c1f64d`,
`scripts/parity_diagnostics/checkpoint_audit/audit_tensors.py`. Its optimizer and
scheduler assumptions are not part of this comparator.

The CLI writes `report.json` and streams `tensor-records.jsonl`. It retains failure
reports and completed records, exits 1 on comparison/read failures, and refuses
to overwrite previous evidence. All input files are streamed through SHA256;
file identity, size, mtime/ctime and directory membership are checked afterward.
Reports retain input pins, helper hash, runtime, profile, full config, tensor
digests and comparison results. Inputs must remain quiescent for the whole run.

Memory holds one logical FP32 source tensor, one BF16 HF tensor and DCP/comparison
temporaries. The comparison block is 4,194,304 elements. For the observed Prelude
layout, the largest tensor has 1,073,745,920 elements: approximately 4 GiB FP32 and
2 GiB BF16. Each saved chunk needs a deserialization temporary, roughly 1 GiB for
the observed four-way sharding; native loading can briefly retain two chunks.
Unsharded writers can require a full-tensor temporary. Block operations add further
temporary memory. The planned CPU trial requests 64 GiB of headroom; this is an
allocation choice, not a measured requirement or qualified bound.
No whole checkpoint is materialized. Full-file hashing still reads the approximately
109 GB DCP files, including uninterpreted optimizer bytes, plus the 18 GB export;
raw-chunk validation and native reconstruction each read approximately 36 GB DCP
model bytes, and comparison reads approximately 18 GB HF bytes. Total planned I/O
is approximately 217 GB, excluding small headers and metadata. These are layout-based
estimates. The subclass uses the native bounded `_slice_file` helper, whose
compatibility must be exercised in the writer's pinned runtime.

This establishes saved artifact correspondence only. It does not validate
optimizer/scheduler/RNG payloads, restored resident state, trainer/inference
agreement, numerical forward parity, model quality or release readiness. PyTorch
DCP metadata uses pickle and must come from a trusted source.

Focused controls use real CPU DCP/safetensors, including two-process Gloo/DTensor
sharding and negative controls for corruption, coverage, mutation and nonfinite
values:

```bash
python -B -m pytest qualification/prime_rl/test_saved_model_export.py -q \
  --cov=compare_saved_model_export --cov-branch --cov-report=term-missing
```

Local CPU controls do not qualify a different site/writer runtime or a full-size
artifact. Record those outcomes separately after executing this command there.
