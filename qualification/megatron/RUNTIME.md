# Preparing the next LUMI comparison

The existing project TE 2.4 image passes native imports with the five-package
Python overlay in [provenance.json](provenance.json). The image's Torch, TE,
Apex and FlashAttention stay intact. The initial import failed because the
container home was unwritable; a dedicated task home/cache fixed it. The newer
LAIF full image lacks TE and is not the candidate used here.

Stage the pinned Megatron source plus vendor patch, pinned Bridge source and
pinned overlay in a dedicated workspace. Use the site's owned allocation and
container bindings; no command below requests an allocation.

```sh
export PYTHONPATH="$comparison_dir/megatron-native:$comparison_dir/megatron-bridge/src:$comparison_dir/bridge-overlay-v1"
python runtime_import_check.py --megatron "$comparison_dir/megatron-native" \
  --bridge "$comparison_dir/megatron-bridge" --output "$evidence/imports.json"
```

[Actual import evidence](lumi-import-readiness-20261218.json) and
[config/tokenizer evidence](lumi-config-readiness-20261218.json) record the
selected source and runtime. `config_preflight.py` repeats the CPU check from
the staged layout, with `config.json`, `proposed-control.json` and
`tokenizer-released/` present.

## Conversion and serialized readback

On one allocated GCD, use the native conversion example with an identified local
HF checkpoint. Source and output directories must be distinct:

```sh
python -m torch.distributed.run --standalone --nproc_per_node=1 \
  "$comparison_dir/megatron-bridge/examples/conversion/hf_megatron_roundtrip_multi_gpu.py" \
  --hf-model-id "$released_model" --tp 1 --pp 1 \
  --output-dir "$evidence/hf-roundtrip" --megatron-save-path "$evidence/megatron"
python verify_hf_roundtrip.py --source "$released_model" \
  --exported "$evidence/hf-roundtrip/$(basename "$released_model")" \
  --output "$evidence/exact-weights.json"
```

The native example uses an absolute tolerance of 0.1. The separate verifier
requires exact dtype, shape, key set and tensor values, with per-tensor hashes.
The [CPU fault checks](cpu-roundtrip-verifier-20261218.json) cover changed
weights/dtypes, missing or extra tensors, signed-zero changes, scientific config
drift, and equivalent single-file versus sharded checkpoints.

For a disk checkpoint reload, repeat the native command with
`--megatron-load-path "$evidence/megatron"`, a fresh output directory, and run the
exact verifier on that export too.

## Forward diagnostic

[gpu_forward_probe.py](gpu_forward_probe.py) completed on one LUMI MI250X GCD
using the original released Prelude checkpoint. [Raw evidence](lumi-forward-conformance-20261218.json)
retains 399 exact converted tensors and all six forward comparisons.
It supports one process and one visible GCD, uses native Bridge conversion,
checks every converted tensor against the original disk bytes, saves and reloads
each HF-format tensor, and compares HF and Megatron logits and losses
on the same frozen token rows. The measured run used the complete 9.09B released model and vocabulary.

```sh
python -m torch.distributed.run --standalone --nproc_per_node=1 \
  gpu_forward_probe.py --megatron "$comparison_dir/megatron-native" \
  --bridge "$comparison_dir/megatron-bridge" --hf-model "$released_model" \
  --rows common-rows-released.jsonl --row-count 6 --output "$evidence/forward"
```

The first training control is [proposed-control.json](proposed-control.json).
Replace its named path placeholders with identified staged inputs. Its arguments
and full native dataset builder passed actual CPU validation. The engineering
timing scripts use four updates: two instrumented updates, then two timed updates,
with checkpoint I/O outside those times. TRL completed them and exported its model.
Native Megatron reached backward but its TE GEMM failed before the first update;
see [the retained results](RESULTS.md). Native update/performance agreement remains
unqualified.

## Repeating the CPU mask checks

Use TRL 0.29.0 and Transformers 5.3.0. Keep the pinned native source unchanged;
apply `generation-mask.patch` to a second copy for the proposed tokenizer:

```sh
python cpu_mask_probe.py --megatron /path/to/native-source \
  --packer /path/to/vendored/pack_sft_data.py \
  --patched-tokenizer /path/to/patched/megatron/core/tokenizers/text/libraries/sft_tokenizer.py \
  --released-tokenizer /path/to/released-tokenizer \
  --continuation-tokenizer /path/to/continuation-tokenizer \
  --output /path/to/new-evidence
```

The raw result and frozen rows are generated together. The dataset class is
executed with only its import/base dependencies isolated; the explicit and
legacy `__getitem__` branches are native code.

Keep the container's `TMPDIR` short and node-local (for example an owned directory
under `/tmp`). The first native checkpoint attempt failed because multiprocessing
Unix socket paths exceeded the operating-system limit inside a deeply nested
scratch directory. The failed attempt is retained; retry changes only this site
setting, not weights or training code.

The [native checkpoint recovery](lumi-checkpoint-readback-20261218.json) passed
with the optional ModelOpt import patch. It retains the GPU-step timeout and
successful independent CPU continuation separately. Plain BF16 loading does not
need ModelOpt; restoring actual ModelOpt state still requires that package.

For a no-evaluation native training control, set both `--eval-iters 0` and an
explicit nonzero `--eval-interval`. The source's sample-count calculation still
uses the interval when the number of evaluation iterations is zero.
