# TRL packed-document check

This checks whether changing one packed conversation affects another through the
selected TRL, FlashAttention and Liger runtime. Run it before relying on a changed
runtime's packed-document isolation. It uses two synthetic conversations and the
actual selected model, with BF16 forward/backward and no optimizer update.

The probe moves unchanged assay logic from
[`post-training@d08af36a`](https://github.com/OpenEuroLLM/post-training/tree/d08af36a46243c7a295947a11084893fa0ba509f/src/post_training/diagnostics)
into the Hub. The TensorWave adaptation adds an explicit runtime profile and
handles Transformers 5.2's earlier Liger initialization. The original tolerances,
positions, shifted labels, B-only gradients and merged-document negative control
are preserved.

## Run in the selected runtime

Use a pinned Hub checkout and the same tokenizer, effective chat template and
model export as the planned training run. `EXPECTATIONS` must describe that exact
tokenizer/template; the older fixtures under `qualification/megatron` apply only
to their recorded assets. Keep fresh input expectations separate when assets
change, checking authored token/mask expectations independently. An old CPU pass
cannot qualify a new tokenizer or changed probe source.

First run the CPU input check inside the selected runtime, with a short private
`TMPDIR`. It initializes a tiny CPU model but never executes its forward:

```bash
python -m qualification.trl.packed_inputs \
  --cases qualification/megatron/mask-cases.json \
  --expectations "$EXPECTATIONS" --variant continuation \
  --tokenizer "$TOKENIZER" --max-length 4096 \
  --document-a tool_roundtrip --document-b system_unicode \
  --intervention-case qualification/trl/packed-probe-intervention.json \
  --output "$CPU_OUTPUT"
```

Then run the GPU check in an owned job with exactly one visible GPU. The runtime
inventory is a separately retained CPU capture of installed package versions and
source-file pins; the probe verifies those exact files and import locations.
Keep the job's verified model-weight inventory with its result as well.

```bash
python -m qualification.trl.packed_gpu \
  --runtime-profile tensorwave-primus262 \
  --cpu-report "$CPU_OUTPUT/result.json" \
  --cases qualification/megatron/mask-cases.json \
  --tokenizer "$TOKENIZER" --model "$MODEL" \
  --model-config-sha256 "$MODEL_CONFIG_SHA256" \
  --runtime-inventory "$RUNTIME_INVENTORY" \
  --output "$GPU_OUTPUT" --loss-path liger \
  --repeats 3 --seed 42 --loss-atol 1e-6 \
  --gradient-rtol 0.01 --sensitivity-factor 10
```

Both output directories must be new. Inspect `result.json`: success requires
`status: fixture_passed` and every assessment criterion passing. Failed evidence
must be retained. `--deterministic` selects a separate FlashAttention experiment;
its result does not qualify the default algorithm.

The supported profiles are `tensorwave-primus262` (Torch
`2.10.0a0+git449b176`, HIP `7.2.26015`, Transformers `5.2.0`, FlashAttention
`2.8.3`) and the retained `lumi-rocm724` (Torch `2.9.1`, HIP `7.2.*`,
Transformers `5.3.0`, FlashAttention `2.8.3.post1`). Both require TRL `0.29.0`
and Liger `0.7.0`, plus the exact independently recorded runtime package and
source pins. A profile names a supported probe path; it does not assert a GPU pass.

## What a pass covers

The GPU check uses a 512-token packing ceiling, gradient checkpointing disabled,
no optimizer and one device. A pass establishes isolation only for the measured
fixture/model/runtime. It does **not** qualify 64K capacity, checkpointed training,
ZeRO, distributed execution, a complete SFT run or a release. Those require their
own execution evidence.

The focused CPU regression tests require Torch, TRL, Transformers, datasets,
Liger and Triton from a selected runtime. They never execute a GPU model:

```bash
python -m pytest qualification/trl/test_packed_inputs.py \
  qualification/trl/test_packed_gpu.py -q
```

These runtime-dependent tests are separate from the Hub's default CPU suite.
Do not count a dependency-skipped test as runtime validation.
