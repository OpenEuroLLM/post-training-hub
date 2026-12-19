# Checking the token-normalized gradient

The [CPU probe](cpu_gradient_probe.py) checks the gradient before an optimizer can
hide a scaling error. It executes the pinned Megatron loss, loss-schedule and
gradient-finalizer functions, plus TRL's actual `SFTTrainer.compute_loss` and its
Transformers denominator/causal-loss functions. Two Gloo processes accumulate
microbatches with **[1, 0]** and **[2, 3]** supervised tokens. The zero-token
microbatch contributes zero without changing the global denominator of six.
In the mean-of-means control it still counts as one of the four microbatches;
the pinned native schedule clamps its zero divisor.

Every element of the toy model's gradient and first SGD update is compared with
an independent objective that selects and averages the six next-token
log-probabilities directly. The pad token remains a class in the softmax. A second
pass changes only masked padding tokens and must retain the same result.

The global-token paths pass at an absolute tolerance of `1e-7`: native gradient
error is `1.49e-8`, TRL gradient error is zero, and both updates match exactly.
Four deliberate errors fail the comparison: native mean-of-microbatch-means,
an averaged native collective instead of a sum, omitted TRL world-size
compensation, and ignoring the native loss mask. Each must also match its own
analytic wrong gradient and update; arbitrary wrong output cannot pass the test.
The first three happen to share a maximum gradient error of `0.07937` and update
error of `0.00992`, but mean-of-means has different per-token weights from the
other two. The native path computes CE for real token IDs at every position, so
its loss mask is solely responsible for excluding prompt and padding targets.
The [retained result](cpu-gradient-conformance-20261219/result.json) includes full
matrices, source hashes and hashes of both rank receipts.
The [validation ledger](cpu-gradient-conformance-20261219/validation.json) records
31 passing regressions and 100% coverage of the harness's 237 statements and 66
branches. [Independent review and correction](GRADIENT_REVIEW.md) retain the
masking weakness found in the first draft and its resolution.

## Run it

Use a CPU Python environment with PyTorch (qualified here with `2.10.0+cpu`).
`MEGATRON_SOURCE` identifies the existing source reconstructed from
[provenance.json](provenance.json); `TRANSFORMERS_TRL_SOURCE` contains the retained
Transformers 5.3.0 and TRL 0.29.0 package sources. Every executed file must match
[gradient-source-pins.json](gradient-source-pins.json). No GPU libraries need to
be imported, and no model or dataset is downloaded.

```bash
python qualification/megatron/cpu_gradient_probe.py \
  --megatron "$MEGATRON_SOURCE" \
  --python-packages "$TRANSFORMERS_TRL_SOURCE" \
  --output /tmp/prelude-gradient-check
python -m pytest -q qualification/megatron/test_cpu_gradient_probe.py
```

The output directory must be new. Failed attempts remain available for inspection.

## What this establishes

The function bodies are extracted intact from the pinned source. The CPU adapter
performs real Gloo collectives, while the toy model supplies gradient accumulation
and synchronization. Features absent from that model—tied embeddings, layernorm,
MoE and temporary model tensors—have explicit no-op adapters. Pipeline groups
contain one rank. This is a check of the normalization contract, **not execution
of native DDP, pipeline/context parallelism, Trainer/Accelerate backward or ZeRO**.
The model and SGD update are intentional controls, not Prelude or AdamW parity.
The TRL omission is an injected fault after gathering the global count. It is not
a run with `average_tokens_across_devices=False`, which would also change the
denominator. The harness explicitly declares that the toy model accepts loss
kwargs; it does not test Trainer's detection of that property on a real model.

For a future GPU comparison, retain actual sample indices, shifted labels and
supervised counts, then measure gradients before clipping and reconstruct the
same identified tensor elements across layouts. Also record optimizer groups,
collective operations/dtypes and the first update. Keep timing outside diagnostic
collection and use the same batch-acquisition boundary in both engines. The
existing TRL/native control timings have different boundaries and must remain
separate; this CPU check does not make them comparable.

## Upstream refresh, 19 December

`LumiOpen/model-factory-projects` main still resolves to
`74d1dcff4bd53ba33b0f2747f9c12c0e809eaf60`. Its SFT provenance records the private
`luomajouni/NVIDIA-Megatron-LM` branch `feature/llama-reasoning-packing` at
`8d68724001ab4bf1cf000248dd8fe277ac3c4991`, plus local changes, reconstructed by the
vendored patch on public base `6c910959b27df154d7adbba80f041bd73ed24260`. The private
branch was not accessible through GitHub; this refresh verifies the published
snapshot, not the current private working tree or its correspondence to every
Poro 3 run.

`jmokoistinen/Megatron-Bridge` branch `feat/qwen3.5_conv_squashed` now resolves to
`08abef7d7a1981380a3a85ff76359502b9213d35`. Existing controls retain their immutable
`f6c7a064ce97964c8874fdf646b83ca5d4823b62` pin. No framework adoption or repinning
decision follows from this audit.
