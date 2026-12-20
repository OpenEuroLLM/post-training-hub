# Matched TRL–Megatron Runtime Control

Run this diagnostic to compare native TRL and Megatron training loops on the same released Prelude model and 16 frozen pretokenized rows (context length 512, global batch 8). TRL runs ZeRO-3/DP8; native Megatron runs TP1/PP4/DP2/CP1.

TRL remains the current SFT stack—Megatron is an alternative under evaluation, not an approved replacement. These controls are diagnostics, not production recipes or a performance ranking, and numerical/gradient parity remain unqualified. See [README.md](README.md) and [COMPARISON.md](COMPARISON.md) for the broader comparison context.

## Prerequisites

- **Execution environment**: Use the site container on an allocated worker with eight visible GPUs. The enclosing execution adapter verifies the source bundle and retains scheduler evidence.
- **Site bindings**: Supply your site-specific paths for `ORIGINAL_HF`, `RELEASED_TOKENIZER`, `CONVERTED_NATIVE`, `CONVERSION_RESULT_JSON`, and `PRESERVED_SOURCE_ROOT` (which contains `megatron-native/` and `megatron-bridge/`).
- **Fresh outputs**: Use a new output directory for every attempt.
- **Primus/AITER cache**: In the site environment, set `AITER_JIT_DIR` to a fresh writable cache for each attempt before launching the ranks. This avoids the concurrent first-import failure observed on TensorWave; it does not change the training configuration.
- **Stock TE runtime**: Keep `--te-mode stock` with `NVTE_ROCM_BF16_WGRAD` unset or `0`. The explicit `lumi-bf16-wgrad` mode (`NVTE_ROCM_BF16_WGRAD=1` plus its helper) is separate from stock TensorWave runs and requires the native-matrix and fallback audit gates below.

## Run a short first control (4 updates)

Inside that allocated worker container, launch each control from `qualification/megatron/`. The default window runs 4 updates (`--diagnostic-steps 2`, `--warmup-steps 0`, `--measured-steps 2`), which is the right starting point for a first run:

```bash
cd qualification/megatron

python -m torch.distributed.run --standalone --nproc_per_node=8 comparison_trl.py \
  --hf-model ORIGINAL_HF \
  --tokenizer RELEASED_TOKENIZER \
  --rows common-rows-released.jsonl \
  --cases mask-cases.json \
  --output TRL_OUTPUT

python -m torch.distributed.run --standalone --nproc_per_node=8 comparison_native.py \
  --root PRESERVED_SOURCE_ROOT \
  --hf-model ORIGINAL_HF \
  --tokenizer RELEASED_TOKENIZER \
  --rows common-rows-released.jsonl \
  --checkpoint CONVERTED_NATIVE \
  --checkpoint-receipt CONVERSION_RESULT_JSON \
  --output NATIVE_OUTPUT \
  --te-mode stock
```

### Extending the step window (optional)

Use identical window flags on both launches (`--diagnostic-steps` ≥ 2, `--warmup-steps` ≥ 0, `--measured-steps` ≥ 1). For a 32-update run, append the following to both commands:

```bash
--diagnostic-steps 2 --warmup-steps 10 --measured-steps 20
```

If you run 32 updates, pass `--steps 32` during [trained checkpoint readback](TRAINED_READBACK.md). Longer windows alone do not establish steady-state throughput or model parity.

## Reading the results

- **Wall-time observation**: Use the per-update **MAX** duration across all 8 ranks (not rank 0 or the mean). Each step timer wraps batch acquisition/token counting, forward/backward/update, and scheduler bookkeeping with device synchronization at both ends. Initialization, export, evidence writes, and MAX aggregation sit outside the timer. Framework-specific metric work differs: native reduced-loss metrics are included, while TRL Trainer logging is excluded. Keep that difference visible when interpreting timings.
- **Outputs**: Each run retains per-rank JSONL traces, `training-complete.json`, and a weights-only export (`hf-final/` for TRL, `native-final/` for Megatron). Optimizer and RNG resume are not qualified here.
- **Next action**: `training-complete.json` alone does not prove scheduler success. Once the enclosing execution adapter confirms a clean terminal exit, verify `native-final/` with [TRAINED_READBACK.md](TRAINED_READBACK.md).

Audit each collected run with its enclosing execution evidence, then compare the two audited reports:

```bash
python audit_comparison.py run --framework trl --run TRL_COLLECTED \
  --execution-receipt RECEIPT.json --terminal TERMINAL.json \
  --worker-exit WORKER_EXIT.json --output TRL_AUDIT.json

python audit_comparison.py run --framework megatron --run NATIVE_COLLECTED \
  --execution-receipt RECEIPT.json --terminal TERMINAL.json \
  --worker-exit WORKER_EXIT.json --output NATIVE_AUDIT.json

python audit_comparison.py compare --trl TRL_AUDIT.json \
  --megatron NATIVE_AUDIT.json --output COMPARISON.json
```

The auditor checks the stock-TE control's actual rows, supervision counts, all eight rank traces, timing maxima and runtime bindings. Checkpoint readback, numerical parity and model quality remain separate checks. The [corrective review](CONTROL_REVIEW.md) explains the observed-row and normalization checks.

## Harness checks

From the repository root, CPU contract tests (`pytest qualification/megatron/test_comparison_*.py`) have passed for the harness itself; actual native GPU qualification is separate. Source pins live in [provenance.json](provenance.json).

## Explicit LUMI fallback audit

After the root-owned LUMI resumption, the isolated native TE matrix must pass for
all four projections, both activation ranks and both stream modes before the
fallback control runs. Keep the prepared candidate, all 16 native receipts and
raw exits, and the enclosing scheduler evidence. The direct rocBLAS matrix alone
does not qualify native dispatch. Current native qualification accepts status-zero
enqueues only; the candidate's status-7 degraded-performance path needs separate
qualification. Neither matrix qualifies model gradients or distributed training.

Use the current `comparison_native.py` with `--te-mode lumi-bf16-wgrad` and the
explicitly pinned candidate overlay/runtime environment. The initial observation
on every rank now includes the actual loaded helper source pin, process ID and local rank. Use a fresh
four-update control first (2 diagnostic, 0 warmup, 2 measured); audit it and check
its final checkpoint before considering the identical 32-update window on both
frameworks. The recovered old fixed four-update launcher is a different control
and must not replace this matched-control producer.

The auditor defaults to stock TE. Opt into the separate LUMI runtime gate using
both native-matrix and prepared-overlay evidence:

```bash
python audit_comparison.py run --framework megatron --run NATIVE_COLLECTED \
  --execution-receipt RECEIPT.json --terminal TERMINAL.json \
  --worker-exit WORKER_EXIT.json --lumi-wgrad-matrix NATIVE_MATRIX_DIRECTORY \
  --lumi-wgrad-prepared PREPARED_OVERLAY.json --output NATIVE_AUDIT.json

python audit_comparison.py compare --trl TRL_AUDIT.json \
  --megatron NATIVE_AUDIT.json --lumi-wgrad --output COMPARISON.json
```

The gate rechecks the full native matrix, actual loaded TE/helper sources, native
libraries/runtime, numerical element counts, enqueue signatures/counts, and
handle cleanup. The matrix records the descriptor's candidate image hash; its actual image
execution is established by the enclosing site receipt, while loaded TE, HIP,
rocBLAS and Tensile identities are observed by the probe. Training must identify
that candidate image through the existing worker receipt and all eight ranks'
helper identity, initial process/local-device identity and final/cleanup state.
This fallback gate is scoped to one node with eight local ranks: PIDs must be
distinct and each call must use its rank's device. The fixed non-recompute
TP1/PP4/DP2 control requires exactly 9 local layers × 4 microbatches × completed
updates enqueued per projection on every rank, summed across stream/accumulation
signatures (144 per projection for four updates; 1,152 for 32).
The matrix result pins its own raw artifacts; its enclosing scheduler termination
remains a separate execution receipt. Training still requires the existing
complete scheduler/worker/trace joins and all stock scientific-control checks.
Fallback comparisons retain their mode and matrix qualification in the report.
They remain engineering observations, with the differing timing scopes intact;
model-gradient parity, checkpoint readback, steady state and ranking are separate.

Run the control and auditor under the qualified Python 3.12 environment. The
existing shared control uses `hashlib.file_digest`; login Python 3.10 is not a
supported substitute. The new audit module imports no Torch, native GPU library,
or recovered executable code.
