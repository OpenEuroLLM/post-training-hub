# Matched TRL–Megatron runtime control

These launchers exercise the native training entrypoints on the same identified
Prelude model and sixteen prepared rows. They preserve the released supervision
policy, S512 and global batch 8. TRL uses ZeRO-3/DP8; Megatron uses
TP1/PP4/DP2/CP1 with four microbatches per update. Numerical and gradient parity
remain **unqualified**. Kernel differences are still an open scientific question.

The older `trl_training_control.py`, `native_training_control.py`, auditor and
receipts retain their original scope. These new launchers produce separate evidence.

Run each control with the site's ordinary eight-rank launcher and a fresh output
directory. Paths below are explicit bindings to the preserved source/assets:

```bash
python comparison_trl.py \
  --hf-model ORIGINAL_HF --tokenizer RELEASED_TOKENIZER \
  --rows common-rows-released.jsonl --cases mask-cases.json --output TRL_OUTPUT \
  --diagnostic-steps 2 --warmup-steps 10 --measured-steps 20

python comparison_native.py \
  --root PRESERVED_SOURCE_ROOT --hf-model ORIGINAL_HF \
  --tokenizer RELEASED_TOKENIZER --rows common-rows-released.jsonl \
  --checkpoint CONVERTED_NATIVE --checkpoint-receipt CONVERSION_RESULT_JSON \
  --output NATIVE_OUTPUT --te-mode stock \
  --diagnostic-steps 2 --warmup-steps 10 --measured-steps 20
```

`PRESERVED_SOURCE_ROOT` contains `megatron-native/` and `megatron-bridge/`.
Use the same window settings for both launches. Defaults are two diagnostic and
two measured updates, suitable for a bootstrap; those timings are a short control,
not steady-state throughput. Longer explicit warmup/measurement windows are
supported without changing the scientific batch. A larger window alone does not
establish convergence or numerical equivalence.

`stock` never imports the optional LUMI helper and requires
`NVTE_ROCM_BF16_WGRAD` unset or `0`. The separate `lumi-bf16-wgrad` mode requires
that variable set to `1` and the identified fallback installation. Compare and
report these runtime modes separately.

Both timers start before batch acquisition and supervised-token counting, and
stop after native update and scheduler bookkeeping with device synchronization.
Per-update maximum duration across all eight ranks is the wall-time observation;
rank 0 and mean rank duration are not substitutes. Initialization, checkpoint
export, evidence writes and the MAX aggregation are outside the interval. Native
framework metrics remain inside it. Heavy input/mask/position/optimizer inspection
occurs only during diagnostic steps; all steps retain stable row-index checks.

Each rank writes its own exclusive JSONL trace. `training-complete.json` appears
only after all requested updates and the final save return. Megatron saves to
`native-final/`; TRL saves an HF inference export to `hf-final/`. Completion is
not a checkpoint-readback or optimizer/RNG recovery qualification. The separate
consumer must verify the terminal site exit and native post-update readback.
Declared source revisions refer to preserved snapshots; observed source hashes
identify the actual imported files. The enclosing site preflight still verifies
the complete source bundle, libraries and container.

CPU tests exercise the actual retained TRL collator and native-facing observation
boundaries, including repeated-token row swaps, failed/skipped updates, fractional
normalizers, stage roles, longer windows and failed exports. Run the three
`test_comparison_*.py` files with pytest and a CPU Torch/TRL environment. These
checks qualify the harness contracts; actual native GPU execution remains separate.
