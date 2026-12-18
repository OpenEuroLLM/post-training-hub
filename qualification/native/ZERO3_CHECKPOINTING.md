# ZeRO-3 checkpoint recomputation — 18 December 2026

The proposed Prelude scale recipes now use `early_stop: true` with nonreentrant
activation checkpointing. The historical FSDP recipes remain unchanged.

Actual Prelude 9B startup at 2K failed on every rank at first backward with
`size of tensor a (0) must match ... b (12288) ... dimension 1`. LUMI used
Torch 2.9.1/ROCm 7.2.4, DeepSpeed 0.19.3 and Transformers 5.3.0; TensorWave used
Torch 2.10 development, DeepSpeed 0.18.6 and Transformers 5.2.0. Both used TRL
0.29 and Liger 0.7. Disabling only Liger on LUMI retained the same failure.
Changing only `early_stop` to `true` on TensorWave retained Liger and completed
16 steps with checkpoints at 8 and 16. Checkpoint recovery remains a separate
gate: its ZeRO-3 resume fingerprints were empty and the harness correctly refused
to qualify them. LUMI's corrected trial and full-context capacity remain pending.

## Source-backed explanation

DeepSpeed registers a forward pre-hook to fetch a parameter, a forward post-hook
to release it, and an autograd wrapper that fetches it before backward. Its
[`free_param`](https://github.com/deepspeedai/DeepSpeed/blob/v0.18.6/deepspeed/runtime/zero/partition_parameters.py)
replaces the parameter's data with an empty tensor. See the installed-version
[`parameter_offload.py`](https://github.com/deepspeedai/DeepSpeed/blob/v0.18.6/deepspeed/runtime/zero/parameter_offload.py)
hook registration and `pre_sub_module_backward_function` /
`post_sub_module_forward_function`.

In nonreentrant checkpointing, unpacking saved tensors triggers recomputation.
With early stop disabled, the last linear layer completes its forward again,
including its release hook. The original backward can then accumulate a full
gradient into the now-empty parameter. With early stop enabled, PyTorch's
[`_recomputation_hook`](https://github.com/pytorch/pytorch/blob/v2.9.1/torch/utils/checkpoint.py)
raises `_StopRecomputationError` after the final needed saved tensor, before that
post-forward release. The last Prelude MLP projection has input width 12,288,
consistent with the failed dimension; a live operator trace was not captured.
This is a mechanism consistent with the observed failure, not a traced proof of
the exact failing operator. The parameter coordinator's release is conditional:
both inspected DeepSpeed versions track active modules in a set keyed by module
ID; repeated fetches are not reference counted. Persistence, external parameters
and a completed reuse trace can also prevent release. The CPU model isolates the
first-step release case rather than reproducing that entire coordinator.

The native producer already defaults to early stop and describes the distinction
from FSDP in
[`selective_checkpointing.py`](https://github.com/OpenEuroLLM/post-training/blob/dc94ffcd228bf504d74449dfb1d77ea52f2870c2/src/post_training/methods/selective_checkpointing.py).
The proposed ZeRO-3 recipes had carried over the historical FSDP setting.

## Regression and remaining scope

`test_zero3_checkpointing.py` models this hook order using real CPU autograd.
The full-recompute case produces the same size error, scaled to width 12; early
stop and ordinary forward both succeed with identical outputs and gradients.
Another check loads all four proposed recipes through the actual native config
loader and verifies the kwargs passed to checkpointing. The synthetic hook model
is **not** an executed DeepSpeed integration or a distributed-gradient proof.

Run within the existing qualified CPU environment:

```bash
PRELUDE_NATIVE_CHECKOUT=/path/to/pinned/post-training \
PYTHONPATH=src uv run --project qualification --locked python -m pytest \
  qualification/native/test_zero3_checkpointing.py -q --no-cov
```

Before production use, complete real save/resume, nonempty optimizer/weight
verification and checkpoint loading, then separately test full context and
multiple nodes. A proposed native preflight should identify ZeRO-3 plus
nonreentrant checkpointing with full recomputation and explain the observed
incompatibility. Its version/support policy needs review; no producer guard or
blanket restriction on every future DeepSpeed release is introduced here.

Opus 5.5 high independently reviewed the source excerpts and reproducer. It
agreed the explanation is plausible and required the coordinator source check
above, each site's own trial, and numerical comparison with checkpointing off
before claiming gradient equivalence. Its longer-run recommendation is to check
step-boundary memory, active-parameter sets and forward-hook stack depth for
growth. Those real-runtime numerical/bookkeeping checks remain pending; passing
this CPU model does not close them. Review and result hashes are retained in
[zero3-checkpointing-results.json](zero3-checkpointing-results.json).
