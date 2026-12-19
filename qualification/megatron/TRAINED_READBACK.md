# Reading Back a Trained Native Checkpoint

Run `trained_checkpoint_readback.py` after a native [matched control](MATCHED_CONTROL.md) to verify that the saved Megatron checkpoint reloads repeatably into identical Hugging Face weights. Unlike a same-as-parent roundtrip check, this diagnostic expects weights to have changed relative to the original Prelude parent.

## Before you run

- **Confirm clean completion first**: Run readback only after your enclosing execution adapter records a successful execution receipt and terminal scheduler exit. `training-complete.json` is a required input, not proof of scheduler success.
- **Single-GPU allocation**: Run inside the site container with **one visible allocated GPU**.
- **Fresh output & I/O budget**: Use a new output directory for every attempt. Export and full input hashing run outside training timing and can incur substantial shared-storage I/O.

## Run the readback

From the repository root, point the script at the site-specific paths from your native control run:

```bash
python qualification/megatron/trained_checkpoint_readback.py \
  --checkpoint NATIVE_OUTPUT/native-final \
  --training-complete NATIVE_OUTPUT/training-complete.json \
  --hf-model ORIGINAL_HF \
  --megatron PRESERVED_SOURCE_ROOT/megatron-native \
  --bridge PRESERVED_SOURCE_ROOT/megatron-bridge \
  --steps 4 \
  --output READBACK_OUTPUT
```

`--steps` defaults to `4` (matching the default 4-update matched control). If you ran a longer window—such as `2/10/20` (32 updates)—pass `--steps 32` here. Both the checkpoint marker and `training-complete.json` must match `--steps`; the script launches two fresh child processes that each explicitly load `iter_NNNNNNN` for that step rather than selecting "latest".

## Reading the results

- **What a pass checks**: Both fresh HF exports have exactly matching tensor bytes, all weights are finite, scientific config/keys/shapes/dtypes/vocabulary remain unchanged, and at least one weight differs from `ORIGINAL_HF`.
- **On failure**: The script exits nonzero while preserving logs and partial outputs in `READBACK_OUTPUT` for inspection. Start with a fresh output directory when retrying.
- **Scope**: Passing establishes repeatable serialized HF weight readback only. It does not prove native-versus-HF forward equivalence, complete native checkpoint-key consumption, optimizer/RNG resume, model quality, or release readiness—and CPU harness tests do not substitute for GPU readback qualification. See [COMPARISON.md](COMPARISON.md), [README.md](README.md), and [provenance.json](provenance.json) for full qualification criteria and pinned sources.
