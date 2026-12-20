# Matched-Attention Diagnostic Driver

An opt-in fixed-forward diagnostic for experts investigating trainer/sampler mismatch. The [corrected driver](MATCHED_RPC_FIX.md) completed the Prelude 9B GPU diagnostic on TensorWave, with independent CPU verification of retained tensors. [Full-model parity still fails](../../qualification/prime_rl/tensorwave/MATCHED_ATTENTION_RESULT_20261218.md); this is not a normal training launch. LUMI testing resumed on 20 December; this diagnostic retains its recorded qualification scope. The original driver source pins and CPU test counts live in [MATCHED_ATTENTION_DRIVER_PIN.json](MATCHED_ATTENTION_DRIVER_PIN.json).

## Setup

- **Patch order:** Apply `matched-attention-driver.patch` after the [prepared runtime](PREPARED_RUNTIME.md) (`df06bf8`) and [matched-attention-core.patch](matched-attention-core.patch) (`e4f562a`), then apply the [RPC metadata correction](MATCHED_RPC_FIX.md) to produce the tested `9cbb5ee` source.
- **Fresh enriched capture:** Run a separate, fresh ordinary parity capture with enriched observers first. Older captures omit exact execution-context and decoder-layer-one input fields, which blocks attribution; leave historical captures intact.
- **Frozen environment:** Reuse the same frozen container and native settings from that capture (preserving FP32 optimization/reduction and BF16 computation). Clear inherited `PRIME_RL_PARITY_PLAN`, `PRIME_RL_PARITY_OUTPUT`, and `PRIME_RL_PARITY_PHASE` before starting.

## Usage

Copy the native `examples/diagnostics/matched-attention-request.json` to `diagnostic.json`. Replace its paths, plan hash, source commit, seed and allocated device IDs with those of the fresh parity capture, and target a new output directory. The driver reads source hashes from that Git commit; there is no hash dictionary to maintain. Missing or modified inputs fail, and failed attempts remain retained on disk.

```bash
uv run python -m prime_rl.utils.matched_attention_driver prepare --request diagnostic.json --output NEW_DIRECTORY
uv run python -m prime_rl.utils.matched_attention_driver run --output NEW_DIRECTORY
uv run python -m prime_rl.utils.matched_attention_driver collect --output NEW_DIRECTORY
```

`run` executes then collects; `collect` re-reads retained evidence. (`trainer` and `sampler` are internal child modes.) Across the four original cases, the driver compares trainer `T1`/`T2` against one loaded sampler's `N1`/`N2` native, `A1`/`A2` shadow, `B1`/`B2` layer-zero matched, and `A3` rollback forwards.

## Interpreting Results

Runs emit `processes.json`, `result.json`, and per-forward evidence. `status: "controls_stable"` indicates repeatability only; `original_pipeline_interpretation_qualified` gates attribution to the original parity path. Original TensorWave full-model fixed/reloaded/rollout numerical gates remain failed, and this diagnostic does not qualify optimizers or ordinary RL.
