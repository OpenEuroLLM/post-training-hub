# Prelude Poro-Source Asynchronous RL Diagnostic (32K)

This recipe transfers stock Poro-source asynchronous RL to the released `openeurollm/prelude-sft-v0.1` checkpoint ([parent.json](parent.json)). It runs four optimizer updates with a 32,768-token context cap across two math arms (English and Finnish).

The native `trainer.toml`, `orchestrator.toml`, and `inference.toml` files define the scientific configuration and remain independent of site-specific execution settings.

**Status: GPU execution and bounded recovery tested; numerical tail limits failed.** The native command completed four updates, policy reloads, checkpoint/export writes and its execution audit on TensorWave ([execution evidence](../../../../../qualification/prime_rl/tensorwave/public-stock-async-execution-20261223.json)). Those GPU receipts apply to the earlier published revision `239dd0d3`. The current pin `594ce6aa` includes a [CPU-tested launch optimization](../../../../../docs/reviews/prime-async-runtime-io-20261223.json) that avoids repeated container hashing during recovery; it has not yet been rerun on GPUs. The [128-sample audit](../../../../../qualification/prime_rl/tensorwave/public-stock-async-population-20261223.json) found that first-batch p99 and maximum score differences exceeded the retained limits. Its longest trained sequence was 20,505 tokens; full-length 32K behavior and learning quality remain unqualified.

## Before you run

Your site administrator provides:

- The selected runtime/container and interpreter (`$RUNTIME_PYTHON`), which must match `bindings.runtime.python`, with Python import paths for the pinned checkout and its dependencies set as described in the [native guide](https://github.com/LumiOpen/prime-rl/blob/594ce6aa6b21e4bb894d1fd0057c07030424eb0b/docs/async-run.md).
- A compute allocation for the training step.
- Immutable, read-only local snapshots of the parent model and English/Finnish math datasets.
- A site-specific bindings file. Copy and edit [bindings.example.json](bindings.example.json) with real local paths, runtime artifacts, device placement, ports, and network settings—the example placeholders are not runnable as-is.

Check out Prime-RL at the `native_revision` recorded in [recipe.json](recipe.json) with a clean working tree and initialized, pinned recursive submodules. For detailed runtime, device-mapping, and receipt documentation, see the [native async-run guide](https://github.com/LumiOpen/prime-rl/blob/594ce6aa6b21e4bb894d1fd0057c07030424eb0b/docs/async-run.md).

Always invoke the entrypoint with the explicit `uv` prefix shown below rather than bare `uv run python`, which can select or sync a checkout virtualenv instead of `bindings.runtime.python`.

## Fresh diagnostic (`prepare → run → audit`)

Use a fresh output directory (`ATTEMPT`) for each attempt. Replace `DIR` with this recipe directory and `FILE` with your filled site bindings file.

```bash
# 1. CPU-only (allocation-free) inside the selected runtime: freezes source and inputs
uv run --no-project --offline --python "$RUNTIME_PYTHON" python -m prime_rl.utils.async_run \
  prepare --recipe DIR --bindings FILE --output ATTEMPT

# 2. Inside the GPU allocation: runs the four-update diagnostic
uv run --no-project --offline --python "$RUNTIME_PYTHON" python -m prime_rl.utils.async_run \
  run --prepared ATTEMPT/prepared

# 3. CPU-only (allocation-free) inside the selected runtime: audits retained evidence
uv run --no-project --offline --python "$RUNTIME_PYTHON" python -m prime_rl.utils.async_run \
  audit --prepared ATTEMPT/prepared
```

- `prepare` snapshots the source checkout and input identities so `run` and `audit` execute against frozen inputs even if the checkout later changes.
- `run` requires your allocation's real inherited `ROCR_VISIBLE_DEVICES` (ROCm) or `CUDA_VISIBLE_DEVICES` (CUDA) selectors. Do not clear or hide them: `run` validates those selectors against `bindings.execution.visible_devices` before masking controller devices.

## Bounded step-2 recovery

This path has [passed on TensorWave](../../../../../qualification/prime_rl/tensorwave/public-stock-async-resume-20261223.json), including five matched state-load receipts, startup policy reload, updates 3/4, final exports and the native audit.

From a **completed** fresh four-update attempt (`OLD_ATTEMPT`), you can test bounded recovery of the retained step-2 checkpoint through updates 3 and 4 into a new output directory (`NEW_ATTEMPT`):

```bash
# 1. CPU-only (allocation-free): stages independent copies from the step-2 checkpoint
uv run --no-project --offline --python "$RUNTIME_PYTHON" python -m prime_rl.utils.async_run \
  resume --from OLD_ATTEMPT/prepared --output NEW_ATTEMPT

# 2. Inside the GPU allocation: executes updates 3 and 4
uv run --no-project --offline --python "$RUNTIME_PYTHON" python -m prime_rl.utils.async_run \
  run --prepared NEW_ATTEMPT/prepared

# 3. CPU-only (allocation-free): audits resumed outputs
uv run --no-project --offline --python "$RUNTIME_PYTHON" python -m prime_rl.utils.async_run \
  audit --prepared NEW_ATTEMPT/prepared
```

Recovery does not support arbitrary interrupted jobs, dataloader cursor or RNG restoration, or exact asynchronous trajectory replay. Your administrator must keep the prior step-2 checkpoint and input snapshots mounted read-only from recovery preparation through the resumed audit; see the [native async-run guide](https://github.com/LumiOpen/prime-rl/blob/594ce6aa6b21e4bb894d1fd0057c07030424eb0b/docs/async-run.md) for mount and verification requirements.

## Evidence and references

An earlier private supervised four-update run ([historical TensorWave retry report](../../../../../qualification/prime_rl/tensorwave/PORO_ASYNC_RETRY_20261222.md)) is retained as historical context only; its first-batch numerical comparison exceeded existing limits. The separate [native-command execution report](../../../../../qualification/prime_rl/tensorwave/public-stock-async-execution-20261223.json) retains this attempt's own audit and artifact identities. Neither execution success nor the configured context establishes numerical or full-length qualification.

- [recipe.json](recipe.json) — recipe manifest and pinned `native_revision`
- [parent.json](parent.json) — released parent checkpoint manifest and token IDs
- [bindings.example.json](bindings.example.json) — template for site-specific bindings
- [PROVENANCE.json](PROVENANCE.json) — scientific base and transfer provenance
- [Native async-run guide](https://github.com/LumiOpen/prime-rl/blob/594ce6aa6b21e4bb894d1fd0057c07030424eb0b/docs/async-run.md) — runtime setup, device mapping, mounts, and receipt details
- [Historical four-update retry report](../../../../../qualification/prime_rl/tensorwave/PORO_ASYNC_RETRY_20261222.md) — prior private run evidence (unqualified)
