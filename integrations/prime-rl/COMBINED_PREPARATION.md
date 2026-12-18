# Prepare a combined Prime-RL run

Combine a native RL recipe, a site preset, and local path bindings into a
validated run bundle without starting GPUs:

```bash
uv run python -m prime_rl.utils.prepare_rl \
  --config rl.template.toml \
  --site site.toml \
  --bindings /private/paths.json \
  --output /private/new-preparation
```

## Separate inputs and boundaries

- **Recipe (`--config`)**: Native Prime-RL `RLConfig` with all scientific settings.
- **Site preset (`--site`)**: Machine/cluster settings only (deployment,
  server/parallelism, endpoints, and per-role environment variables). Scientific
  fields are rejected, and site values cannot overwrite authored recipe values.
- **Bindings (`--bindings`)**: JSON map replacing complete `${NAME}` string/path
  values only. Keep numbers and booleans in TOML.
- **No silent overrides**: Native auto-setup that would change an explicit field
  (such as transport or inference DP choices) raises an error.

## Outputs and handoff

`--output` must be a new, non-existent directory. The preparer rejects
cleanup/resume settings and never submits a job. On success it writes the
prepared bundle and `handoff.json` (the completion marker, identical to the JSON
printed to stdout). Treat a completed bundle directory as read-only—do not add
or edit files inside it.

If preparation fails or a write is interrupted, **leave the failed/incomplete
output directory untouched** and retry with a new `--output` directory (for
example, `attempt2`).

Inspect `rl.effective.toml` and `handoff.json` before launch. Absolute paths
make the bundle non-relocatable. After assets, runtime, and site environment
variables (which can affect numerics) are verified, launch inside the target
allocation with:

```bash
uv run rl @ /private/new-preparation/rl.toml
```

## Scope and provenance

This step provides **CPU-only configuration validation**, not runtime, GPU,
numerics, or asset qualification.

Apply [combined-preparation.patch](combined-preparation.patch) on top of the
native parity runner at `0e97714`; see
[COMBINED_PREPARATION_PIN.json](COMBINED_PREPARATION_PIN.json) for exact pins.
The original trainer/orchestrator component preparer remains independently
usable for component recipes.
