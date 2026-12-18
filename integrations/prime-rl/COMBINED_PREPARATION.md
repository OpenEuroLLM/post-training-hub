# Prepare a combined Prime-RL run

Keep a native RL recipe and a native site preset, then bind local paths without
starting GPUs:

```bash
uv run python -m prime_rl.utils.prepare_rl \
  --config rl.template.toml --site site.toml \
  --bindings /private/paths.json --output /private/new-preparation
```

The recipe uses Prime-RL's `RLConfig`. The site preset supplies native deployment,
server/parallelism and per-role environment fields. Bindings replace complete
`${NAME}` string/path values; numbers and booleans stay in TOML. Site settings
cannot overwrite an authored value. Native auto-setup that changes an explicit
field produces an error, including conflicting transport or inference DP choices.

Inspect `rl.effective.toml` and `handoff.json`. After runtime/assets are verified,
use the native entrypoint inside the selected site environment and allocation:

```bash
uv run rl @ /private/new-preparation/rl.toml
```

Preparation requires a fresh output, rejects cleanup/resume settings, and never
submits a job. `handoff.json` marks completed preparation; retain incomplete
outputs and choose a new directory after a failed write. Absolute output paths
make the prepared bundle nonrelocatable. Environment variables can affect
numerics and must be covered by runtime qualification.

Apply [combined-preparation.patch](combined-preparation.patch) after the native
parity runner's source at `0e97714`. [Exact pins](COMBINED_PREPARATION_PIN.json)
identify the additive native implementation. The original trainer/orchestrator
component preparer remains independently usable for component recipes. This is
CPU-qualified configuration preparation, not GPU qualification of a new pipeline.
