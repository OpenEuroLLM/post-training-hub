# Native Prime-RL integration

Prime-RL owns RL configuration, rewards, sampling and execution. The hub keeps
the [Prelude recipes](../../models/prelude/v0.1/rlvr/README.md), their history and
review evidence. This local patch adds a small CPU component preparer to the
native config package. It has not been submitted upstream.

Apply `component-preparation.patch` to the exact base revision in `upstream.json`.
Keep the recorded submodule commits. Their version metadata also needs Git tags;
a shallow checkout without tags can incorrectly appear older than the package's
declared requirements.

After installing the native config package, prepare one recipe directly:

```bash
uv run python -m prime_rl.utils.prepare_components \
  --trainer /path/to/run/train_config.toml \
  --orchestrator /path/to/run/orch_config.toml \
  --bindings /private/run-bindings.json \
  --output /private/new-preparation
```

The JSON maps `${NAME}` leaves to strings. The output retains original templates,
bound configs, effective defaults and file hashes. Nothing launches or downloads.
The trainer uses `run/`; the orchestrator uses its native `run/run_default/`
subdirectory. Native shared validators and a TOML reload check protect the handoff.

Inspect `handoff.json` for the configuration check and pending input/runtime work.
It is not a launch approval. The historical `resume_step = -1` remains unchanged:
reusing an output containing checkpoints makes native code select its latest
checkpoint. Verify the intended state before any later launch or resume.

This preparer does not assemble the combined native `RLConfig`, which can rewrite
explicit weight-broadcast topology. Inference/judge configuration and site launch
remain the next integration step. [CPU qualification](../../qualification/prime_rl/README.md)
exercises actual native behavior; no GPU run is claimed by this patch.
