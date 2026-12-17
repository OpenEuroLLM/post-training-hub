# Native Prime-RL integration

Prime-RL owns RL configuration, rewards, sampling and execution. The hub keeps
the [Prelude recipes](../../models/prelude/v0.1/rlvr/README.md), their history and
review evidence. This local patch adds a small CPU component preparer to the
native config package and two bounded input/reward reliability fixes. It has not
been submitted upstream.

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

The English IFEval loader recognizes Hugging Face `save_to_disk` directories as
well as dataset repositories. All four English/Finnish single- and multi-turn
IFEval loaders check their NLTK tokenizer assets before sampling. Missing or
corrupt assets stop construction; they cannot silently become initial zero
rewards. Provision pinned Punkt assets in the runtime image or `NLTK_DATA`;
the loaders never download them. Finnish sentence counting retains its inherited
English tokenizer; changing that is a separate scoring-protocol decision.

The packaged patch was applied to a clean upstream tree and its installed
packages passed the [CPU checks](../../qualification/prime_rl/README.md).
[Review findings and dispositions](../../docs/reviews/prime-resources.md) retain
the tokenizer review and the limits of this correction.
The [source-equivalence record](configuration-source-equivalence.json) confirms
that the original Terra/Luna authoring trial's 14 native configuration files are
unchanged. Those retained trials do not qualify reward-model inference or GPU RL.
