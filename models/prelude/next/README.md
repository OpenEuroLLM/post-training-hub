# Prelude: next

Start new SFT work from the standalone baseline run under [`sft/baseline/`](sft/baseline/run.yaml). You do not need to author RL, evaluation, or release plans to run SFT.

## Default SFT path (`sft/baseline/`)

Each standalone SFT run directory is self-contained and holds three files:

| File | Purpose |
|---|---|
| [`sft/baseline/run.yaml`](sft/baseline/run.yaml) | Run metadata, `OpenEuroLLM/post-training` pin, and sibling refs |
| [`sft/baseline/model.yaml`](sft/baseline/model.yaml) | Base model, tokenizer, and chat template pins |
| [`sft/baseline/train.yaml`](sft/baseline/train.yaml) | **Edit scientific settings here** (currently a two-step SFT recipe) |

To start a new experiment, copy `sft/baseline/` to a sibling directory:

```bash
uv sync --locked
cp -r models/prelude/next/sft/baseline models/prelude/next/sft/my-run
```

Give the copy a new `name` in `run.yaml`, edit its `train.yaml` (or `model.yaml`), then check and prepare it:

```bash
uv run hub sft check models/prelude/next/sft/my-run/run.yaml
uv run hub sft prepare models/prelude/next/sft/my-run/run.yaml \
  --bindings /path/to/private/bindings.yaml \
  --output /path/to/fresh-handoff
```

Copy [`examples/bindings/prelude-local.yaml`](../../../examples/bindings/prelude-local.yaml) outside Git to supply local paths, your conversational `.jsonl` subset (currently 1–100 conversations, max 2 MB), output directory, and site config (see the [LUMI example](../../../clusters/lumi-native.yaml.example)). Nothing is downloaded automatically.

## Launch, collect, and resume

Inspect `config.yaml`, `preparation.json`, and `command.json` in the handoff, then run the exact `argv` and `cwd` from `command.json` through one outer scheduler task per node with the declared GPU count. The native launcher owns its container and distributed processes—do not wrap it in another container or Accelerate launcher.

After the attempt terminates, collect its evidence:

```bash
uv run hub sft collect /path/to/fresh-handoff \
  --output /path/to/fresh-evidence \
  --execution-receipt /path/to/attempt-process-result.json
```

- **Full-state resume (same run, new attempt):** After collecting the stopped attempt, prepare a fresh handoff with `continuation: resume` and `resume_handoff: /path/to/latest-handoff` in your bindings, keeping the run's three files, inputs, and site unchanged. Edits to external campaign notes do not block resume.
- **New experiment (new run):** If you change hyperparameters, data, or start from new weights, create a new run directory instead of resuming.

Evaluate collected checkpoints independently with `oellm-eval` (`hub campaign collect-eval` remains supported). For locking, scheduler receipts, and the explicit upstream patch, see [`docs/NATIVE_INTEGRATION.md`](../../../docs/NATIVE_INTEGRATION.md). For PR workflow, see [`docs/COLLABORATION.md`](../../../docs/COLLABORATION.md).

## Existing `campaign.yaml` entrypoint and RLVR

- **Legacy campaign entrypoint:** [`campaign.yaml`](campaign.yaml) and `hub campaign check/prepare/collect` remain supported unchanged; [`configs/sft-native.yaml`](configs/sft-native.yaml) belongs to that entrypoint. Prefer `sft/baseline/train.yaml` for new SFT work.
- **Standalone RLVR:** Historical `prime-rl` recipes remain under [`models/prelude/v0.1/rlvr/`](../v0.1/rlvr/README.md), with lineage and decisions recorded in [`RUN_HISTORY.md`](../v0.1/rlvr/RUN_HISTORY.md).
- **Run-first layout:** See [`docs/STAGE_COMPOSITION.md`](../../../docs/STAGE_COMPOSITION.md).

## Qualification status

Preparation delegates to the same native service as `hub campaign prepare`. The [bounded two-node LUMI workflow](../../../qualification/lumi/two_node/RESULTS.md) passed training, interruption/continuation, checkpoint checks and native evaluation. Full-corpus/release readiness, large-model performance and exact RNG/sampler restoration remain separate; see [`docs/PROGRESS.md`](../../../docs/PROGRESS.md).
