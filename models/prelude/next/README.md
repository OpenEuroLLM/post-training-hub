# Prelude: next

Start new SFT experiments from [`sft/baseline/`](sft/baseline/run.yaml). You do not need to configure RLVR, evaluation, or release campaigns to run SFT.

## Before you start

To run on a cluster, you need:

- An active Slurm allocation (`SLURM_JOB_ID`).
- A private JSON bindings preset pointing to your local model assets, site paths, container, and scheduler settings (see [Cluster setup](../../../docs/CLUSTER_SETUP.md)). Presets point to existing local assets and never auto-download.
- A reviewed conversational `.jsonl` dataset (currently bounded to 1–100 conversations, max 2 MB).

`./hub` runs directly from the checkout using Python 3.11+ stdlib; the native container supplies training dependencies, so no `uv sync` or virtualenv is required on the cluster.

## Starting a new experiment

Each SFT run directory holds three files:

| File | What it controls |
|---|---|
| `run.yaml` | Run name, owner, and native trainer refs |
| `model.yaml` | Base model, tokenizer, and chat template pins |
| `train.yaml` | Native training settings (edit hyperparameters here; baseline is 2 steps) |

To create a new experiment, copy `sft/baseline/`, give it a distinct `name` in `run.yaml`, and edit `train.yaml`:

```bash
cp -r models/prelude/next/sft/baseline models/prelude/next/sft/my-run
```

Then run it (pass either the run directory or `run.yaml`):

```bash
./hub sft run models/prelude/next/sft/my-run \
  --bindings /private/prelude-lumi.json \
  --data /private/reviewed.jsonl \
  --allocation "$SLURM_JOB_ID"
```

Verify the printed model, dataset, and site summary at startup. Because the bindings preset selects local model assets as well as site settings, both `--bindings` and `--data` are scientific choices.

## Monitoring, resuming, and finishing

- **Status and logs:** `./hub sft status <attempt-dir>` prints the current status and log/attempt paths.
- **Resume an interrupted run:**
  ```bash
  ./hub sft resume <attempt-dir> --allocation "$SLURM_JOB_ID"
  ```
  `resume` creates a fresh attempt using the original run's retained scientific settings, dataset, and site. Do not edit continuation fields in your bindings file. If you change hyperparameters, data, or parent weights, start a new run directory instead of resuming.
- **Finish delayed collection:** If Slurm accounting or collection is delayed, retry with a current allocation:
  ```bash
  ./hub sft finish <attempt-dir> --allocation "$SLURM_JOB_ID"
  ```
  `finish` observes the original training step and uses the current allocation for collection. It never launches training. If the controller was killed before saving a process receipt, status reports the evidence gap; inspect the owned step before recovery.

## Review and next steps

- **Evaluation:** `run` does not auto-evaluate or upload outputs; evaluate collected checkpoints separately with `oellm-eval`.
- **PR review:** Commit your run directory (`run.yaml`, `model.yaml`, `train.yaml`) and keep private bindings and datasets outside Git. See [Collaboration](../../../docs/COLLABORATION.md) for review conventions.
- **Advanced / manual protocol:** Installed `uv run hub` supports YAML bindings and lower-level `check`/`prepare`/`collect` commands; see [Native integration](../../../docs/NATIVE_INTEGRATION.md) and [Reference](../../../docs/REFERENCE.md).
- **Qualification & legacy paths:** The underlying bounded two-node LUMI training, interrupt/continue, checkpointing, and native evaluation passed separately ([results](../../../qualification/lumi/two_node/RESULTS.md)). The new `run` interface is undergoing its own qualification. Legacy `campaign.yaml` remains supported, and historical Prelude v0.1 / RLVR recipes live under [`models/prelude/v0.1/`](../v0.1/README.md).
