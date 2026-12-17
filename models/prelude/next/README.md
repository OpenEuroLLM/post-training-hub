# Prelude: next campaign

This directory holds the proposed next Prelude campaign. Edit scientific choices
here; keep local assets and cluster settings in private bindings.

| File | What to edit |
|---|---|
| [model.yaml](model.yaml) | Base model, tokenizer and template pins |
| [configs/sft-native.yaml](configs/sft-native.yaml) | Native training settings, starting with a small two-step run |
| [configs/sft.yaml](configs/sft.yaml) | Training repository pin and native configuration reference |
| [configs/data.yaml](configs/data.yaml) | Candidate data and processing requirements |
| [configs/evaluation.yaml](configs/evaluation.yaml) | Evaluation choices and policy references |
| [experiments/judge-ab.yaml](experiments/judge-ab.yaml) | Proposed Judge A/B comparison |
| [release/requirements.yaml](release/requirements.yaml) | Required release checks |

## Check and prepare

```bash
uv sync --locked
uv run hub campaign check models/prelude/next/campaign.yaml
uv run hub campaign prepare models/prelude/next/campaign.yaml \
  --bindings /path/to/private/prelude-local.yaml \
  --output /path/to/new-handoff
```

Start from [the binding example](../../../examples/bindings/prelude-local.yaml).
It names the pinned trainer checkout, local model and tokenizer, original chat
template, a conversational JSONL subset, your output directory and a native site
configuration. [The LUMI example](../../../clusters/lumi-native.yaml.example)
shows the container and Slurm fields. Nothing is downloaded automatically.

The input adapter accepts 1–100 conversations, at most 2 MB, and preserves each
assistant target and its tools. The producer validates native settings, freezes
its configuration/code and renders its own launch script. Batch size, packing
and distributed strategy stay in the native configuration.

## Run and review

Inspect `config.yaml`, `preparation.json` and `command.json` in the handoff.
Run its command through an owned single-node scheduler step with **one task**
and the declared GPU count. Keep the command's per-run `flock` wrapper; it prevents
simultaneous attempts from updating the same native run. The native `native-launch/launch.sh` owns the container
and distributed processes. Keep scheduler outputs in the separate recorded
working directory. Do not wrap it in another container or Accelerate launcher.

After the attempt stops:

```bash
uv run hub campaign collect /path/to/new-handoff \
  --output /path/to/new-evidence \
  --execution-receipt /path/to/attempt-process-result.json
```

Keep the collection and scheduler records with the evidence for your PR. A
missing process record leaves the result partial. For a stopped run, prepare a
new handoff with `continuation: resume` and `resume_handoff` in your bindings;
keep the recipe and inputs unchanged and execute only one attempt per run.

[Native integration details](../../../docs/NATIVE_INTEGRATION.md) explain the
explicit pending upstream patch, resume constraints and evidence contract.
[Collaboration](../../../docs/COLLABORATION.md) covers the PR workflow.

## Qualification

The new producer-owned preparation path passes actual CPU preparation and
native trainer/collator checks with both packed and unpacked fixtures. Runtime
qualification is tracked separately in [progress](../../../docs/PROGRESS.md).
The earlier bounded single-GPU LUMI result remains [retained](../../../qualification/lumi/README.md).
The Judge A/B document is still a proposal, and release requirements do not by
themselves establish a qualified release.
