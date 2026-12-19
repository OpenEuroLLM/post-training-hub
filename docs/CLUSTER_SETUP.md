# Set up a cluster profile

The team prepares a profile once; experiment authors then use `./hub sft run`.
A profile selects **both the local model assets and the execution environment**.
Scientific settings stay in the experiment's `run.yaml`, `model.yaml` and native
`train.yaml`.

The login host needs this checkout, Python 3.11 or newer, and working Slurm and
container commands. `./hub` uses only the standard library for run, status,
resume and finish when profiles are JSON. Preparation and collection use the
training container, where Python 3.12, the hub's dependencies (including `ijson` for streaming evidence) and the pinned
native trainer's dependencies must be available.

Copy [the binding example](../clusters/sft-bindings.json.example) and
[the native site example](../clusters/lumi-native.json.example) into private
project storage and fill in the paths. They use the existing native schemas.
Keep the model, tokenizer, chat template and clean pinned trainer checkout on
shared storage visible at the same paths inside the container. The bindings'
top-level paths may be relative to the binding file; paths inside the site file
are absolute. Create `output_root` before running.

The site's `env_file` is the team's trusted shell environment file, sourced by
the native launcher and preparation worker. Put writable caches in the owned
project directory and provide the short `/hub-tmp` bind shown in the example.
Set the container's actual interpreter search path, and prefer an explicit
in-container interpreter path (such as `/usr/bin/python3`) over bare `python3`
so host-managed interpreters cannot be selected in place of the image's
Python. Keep credentials out of
tracked profiles. [Native integration](NATIVE_INTEGRATION.md) has the detailed
input and runtime requirements.

For each session, obtain an owned Slurm allocation that provides the site's
requested resources. The hub runs steps inside it; the caller releases it.
Then select the experiment and reviewed conversational JSONL data:

```bash
./hub sft run models/prelude/next/sft/baseline \
  --bindings /path/to/private/sft-bindings.json \
  --data /path/to/reviewed-subset.jsonl --allocation "$SLURM_JOB_ID"
```

The profile can omit `train_data` when `--data` supplies it. The command prints
the chosen model, data and site, then the generated attempt and log paths.
Use `sft status ATTEMPT`, `sft resume ATTEMPT --allocation JOB_ID`, or
`sft finish ATTEMPT --allocation JOB_ID` as directed by its output. Resume retains
the original scientific inputs; finish only retries accounting and collection.
Changing the science starts a new run. Different users receive separate attempt
directories and share immutable input assets.

The site wall time supplies each preparation, training and collection step's
budget. Multi-day values use `D-HH:MM:SS`; the cluster enforces allocation limits.
Plan CPU preparation/cache work before a long GPU allocation; the [real-scale
runbook](MORNING_LUMI.md) records current preparation-reuse and runtime gaps.

For RL, qualify the trainer and inference environment together. The reusable
[RL environment smoke check](../qualification/prime_rl/parity/README.md) compares
fixed scores, a checkpoint publish/reload, and tiny rollouts for the identified
site, containers, hardware and distributed layout. Rerun it after changing those
settings, then use the broader verification probes before promoting the profile.
The local checker and CPU fixtures are available now; native GPU capture still
requires producer instrumentation and does not follow from passing fixture tests.

When changing a training config or runtime profile, CI checks the
[qualification registry](../qualification/environment/REGISTRY.md) and warns
about missing, changed or failed coverage. It matches explicit model architecture,
framework, site, runtime and workload scope. These are advisory checks of declared
inputs; checking the actual installed runtime remains a separate step.
