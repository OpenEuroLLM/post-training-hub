# Choosing a native training strategy on LUMI

Use `post-training`'s own configuration and launcher for each strategy. The hub
binds the campaign to a site and retains the results; it does not implement
distributed training. The [native site example](../../clusters/lumi-native.yaml.example)
and [environment example](../../clusters/lumi-native.env.example) keep LUMI paths,
ROCm/container choices and Slurm placement outside the scientific configuration.
The outer Slurm adapter starts one task per node; native `launch.sh` starts the
container and training ranks. Do not configure a second outer container.

A LUMI-G node exposes eight independently allocated MI250 GPU compute dies
(GCDs). A Slurm GPU is one GCD with its own memory, not an entire four-card node.
Check actual allocation/device observations before interpreting memory or speed.

| Strategy | Useful when | Tradeoff to measure |
|---|---|---|
| DDP | Model, gradients, optimizer and activations fit on each GCD | Simple replicated baseline; often too much memory for full 9B training |
| DeepSpeed ZeRO-2 | Replicated weights fit; optimizer/gradient sharding provides enough headroom | Strong first candidate without parameter all-gathers every layer |
| DeepSpeed ZeRO-3 | Parameters also need sharding | Lower memory, with additional communication and checkpoint complexity |
| FSDP2 | The qualified PyTorch/Accelerate stack supports the model and resume format | Compare full sharding and reshard behavior; performance depends on workload and topology |

These are candidates, not a measured ranking. Start with ZeRO-2 for a model that
fits its memory envelope. Keep FSDP2 as a comparison rather than assuming all
FSDP configurations perform poorly. CPU offload is a separate experiment: it
changes memory pressure and host/device transfer costs substantially.

## Compare the same work

Retain the model, tokenizer/template, selected conversations, prepared targets,
sequence length, packing, effective batch, optimizer budget, precision, seed and
attention implementation for every strategy. Explicitly record required changes
to activation checkpointing or optimizer implementation. A run with different
effective work cannot establish a strategy-only speed comparison.

Measure startup/preparation, the training loop and checkpoint save separately.
Retain completed optimizer steps, input/supervised token counts when observed,
native timing metrics, failures and GPU-hours. Repeat a short measured interval
after warmup before choosing a default. Native rank-zero peak-memory metrics are
a sample of one rank; they are not the maximum memory of the whole job.

A tiny random model is useful for checking launch, collect and recovery paths.
Its timings cannot predict Prelude-scale throughput or memory needs. A strategy
must also pass an interrupted-run recovery check through the native engine,
including its optimizer-state probe; increasing `global_step` alone is not proof
that full state was restored.

## Qualification boundaries

Keep the exact image digest and installed package/source identities with every
result. Missing DeepSpeed kernels, incompatible Accelerate/FSDP checkpoint
loading, an unsupported attention head size or failed native tool imports are
runtime failures to retain. A filename advertising a library version does not
qualify that library. GPU visibility, dtype, masks and actual checkpoint loading
need observed checks inside the selected image.

The [earlier LUMI qualification](README.md) covers a bounded single-device native
run and same-environment repeatability. It does not establish a distributed
strategy ranking. New distributed and evaluation results must retain their own
source, site and attempt identities.
