# Optional SFT Communication Diagnosis

The everyday edit-run / `status` / `resume` loop remains simple and unchanged. To diagnose interconnect behavior before training, you can run an optional synthetic communication check using an existing prepared Megatron handoff created in the installed hub environment:

```bash
hub sft prepare RUN --bindings BINDINGS --output HANDOFF
```

The diagnostic commands are dependency-light and run on site with an existing owned Slurm allocation and the handoff's pinned runtime:

```bash
./hub sft communication run HANDOFF --output CHECK --allocation JOB_ID
./hub sft communication status CHECK
./hub sft communication finish CHECK --allocation JOB_ID
```

`CHECK` must be fresh, disjoint from all inputs, and retained in place. The parent handoff and its training slot remain unchanged.

## Supported Layouts and Options

This check runs synthetic BF16 payload exchanges without training a model. It supports single-node and multinode `PP >= 2` layouts with `TP = CP = 1` (excluding features such as overlap or virtual pipelining). Native `unsupported-layout` reasons are authoritative.

Optional flags for `run`:

- `--exchanges N`: number of synthetic exchanges (default `2`).
- `--observe-monitor`: request monitor observation.
- `--expect-monitor NAME`: explicit expectation (`memhooks`, `userfaultfd`, or `kdreg2`); the native check fails if it is not observed.

Setting `FI_MR_CACHE_MONITOR=userfaultfd` is not selected-monitor proof, and monitor observation makes no claim of activation.

## Reading Output and Raw Reports

`status` reads retained metadata offline (pass `--json` to any command for structured output) and reports the raw native report path under `Evidence`. A native collector exit code of `0` only confirms collection succeeded; the reported status may still be `failed` or `incomplete`. Unknown simulation lineage remains `null`. Library identity and monitor proof are reported separately.

A `passed` status covers synthetic communication only; it is not model, runtime, performance, or release qualification.

## Accounting and Collection Retries

`finish` only retries original Slurm accounting and native collection, optionally using a replacement owned `--allocation JOB_ID` for collection. It never reruns ranks; any new rank launch requires a fresh `CHECK` directory. If the retained process receipt is missing after a hard controller death, inspect the owned Slurm step manually.
