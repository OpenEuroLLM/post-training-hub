# Running Native Prime-RL Postrun

`./hub prime-rl postrun` audits, reloads (when applicable), and evaluates the final export from a completed native Prime-RL diagnostic attempt into a fresh evidence directory.

> **Current status:** `prime-rl postrun` has completed its bounded TensorWave FP32 diagnostic run—checkpoint audit, FP32 sampler readback, and 64-item BF16/8192 development evaluation on the existing seven-update checkpoint, with no new training—and passed independent retained-evidence audits. See the [TensorWave status](../qualification/prime_rl/tensorwave/README.md) and [completion ledger](../qualification/prime_rl/tensorwave/public-cli-completion-20261219.json) for exact commit pins, audit limits, and the two preserved earlier CLI failures. A passing postrun is bounded diagnostic evidence for that pinned commit only, not release qualification, descendant reuse, or GPU qualification of later CPU-only changes. LUMI remains paused.

## Before you run

This command only supports completed reference diagnostic attempts using the retained reference layout:

- `ROOT/attempts/NAME` — retained diagnostic controls and configs
- `ROOT/execution/NAME` — retained training `receipt.json` (and `terminal.json` on Slurm)

Arbitrary `prepare_rl` bundles are not supported.

You do not need to supply checkpoint hashes, export paths, step numbers, or `JobSpec` wiring. The command derives the final checkpoint, export, step, native science ownership, and simulation scope directly from the retained training attempt.

You will need three inputs:

1. **Completed attempt path (`ATTEMPT`)** — the explicit `ROOT/attempts/NAME` directory.
2. **Operator runtime profile (`--bindings runtime.json`)** — supplied by your site operator. It holds cluster resources, container images, interpreters, and operational timeouts, never evaluation cohort choices.
3. **Evaluation options (`--evaluation-options retention.args.json`)** — authored separately by you to choose the evaluation cohort (see below).

For cluster runs, also have an **existing owned Slurm allocation (`JOB_ID`)**. This command never requests or releases nodes. Local CPU fixtures omit `--allocation` and inherit simulation mode from the fixture attempt.

## Daily command

Run on a cluster inside an existing allocation:

```bash
./hub prime-rl postrun ATTEMPT \
  --bindings runtime.json \
  --evaluation-options retention.args.json \
  --allocation JOB_ID \
  --output NEW_DIRECTORY
```

- **Local CPU fixtures:** omit `--allocation JOB_ID`.
- **Sampler readback (`--inference`):** optional. Pass `--inference PATH` to select an explicit native inference TOML; otherwise, FP32 attempts automatically use the attempt's retained `configs/final-readback.toml`.
- **Output directory (`--output`):** must be a brand-new path outside the attempt, source, checkpoint, and export directories. Existing outputs are never overwritten.

## Authoring `retention.args.json`

Write your evaluation choices as a flat JSON argv array containing **exactly** these five flags, each once: `--source`, `--candidate`, `--round-id`, `--subset-items`, and `--seed`.

Relative `--source` paths are resolved from the directory containing `retention.args.json`. Do not add unknown flags or manual `--model`, `--output`, or timeout arguments—the CLI assembles those from the retained attempt and operator profile.

Example (**development screen** using a 16-item subset and UTC date/tag):

```json
[
  "--source", "./retained-eval-sources",
  "--candidate", "prelude-fp32-2026-12-19-dev",
  "--round-id", "2026-12-19-dev-screen",
  "--subset-items", "16",
  "--seed", "464"
]
```

## Reading progress, results, and retrying

- **Progress & summary:** stage progress streams to `stderr`. When everything succeeds, `stdout` prints the status, classification, simulation flag, and the single result path (`--json` emits the same summary as JSON).
- **One passing result file:** `NEW_DIRECTORY/result.json` is written **only after all stages pass**. If it is absent, the postrun did not complete.
- **On failure:** keep `NEW_DIRECTORY`—stage logs and receipts are preserved for diagnosis. Never edit old receipts or relax validation gates.
- **To retry:** fix the underlying issue, choose a **fresh `--output` directory**, and run the command again. Retrying reruns audit, readback, and evaluation from scratch; this command never retrains and cannot resume only evaluation.

## Further reading

- **Service internals, stage checks, and native command contracts:** [Prime-RL postrun integration](../integrations/prime-rl/POSTRUN.md)
- **PR summaries, durable storage, and team review workflow:** [Collaboration guide](COLLABORATION.md)
