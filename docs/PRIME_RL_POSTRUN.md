# Running Native Prime-RL

Prepare a native Prime-RL recipe against a chosen local parent model, run training in an existing cluster allocation, and audit and evaluate the final export into a fresh evidence directory.

> **Status:** Bounded FP32 training (`run`) and `postrun` (audit, fresh sampler readback, and 64-item BF16 evaluation)—now including opt-in `hf-resident-v1` resident-weight verification—have completed on TensorWave for this prepared-bundle route on pinned GPU commits ([ledger](reviews/connected-sft-rl-resident-postrun-20261220.json)); newer Hub changes remain CPU-tested only. Scope is fresh single-node, full-model FP32 `request_drain` runs with a finite `max_steps`. Resident verification checks weights only; overall qualification remains unassessed (see [detailed status](PROGRESS.md)).

## What you need

- **Native recipe inputs (Prime-RL checkout):** `recipe.toml`, `site.toml`, and `paths.json` pointing to your chosen local parent directory.
- **Operator runtime profile (`runtime.json`):** supplied by your site operator for the Hub commands (distinct from `paths.json`).
- **Evaluation options (`retention.args.json`):** your JSON list selecting the evaluation cohort (see below).
- **Existing Slurm allocation (`JOB_ID`):** required on clusters for both Hub commands—neither allocates or releases nodes. Omit `--allocation` for local CPU fixtures.

## 1. Prepare the bundle (Prime-RL checkout)

Run inside your Prime-RL environment:

```bash
uv run python -m prime_rl.utils.prepare_rl \
  --config recipe.toml \
  --site site.toml \
  --bindings paths.json \
  --pin-parent \
  --output /abs/path/to/PREP
```

`--pin-parent` locks the recipe to one immutable local parent directory across trainer, inference, and orchestrator. Use a **brand-new absolute path** for `PREP` and do not move it; prepared bundles are non-relocatable.

## 2. Run training (Hub checkout)

```bash
./hub prime-rl run /abs/path/to/PREP \
  --bindings runtime.json \
  --allocation JOB_ID
```

For FP32 trainer configs, run preflight derives and validates `PREP/final-readback.toml` immediately before launching training, failing early if readback settings are unsupported.

`PREP/execution/result.json` is written only after all Hub checks pass; native training details live in `PREP/run-completion.json`. Passing `run` confirms training execution completed, not audited checkpoint tensors or model quality.

Wait for `run` to return successfully before starting `postrun`. A native
`status: incomplete` snapshot does not establish whether the run is still active.
Older producers write provisional `status: failed` with both `failure` and
`lifecycle` null; that snapshot does not establish a terminal failure either.
Inspect the owning process, native lifecycle and exact scheduler step before
deciding recovery. Keep confirmed failed attempts; confirm that the owning process
and scheduler step have stopped, then resolve the failure and prepare a fresh directory.

## 3. Audit and evaluate (Hub checkout)

```bash
./hub prime-rl postrun /abs/path/to/PREP \
  --bindings runtime.json \
  --evaluation-options retention.args.json \
  --allocation JOB_ID \
  --output NEW_DIRECTORY
```

`postrun` reads the final checkpoint, HF export, config, and step count directly from the completed `PREP` bundle, then runs checkpoint audit, FP32 sampler readback, and `oellm-eval`.

- **Readback:** FP32 runs use the readback config derived during run preflight. BF16 runs currently omit readback. (`--inference` is only for historical diagnostic attempts.)
- **Output:** pass a path beside `PREP` that does not exist yet (do not pre-create it), outside source, checkpoint, and export trees. It is created only after input checks pass; `NEW_DIRECTORY/result.json` is written only after every stage passes.
- **Progress:** both `run` and `postrun` stream stage progress to `stderr`, print a concise summary to `stdout`, and accept `--json`.

## Authoring `retention.args.json`

Write a flat JSON argv array containing `--source`, `--candidate`, `--round-id`, `--subset-items`, and `--seed` once each. Relative `--source` paths resolve from the directory containing `retention.args.json`; model, output, and timeout flags are added automatically.

```json
[
  "--source", "./retained-eval-sources",
  "--candidate", "prelude-fp32-2026-12-19-dev",
  "--round-id", "2026-12-19-dev-screen",
  "--subset-items", "16",
  "--seed", "464"
]
```

The evaluator runs in BF16/8192 and leaves `runtime_model_verified: false` by default. A passing postrun leaves qualification unassessed, with release and descendant reuse set to `false`.

To verify which checkpoint weights the evaluator actually loaded, add the optional pair `"--runtime-verification", "hf-resident-v1"` to `retention.args.json` (requires the operator `oellm-eval` update in [resident-weights setup](../integrations/oellm-eval/RESIDENT_WEIGHTS.md)). Hub forwards the option, records `runtime_evidence` and `evaluation_files` in `result.json`, and fails the postrun—preserving the output directory—if the native proof is missing, altered, or unsupported. Enabling this check adds I/O and metadata overhead and changes the evaluation protocol (disabling the logits cache), so compare candidates under the same protocol; see the resident-weights guide for protocol details. Synthetic runs remain `simulation: true` and `runtime_model_verified: false` even when weight checks pass, and verified real weights still do not establish numerical, tokenizer/config, or cluster qualification.

## Retrying after a failure

- **If training fails (`run`):** each `PREP` bundle is single-use. Keep the failed `PREP` intact for diagnosis, fix your inputs, prepare a **new `PREP`**, and run it.
- **If postrun fails (`postrun`):** keep `PREP` and any created output directory, fix the issue, pick a **new `--output`**, and rerun `postrun`. It never retrains and always reruns all postrun stages from scratch.

If a failed `postrun` already created its `--output` directory, inspect `failure.json` inside it for the recorded reason; if the prepared bundle or export itself is stale or invalid, preserve the failed directory and prepare a fresh `PREP` from your intended parent before running again.

For review, link your local parent directory, `PREP`, and `NEW_DIRECTORY/result.json`.

## Historical diagnostic attempts

`./hub prime-rl postrun` still supports the older reference diagnostic layout (`ROOT/attempts/NAME` with `ROOT/execution/NAME`), defaulting to retained `configs/final-readback.toml` (or an explicit `--inference PATH`).

## Further reading

- **Operator runtime profile, stage contracts, and native boundaries:** [Prime-RL integration reference](../integrations/prime-rl/POSTRUN.md)
- **PR summaries, durable storage, and review workflow:** [Collaboration guide](COLLABORATION.md)
