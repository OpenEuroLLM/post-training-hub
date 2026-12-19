# Runtime qualification warnings

Check whether your training runs have reviewed runtime evidence on a target site. The checker is read-only and non-blocking: it never allocates GPUs, runs training, downloads files, or blocks exploratory work.

## Run the check

From the hub root:

```bash
uv run python qualification/environment/check_registry.py \
  --targets qualification/environment/targets.yaml
```

Use `--json` for machine output or `--github` for GitHub warnings. Qualification issues warn and exit `0`; invalid inputs or an unwritable summary file exit `2`. Existing numerical smoke checks stay separate.

Human output and GitHub warnings group capabilities with identical claims, including evidence and limits. JSON keeps one result per capability. CI also shows a summary table; use `--summary FILE` to append the same table locally. Combining `--json --github` keeps stdout as JSON and sends warnings to stderr.

## Statuses

| Status | What it means |
| --- | --- |
| `matched` | Reviewed evidence covers these inputs and capabilities. |
| `failed` | Unresolved failure for this case or its reused source evidence. |
| `changed` | Nearby evidence exists, but inputs or projections differ. |
| `missing` | No relevant evidence record exists. |
| `unknown` | Required runtime, workload, or architecture details are unavailable (including unsupported frameworks). |

Matched and nearby results show measured scope, limits, and checkpoint IDs. Checked-in Prelude LUMI/TensorWave targets intentionally warn `unknown`—prior trials are not imported, and no GPU passes are fabricated.

## How matching works

The checker loads your `run.yaml`, model/train/site configs, runtime declaration, framework revision, and patches, warning on unpaired SFT runs and unused profiles under the configured discovery roots. Only listed run+site targets are checked, using your explicit architecture ID (never inferred from checkpoint names).

- **Scientific settings:** Only known scalar LR/seed (and run budgets for implementation/capacity reuse) are excluded. Runtime, kernel, precision, packing, topology, env/image paths, and unknown keys all matter.
- **Exact workloads:** Observed workload and context must match—long-prompt, short-answer evidence cannot qualify dense long-answer capacity.
- **Bounded scope:** Synthetic GPU runs qualify bounded runtime behavior, not model quality or cross-site equivalence. Checkpoint restoration is never inherited across checkpoints.

## Updating evidence

Evidence records are reviewed assertions, not live CI checks. Automatic receipt import and launch-time runtime verification remain pending. Inspect native receipts before recording them, keep private logs and secrets out of Git, and bundle target, config, and evidence changes in one PR. Keep failed records; clear a failure only with an explicit `resolves` reference on a passing rerun.

To inspect retained native SFT runtime observations locally without changing qualification status, see [OBSERVATIONS.md](OBSERVATIONS.md).

See the [projection and matcher](../../src/prelude_hub/qualification_registry.py) and [contract tests](../../tests/test_qualification_registry.py) for the exact rules and evidence schema.
