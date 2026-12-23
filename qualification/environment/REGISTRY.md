# Runtime qualification warnings

Check whether your training runs have reviewed runtime evidence on a target site. The checker is read-only and non-blocking: it never allocates GPUs, runs training, downloads files, or blocks exploratory work.

## Run the check

From the hub root:

```bash
./hub qualification check --targets qualification/environment/targets.yaml

# The same matcher with CI annotations and a job-summary table:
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

Matched and nearby results show measured scope, limits, and checkpoint IDs. Checked-in Prelude LUMI/TensorWave targets still produce 27 `unknown` results. Three historical LUMI observations are visible alongside them: startup, sparse 64K training, and dense two-node 64K training/continuation. Their missing host/runtime facts prevent them from satisfying coverage. They do not qualify the current FSDP2 recipes, another fork, a new host, RL, or a larger/differently supervised workload.

## How matching works

The checker loads your `run.yaml`, model/train/site configs, runtime declaration, framework revision, and patches, warning on unpaired SFT runs and unused profiles under the configured discovery roots. Only listed run+site targets are checked, using your explicit architecture ID (never inferred from checkpoint names).

- **Scientific settings:** Only known scalar LR/seed (and run budgets for implementation/capacity reuse) are excluded. Runtime, kernel, precision, packing, topology, env/image paths, and unknown keys all matter.
- **Exact workloads:** Observed workload and context must match—long-prompt, short-answer evidence cannot qualify dense long-answer capacity.
- **Bounded scope:** Synthetic GPU runs qualify bounded runtime behavior, not model quality or cross-site equivalence. Checkpoint restoration is never inherited across checkpoints.

## Updating evidence

Evidence records are reviewed assertions, not live CI checks. Keep strict reviewed records in `evidence`; keep imported partial observations in the separate `observations` list. Neither a content hash nor successful import authenticates a GPU claim or supplies missing runtime facts. Keep failed records; clear a failure only with an explicit `resolves` reference on a passing rerun.

```bash
./hub qualification import /path/to/stopped-native-collection --output /path/to/new-observations.json
./hub qualification import docs/qualifications/lumi-prelude9b-20261218.json --output /path/to/new-ledger-observations.json
```

Imports are atomic, refuse overwrite, and never modify a collection. The collection adapter reuses the existing native observation review and exports sanitized scope/gaps; complete attachment/microstep observations still do not prove GPU execution or an optimizer update. The public ledger adapter preserves its three distinct scopes, exact source/patch identities, synthetic lineage, retained failures and limits. It indexes the public assertions without replaying their private artifacts. Other receipt formats, including RL, remain unsupported. Review output before adding its path to the catalog's `observations` list. `--json` shows full limits and pins. There is no automatic promotion into `evidence`.

## Ordinary SFT advice

`hub sft check RUN` reports declared coverage. Add `--bindings FILE` to select the existing site binding. `hub sft run RUN --bindings FILE --allocation JOB` shows the same advice before preparation and retains it in the attempt. Both commands accept `--qualification-targets FILE` for an explicit catalog; the default is this checkout's registry. Missing catalogs/pairings produce an unknown advisory; an explicitly supplied invalid catalog is an input error.

Advice always leaves the current host, worker runtime and workload unverified. It describes declarations before native preparation, not resolved effective configuration or a live-site check. New host/container/source/workload identities require separate evidence; current runtime coverage cannot be inherited from a declaration match. Existing native preparation and source/site pin refusals continue independently. Full observed-runtime capture, automatic production of eligible reviewed assertions, and live runtime comparison remain future native/Hub integration work.

Selected-site advice uses only a catalog pairing whose run and site references resolve to the selected files. An unpaired site remains unknown even if its file contents match another site's. Without bindings, each intended pairing stays unknown; shared observation scopes are counted once while per-target differences remain in JSON/CI output. Native collection imports with no explicit architecture identity appear in the catalog inspection, but remain unbound and do not enter model-specific advice.

To inspect retained native SFT runtime observations locally without changing qualification status, see [OBSERVATIONS.md](OBSERVATIONS.md).

See the [projection and matcher](../../src/prelude_hub/qualification_registry.py) and [contract tests](../../tests/test_qualification_registry.py) for the exact rules and evidence schema.
