# Prepare a combined Prime-RL run

Combine a native RL recipe, a site preset, and local path bindings into a
validated run bundle without starting GPUs:

```bash
uv run python -m prime_rl.utils.prepare_rl \
  --config rl.template.toml \
  --site site.toml \
  --bindings /private/paths.json \
  --output /private/new-preparation
```

## Separate inputs and boundaries

Keep three concerns clear while using the existing native files:

| Concern | Owns |
| --- | --- |
| Native recipe | Exact model/data ancestry, objective and judge policy, batch, context, precision, sampling and schedule. |
| Deployment profile | One trainer job, policy/judge serving instances and their ownership; an explicitly selected native parallel layout and consistency contract. |
| Site binding | Hosts and GPU placement, CPU/host-RAM reservations, runtime images/overlays, paths, endpoints and execution budgets. |

These are ownership boundaries, not three new schemas. Native Prime-RL remains
independently usable; Hub consumes its preparation and completion contracts.
Today the inputs map to these concerns as follows:

- **Recipe (`--config`)**: Native Prime-RL `RLConfig`.
- **Site preset (`--site`)**: Allowed native deployment, server/parallelism,
  endpoint and environment fields. It currently combines logical layout and
  site details; values cannot overwrite authored recipe fields.
- **Bindings (`--bindings`)**: JSON map replacing complete `${NAME}` string/path
  values only. Keep numbers and booleans in TOML. The Hub operator runtime profile
  is a separate execution input; see [running native Prime-RL](../../docs/PRIME_RL_POSTRUN.md).
- **No silent overrides**: Native auto-setup that would change an explicit field
  (such as transport or inference DP choices) raises an error.

Select numerical layouts explicitly in native fields and inspect
`rl.effective.toml`: TP/DP/CP, FSDP sharding, offload and runtime changes can affect
numerics even when a preset contains them. Show and qualify changed effective
settings; available GPUs must not silently choose a different layout.

## Choosing a deployment

One **trainer job** may contain many ranks updating one policy. One **serving
instance** may use several TP-sharded GPUs; service replicas, native DP, API
frontends and GPU counts are distinct. Native validators own their relationships.

- **Single-node validation:** choose an explicit bounded validation recipe and
  colocate its roles when supported and measured to fit.
- **Minimal deployment:** one trainer job, one policy service and a judge service
  when the objective requires it. Their GPU and host-memory needs determine
  whether they share a node or need separate hosts.
- **Larger deployment:** select a supported native layout with more trainer ranks
  or serving instances, then bind it to available hardware. Preserve and review
  the numerical, routing and policy-version changes.

Memory estimates guide placement; configuration validation does not prove fit.
Less accelerator memory or host RAM never silently reduces context/batch, changes
dtype, adds offload or removes a required judge. Such changes need an explicit
native experiment and appropriate qualification. Judge identity, rubric and
failure behavior belong to the recipe; placement cannot replace them.

**Current combined/schema-1 managed support:** this route is single-node with one
policy service, DP1/one API and filesystem `request_drain`. It rejects managed
`rm_inference`; separate-host roles, multi-node completion and replicated policy
serving remain unsupported here. These restrictions apply to combined preparation.
The separate schema-2 component route is described in [SPEC P06](../../docs/SPEC.md).
Its execution contract does not establish runtime or numerical qualification.
See [RL-17](../../docs/UPSTREAM_GAPS.md).

## Outputs and handoff

`--output` must be a new, non-existent directory. The preparer rejects
cleanup/resume settings and never submits a job. On success it writes the
prepared bundle and `handoff.json` (the completion marker, identical to the JSON
printed to stdout). Treat the prepared config files and `handoff.json` as
immutable—do not edit them or add extra files (keep notes outside the bundle).
Native launch intentionally writes runtime outputs under `run/` inside the
bundle; during preparation-only exercises, leave the directory untouched.

If preparation fails or a write is interrupted, **leave the failed/incomplete
output directory untouched** and retry with a new `--output` directory (for
example, `attempt2`).

Inspect `rl.effective.toml` and `handoff.json` before launch. Absolute paths
make the bundle non-relocatable. Never launch a bundle prepared with
synthetic/fixture bindings—create a fresh preparation with actual bindings
rather than editing generated files. After assets, runtime, and site environment
variables (which can affect numerics) are verified, launch inside the target
allocation with:

```bash
uv run rl @ /private/new-preparation/rl.toml
```

## Scope and provenance

This step provides **CPU-only configuration validation**, not runtime, GPU,
numerics, or asset qualification.

The original component is [combined-preparation.patch](combined-preparation.patch)
on top of the native parity runner at `0e97714`; see
[COMBINED_PREPARATION_PIN.json](COMBINED_PREPARATION_PIN.json) for exact pins.
For the newer runtime lineage, use the single
[prepared-runtime candidate](PREPARED_RUNTIME.md) patch against its upstream
base instead; do not stack the historical component patches on top.
The original trainer/orchestrator component preparer remains independently
usable for component recipes.
