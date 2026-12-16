# Documentation Refresh & Live Walkthrough Review (Gemini 4 Neon — 07)

This review records the six-guide documentation refresh, live CPU CLI walkthrough outcomes in `/tmp/opencode/docs-walkthrough-final`, and concrete CLI/UX bugs and ergonomic friction observed firsthand that need small code fixes (rather than quietly documenting them as permanent limitations).

---

## 1. Documentation structure & editorial changes

Implemented the six-guide structure recommended in `docs/reviews/gemini-readiness-06.md`, plus one concise reference index:

- **`README.md`** (~82 lines): Short entry point with 2-minute CPU quick start, explicit "acceptance in progress" status note, updated Real vs. Simulated table, the 5 core concepts stated once, and a 6-row guide table replacing the prior 12-link sprawl.
- **`docs/WORKFLOWS.md`** (~198 lines, down from 421): Daily researcher/agent guide covering `hub materialize` / `hub mix`, authored judge caching & parser repair, `population_control` (`same_canonical` / `same_source` / `declared_sources`), scoped chronological `hub status`, `hub recommendation` scope listing, `hub evaluate`, weighted `hub merge`, `hub recommend` (`build:`/`lock:`/`ckpt:`) + `hub decision export`, backtracking decision table, registering new generations/recipes/frameworks, recovery recipes, and a compact command index deferring flag lists to `hub <cmd> --help`.
- **`docs/DATASET_REVIEW.md`** (~98 lines): Refreshed for short-prefix resolution in `hub register dataset-review`, `review:` binding inside `hub materialize` recipes, restrictive propagation through `hub mix`, and explicit real-sample parsing vs. quality-review boundary (34/48 + 48/48).
- **`docs/COLLABORATION.md`** (~160 lines): Full Git/PR loop across laptop, CPU dev node, and HPC login/compute bindings; what must be committed **before** freezing vs. shared afterward; v2 pretty `review.json` (`tool_checkout`/`workspace_checkout`, `rerun.starts`/`rerun.repairs`, `producer_authenticated: false`, `verification_scope`); concrete `locations` example; `hub decision export` shared-checkout CAS vs. multi-clone Git reconciliation; reviewer `verify` / `import` / `materialize --reproduce` / `run` loop; and durable retention rules.
- **`docs/REPORTS.md`** (~76 lines): Report v2 roots (`compare:`, `eval:`, `ckpt:`, `model:`, `lock:`, `decision:`, `simulation/<line>/<release>/<stage>`), repeated `--packet` bindings, preserved v1 compatibility, grouped 31-table directory guide, and 6 safe-reading rules (observational vs. controlled deltas, non-overlapping language aggregations, item-cluster intervals & Bradley–Terry ratings, capacity vs. exposure, synthetic labels, unavailable vs. zero).
- **`docs/ADAPTERS.md`** (~130 lines): CLI `adapters.yaml`, `hub register framework`, `allowed_diffs: [framework]` ablations with per-arm `--adapters`, `worker train --native-style flat|nested`, explicit recipe `parameters` (`learning_rate`, `micro_batch_size`, `gradient_accumulation`, `sequence_length`, `packing`) with CPU translation-only boundary, minimal `--request`/`--output` bridge contract summary, wrapper pinning rules, and `simulation: true` qualification gate.
- **`docs/REFERENCE.md`** (~40 lines): Concise index keeping executable contracts, maintainer operations (`OPERATIONS.md`), sample/consumer ledgers, historical baseline (`7fc6822`), and in-progress acceptance docs out of human onboarding.

---

## 2. Live CPU CLI walkthrough outcomes

Executed end-to-end in fresh temporary workspaces (`/tmp/opencode/docs-walkthrough` and `/tmp/opencode/docs-walkthrough-final`) against the live checkout:

- **Passed:** `hub init`, `hub inspect --schema` (`data`, `adapters`, `recipe`, etc.), `hub plan`, `hub freeze`, `hub run` (`local` + `slurm-shim`), chronological filtered `hub status --release`, `hub compare`, `hub review prepare`, `hub review verify --report`, `hub review import` into a clean reviewer workspace.
- **Passed:** `hub materialize` (two authored data recipes), `hub mix` (weights 2:1), and `hub materialize --reproduce` (rebuilt exact selection and mix IDs with 16 judge observations reused, 0 new judge calls).
- **Passed:** `hub register framework` (`flat` and `nested` bridges), `allowed_diffs: [framework]` experiment `plan`/`freeze`, per-arm `hub run --adapters`, `hub compare`, and `hub review prepare`.
- **Passed:** `hub merge --weights 1 3`, `hub evaluate` on the merged checkpoint, `hub recommend` targeting `ckpt:` and `lock:`, `hub recommendation` scope listing, `hub decision export` to `models/prelude/reference/release/decisions/sft.json`.
- **Passed:** Report v2 combining a simulation release scope, a second comparison, and an observational evaluation with **two repeated `--packet` flags**, followed by `hub report --verify` (`verified: true`, human-labeled `metrics.tex` with `all languages` and `training.tex`).

---

## 3. Observed bugs and ergonomic friction needing small code fixes

1. **Bug — `hub recommendation <scope>` mislabels `lock:` targets as `ckpt:` (`src/prelude_hub/cli.py:490`).**
   When a decision targets a `lock:` artifact (the documented pattern when recipe or framework arms share one `data_build`), `current.get("selected_arm")` is truthy, so `cli.py:490` hardcodes `"ckpt" if current.get("selected_arm") else "build"` and prints `simulation/...: ckpt:<lock-hash>`. Passing that printed prefix to `hub inspect` fails immediately because the artifact is a `lock`, not a `checkpoint`.
   - *Fix:* Resolve the actual artifact kind from `hub.store.get(current["target"])["kind"]` (mapping `selection -> build`, `checkpoint -> ckpt`, `lock -> lock`) rather than guessing from `selected_arm`.

2. **Ergonomic friction — `hub decision export --expected` rejects typed `decision:<prefix>` short refs (`src/prelude_hub/decisions.py:54`).**
   `hub recommend --expected` calls `hub.resolve(expected, "decision")`, accepting both `decision:<prefix>` and full `sha256:...`. By contrast, `export_decision()` compares `prior.get("decision_id") != expected` directly, rejecting typed short prefixes printed by `hub recommendation <scope>`.
   - *Fix:* Resolve `--expected` through `hub.resolve(expected, "decision")` (or accept full `sha256:` when updating from a Git decision not yet present in the local store, and resolve `decision:` prefixes when present).

3. **Ergonomic friction — `hub inspect ckpt:<prefix>` default summary omits useful checkpoint fields (`src/prelude_hub/discovery.py:48`).**
   `inspect_summary()` looks for top-level `("lock", "parent", "parents", "committed_steps")` on `checkpoint` artifacts, so `hub inspect ckpt:<prefix>` prints only `"labels": {"parents": []}` on trained checkpoints (which store `planned_steps`, `complete`, `total_consumption.committed_steps`, and `checkpoint.lock_id`) and omits `operation`/`model_state` on merged checkpoints.
   - *Fix:* Surface `planned_steps`, `complete`, `total_consumption.committed_steps`, `checkpoint.lock_id` (for trained checkpoints), and `operation` + `merge_receipt.coefficients` (for merged checkpoints) in `inspect_summary()`.

4. **Ergonomic friction — `hub register --help` omits `framework` from its help text (`src/prelude_hub/cli.py:43`).**
   `cli.py:44` accepts `framework` as a choice, but the help summary still reads `"Register a model, recipe, evaluation suite or dataset review"`.
   - *Fix:* Update help text to include `framework`.

5. **Carried-over friction from `gemini-readiness-06.md` (still present in live CLI):**
   - `hub init` still writes an unused `models/prelude/reference/model.yaml` (`{"schema_version": 1, "model": "sha256:..."}`, `service.py:1323`) whose schema conflicts with `hub register model`.
   - `hub build` and `hub select` human output still omit rejected row counts / admission status (`cli.py:470-479`).
   - `hub plan`, `hub diff`, and `hub validate` still execute identical `hub.plan()` output (`cli.py:374`).
   - `hub report` `availability.csv` emits 50–72+ rows even on a 1–2 experiment export without a grouped per-measure summary in the exported `README.md`.
