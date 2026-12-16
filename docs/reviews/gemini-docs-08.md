# Documentation Refresh & Live Walkthrough Review (Gemini 4 Neon — 08)

This review records the follow-up editorial refresh across the seven owned human guides (`README.md`, `docs/WORKFLOWS.md`, `docs/DATASET_REVIEW.md`, `docs/COLLABORATION.md`, `docs/REPORTS.md`, `docs/ADAPTERS.md`, `docs/REFERENCE.md`), live CPU CLI walkthroughs of late changes in fresh temporary workspaces (`/tmp/opencode/docs-wt-08-*`), disposition of prior `gemini-docs-07.md` findings, and one newly observed code bug plus small ergonomic friction points.

**Project status:** Acceptance is **in progress** (the full 44-cell Luna/Terra matrix has not yet been run). A replacement branch in `OpenEuroLLM/post-training-hub` is authorized only after full acceptance; no completion claim is made.

---

## 1. Environment & mid-walkthrough code identity diagnostic

- **Git HEAD:** `31262ab49b138dc0035a6be04c6ee5eb9cc73df7` (dirty working tree with concurrent focused tests/edits).
- **Mid-walkthrough code identity transition captured:**
  - Start of walkthroughs (A, B, C): `code_digest = sha256:ea9afea99b0f480b29440404e8fd8d313109515e42fd75843f4f360aa8b57482`
  - During Walkthrough D: `code_digest = sha256:fc9fd820bde181b685e8c7e38d75ba8791234e3e1f7eefffeee5dbc84fc4dafb` (concurrent update added human `Population control:` / `Added sources:` / `Removed sources:` / `Reweighted sources:` lines in `cli.py:605-610`).
  - `dependency_digest` unchanged throughout: `sha256:1d830dcfb4bcdf11e14269aa102cf39fa7f5c2bd973e701834b270e4443e2ba8`.
- **Clean restart:** Walkthrough D was restarted cleanly in a fresh workspace (`/tmp/opencode/docs-wt-08-d2`) under `sha256:fc9fd820...` so no stale code-drift output was misreported as a product failure.

---

## 2. Disposition of `gemini-docs-07.md` findings

All five items reported in `docs/reviews/gemini-docs-07.md` were verified fixed in the live CLI:

1. `hub recommendation <scope>` now labels `lock:` targets correctly (`cli.py:543`).
2. `hub decision export --expected` now accepts typed `decision:<6..64-hex>` prefixes (`decisions.py:130-132`).
3. `hub inspect ckpt:<prefix>` now surfaces `planned_steps`, `complete`, `subject_complete`, `operation`, `lock`, `committed_steps`, and `coefficients` (`discovery.py:51-57`).
4. `hub register --help` now includes `framework` (`cli.py:44`).
5. Carried-over items verified fixed: `hub init` writes a directly registrable `model.yaml`; `hub build` and `hub select` human summaries print rejected counts and admission status; `hub diff LEFT RIGHT` compares two canonical populations or builds; and exported report `README.md` groups `availability.csv` gaps by measure and affected subject count.

---

## 3. Editorial updates across the seven owned guides

Kept onboarding concise and pushed optional producer/capture details to reference docs:

- **`README.md`** (~74 lines): Updated acceptance status note (full 44-cell Luna/Terra matrix not yet run), `hub doctor` subprocess probe note, native JSON write + independent read-back wording, integer replication factors for `hub mix`, and Git-first `hub recommendation` summary.
- **`docs/WORKFLOWS.md`**: Clarified mix weights as interleaved positive integer replication factors (no hidden fractions), `hub diff LEFT RIGHT`, nested-mix traversal and derived source deltas under `same_source` / `declared_sources`, leaf decontamination suite enforcement, metadata-only recipe rule, `hub merge --allow-partial`, observational `subject_complete` & `hub replay` repair, dual `--expected` IDs (`recommend` local vs. `decision export` Git) + `--reconcile`, registrable `init` `model.yaml`, `--scaffold` pointer, and updated error-recovery / command index.
- **`docs/DATASET_REVIEW.md`**: Featured `hub register dataset-review --scaffold canonical:<prefix> --output review-draft.yaml` as the primary drafting entry point, noting prefilled observed component/group accounting with licenses, Llama lineage, quality findings, and signoff explicitly unresolved.
- **`docs/COLLABORATION.md`**: Clarified Git-first `hub recommendation` (including Git-only third checkouts), `local_proposal` / `local_proposal_differs`, typed `decision:<short>` in `decision export --expected`, distinct `--expected` IDs for `recommend` vs. `decision export`, explicit `--reconcile` after importing/reviewing both packets (preserving both histories), and no automatic publication or merge.
- **`docs/REPORTS.md`**: Added `hub report --snapshot PRIOR_EXPORT --output NEW_DIR` (exact immutable roots, `evaluation_snapshot`, `scope_snapshot`, and required repeated `--packet` reverification) contrasted with default scope exports discovering newer evaluations; noted reconciled decision histories, grouped `README.md` availability summary, `subject_complete`, and the expanded 38-table v2 layout (deferring optional capture details to `docs/EVIDENCE_CONTRACTS.md` and `docs/REFERENCE.md`).
- **`docs/ADAPTERS.md`**: Added `hub doctor --adapters` subprocess probing, `NO_FRAMEWORK_TREATMENT` same-descriptor rejection, native JSON write + independent read-back (`native_bytes`, `native_digest`, `bindings` supporting third frameworks beyond `flat`/`nested`), `--native-fault clamp` -> `CONFIG_EFFECTIVE_MISMATCH` with retained attempt, and CPU translation vs. real optimizer boundary.
- **`docs/REFERENCE.md`**: Updated status note (44-cell matrix not yet run), linked `docs/EVIDENCE_CONTRACTS.md`, and documented optional `hub capture generation FILE --shim`, `hub capture replacement FILE`, and `hub inspect --schema generation|replacement`.

---

## 4. Live CPU walkthrough outcomes

Executed in fresh temporary workspaces under `/tmp/opencode/docs-wt-08-*`:

- **Walkthrough A (`docs-wt-08-a` & `docs-wt-08-doc`):**
  - `hub doctor` passed with live subprocess probe (`Probe evidence: .../.hub/probes/<uuid>`). With a clamping `--adapters` file, `hub doctor` failed with `CONFIG_EFFECTIVE_MISMATCH` and retained the failed probe workspace.
  - `hub init` wrote a `models/prelude/reference/model.yaml` that registered cleanly via `hub register model`.
  - `hub build` and `hub select` human summaries printed rejected row counts and admission status.
  - `hub register dataset-review --scaffold` wrote a clean YAML draft with observed groups prefilled and licenses/quality/signoff unresolved.
  - `hub capture generation FILE --shim` and `hub capture replacement FILE` succeeded and exported through `hub report` (38 CSV tables verified).
- **Walkthrough B (`docs-wt-08-b`):**
  - Two independent runtime stores (`state1`, `state2`) against one workspace checkout + a third Git-only empty store (`state3-gitonly`).
  - `state3-gitonly` read the exported Git decision via `hub recommendation` and `hub recommendation <scope>`.
  - `state2` displayed `Current decision (git_record)` first and separately flagged `Local proposal differs`.
  - `hub decision export --expected decision:<12-hex>` accepted the typed short ref and rejected independent history with `DECISION_RECONCILIATION`.
  - After `hub review import` of `pkt1`, `--reconcile` succeeded with both histories preserved (`History: 2 decisions`) and immediately visible to `state3-gitonly`.
  - Scope report (`rep1`) captured both reconciled histories and `scope_snapshot`; adding an observational evaluation caused default `rep2` to discover 5 evaluations while `hub report --snapshot rep1 --output rep1-snap` with repeated `--packet` paths reproduced `rep1/report.json` identically (`rep1 == rep1-snap`) and omitting `--packet` failed `REPORT_SNAPSHOT_PACKETS`.
- **Walkthrough C (`docs-wt-08-c`):**
  - Clamping adapter (`--native-fault clamp`) failed `CONFIG_EFFECTIVE_MISMATCH` and retained the failed attempt (`hub status --outcome failed`).
  - `hub merge` with one partial parent (`--fault uncommitted`) failed `MERGE_PARTIAL`; re-running with `--allow-partial` succeeded with `subject_complete: false`.
  - `hub evaluate` on the partial merge recorded `subject_complete: false`; `hub replay` repaired it with `numeric`, `extraction`, and `judge` without rerunning the producer, preserving `inputs` and `parent_bundle_id` ancestry, and `hub report` + `--verify` succeeded.
- **Walkthrough D (`docs-wt-08-d` & clean restart `docs-wt-08-d2`):**
  - `same_source` cleaner change passed; `declared_sources` reweight/add passed and printed `Population control: declared_sources`, `Added sources:`, and `Reweighted sources:`.
  - Selection-stage metadata-only recipe spelling difference (omitted vs. explicit default `preparation`) failed `NO_DATA_TREATMENT`.
  - Missing `suite` on one leaf of a mix failed `DECONTAMINATION_SCOPE` (`nested mixes do not expand scan coverage`).
  - **One code bug uncovered** on source-stage metadata-only recipe spelling (below).

---

## 5. Observed code bug and concise ergonomic friction

1. **Bug — Source-stage metadata-only recipe spelling bypasses `NO_DATA_TREATMENT` under `same_source` (`src/prelude_hub/populations.py:69`).**
   - *Repro:* Materialize two recipes against the same source file where recipe A omits `cleaning:` and recipe B sets `cleaning: {}` (all default cleaning policies identical; identical cleaned records, rejected rows, judge, selection, preparation, and suite). Because `canonical` hashes `authored_recipe` and `recipe_digest`, the two builds get different `canonical` IDs. Running `hub plan` with `population_control: same_source` succeeds instead of raising `NO_DATA_TREATMENT`.
   - *Root cause:* `populations.py:69` computes `semantic = [{source: {k: v for k, v in leaf.items() if k not in {"selection", "review"}} ...}]`. Because `"canonical"` is kept inside `semantic` (even though `"canonicalizer"` and `"cleaning"` policies are already compared as separate keys), any source-stage authoring spelling difference (e.g., `cleaning: {}` vs. omitted `cleaning`, or `./path` vs. `path`) makes `semantic[0] != semantic[1]` and skips `NO_DATA_TREATMENT`.
   - *Fix:* Exclude `"canonical"` from `semantic` in `populations.py:69` (keeping `canonicalizer`, `cleaning`, `judge`, `selection_policy`, `preparation`, `scope`, `weight`) — and/or include a content digest of cleaned canonical rows/rejections — so metadata-only source-stage recipe spelling cannot serve as the sole scientific treatment.

2. **Ergonomic friction (small polish items):**
   - `hub inspect --schema generation` (`src/prelude_hub/data_capture.py:22-23`) shows empty `"candidates": []` and `"scans": []` with no example entry shape (unlike `replacement`, which shows an example `edges` item), forcing users to guess or read source code for candidate/scan keys.
   - `hub replay` on an **observational** evaluation prints `"Repair the other arm with the same protocol before comparing."` (`src/prelude_hub/cli.py:507`), which only applies to controlled comparison arms.
   - `hub doctor` retains failed subprocess probe workspaces under `.hub/probes/<uuid>/`, but when the probe raises an error (e.g. `CONFIG_EFFECTIVE_MISMATCH`), the printed error does not mention the `.hub/probes/<uuid>` path where `failure.json` / `native-training.json` can be inspected.
   - `hub recommendation` (list view without `<scope>`, `src/prelude_hub/cli.py:538`) omits `source` (`git_record` vs. `local_proposal`) and `local_proposal_differs` in human output even though `--json` returns both.
   - `hub decision export` and `hub merge` have no dedicated `human_summary()` formatter in `src/prelude_hub/cli.py` and fall through to raw JSON (clear enough, minor polish).

---

## 6. Pre-freeze editorial addendum (08b)

Applied one final documentation-only polish before freezing the live-matrix candidate (no code changes, no commits, and no full matrix has run):

- **`README.md` & `docs/REFERENCE.md`:** Removed temporal acceptance status phrasing ("in progress" / "has not yet been run") and the mutable/baseline test count from player-facing guides, replacing them with stable navigation to the authoritative version-pinned ledgers (`docs/PROGRESS.md`, `docs/ACCEPTANCE_PLAN.md`, `docs/QUALIFICATION.json`, `docs/AGENT_RESULTS.md`). No claim of acceptance completion is made.
- **`docs/WORKFLOWS.md`:** Clarified `same_canonical` (selection-recipe/judge+threshold studies holding source population, preparation, scan scope, and weights fixed; judge comparisons across already-selected mixes unsupported—compare source selections first then mix), `same_source` (pre-judge cleaner, adapter, or mapping ablations holding downstream judge/selection/preparation/scope/weights fixed), and explicit changed-controls display in `hub plan`.
- **`docs/ADAPTERS.md`:** Noted as an ordinary CPU adapter boundary that core native-file read-back verifies only adapter-declared field mappings (`bindings`) and receipt consistency, not external engine interpretation.
- **`docs/REPORTS.md`:** Noted that paired delta direction in `metric_differences.csv` follows actual arm binding regardless of `hub compare` argument order.
