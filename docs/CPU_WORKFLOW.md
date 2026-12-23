# Offline CPU Development Workflow and CLI Reference

This guide covers the offline CPU reference workflow: local development, fixture-based demos (`hub demo`, `hub init`, `hub doctor`), daily CLI mechanics, release filtering, backtracking, CPU-only `hub merge` / `hub replay`, error recovery, and the full command index. It needs no GPUs, model weights, or remote credentials.

For the primary Prelude campaign path (`models/prelude/next/`, `hub campaign check` / `hub campaign prepare` handoff to `OpenEuroLLM/post-training`), start with [**docs/WORKFLOWS.md**](WORKFLOWS.md); for the bounded single-GPU Slurm evidence route, see [**docs/GPU_WORKFLOW.md**](GPU_WORKFLOW.md).

Related guides: [**docs/DATA_RECIPES.md**](DATA_RECIPES.md) (flat authored data/mix recipes & judge caching), [**docs/DATASET_REVIEW.md**](DATASET_REVIEW.md) (dataset quality & license admission), [**docs/COLLABORATION.md**](COLLABORATION.md) (Git/PR loop, `hub review`, and team decisions), [**docs/REPORTS.md**](REPORTS.md) (technical-report tables), [**docs/ADAPTERS.md**](ADAPTERS.md) (framework bridges), and [**docs/REFERENCE.md**](REFERENCE.md) (contracts & audits).

---

## Quick start (CPU only, ~2 minutes)

Requirements: Python 3.12+ and [`uv`](https://docs.astral.sh/uv/). Ordinary `hub doctor`, `hub init`, and `hub demo` are CPU development operations—they do not provision or qualify a GPU worker.

```bash
# 1. Install pinned dependencies
uv sync --locked

# 2. Verify local readiness (CPU tokenizer, loss masks, and configured adapter subprocesses)
uv run hub doctor

# 3. Run the end-to-end two-arm CPU demo in a fresh directory
uv run hub demo --workspace /tmp/prelude-demo
```

To run the offline test suite:

```bash
uv run --extra checkpoint-merge pytest
```

The separately pinned Prelude tokenizer and TRL collator check is documented in [**docs/PRELUDE_CONSUMER.md**](PRELUDE_CONSUMER.md).

### What the CPU workflow exercises

| Real work | Simulated work (`simulation: true`) |
|---|---|
| Bounded data parsing, cleaning, deduplication, admission checks, selection and mixing | LLM quality judgments and generated evaluation answers |
| Tokenization, chat templates and loss-mask validation | Training optimizer steps, checkpoint weights and model merges |
| Immutable storage, checkpoint lineage, evidence verification and technical reports | Scheduler submission and optional synthetic measurements |

Simulation stays visible in every descendant artifact. Passing this workflow verifies hub contracts and software behavior; scientific claims require real measurements and review.

### Five core concepts

1. **Authored files and runtime state.** Keep scientific YAML, code, reusable site templates, and team decisions in Git. Generated artifacts belong in the ignored `.hub/` store; filled private site bindings stay outside Git.
2. **Data recipes and mixes.** Recipes describe canonicalization, cleaning, judging, and selection; mixes combine their pinned results with explicit integer weights. Admission rules propagate from every source into its descendants.
3. **Experiments and locks.** An experiment states a hypothesis and the permitted difference (`allowed_diffs`) between two arms. Commit code and authored inputs before freezing; locks pin what runs and reject implementation drift.
4. **Science and execution.** Framework adapters define training and evaluation behavior, while site files bind scheduler, paths, and worker environment. Moving a lock to another site preserves scientific choices when pinned code and numerical runtime stay the same.
5. **Lineage and team decisions.** Remaining-data queries follow a checkpoint's ancestry, and review packets carry independently verifiable evidence. Reviewed Git decision files own the team's recommendation; local proposals remain distinct.

---

## CLI basics

- **Global flags work anywhere:** `--workspace DIR` (defaults to `.`), `--state DIR` (defaults to `<workspace>/.hub`), `--adapters FILE` (explicit training/evaluation bridges), `--allocation JOB_ID` (for real Slurm steps), and `--json` (full receipts and full `sha256:...` IDs).
- **Artifact IDs:** CLI commands, experiment YAML, and dataset-review YAML accept either a full `sha256:...` digest or a typed short prefix of at least 6 hex characters (`source:`, `canonical:`, `dataset-review:`, `build:`, `model:`, `recipe:`, `framework:`, `suite:`, `lock:`, `run:`, `ckpt:`, `eval:`, `compare:`, `decision:`, `note:`). Authored data recipes (`review:`, `suite:`) and mix recipes (`selection:`) require full 64-hex `sha256:` pins—get them from `--json`, `Full ID:`, or `hub inspect <ref>`.
- **Flat configs, no hidden defaults:** Unknown keys and YAML anchors/aliases are rejected. Discover exact shapes anytime without creating `.hub/`:

```bash
uv run hub inspect --schema data           # Also: mix, judge, cleaning, preparation
uv run hub inspect --schema experiment     # Also: model, recipe, suite, adapters, framework, site
uv run hub inspect --schema dataset-review # Also: mapping, replay-changes, review-location
```

---

## 1. Daily CPU loop: one controlled experiment end to end

### Step 1 — Create or join a workspace

```bash
uv run hub init /tmp/prelude-work          # Fresh empty directory
# or inside an existing Git checkout (never overwrites authored files):
uv run hub init . --in-place
```

Authored files live under `models/<line>/<release>/` (Git-tracked); generated runtime artifacts live in `.hub/` (Git-ignored).

### Step 2 — Materialize data, authored judges, or weighted mixes

For reproducible work, prefer a **flat authored data recipe** (`hub materialize`) over ad-hoc flags. Keep real bounded subsets in ignored storage (e.g. `samples/`, max 2 MB, default 100 rows); synthetic fixtures may be committed. Paths in a data recipe resolve relative to the recipe file:

```bash
# Build canonical population + judge selection + explicit preparation in one step
uv run hub --workspace "$WS" materialize models/prelude/reference/data/source-a.yaml

# Compose two or more pinned selections with positive integer weights (1..100)
uv run hub --workspace "$WS" mix models/prelude/reference/data/mix-v1.yaml
```

Key data rules (see [**docs/DATA_RECIPES.md**](DATA_RECIPES.md) for complete YAML examples):
- **Stable row identities:** Pin `namespace: org/dataset@<40-char-sha-or-sha256>/config/split` with `key_policy: id` (or `content`) so `hub remaining` still works if a subset is expanded or re-delivered.
- **Authored judges & observation caching:** Pass `judge-a`, `judge-b`, or an authored judge YAML (`hub inspect --schema judge`). Raw judge observations are cached by exact conversation view and inference descriptor: changing only `threshold` or repairing `parser` (`json-score@1` -> `fenced-json-score@1`) reuses retained raw observations with **zero new judge calls**.
- **Explicit preparation & weighted mixes:** Declare `preparation` (`supervision`, `reasoning`, `max_tokens`, `truncation`). Mix `weight` values are positive integer **replication factors** (`1..100`) interleaved across members—no hidden fractions—preserving original source identity and nested weights while keeping **whole-build capacity** (`unique_capacity`) distinct from **committed training exposure**. Admission propagates the most restrictive member review.
- **Ad-hoc building & data diffs:** `hub build FILE --adapter openai|sharegpt|alpaca|prompt-response|dolci|text ...` and `hub select canonical:<id> --judge ...` print rejected row counts and admission status on the first screen; use `hub diff <canonical-or-build-a> <canonical-or-build-b>` to inspect row-membership changes between two builds.

### Step 3 — Preview with `hub plan`

Edit your experiment YAML under `models/<line>/<release>/experiments/<name>.yaml` to vary one controlled field listed in `allowed_diffs`, then preview:

```bash
SPEC=$WS/models/prelude/reference/experiments/judge-ab.yaml
uv run hub --workspace "$WS" plan "$SPEC"
```

(`hub validate SPEC` and single-argument `hub diff SPEC` run the same check.) `plan` verifies artifact kinds, exact `allowed_diffs` (no stale or undeclared changes), decontamination suite scope, dataset admission for `purpose` (`ablation` vs. `final_training`), repetition policy, and matched budget (`optimizer_steps`, `scheduled_rows`, `supervised_tokens`, or `selected_rows`).

Set `population_control` to match the kind of data experiment (all modes traverse nested mixes automatically, and `plan` displays changed controls explicitly):
- `same_canonical` *(default)* — Selection-recipe ablations (comparing judges and their intentionally chosen thresholds) while holding source population, preparation, scan scope, and weights fixed. Judge comparisons across already-selected mixes are unsupported: compare source selections first, then compose the chosen outputs with `hub mix`.
- `same_source` — Pre-judge cleaner, adapter, or mapping ablations on the same pinned source while holding downstream judge, selection, preparation, scan scope, and weights fixed.
- `declared_sources` — Adding, dropping, or reweighting sources across mixes while holding shared-source controls fixed; `plan` derives exact source deltas (no redundant source lists required) and reports per-source exposure in `--json`.

When decontamination scoping applies (always required for `purpose: final_training`), **every** leaf in a mix must match the experiment's `eval_suite`. Metadata-only recipe spelling is retained for authorship, but cannot serve as the sole scientific treatment.

### Step 4 — Commit authored work, freeze, and run

For reviewable PR work, **commit your code and authored YAML before freezing** ([**docs/COLLABORATION.md**](COLLABORATION.md)):

```bash
uv run hub --workspace "$WS" freeze "$SPEC"

# Run each printed lock ID on local CPU, slurm-shim, or a site YAML path
uv run hub --workspace "$WS" run lock:<baseline-prefix> --site local
uv run hub --workspace "$WS" run lock:<treatment-prefix> --site slurm-shim
```

`freeze` pins code, `uv.lock`, Git checkout provenance, adapters, tokenizer/template, and scientific inputs into two site-independent locks. For framework ablations, pass `--adapters <matching-adapters.yaml>` when running each arm ([**docs/ADAPTERS.md**](ADAPTERS.md)). `examples/clusters/slurm-render-only.yaml` (`scheduler: slurm`) intentionally refuses execution on the default CPU path; real Slurm execution uses an explicit site file and `--allocation` ([**docs/GPU_WORKFLOW.md**](GPU_WORKFLOW.md)).

### Step 5 — Compare, evaluate, merge, or query remaining data

```bash
# Controlled comparison (paired complete baseline + treatment arms from one freeze)
uv run hub --workspace "$WS" compare eval:<left-prefix> eval:<right-prefix>

# Independent observational evaluation (labels subject completeness; never valid as a controlled comparison)
uv run hub --workspace "$WS" evaluate ckpt:<ckpt-prefix> --suite suite:<suite-prefix>
uv run hub --workspace "$WS" evaluate model:<model-prefix> --suite suite:<suite-prefix>

# Weighted CPU merge (rejects incomplete parents unless explicit --allow-partial; can be evaluated or forked)
uv run hub --workspace "$WS" merge ckpt:<left-prefix> ckpt:<right-prefix> --weights 1 3

# Unseen rows relative to one checkpoint's ancestry (--policy report|exclude_seen_rows|exclude_seen_families)
uv run hub --workspace "$WS" remaining ckpt:<ckpt-prefix> canonical:<canon-prefix>
```

Historical ancestry-only merges remain readable for `hub remaining`, while weighted merges produced by `hub merge` can also be evaluated (`hub evaluate`) and continued with `--continuation fork`. Observational evaluations retain `subject_complete` and can be repaired (`numeric`, `extraction`, or `judge`) via `hub replay` without rerunning the producer while keeping ancestry intact.

### Step 6 — Record a local proposal, note, or Git team decision

```bash
# Local proposal in runtime --state (target a build:, lock:, or ckpt: from the comparison)
# Use the winning arm's lock: or ckpt: when recipe/framework arms share one data build.
uv run hub --workspace "$WS" recommend simulation/prelude/reference/sft ckpt:<winner-prefix> \
  --evidence compare:<cmp-prefix> \
  --rationale "Treatment passed CPU workflow and budget checks."

# Record uncertainty or a block without moving any recommendation pointer
uv run hub --workspace "$WS" note simulation/prelude/reference/rl \
  --decision blocked \
  --reason "Ancestor used checkpoint granularity; row exclusion is blocked."

# Export the local proposal to the one Git-scoped team decision file for PR review
uv run hub --workspace "$WS" decision export simulation/prelude/reference/sft
```

Local recommendations are **proposals**, and simulated evidence can target only `simulation/<line>/<release>/<sft|rl|eval|data>` scopes matching the experiment's release home. `hub recommendation <scope>` reads the scoped Git decision file first (so even a Git-only third checkout sees it) and separately reports `local_proposal` / `local_proposal_differs` when your local store diverges. Use your **local proposal ID** for `hub recommend --expected`, and the **current Git decision ID** (typed `decision:<prefix>` or full `sha256:`) for `hub decision export --expected`; independent local histories require explicit `--reconcile` after reviewing both evidence packets ([**docs/COLLABORATION.md**](COLLABORATION.md)).

---

## 2. Finding your release among many runs

Over a multi-year multi-release campaign, filter `status`, `inspect`, and `recommendation` instead of scanning raw hashes:

```bash
# Chronological (newest first), bounded, and filtered by release/experiment/outcome
uv run hub --workspace "$WS" status \
  --release prelude/v2 \
  --experiment prelude-v2-cleaner-ab \
  --outcome failed \
  --limit 20 --offset 0

# Compact human summary by default; --full dumps the complete manifest; --file reads a retained text/JSON file
uv run hub --workspace "$WS" inspect lock:<prefix>
uv run hub --workspace "$WS" inspect lock:<prefix> --full
uv run hub --workspace "$WS" inspect eval:<prefix> --file generation.json
uv run hub --workspace "$WS" inspect --kind lock --release prelude/v2 --limit 20

# List every scope that has local decisions or notes, or inspect one scope's full chain
uv run hub --workspace "$WS" recommendation
uv run hub --workspace "$WS" recommendation simulation/prelude/v2/sft
```

`hub status` always reports out-of-page `failed`, `incomplete`, `unknown`, and `unresolved` counts so hidden failures never drop off the first page.

---

## 3. Backtracking after a discovery

Pick the cheapest honest loop for what you discovered:

| What changed? | Honest path |
|---|---|
| **Raw data or cleaner defect** (e.g. `<unused...>` tokens, malformed `<think>`, bad sub-source) | Update `cleaning:` or adapter/mapping in your data recipe -> `hub materialize` -> re-bind `dataset-review` to the new `canonical:` -> set `population_control: same_source` (or `declared_sources` for mix changes) -> `plan` -> `freeze` -> **train fresh**. Never fork from a checkpoint trained on defective data to "wash out" ancestry. |
| **Judge parser bug or threshold tweak** | Edit `parser:` or `threshold:` in a copy of your data/judge YAML -> re-run `hub materialize` or `hub select`. Retained raw judge observations are reused with **zero new judge calls**. |
| **Evaluation extractor, scorer, rubric, or judge defect** | Run `hub replay eval:<id> --repair numeric\|extraction\|judge [--changes FILE]` without rerunning the producer (on **both** arms for controlled comparisons, or directly on an observational evaluation—ancestry is preserved), then re-compare or re-report. (`--repair generation` is rejected: freeze a new protocol and rerun.) |
| **Incomplete run (e.g. 3/4 steps)** | Resume with the **exact original frozen lock** and `--parent ckpt:<partial> --continuation resume` to finish the cumulative step target and emit an eligible evaluation. |
| **New code, new step target, or continuing from a weighted merge** | Freeze a new lock with a compatible `base_model`/`tokenizer`/`template`, then run with `--parent ckpt:<prior> --continuation fork`. |

---

## 4. Registering new generations, recipes, suites, and frameworks

Each release keeps its own authored specs under `models/<line>/<release>/` with no central mutable catalog:

```bash
uv run hub --workspace "$WS" register model models/prelude/v2/model.yaml
uv run hub --workspace "$WS" register recipe models/prelude/v2/recipe.yaml
uv run hub --workspace "$WS" register suite models/prelude/v2/suite.yaml
uv run hub --workspace "$WS" register framework models/prelude/v2/adapters.yaml
uv run hub --workspace "$WS" register dataset-review path/to/review.yaml
```

- **Models** declare `home`, `tokenizer`, `template`, and the pretrained `checkpoint_fixture` (`hub init` writes a directly registrable `models/prelude/reference/model.yaml` starter; GPU models use `checkpoint_fixture: gpu-runtime@1`; do not register trained or merged checkpoints as new bases—continue from them via `--continuation fork`). On the CLI, the experiment file path under `models/<line>/<release>/experiments/` owns the release scope so a new release can reuse an existing registered base model.
- **Recipes** declare `name`, explicit `allow_repetition`, and optional framework-neutral `parameters` (`learning_rate`, `micro_batch_size`, `gradient_accumulation`, `sequence_length`, `packing`).
- **Suites** use `preset: reference-eu-screen-v1` (or optional `preset: reference-report-v2` for synthetic evaluation source/few-shot and CPU context captures; see [**docs/REPORTS.md**](REPORTS.md)) with optional explicit `overrides`.
- **Frameworks** register an `adapters.yaml` bridge bundle for controlled framework ablations ([**docs/ADAPTERS.md**](ADAPTERS.md)).
- **Dataset reviews** can be drafted from a canonical build via `hub register dataset-review --scaffold canonical:<prefix> --output review.yaml` before completing licenses, quality findings, and signoff ([**docs/DATASET_REVIEW.md**](DATASET_REVIEW.md)).

### Bounded Prelude catalog sampling (`hub sample`)

To acquire, qualify, or report bounded revision-pinned subsets from the Prelude inventory into an ignored directory (`samples/`):

```bash
uv run hub sample --mode acquire --output samples --workers 2
uv run hub sample --mode components --output samples
uv run hub sample --mode qualify --output samples
uv run hub sample --mode report --output samples
```

See [**docs/SAMPLE_COVERAGE.md**](SAMPLE_COVERAGE.md) for per-source acquisition outcomes and inaccessible historical/gated entries. Sample parsing never implies dataset-quality approval ([**docs/DATASET_REVIEW.md**](DATASET_REVIEW.md)).

---

## 5. Common error-recovery recipes

- **`STALE_LOCK` / `IMPLEMENTATION_DRIFT` / `ADAPTER_DRIFT`:** Code, `uv.lock`, experiment YAML, or configured adapters changed after `freeze`. To run the updated code/config, re-freeze and run the new lock. To reproduce or exact-resume the old lock, follow the lock's printed restoration hint (`git worktree add <dir> <commit>` + `uv sync --locked`) and pass the original `--state` and `--adapters`.
- **`CONFIG_EFFECTIVE_MISMATCH` / `hub doctor` probe failure:** A training bridge wrote native parameters that disagreed with the frozen recipe on independent read-back (or a configured subprocess failed `hub doctor`). Inspect the retained failed attempt (`hub status --outcome failed`, `<state>/work/attempt-.../native-training.json` or `<state>/probes/...`), fix the bridge, and retry or re-freeze.
- **Failed or incomplete run:** Check `hub status --outcome failed` / `--outcome incomplete`, inspect `hub inspect run:<prefix> --full` and `<state>/work/attempt-.../{execution.json,failure.json}`, then either:
  - `hub retry run:<prefix>` (fresh attempt preserving lock, start state, granularity, and site; pass `--site` only to change site), or
  - `hub run lock:<original-lock> --parent ckpt:<partial> --continuation resume` (finishes remaining steps on an incomplete run).
- **Repairing an evaluation (`hub replay`):** Registered CPU repair adapters are judges `fixture-judge-v1` / `fixture-judge-v2`, scorers `fixture-exact-match-v1` / `fixture-score-v2`, and extractor `fixture-channel-parser-v1`. Inspect `hub inspect --schema replay-changes`. For controlled comparisons, replay **both** arms with the same repair protocol, then run `hub compare`; observational evaluations can be repaired directly without rerunning the producer.
- **`STALE_RECOMMENDATION` / `STALE_TEAM_DECISION` / `DECISION_RECONCILIATION`:** Run `hub recommendation <scope>` to see both the current Git decision and any differing local proposal. Use the local proposal ID for `hub recommend --expected` and the Git record ID (`decision:<prefix>` or full `sha256:`) for `hub decision export --expected`. When two independent local histories compete, import and review both evidence packets first, then pass `--reconcile` to supersede while preserving both histories.
- **`MERGE_PARTIAL` / `resume_*` / `FORK_MODEL_MISMATCH` / `MERGE_RUNTIME_UNAVAILABLE`:** `hub merge` rejects incomplete parents unless you finish their original locks or explicitly pass `--allow-partial`. True `resume` requires the exact original lock, intact optimizer/scheduler/sampler state, and an incomplete checkpoint (not a merge). For new code, new step targets, or continuing from a weighted merge, freeze a new lock with the same `base_model`/`tokenizer`/`template` and pass `--continuation fork`.
- **`remaining` reports `unknown` (`UNKNOWN_CONSUMPTION` / `SOURCE_IDENTITY_SCOPE`):** An ancestor used `--granularity checkpoint` or a re-delivered local file lacked a pinned `--namespace`. Run with `--policy report --json` to identify blocking checkpoints, record the block with `hub note`, and rebuild future sources with a pinned `--namespace` and `--granularity row`.
- **`DATASET_NOT_ADMITTED` / `FINAL_DATA_INELIGIBLE` / `FINAL_ANCESTRY_INELIGIBLE`:** Run `hub inspect dataset-review:<prefix> --full` for exact reasons. Unreviewed, simulated, `experiment_override`, or Llama-derived data can never enter `purpose: final_training` (including via ancestors).
- **Integrity check:** Run `hub verify lock:<prefix>` (or any artifact ref) to recursively verify manifests, files, and transitive inputs.

---

## Command index

Run `hub <command> --help` for exact flags and choices.

| Phase | Commands |
|---|---|
| **Campaign handoff** | `hub campaign check FILE`, `hub campaign prepare FILE --bindings FILE --output DIR` ([`docs/WORKFLOWS.md`](WORKFLOWS.md)) |
| **Setup & discovery** | `hub doctor`, `hub demo`, `hub init DIR [--in-place]`, `hub status`, `hub inspect [REF] [--schema ...] [--full \| --file NAME]`, `hub verify REF` |
| **Data & authoring** | `hub materialize FILE \| --reproduce BUILD --output DIR`, `hub mix FILE`, `hub build`, `hub select`, `hub diff LEFT RIGHT`, `hub register {model,recipe,suite,framework,dataset-review}`, `hub sample`, `hub capture {generation,replacement}` ([`docs/REFERENCE.md`](REFERENCE.md)) |
| **Plan, freeze & run** | `hub plan SPEC` (`validate`, `diff`), `hub freeze SPEC`, `hub run REF`, `hub retry RUN_REF`, `hub evaluate REF --suite SUITE`, `hub merge CP... [--weights ...] [--allow-partial]` |
| **Lineage, review & decisions** | `hub remaining CKPT CANONICAL`, `hub compare EVAL_A EVAL_B`, `hub replay EVAL`, `hub review {prepare,verify,import}`, `hub report EVIDENCE_OR_SCOPE... --output DIR \| --snapshot DIR --output NEW_DIR \| --verify DIR`, `hub recommendation [SCOPE]`, `hub recommend`, `hub note`, `hub decision export SCOPE [--expected ...] [--reconcile]` |
