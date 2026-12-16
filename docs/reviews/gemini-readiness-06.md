Here is a read-only usability and workflow-readiness review against `NORTH_STAR.md` (two-year multi-release team horizon, human researchers, and less capable Luna/Terra agents), grounded in the live codebase, human guides, and fresh synthetic CPU CLI runs.

---

## Executive summary

The core architecture (immutable content-addressed artifacts, explicit locks, site separation, safe CAS recommendations, attested dataset admission, private packets, and deterministic report exports) is sound. However, hands-on CLI testing exposes **concrete workflow blockers and high-ceremony gaps** that would trip both new humans and less capable agents over a multi-year campaign:

1. **You cannot currently ablate a revised cleaner or dataset mix:** `hub plan` unconditionally rejects different `canonical` populations (`DIFFERENT_POPULATIONS`), blocking the primary data-discovery backtracking loop.
2. **Discovery breaks down past a handful of runs:** `hub status` and `hub inspect` sort by SHA-256 hash, slice `[-20:]`, show zero human context (release, experiment, arm, site, recency), and offer no way to list recommendation scopes or notes. *(Noted: scoped/bounded status is in active work; specific human requirements are detailed below.)*
3. **CLI self-discovery is incomplete:** Most subcommand `--help` flags have no descriptions, `hub inspect <ref>` prints field *names* instead of a summary, and required side-files (`cleaning`, replay `changes`, review `locations`) have no `--schema`.
4. **Framework swapping is Python-only today and lacks an integrator contract example:** `cli.py` hardcodes the default shims, and `docs/ADAPTERS.md` points developers to read `training.py`/`evaluation.py` rather than showing a minimal request/result contract or dry-run check. *(Noted: adapter config is in active work.)*
5. **Handoff and paper-table outputs hide human labels:** Committed `review.json` is a single minified line with unconditional repair instructions; `metrics.csv`, `training.csv`, and `.tex` fragments label rows only by 71-char `sha256:...` IDs and overload `--` to mean both "unavailable" and "all languages."

---

## 1. Unclear conceptual steps

- **Starter `model.yaml` contradicts `hub register model`.** `hub init` writes `models/prelude/reference/model.yaml` containing `{"schema_version": 1, "model": "sha256:..."}` (`src/prelude_hub/service.py:1209`), which no command reads. A human copying it to register `prelude/v2` fails immediately because `hub register model` expects `{schema_version, name, home, tokenizer, template, checkpoint_fixture}` (`src/prelude_hub/registration.py:12`).
  - *Recommendation:* Either write the actual authored model registration spec to `model.yaml` (matching `hub inspect --schema model`) or remove the unused pointer file from `hub init`.
- **Three identical commands create false ceremony (`validate`, `diff`, `plan`).** `docs/WORKFLOWS.md:53-55` instructs humans to run `validate`, `diff`, and `plan` in sequence, yet all three execute the exact same `hub.plan(spec)` call and print identical output (`src/prelude_hub/cli.py:324-326, 464`).
  - *Recommendation:* Keep `hub plan` as the single primary command in docs (and either make `diff` print a focused field/membership diff and `validate` a quiet check, or deprecate redundant aliases from the primary guide).
- **`hub recommend` only accepts `build:` (`selection`) targets.** `docs/COLLABORATION.md:181` speaks of promoting "a model, data build, or recipe," but `src/prelude_hub/cli.py:372` and `src/prelude_hub/service.py:936` hardcode `resolve(target, "selection")`. If a team runs a recipe, model, or step-budget ablation where both arms share one `data_build`, `recommend` cannot even distinguish which arm won, and passing `recipe:` or `ckpt:` fails with `ARTIFACT_KIND`.
  - *Recommendation:* Either allow recommending `lock:`/`ckpt:`/`recipe:`/`model:` targets tied to the comparison's arms, or explicitly document the `build:`-only restriction in `--help` and `COLLABORATION.md` until generalized.
- **Skeletal subcommand `--help` leaves humans and agents guessing.** Running `hub recommend --help`, `hub note --help`, `hub remaining --help`, `hub replay --help`, `hub build --help`, and `hub inspect --help` prints flag names with almost no help text (`src/prelude_hub/cli.py:36-150`). Users cannot discover the required `simulation/<line>/<release>/<sft|rl|eval|data>` scope pattern, that `recommend` targets a `build:`, or what JSON keys `--cleaning` and `--changes` expect without leaving the terminal.
  - *Recommendation:* Add concise `help=` strings and one-line `epilog=` examples to every subcommand parser so `--help` is self-sufficient for humans and weaker agents.
- **`hub build` and `hub select` omit outcome accounting in output.** `hub build` prints only `Canonical rows: 8` (even in `--json`), hiding `rejected_count` and cleaning rejection reasons (`src/prelude_hub/service.py:341`, `cli.py:415`). `hub select` prints only `Selected build: build:<prefix>`, hiding selected vs. rejected counts (dedup/decontam/threshold) and admission status (`cli.py:323, 417`).
  - *Recommendation:* Print kept/rejected counts and top rejection reasons on `build`, and kept/rejected counts + admission status (`eligible_experiment` / `final_candidate`) on `select`.

---

## 2. Too much ceremony

- **25 top-level commands with flat grouping.** `hub --help` lists 25 subcommands in an ungrouped block (including identical aliases `validate`/`diff`/`plan`, catalog script `sample`, and low-level `merge`/`verify`).
  - *Recommendation:* Group `hub --help` epilog/usage by phase (Iterate / Data / Review & Report / Inspect) and trim redundant aliases from everyday docs.
- **`hub inspect <ref>` without `--full` is unhelpful.** Running `hub inspect lock:<prefix>` prints `"fields": ["adapters", "allowed_diffs", ...]` (just key names) and unlabeled `sha256:...` input hashes (`src/prelude_hub/cli.py:304-311`). Humans must pass `--full`—dumping hundreds of lines of JSON including every eval item—just to see `model_home`, `experiment_id`, `arm`, or cleaning counts.
  - *Recommendation:* Make default `hub inspect <ref>` render a human-readable 5–10 line summary per artifact kind (e.g., for `lock`: `model_home`, `experiment_id`, `arm`, `purpose`, `steps`, typed short input refs; for `canonical`: `rows`, `rejected`, cleaning policy; for `dataset-review`: eligibility and reasons).
- **Missing `--schema` entries for required JSON files.** Users must author JSON for `build --cleaning`, `replay --changes`, and optional `review.json` `locations`, yet `hub inspect --schema` only knows `experiment`, `site`, `mapping`, `model`, `recipe`, `suite`, and `dataset-review` (`cli.py:67`). Nobody can know the 9 strict keys of `cleaning` (`src/prelude_hub/data.py:843-853`) without reading Python source.
  - *Recommendation:* Add `cleaning`, `replay-changes` (listing registered CPU repair adapter names), and `review-location` to `hub inspect --schema`.
- **Typed short-prefix inconsistency in `dataset-review`.** `docs/WORKFLOWS.md:13` promises typed short prefixes work across commands, and `hub build` only prints short prefixes in human mode—yet `src/prelude_hub/admission.py:57-63, 263-264` rejects `source:` / `canonical:` prefixes and requires full 71-character `sha256:...` digests, forcing an extra `--json` or `--full` call.
  - *Recommendation:* Either resolve typed prefixes in `hub register dataset-review` before sealing full digests into the stored artifact, or print a helper command (`hub register dataset-review --scaffold canonical:<prefix>`) that pre-populates `source`, `canonical`, `dataset`, and observed languages into a starter file (eliminating hand-editing a 78-line nested skeleton).
- **Noisy `transformers` stderr banner on CPU.** Commands invoking tokenization (`hub init`, `hub select`, `hub doctor`) print `None of PyTorch, TensorFlow >= 2.0, or Flax have been found...` to stderr. To a new human this looks like a broken install; for scripts merging stdout/stderr it breaks JSON parsing.
  - *Recommendation:* Keep `transformers` imports lazy/isolated or suppress that framework-availability notice when using tokenizer-only CPU code.

---

## 3. Framework swap developer experience

*(Acknowledging active work is adding CLI adapter configuration.)*

- **Currently impossible from the CLI:** `src/prelude_hub/cli.py:567` instantiates `Hub(workspace, state)` with default `ShimTrainer()` and `ShimEvaluationAdapter()`. A developer cannot test `hub freeze`, `hub run`, `hub retry`, or `hub review import` with a custom `CommandTrainer` / `CommandEvaluationAdapter` via the CLI.
- **Requirements for the upcoming adapter config to feel natural:**
  1. **Schema & binding:** Expose `hub inspect --schema adapters` (covering trainer/evaluator `argv`, `adapter_id`, `simulation`), support a clean workspace default (e.g., `adapters.yaml` or `--adapters FILE`) without hidden fallbacks, and make `ADAPTER_DRIFT` show a concrete diff (`expected vs configured` adapter ID/command) so reviewers immediately see which bridge a frozen lock requires.
  2. **Concrete bridge contract + runnable minimal template:** `docs/ADAPTERS.md:44-45` tells integrators *"The trainer contract is in `training.py`; the evaluator contract is in `evaluation.py`."* Requiring framework engineers (TRL, Axolotl, Megatron, oellm-eval) to reverse-engineer `validate_training_result()` (`training.py:133-213`) and `validate_bundle()` (`evaluation.py:135-212`) is high friction. Provide a small example request/result JSON pair (or `examples/adapters/` minimal bridge script) and ideally a `hub doctor --adapters FILE` / dry-run contract check so an engineer can validate a bridge before freezing an experiment.
  3. **Non-`.py`/`.sh` wrapper identity trap:** `src/prelude_hub/adapters.py:17` hashes script contents only when `path.suffix in {".py", ".sh"}` and `path.is_file()`. A real cluster wrapper using `-m my_trainer.bridge`, an extensionless executable, or a container entrypoint is pinned only by its argv string unless the integrator sets a pinned `adapter_id` (e.g., `my-bridge@git-sha`). Call this out loudly in `docs/ADAPTERS.md` and the adapter schema.
  4. **Evaluation repair adapters remain hardcoded:** `src/prelude_hub/service.py:975-996` hardcodes two fixture judges, two fixture scorers, and one fixture extractor. Document clearly that custom evaluation frameworks own their own upstream replay/repair bridges until a pluggable repair-command contract exists.

---

## 4. Rebuilding after data discovery (backtracking)

Testing the realistic loop—*discover a `<unused0>` / malformed `<think>` defect in a source file, write `cleaning.json`, rebuild, re-select, and evaluate the fix*—hit four concrete walls:

1. **Cleaner / mix A/B ablations are blocked (`DIFFERENT_POPULATIONS`).** Because `clean()` runs inside `hub build` (producing a new `canonical:` ID), and `src/prelude_hub/service.py:404-408` unconditionally rejects any experiment where `baseline` and `treatment` have different `canonical` IDs (*"Judge ablations must use the same pre-judge canonical population"*), **a researcher cannot compare an old cleaner vs. a revised cleaner—or an old mix vs. a new mix—in one controlled experiment!** Even when both builds come from the exact same `source:`.
   - *Recommendation:* Distinguish **judge/selection ablations** (must share `canonical`) from **cleaning/population ablations** (explicitly declared—e.g., sharing `source` or declaring an explicit population-change mode in the experiment spec—with `plan` showing the exact row diff between populations). Until changed, humans have no honest way to ablate a cleaner fix.
2. **No visibility into what changed between builds.** After revising `cleaning.json` and running `hub build`, the CLI reports only `Canonical rows: 8`—not which rows were dropped or why, and there is no way to diff two `canonical:` or `build:` artifacts before re-selecting.
   - *Recommendation:* Report cleaning rejections on `hub build` and add a lightweight `hub diff canonical:<old> canonical:<new>` (or `hub inspect --summary`) showing added/dropped row counts and rejection-reason deltas.
3. **High-ceremony cascade with no documented backtracking recipe.** Revising a cleaner currently requires: hand-writing `cleaning.json` (undocumented schema) → `hub build` → re-binding `dataset-review` with new full `sha256:` canonical ID (even if the underlying source and strata are unchanged) → re-selecting **both** arms → editing experiment YAML → `hub freeze` → fresh `hub run` on both arms → `hub compare` → `hub review prepare` → `hub recommend --action supersede --expected ...`. None of the human guides walk through this end-to-end story, nor explain **when to restart fresh vs. `fork`** when prior checkpoints trained on defective data.
   - *Recommendation:* Add a dedicated "Backtracking after a data or cleaner discovery" recipe in `docs/WORKFLOWS.md`, explicitly contrasting: (a) fixing raw data/cleaner → rebuild & restart fresh (cannot wash defective data out of a checkpoint's ancestry), (b) fixing eval extraction/judging → `hub replay` both arms without retraining, and (c) continuing from a valid checkpoint with new code/config → `fork` vs. exact-lock `resume`.
4. **Silent file-scoped identity trap in `hub init`.** `hub init` builds `fixtures/conversations.jsonl` without `--namespace` (`service.py:1163`). If a user later expands or re-delivers a local file, its SHA-256 changes and `hub remaining` silently degrades to `unknown` (`SOURCE_IDENTITY_SCOPE`) for all prior checkpoints.
   - *Recommendation:* Recommend `--namespace` in the default `hub build` example and warn on `hub build` (one line) when creating a file-scoped source that won't survive file re-delivery.

---

## 5. Finding a release among many runs (2-year horizon)

*(Acknowledging active work is adding scoped/bounded status.)*

Live `hub status` and `hub inspect` fail completely once a store holds more than ~20 runs across multiple releases:

- **Arbitrary hash-order slicing in `hub status`:** `ArtifactStore.list("run")` iterates `sorted(self.objects.iterdir())` (alphabetical by SHA-256 hex digest, `src/prelude_hub/store.py:230`), and `cli.py:509` prints `result["runs"][-20:]`. Over two years with hundreds of runs, `hub status` displays 20 random runs whose hashes start with `e`/`f` from arbitrary releases and dates.
- **Zero human labels in `hub status`:** Live output is:
  `run:0f1eb8c086f6  succeeded  lock:8cebc5971867  ckpt:6083ee8746a6  eval:eca188bce838`
  There is no `model_home` (`prelude/v2`), `experiment_id`, `arm` (`baseline`/`treatment`), `purpose`, `site`, `continuation`, or ordering by recency.
- **No discovery for recommendations, notes, or filtered artifacts:**
  - `hub inspect` has no `--kind`, `--home`/`--release`, or `--experiment` filter, and already truncates (`total: 21`, default `--limit 20`) after a single two-arm run.
  - `hub recommendation <scope>` requires already knowing the exact scope string; `.hub/recommendations/` stores files named by `<sha256(scope)>.json` (`store.py:256`), so neither a human nor an agent can even list which scopes have active decisions or notes in a shared store!

**Concrete checklist for the scoped/bounded status & discovery work:**
- Support `--home` / `--release <line>/<release>` (or `<line>` prefix), `--experiment <id>`, `--state <succeeded|incomplete|failed|unresolved>`, and `--limit N` (plus a clear `"showing X of Y matching runs"` footer) on `hub status`.
- Include `model_home`, `experiment_id`, `arm`, `state`, `site` (or scheduler), `lock:`, `ckpt:`, `eval:`, and chronological ordering (e.g., manifest `mtime` fallback or retained sequence/creation metadata—without breaking deterministic artifact digests!) so the latest runs for a release appear first.
- Add `--kind` and `--home` filters to `hub inspect`, and add a way to list active recommendation scopes (e.g., `hub recommendation` with no positional arg, or `hub status --recommendations`) and scoped notes (`hub note --list` or inside `hub recommendation <scope>`).

---

## 6. Handoff and reporting

### Handoff (`hub review`)
- **Minified single-line `review.json` hurts Git PR review.** `prepare_review` writes `review.json` via `canonical_json` (one 3 KB line, `src/prelude_hub/review.py:406`). Humans reviewing a PR diff on GitHub cannot easily read budgets, outcomes, or `locations` changes. Note that `_verified_packet` checks `review.json` by parsed JSON equality (`review.py:468-472`) rather than raw byte hash in `packet.json`, so pretty-printed deterministic JSON (`indent=2, sort_keys=True`) would make PR diffs human-readable without breaking verification.
- **`source_checkout` reads the `prelude_hub` package repo, not `--workspace`.** `src/prelude_hub/review.py:283` runs `git -C` on `Path(__file__).resolve().parents[2]`. When a user works in a separate `--workspace` campaign checkout (like `hub init /tmp/prelude-work`), `review.json` silently records the tool repo's Git commit and dirty state instead of the campaign workspace's commit.
  - *Recommendation:* Record the workspace checkout commit/dirty state (or separate `tool_checkout` and `workspace_checkout`) so reviewers see the actual PR commit under review.
- **Unconditional / incomplete `rerun` instructions in `review.json`.** `review.json` always says *"Reapply the retained immutable evaluation repairs before comparing"* (`review.py:335`) even when zero repairs occurred—and when repairs *did* occur, `review.json` omits the repair chain (`level`, `changed_fields`, `adapter`), forcing the reviewer to inspect `--full` imported manifests to reconstruct the `hub replay` command.
  - *Recommendation:* Include an explicit `repairs` list in `review.json` (empty when none) and tailor `rerun.requires` accordingly.
- **Undocumented `locations` format.** `docs/COLLABORATION.md:142` tells authors they can add `locations` to committed `review.json`, and `review.py:352-381` strictly validates exact keys (`backend: huggingface|internal`, `retention_owner`, `retention`, `access`, plus backend-specific fields), yet no doc or `--schema` shows an example and no CLI helper attaches it.
  - *Recommendation:* Add `hub inspect --schema review-location` (or a `--location` flag / subcommand) and a 6-line example in `COLLABORATION.md`.

### Reporting (`hub report`)
- **Primary tables lack human-readable labels.** `metrics.csv`, `training.csv`, `metrics.tex`, and `training.tex` identify rows only by full 71-char `sha256:...` IDs (`evaluation_id` / `checkpoint_id`). A paper author opening `metrics.tex` or `training.csv` cannot tell which row is `baseline` vs. `treatment` or which `model_home`/`experiment_id` it came from without joining `evaluations.csv`.
  - *Recommendation:* Include `model_home`, `experiment_id`, and `arm` (sanitized allowlisted identifiers) in `metrics.csv`, `training.csv`, and short readable labels alongside IDs in `.tex` fragments.
- **Ambiguous `--` symbol in `metrics.tex`.** `metrics.tex` opens with `% -- means unavailable` (`src/prelude_hub/reporting.py:47`), then immediately renders all-language summary rows as `drift & -- & fixture_match & 1 & 1.0 \\`. Readers will mistake "all languages" for "unavailable."
  - *Recommendation:* Render all-language aggregate rows explicitly as `all` (in CSV/LaTeX or via a `scope=all|language` column) and reserve `--` strictly for unavailable measurements.
- **Single-packet binding on multi-comparison reports.** `hub report` accepts multiple `COMPARISON...` arguments, but `--packet` binds at most one packet (`cli.py:42`, `docs/REPORTS.md:26`), creating friction when compiling a multi-experiment release table.
  - *Recommendation:* Allow repeatable `--packet` flags (one per covered comparison/packet) when exporting multi-comparison tables.
- **`availability.csv` noise.** A single 2-arm demo emits **52 rows** in `availability.csv`, mixing report-level R01–R24 capabilities with repetitive per-artifact gap rows.
  - *Recommendation:* Keep the full machine ledger in `availability.csv` / `report.json`, and add a compact human summary in the exported `README.md` (grouping repeated per-artifact gaps by measure + affected count).

---

## 7. Editorial judgment: Minimal human docs vs. references

Right now, the repository has **19 top-level `.md` files in `docs/`** (plus `README.md` and 10 files under `docs/reviews/`). `README.md`'s Project Map lists 12 links mixing researcher guides with internal audits, and the same concepts (5 ideas, simulation limits, release homes, `recommend` vs `note`) are repeated 3–4 times across `README.md`, `WORKFLOWS.md`, `COLLABORATION.md`, and `OPERATIONS.md`.

### Minimal human documentation set (keep small, distinct, zero overlap)

| Document | Audience & single job | Target shape |
|---|---|---|
| **`README.md`** | **Everyone (start here).** What the hub does, 2-minute CPU quick start, Real vs. Simulated boundary table, the 5 core concepts (stated once), and a 5-row "Guides" table + 1 link to Reference/Audits. | ~80–100 lines. Remove the 12-link sprawl; move detailed CLI snippet into `WORKFLOWS.md` or keep a 6-line teaser only. |
| **`docs/WORKFLOWS.md`** | **Daily researcher & agent guide.** End-to-end loop (`init` → `build`/`select` → `plan` → `freeze` → `run` → `status` → `compare` → `recommend`/`note`), **finding your release among many runs**, **backtracking after data/cleaner/eval discoveries**, `resume` vs `fork` vs `remaining`, registering new generations, and compact error-recovery recipes. | ~220–260 lines (down from 421). Let enriched `hub <cmd> --help` carry flag syntax instead of duplicating a 25-row command table verbatim. |
| **`docs/DATASET_REVIEW.md`** | **Data admission gate.** Pre-proposal workflow: aggregate decomposition, `(group, language)` frontier quality review, 7 risk checks, allowlist/Llama policy, experiment-only override, binding `--review`, and re-binding after cleaner changes. | Keep ~100 lines (already crisp and well-scoped). |
| **`docs/COLLABORATION.md`** | **Team PR & review handoff.** Right-sized evidence by PR type, commit-before-freeze developer loop (laptop/dev/HPC), `hub review` prepare/verify/import/rerun, durable retention ownership & storage rules (absorbing the human team habits from `OPERATIONS.md`), and merge vs. promotion. | ~180–200 lines. Add concrete `locations` example and clarify what reviewers check on repaired vs. unrepaired runs. |
| **`docs/REPORTS.md`** | **Paper / technical-report authors.** Exporting & verifying `hub report`, where to start in the export directory, and the 6 table-reading rules (panels, language summaries, failure denominators, cumulative resume, synthetic curves, unavailable vs. zero). | Keep ~70 lines (very useful standalone for report authors who never run training). |
| **`docs/ADAPTERS.md`** | **Framework & cluster integrators (optional read).** Configuring custom trainers/evaluators via CLI adapter config, minimal runnable request/result JSON contract example, script-hashing/pinning rules, and qualification boundary. | ~100–120 lines. Move `hub register model/recipe/suite` out of `ADAPTERS.md` (already owned by `WORKFLOWS.md`). |

### What should stay out of the human onboarding path (Reference & Maintainer Docs)

Keep these clearly separated (e.g., under a single "Contracts, Operations & Audits" link or `docs/reference/` directory if reorganized later), not alongside beginner guides:

- **Executable contracts:** `docs/SPEC.md`, `docs/COLLABORATION_CONTRACT.md`, `docs/DATASET_ADMISSION_CONTRACT.md`, `docs/REPORT_REQUIREMENTS.md`.
- **Maintainer operations & scale boundaries:** `docs/OPERATIONS.md` (schema v1→v2 upgrade/deprecation rules, POSIX `fsync`/`flock` linear-scan scale boundary, backup/restore—after moving everyday team habits into `COLLABORATION.md`).
- **Audits, qualification ledgers & project history:** `NORTH_STAR.md`, `docs/UPSTREAM_AUDIT.md`, `docs/SAMPLE_COVERAGE.md`, `docs/SAMPLE_MANIFEST.json`, `docs/PRELUDE_CONSUMER.md`, `docs/QUALIFICATION.json`, `docs/TEST_MATRIX.md`, `docs/AGENT_STORIES.md`, `docs/AGENT_RESULTS.md`, `docs/AGENT_RESULTS.json`, `docs/PROGRESS.md`, `docs/REVIEWS.md`, and `docs/reviews/*`.

---

## Suggested priority order before human-doc edits

1. **Unblock data-discovery backtracking:** Allow controlled cleaning/population ablations in `hub plan`, add `cleaning` (and `replay-changes`/`review-location`) to `hub inspect --schema`, and surface rejection counts on `hub build` and `hub select`.
2. **Finish multi-release discovery & adapter config:** Land scoped/bounded/labeled `hub status` (chronological, with `model_home`, `experiment_id`, `arm`, filters), add `--kind`/`--home` to `hub inspect`, add recommendation/note scope listing, and land CLI adapter config with actionable `ADAPTER_DRIFT` diffs.
3. **Tighten self-discovery & handoff ergonomics:** Add `--help` descriptions across subcommands, human-readable default `hub inspect <ref>` summaries, pretty-printed `review.json` with accurate `repairs` and workspace checkout metadata, readable labels + unambiguous `all` language marker in `hub report` tables, and fix/remove the unused `model.yaml` from `hub init`.
4. **Update the 6 human docs once the CLI settles:** Trim duplication, add the data-backtracking and multi-release discovery workflows, add the adapter-config + request/result example to `docs/ADAPTERS.md`, and separate reference/audit docs from the `README.md` entry point.
