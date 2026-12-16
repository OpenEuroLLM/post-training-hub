# Gemini 4 Neon high: final human documentation review

Reviewed the working tree based on `6144964`, including the cumulative-resume,
registration and namespace changes. The reviewer edited README and WORKFLOWS
directly; those editorial changes are adopted.

Updated `README.md` and `docs/WORKFLOWS.md` (no other files modified, no commits or downloads). All documented CLI commands, flags, typed IDs, and recovery behaviors were verified directly against `src/prelude_hub/cli.py`, `src/prelude_hub/registration.py`, `src/prelude_hub/service.py`, `src/prelude_hub/lineage.py`, `src/prelude_hub/training.py`, and a fresh `/tmp/opencode/docs-check` workspace (cleaned up afterward).

### What changed

**`README.md`**
- Kept entry point compact (~106 lines) and anchored to a large team running parallel model releases over multiple years.
- Updated the **What is real vs. what is simulated** table and **Running tests & CPU consumer qualification** section with:
  - Bounded sampling audit numbers (`hub sample`: **34/48** top-level Prelude catalog entries + **48/48** Propella components, **258** retained rows; **11** historical local artifacts missing, **3** restricted).
  - Separate pinned Prelude tokenizer + actual TRL collator CPU qualification (`scripts/qualify_prelude.sh`, linking `docs/PRELUDE_CONSUMER.md`), explicitly stating no weights, GPUs, or shared cluster execution are qualified.
  - Custom `CommandTrainer` / `CommandEvaluationAdapter` bridges (linking `docs/ADAPTERS.md`) and adapter-pinning in frozen locks.
- Updated the **Five concepts**, **Everyday workflow** (`hub status` inline `ckpt:`/`eval:` IDs), and **Project map** to link `docs/ADAPTERS.md` and `docs/PRELUDE_CONSUMER.md`.

**`docs/WORKFLOWS.md`**
- **CLI basics:** Added `note:` to the typed ID prefix list (removed the stale note saying `note` lacked a typed prefix) and expanded `hub inspect --schema` to all six schemas (`experiment`, `site`, `mapping`, `model`, `recipe`, `suite`).
- **Core workflow:**
  - Documented `hub status` printing inline `ckpt:` and `eval:` IDs.
  - Documented `freeze` verifying `models/<line>/<release>/experiments/<name>.yaml` and pinning adapter descriptors (`ADAPTER_DRIFT`).
  - Clarified **cumulative target on `resume`** (e.g., 3/4 steps -> resuming finishes the remaining 1 step to 4/4, emits an eligible evaluation, and compares cleanly; resuming a completed checkpoint fails with `resume_complete`).
  - Documented `hub recommendation <scope>` returning both the current pointer and full decision `history`, plus scope-to-model-home alignment.
- **New section — Registering new model generations, recipes, and evaluation suites:** Concise `hub register model|recipe|suite` workflow for parallel releases (`prelude/v2`, etc.) without mutating earlier generations, linking `docs/ADAPTERS.md` for custom trainer/evaluator injection.
- **Data & catalog sampling:** Added `--namespace dataset@revision/config/split` and `--key-policy id|content` to `hub build`, explained why file-scoped local samples cannot certify unused rows across re-deliveries (`SOURCE_IDENTITY_SCOPE`), and added `hub sample --mode acquire|components|qualify|report` with the exact audit counts (`34/48 + 48/48`, `258` rows; `11` historical local missing, `3` HTTP 401 restricted).
- **Recovery paths & command reference:** Updated #1 (`ADAPTER_DRIFT`), #2 (`status` + resuming incomplete runs to finish cumulative targets), #5 (`resume_complete`), #6 (split clearly into `UNKNOWN_CONSUMPTION` vs. `SOURCE_IDENTITY_SCOPE`), and added `hub register` and `hub sample` to the command table.

### Editorial decisions
- **Pointers, not duplication:** Kept adapter bridge code (`CommandTrainer`/`CommandEvaluationAdapter`) in `docs/ADAPTERS.md` and pinned Prelude tokenizer/TRL collator details in `docs/PRELUDE_CONSUMER.md`, surfacing concise human-level summaries and links from `README.md` and `docs/WORKFLOWS.md`.
- **Two-year multi-release framing:** Emphasized per-release homes (`models/<line>/<release>/`), immutable `hub register` artifacts, `hub recommendation` decision history, checkpoint-scoped `remaining`, and pinned `--namespace` IDs as the core scaling habits rather than adding extra concepts.
- **Strict qualification honesty:** Repeatedly separated CPU workflow/consumer checks from model quality, GPU execution, packing, and shared cluster qualification.

### Real UX issues observed during CLI testing (for code/other-doc owners)
1. **Misleading `remaining --policy report` summary on `SOURCE_IDENTITY_SCOPE` (`src/prelude_hub/cli.py:420-425`):** When `remaining` returns `status == "unknown"` due to a re-delivered file-scoped source, human output prints the hardcoded line `"Row exclusion is blocked until committed-row evidence exists."` (accurate for `UNKNOWN_CONSUMPTION`, but confusing when committed-row evidence *does* exist and the issue is file-scoped identity) and omits `result["hint"]`. Printing `result.get("hint")` when present would make the human output immediately actionable.
2. **Inconsistent short-prefix vs. raw `sha256:` human output:** `status`, `freeze`, `run`, and `compare` print copy-pasteable typed short IDs (`lock:...`, `ckpt:...`, `eval:...`), whereas `register`, `build`, `select`, `note`, `recommend`, and `recommendation` fall through to raw JSON with full `sha256:...` digests. Not a blocker, but adding concise summaries or typed prefixes there would make everyday CLI chaining smoother.
3. **`hub inspect --schema experiment` (`src/prelude_hub/cli.py:145-147`):** Shows `"data_build": "build:<id>"` alongside `"base_model": "sha256:<id>"`, `"train_recipe": "sha256:<id>"`, `"eval_suite": "sha256:<id>"`. Using `model:<id>`, `recipe:<id>`, `suite:<id>` would match the typed prefix style and `hub register`.
4. **`docs/SAMPLE_COVERAGE.md` reproduce block:** Still points to `uv run python scripts/sample_catalog.py ...` rather than the new `hub sample --mode ...` CLI (left untouched since we only edit `README.md` and `docs/WORKFLOWS.md`).
