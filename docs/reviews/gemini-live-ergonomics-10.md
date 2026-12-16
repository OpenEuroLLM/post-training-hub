# Gemini live ergonomics review 10

Read-only editorial review complete. No files were edited.

---

### 1. CLI human output & error-hint edits (smallest useful set)

#### A. Make `dataset-review` recipe pins directly copyable (`src/prelude_hub/cli.py`)
- **Lines 518–520 (`register` `dataset-review`):** Print `Full ID:` on its own unpunctuated line right below the short ref so it can be copied directly into a data recipe without a second command.
  ```python
        if kind == "dataset-review":
            admission = result["admission"]
            return (
                f"Dataset review: {_short(kind, result[kind])}\n"
                f"Full ID: {result[kind]}\n"
                f"Experiment eligible: {admission['eligible_experiment']}; final-training candidate: {admission['final_candidate']}\n"
                f"Policy: {admission['policy']['id']} ({admission['policy_digest']})\n"
                f"Reasons: {', '.join(admission['reasons']) or 'admission policy satisfied'}\n"
                "This is an attested data review, not release qualification."
            )
  ```
- **Why:** `dataset-review:<12hex>` works on CLI flags (`--review`), while `data.yaml` `review:` requires full `sha256:<64hex>`. A clean `Full ID:` line avoids accidental copy punctuation and eliminates a recovery round-trip.

#### B. Make typed short refs explicitly discoverable for experiment YAML (`src/prelude_hub/cli.py`)
- **Line 521 (`register` for `model`, `recipe`, `suite`, `framework`):**
  ```python
        short = _short(kind, result[kind])
        return f"Registered CPU {kind}: {short}\nUse {short} in an experiment."
  ```
- **Line 530 (`materialize` / `mix`):**
  ```python
        short = _short("build", result["selection"])
        return (
            f"Selected build: {short}\n"
            f"Recipe: {result['recipe_digest']}\n"
            f"Use {short} in an experiment (full sha256: via --json for mix recipes)."
        )
  ```
- **Lines 534–538 (`select`):**
  ```python
        short = _short("build", result["build"])
        return (
            f"Selected build: {short}\n"
            f"Selected rows: {result['selected_rows']}; rejected: {result['rejected_rows']}\n"
            f"Data admission: {'final candidate' if result['admission']['final_candidate'] else 'diagnostic/experiment only'}\n"
            f"Next: use {short} in an experiment, then hub plan <spec>."
        )
  ```
- **Line 85 (`inspect --kind`, alongside root's alias fix):**
  ```python
    inspect.add_argument("--kind", help="Filter by artifact kind (e.g. build, lock, run, dataset-review)")
  ```
- **Why:** Zero extra lines on `register`/`materialize`/`select`. Echoing the actual short ref (`Use build:<12hex> in an experiment`) removes the ambiguity caused by seeded experiment files containing full 64-hex hashes, preventing invented/miscopied digests while still pointing mix authors to `--json`.

#### C. Add exact format + recovery hints to recipe pin errors (`src/prelude_hub/materialization.py`)
Keep validation and error codes unchanged; add the `sha256:<64-hex>` format and `Next:` recovery hint to all three full-pin checks:
- **Line 45 (`DATA_RECIPE_REVIEW`):**
  ```python
        raise HubError(
            "DATA_RECIPE_REVIEW",
            "Recipe review must pin a complete sha256:<64-hex> dataset review ID.",
            "data.review",
            "Copy Full ID from hub register dataset-review, or resolve a short prefix with hub inspect dataset-review:<prefix>.",
        )
  ```
- **Line 48 (`DATA_RECIPE_SUITE`):**
  ```python
        raise HubError(
            "DATA_RECIPE_SUITE",
            "Decontamination suite must pin a complete sha256:<64-hex> evaluation suite ID.",
            "data.suite",
            "Resolve a short prefix to its full sha256: ID with hub inspect suite:<prefix>.",
        )
  ```
- **Line 67 (`DATA_MIX_RECIPE`):**
  ```python
            raise HubError(
                "DATA_MIX_RECIPE",
                "Pin a full sha256:<64-hex> selection ID and a positive integer weight.",
                f"mix.members[{index}]",
                "Resolve a short prefix to its full sha256: ID with hub inspect build:<prefix>.",
            )
  ```
- **Why:** `hub inspect <ref>` (without `--full`) already prints `"id": "sha256:<64-hex>"` as its first field without dumping dataset payloads. Pointing directly to it turns a dead-end error into a single-step recovery.

---

### 2. High-level documentation edits

- **`README.md` — No edit warranted.** It is appropriately high-level and already notes `--json` for full `sha256:` IDs on line 24. Adding YAML-specific ID rules here would be noise.
- **`docs/DATASET_REVIEW.md` — No edit warranted.** Line 83 already states `pin its full sha256: ID under review: in a hub materialize recipe`.
- **`docs/WORKFLOWS.md` (lines 12–13) — Surgical 1-bullet edit warranted.** The existing bullet says *"Most commands accept..."* without naming the one exception (data/mix recipes) or confirming that experiment YAML accepts short prefixes.
  **Replace lines 12–13 with:**
  ```markdown
  - **Artifact IDs:** CLI commands, experiment YAML, and dataset-review YAML accept either a full `sha256:...` digest or a typed short prefix of at least 6 hex characters (`source:`, `canonical:`, `dataset-review:`, `build:`, `model:`, `recipe:`, `framework:`, `suite:`, `lock:`, `run:`, `ckpt:`, `eval:`, `compare:`, `decision:`, `note:`). Authored data recipes (`review:`, `suite:`) and mix recipes (`selection:`) require full 64-hex `sha256:` pins—get them from `--json`, `Full ID:`, or `hub inspect <ref>`.
  ```
- **`docs/DATA_RECIPES.md` (lines 39–40) — Surgical 1-sentence edit warranted.** Lines 131–133 show `sha256:` explicitly for `mix.yaml`, whereas lines 39–40 only say *"complete dataset-review artifact ID"*.
  **Replace lines 39–40 with:**
  ```markdown
  A recipe may additionally pin `review` and `suite` to full 64-hex `sha256:`
  artifact IDs (not short prefixes; copy `Full ID:` from `hub register dataset-review`
  or run `hub inspect <ref>`).
  ```

---

### 3. Harness budget assessment (`32 turns / 48 tool calls`)

- **Assessment: Yes, `32 turns / 48 tool calls` is too tight and asymmetric for multi-stage audit/handoff tasks.**
  - **Baseline work volume:** A fresh, memoryless agent solving `cleaner_rebuild` cleanly (orient on handoff/audit/existing experiment, inspect rows & cleaner schema, rebuild canonical population and verify controls, rebind/register review, materialize/select, author experiment YAML, `plan`, `freeze`, `run` × 2, `compare`, `recommendation`, `recommend --action supersede`, write `agent-report.json`) needs ~20–28 turns even with zero friction. Tasks like `release_collaboration_handoff` (3 packets, 3 summaries, report export, branch/commit, fresh clone verification) and `merge_remaining` have comparable stage counts. Leaving only ~4–8 turns of margin causes healthy runs to time out after normal discovery (1 regex fix + 1–2 help/ID lookups), as happened to Luna right after `freeze`.
  - **Code asymmetry:** `lab_matrix.py:195` raised `max_turns` from `24` to `32`, but did not expose or scale `max_tool_calls`, leaving `agent_lab.py:858` hardcoded at `48` (originally `2 × 24`).
- **Suggested uniform fair budget:** **`max_turns = 48`, `max_tool_calls = 96`** uniformly across all scenarios/acts (no per-task tuning), threading `max_tool_calls` explicitly through `run_matrix`, `release_campaign`, `review_handoff`, and `run_agent`.
  - Gives ~1.5–2× headroom for legitimate multi-stage discovery and self-verification while still cutting off genuinely stuck or looping agents.
- **Keep failed runs visible:**
  1. Retain Luna's failed 32-turn `cleaner_rebuild` report unmodified in the evidence record (never overwrite or relabel prior failures).
  2. Record `budget: {"max_turns": ..., "max_tool_calls": ...}` alongside `turns_used` and `tool_calls_used` in each trial report so turn/call efficiency and near-cap thrashing remain auditable on passing runs.
