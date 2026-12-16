# Gemini 4 Neon report guide review

Requested reasoning: high. Reviewed an isolated snapshot; the original response follows.

### Changed files and rationale

All edits are scoped to the three human documentation entrypoints in `/tmp/prelude-gemini-15-8_0bgmsv`, with no code changes, new files, or publication actions:

1. **`README.md`** (1 line)
   - Removed the stale `v2` label from `deterministic report tables (hub report)` in the *What is real vs. what is simulated* table so the top-level entrypoint stays accurate across schema v3 (and future R21 updates) without cluttering prose with schema version numbers.
   - Left the quick start, CPU-reference scope callout (linking to `docs/PROGRESS.md` and `docs/ACCEPTANCE_PLAN.md`), and five concepts untouched.

2. **`docs/REPORTS.md`**
   - Removed stale `v2` references from Section 1's heading, `--snapshot` comment, and backwards-compatibility bullet so the guide reflects current exports while noting that earlier report exports and review packets remain readable and verifiable without backfilling missing historical fields.
   - Added a short, clearly optional subsection (*Optional: try evaluation source pins and few-shot provenance*) after the normal workflow showing a minimal 5-line `preset: reference-report-v2` suite (`overrides: {fewshot: 1}`) registered with `hub register suite` and run via independent `hub evaluate ckpt:<ckpt-prefix> --suite suite:<suite-prefix>` (or `model:<model-prefix>`) followed by `hub report eval:<eval-prefix> --output ...`. Explicitly noted that changing a training experiment's `eval_suite` never silently updates prior decontamination scope—affected sources must be reselected with `--suite <new-suite>` before freezing—and pointed to `docs/EVIDENCE_CONTRACTS.md` for external source-pin authoring.
   - Updated the Section 2 export-directory table to cover the actual current CSVs (`decontamination_*.csv`, `evaluation_sources.csv`, `evaluation_population.csv`, `evaluation_fewshot.csv`, and raw loss numerator/denominator/timestamps on `training_curve.csv`) while intentionally **not** documenting R21 `context_diagnostics.csv` since `src/prelude_hub/reporting.py` does not export it yet.
   - Updated Rule 5's wording slightly (`optional provenance/metric capture tables`) so simulated provenance tables remain explicitly grouped with synthetic outputs.

3. **`docs/REFERENCE.md`** (1 bullet)
   - Updated the `docs/EVIDENCE_CONTRACTS.md` index description to mention raw per-step training curves, bounded exact decontamination scans, and evaluation source/few-shot provenance (`reference-report-v2`) so researchers looking for contract details can locate them directly.

### Verified locally

Verified the documented CLI syntax and behavior in temporary scratch directories under `/tmp/opencode/` (cleaned up afterward; temporary `.venv` removed from `/tmp/prelude-gemini-15-8_0bgmsv`):
- `uv run hub inspect --schema suite`, `uv run hub evaluate --help`, `uv run hub register --help`, `uv run hub report --help`
- `hub register suite suite-report.yaml` (`preset: reference-report-v2`, `overrides: {fewshot: 1}`) → `hub evaluate model:<id> --suite suite:<id>` → `hub report eval:<id> --output DIR` → `hub report --verify DIR` (confirmed `evaluation_sources.csv`, `evaluation_population.csv`, and `evaluation_fewshot.csv` are populated and verified)
- Confirmed `hub plan` fails closed with `DECONTAMINATION_SCOPE` and an actionable `--suite <new-suite>` reselection hint when an experiment's `eval_suite` changes without reselecting data.

### Usability blockers / non-blocking observations

- **No concrete usability blocker** found in the verified suite-registration, observational-evaluation, decontamination-scoping, or report-export CLI paths.
- **Minor non-blocking polish items** (for code/other-doc owners, not edited here):
  - `hub inspect --schema suite` displays only `preset: "reference-eu-screen-v1"` (and `docs/WORKFLOWS.md` line 180 mentions only `reference-eu-screen-v1`), though passing an unrecognized preset produces a clear error listing both `reference-eu-screen-v1` and `reference-report-v2`.
  - The generated `README.md` inside exported report directories (`src/prelude_hub/reporting.py`) does not yet mention the newer `decontamination_*.csv` and `evaluation_{sources,population,fewshot}.csv` tables.

Acceptance remains in progress and no replacement branch has been published.
