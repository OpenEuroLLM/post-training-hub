# Gemini 4 Neon context guide follow-up

Requested reasoning: high. Original response follows. The applied compatibility sentence corrects one command attribution: review packets use `hub review verify`, not `hub report --verify`.

### Edited files

Refreshed `docs/REPORTS.md`, `docs/REFERENCE.md`, `docs/WORKFLOWS.md`, `docs/EVIDENCE_CONTRACTS.md`, `src/prelude_hub/reporting.py`, and `src/prelude_hub/cli.py`, then made three minimal documentation updates (no code edits or publication):

1. **`docs/REPORTS.md`**
   - **Line 41 (`Backwards compatibility` bullet):** Clarified without cluttering the command block above that `hub report --verify` reads and verifies all prior report exports (including original v1 exports) and review packets, whereas `--snapshot` supports snapshot-capable exports (schema v2 and later, not original v1).
   - **Line 47 (Optional `reference-report-v2` subsection):** Added brief mention that the preset also exercises CPU context diagnostics automatically.
   - **Line 77 (Section 2 export table):** Added `context_diagnostics.csv` with a concise human description (`reference CPU BPE token/context, generator, unsupported-limit, and BOS/EOS diagnostics (when captured)`), leaving schema details in `docs/EVIDENCE_CONTRACTS.md`.

2. **`docs/REFERENCE.md`**
   - **Line 10 (`docs/EVIDENCE_CONTRACTS.md` index bullet):** Appended `and CPU context diagnostics` so readers can locate the R21 contract from the reference index.

3. **`docs/WORKFLOWS.md`**
   - **Line 180 (`Suites` bullet):** Mentioned optional `preset: reference-report-v2` alongside the default `preset: reference-eu-screen-v1`, linking to `docs/REPORTS.md`.

### Exact proposed sentence for generated report v3 `README.md`

To keep historical v1 and v2 report renderings byte-identical in `src/prelude_hub/reporting.py`, gate this single paragraph/sentence strictly on `report["schema_version"] == 3` immediately before `"## Availability\n\n"`:

```text
decontamination_*.csv, evaluation_sources.csv, evaluation_population.csv, evaluation_fewshot.csv and context_diagnostics.csv retain bounded exact-scan provenance, evaluation source/few-shot pins and reference CPU tokenization/context diagnostics where captured, without exporting raw text or claiming real model capability.
```

Acceptance remains in progress and no replacement branch has been published.
