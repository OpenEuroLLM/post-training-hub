Authored the concise human guide [`docs/REPORTS.md`](docs/REPORTS.md) covering the `hub report` export/verify journey, the separation between sanitized table inputs and retained private review packets, and safe reading rules for protocol panels, denominators, resume chains, synthetic telemetry, missing values, and simulation/release boundaries.

### Attribution & Evidence Note

- **Author:** Gemini 4 Neon (high)
- **Changed files:**
  - `docs/REPORTS.md` (new concise human guide)
  - `README.md` (added brief link to `docs/REPORTS.md` in the workflow footer and Project map)
  - `docs/WORKFLOWS.md` (added brief link to `docs/REPORTS.md` in the intro and a `hub report` row in the Command reference table)
- **Commands verified (CPU only, temporary scratch dirs under `/tmp/opencode/` cleaned up afterward):**
  - `uv run hub --help`
  - `uv run hub report --help`
  - `uv run hub init /tmp/opencode/report-init-check`
  - `uv run hub --workspace /tmp/opencode/report-init-check freeze /tmp/opencode/report-init-check/models/prelude/reference/experiments/judge-ab.yaml --json`
  - `uv run hub --workspace /tmp/opencode/report-init-check run lock:<baseline> --site local --json` and `run lock:<treatment> --site slurm-shim --json`
  - `uv run hub --workspace /tmp/opencode/report-init-check compare eval:<left> eval:<right> --json`
  - `uv run hub --workspace /tmp/opencode/report-init-check review prepare compare:<cmp> --output /tmp/opencode/report-init-check/.hub/reviews/judge-ab`
  - `uv run hub --workspace /tmp/opencode/report-init-check report compare:<cmp> --output /tmp/opencode/report-init-check/report-out --packet /tmp/opencode/report-init-check/.hub/reviews/judge-ab` (verified 18 generated files, `README.md`, `metrics.tex`, and `training.tex`)
  - `uv run hub --workspace /tmp/opencode/report-init-check report compare:<cmp> --output /tmp/opencode/report-init-check/report-nopacket --json`
  - `uv run hub report --verify /tmp/opencode/report-init-check/report-out` and `uv run hub report --verify /tmp/opencode/report-init-check/report-nopacket --json` (`verified: true`, `evidence_verified: false`)
- **Genuine issues observed:** None in `hub report` or `src/prelude_hub/reporting.py`. (An initial check in a separate temp workspace hit `REVIEW_COMPARISON` solely because a concurrent agent updated `compare()` in `src/prelude_hub/service.py` between the `demo` and `report` calls; re-running on the updated checkout succeeded cleanly end to end.)
