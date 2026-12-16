# Technical report data

**SIMULATION — CPU plumbing only. These scores are not model quality evidence.**

Start with `metrics.csv`, `training.csv` and `availability.csv`. `report.json` contains every exported table and the exact evidence and exporter pins.

`attempts.csv` preserves each expected trial, its denominator contribution and trace hashes without prompts or outputs. `data_records.csv`, `data_counts.csv` and `preparation.csv` describe bounded sample cleaning, selection and actual prepared token lengths. `consumption.csv` separates delivered from optimizer-committed occurrences; `lineage.csv` retains checkpoint parents and terminal attempts.

Training rows are cumulative within a same-lock resume chain and must not be summed together. Use unique committed occurrences or attempt-local lineage counters to account for ancestry exposure. `training_curve.csv` contains explicitly synthetic CPU curves where retained, never measured model loss. `observations.csv` retains per-row judge scores, exact-dedup families and fixture benchmark-overlap observations, separate from selection policy.

Each evaluation belongs to its own exact scientific protocol panel. Replica counts remain configuration, never extra samples. Do not pool unrelated panels, metrics or model checkpoints; all-language and per-language summaries overlap. A null JSON value, empty CSV cell or `--` in LaTeX means unavailable. The availability table names the missing evidence.

The `.tex` files are escaped table fragments. No TeX or scripts were executed. No raw text or private filesystem paths are included. Unrecognized free-form labels are hashed; the private review packet retains their originals and traces. Use its pinned comparison/evaluation IDs to inspect or repair them.

Reproduce with the pinned reporter implementation: `hub report COMPARISON... --output NEW_DIRECTORY`. Supply the same optional private packet to retain its packet binding. Output paths and clocks do not affect these files.

Structured data identity: `sha256:f9dee19975218cef8a4299e72cebdc6faf2f51b0fd247cccf2403259e480def1`
