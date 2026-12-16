# Exporting and Reading Technical-Report Tables

`hub report` turns retained comparisons, independent evaluations, checkpoints, models, locks, decisions, or simulation release scopes into deterministic, sanitized CSV, JSON, and static LaTeX inputs for paper tables and plots—without rerunning training or hand-copying numbers.

For the underlying R01–R24 evidence audit, see [**docs/REPORT_REQUIREMENTS.md**](REPORT_REQUIREMENTS.md); for packaging and verifying the private execution closure behind a report, see [**docs/COLLABORATION.md**](COLLABORATION.md).

> **CPU simulation boundary:** `report.json` records `simulation: true` and `scientific_evidence: false`; CSV rows, typed metric estimators, synthetic telemetry/merges, and LaTeX comments all preserve simulation labels. Exporting a report never establishes real model quality, GPU cost, or release approval.

---

## 1. Export, snapshot, and verify a report

Pass one or more evidence roots—any mix of `compare:`, `eval:`, `ckpt:`, `model:`, `lock:`, `decision:`, retained data captures, or a `simulation/<line>/<release>/<stage>` scope—into a **new** output directory:

```bash
# Export from a simulation release scope, comparison, checkpoint, or independent evaluation
uv run hub --workspace "$WS" report \
  simulation/prelude/reference/sft \
  eval:<observational-eval-prefix> \
  --output /tmp/report-release \
  --packet "$WS/.hub/reviews/judge-ab"

# Multi-experiment report: repeat --packet for each covered comparison packet
uv run hub --workspace "$WS" report compare:<cmp-1> compare:<cmp-2> \
  --output /tmp/report-multi \
  --packet "$WS/.hub/reviews/exp-1" \
  --packet "$WS/.hub/reviews/exp-2"

# Regenerate the exact immutable roots, evaluation cohort, and scope selection of a prior export
# (if the prior export bound packets, pass the same repeated --packet paths so actual evidence is reverified)
uv run hub --workspace "$WS" report \
  --snapshot /tmp/report-release \
  --output /tmp/report-release-regen \
  --packet "$WS/.hub/reviews/judge-ab"

# Verify exported table bytes and manifest against report.json (run by itself)
uv run hub report --verify /tmp/report-release
```

- **Default scope export vs. `--snapshot`:** Re-running `hub report simulation/<line>/<release>/<stage>` intentionally discovers newer evaluations recorded on covered subjects. Use `hub report --snapshot PRIOR_EXPORT --output NEW_DIR` whenever you need to freeze and reproduce the prior export's exact immutable roots, `evaluation_snapshot`, and `scope_snapshot` (including both reconciled decision histories and which decision was current). If the prior export bound packets, omitting or altering `--packet` paths fails with `REPORT_SNAPSHOT_PACKETS`.
- **Backwards compatibility:** `hub report --verify` verifies prior report exports (including original v1 exports), and `hub review verify` verifies retained review packets; `--snapshot` supports snapshot-capable exports (schema v2 and later, not original v1). Missing historical capture fields stay unavailable rather than being backfilled.
- **Deterministic bytes:** Output directory paths and wall-clock timestamps do not affect exported file hashes.
- **Two separate checks:** `hub report --verify DIR` verifies manifest hashes, schema, and every rendered CSV/LaTeX/`README.md` byte against `report.json` (and intentionally returns `evidence_verified: false`). To verify underlying execution artifacts, hashes, and recomputed comparisons, verify each private packet with `hub review verify PRIVATE_PACKET` ([**docs/COLLABORATION.md**](COLLABORATION.md)).

### Optional: try evaluation source pins and few-shot provenance

The standard workflow above works without any extra suite authoring. To exercise bounded benchmark source pins, ordered few-shot rows, and CPU context diagnostics without touching a training experiment, register a small suite using `preset: reference-report-v2` and run an independent observational evaluation:

```yaml
# suite-report.yaml (synthetic CPU provenance; see docs/EVIDENCE_CONTRACTS.md for external pins)
schema_version: 1
name: reference-report
preset: reference-report-v2
overrides:
  fewshot: 1
```

```bash
uv run hub --workspace "$WS" register suite suite-report.yaml
uv run hub --workspace "$WS" evaluate ckpt:<ckpt-prefix> --suite suite:<suite-prefix>   # or model:<model-prefix>
uv run hub --workspace "$WS" report eval:<eval-prefix> --output /tmp/report-provenance
```

Registering a new suite never silently replaces an existing training experiment's decontamination scope: if you switch a training experiment to a new `eval_suite`, reselect affected sources with `--suite <new-suite>` before freezing.

---

## 2. What is in the export directory

Report exports exclude all prompts, source rows, completions, tool payloads, and private filesystem paths (unrecognized free-form labels are hashed; raw text and traces stay in the private review packet). Formula-leading CSV cells (`=`, `+`, `-`, `@`, etc.) are prefixed with `'`, while `report.json` retains exact strings. `.tex` files are escaped static `tabular` fragments; no TeX or scripts execute.

| Group | Files | What they contain |
|---|---|---|
| **Start here** | `README.md`, `manifest.json`, `report.json`, `metrics.csv`, `training.csv`, `availability.csv`, `metrics.tex`, `training.tex` | Overview with grouped availability summary by measure, SHA-256 manifest, full structured JSON (including `evaluation_snapshot` and `scope_snapshot`), primary metric/training summaries with human `model_home`/`experiment_label`/`arm` labels alongside IDs, static LaTeX tables, and full per-artifact R01–R24 gap ledger. |
| **Stage DAG, config, resources & decisions** | `selections.csv`, `lineage.csv`, `training_configuration.csv`, `execution_attempts.csv`, `allocation_timeline.csv`, `allocation_units.csv`, `merges.csv`, `training_curve.csv` | Root snapshots and reconciled decision histories, checkpoint/parent/run DAG, `submitted`/`resolved`/`effective`/`native` framework config receipts, process execution and requested/allocated/consumed resource units, weighted CPU merge coefficients/state IDs, and explicitly synthetic unsmoothed per-step curves (with raw loss numerator/denominator and step timestamps where captured). |
| **Data, mixes, spans & optional captures** | `sources.csv`, `data_records.csv`, `data_counts.csv`, `source_dimensions.csv`, `mixture_capacity.csv`, `source_exposure.csv`, `preparation.csv`, `preparation_spans.csv`, `observations.csv`, `consumption.csv`, plus `decontamination_*.csv`, `generation_*.csv` & `replacement_edges.csv` | Bounded source pins, cleaning/selection accounting, declared dimensions, weighted planned mix shares vs. per-source delivered/committed exposure, exact per-channel actual token spans (`format`, `system`, `user`, `tool`, `assistant_reasoning`, `assistant_answer`, `assistant_tool_call`), judge/dedup/decontam annotations, bounded normalized exact decontamination scans and benchmark provenance, occurrence-level consumption, and optional generation/replacement capture accounting ([`docs/REFERENCE.md`](REFERENCE.md)). |
| **Typed metrics, provenance, tools & estimators** | `evaluations.csv`, `evaluation_sources.csv`, `evaluation_population.csv`, `evaluation_fewshot.csv`, `attempts.csv`, `context_diagnostics.csv`, `tool_turns.csv`, `metric_observations.csv`, `metric_aggregates.csv`, `metric_differences.csv`, plus family tables (`classification_outcomes.csv`, `confusion_matrices.csv`, `pairwise_outcomes.csv`, `pairwise_rankings.csv`, `translation_statistics.csv`, `code_outcomes.csv`, `likelihood_candidates.csv`) | Protocol panels (`panel_id`), observational `subject_complete` labels, bounded evaluation source pins and ordered few-shot rows (when captured), every expected attempt + trace hashes, reference CPU BPE token/context, generator, unsupported-limit, and BOS/EOS diagnostics (when captured), optional isolated tool-turn validity/side-effect hashes, typed sufficient statistics by metric family, versioned pooled/per-language/language-macro reducers, seeded item-cluster bootstrap intervals, confusion matrices, regularized Bradley–Terry pairwise fits, and paired deltas for verified controlled comparisons only ([`docs/EVIDENCE_CONTRACTS.md`](EVIDENCE_CONTRACTS.md)). |

---

## 3. Six rules for reading the numbers safely

1. **Separate controlled comparisons from observational evaluations.**
   Every evaluation belongs to an exact protocol `panel_id` (excluding `serving_replicas`). Independent `hub evaluate` runs record `evaluation_mode: observational` and **never** appear in `metric_differences.csv`—only verified controlled comparisons create paired deltas (with direction following actual arm binding regardless of `hub compare` argument order). Never pool across different `evaluation_id`s, `panel_id`s, tasks, modes, or metrics.
2. **Never sum overlapping language aggregations.**
   `metrics.csv` and `metrics.tex` emit both an all-language summary row (`all languages` in `.tex`, empty `language` in CSV, `null` in JSON) and separate per-language rows. In `metric_aggregates.csv`, `pooled_items`, `per_language`, and `language_macro` rows are also separate—never add them together.
3. **Respect denominators, intervals, and ranking definitions.**
   Primary `metrics.csv` uses the frozen expected denominator (`items × samples_per_item × (retries_per_sample + 1)`); failed/rejected attempts keep `score: null` and contribute `0.0`. In `metric_aggregates.csv` and `metric_differences.csv`, seeded item-cluster percentile intervals require ≥2 valid items (`singleton` cohorts have no interval), and `pairwise_rankings.csv` fits a declared regularized Bradley–Terry model—not online Elo updates.
4. **Separate capacity from committed exposure—and never sum resume rows.**
   `training.csv` reports **cumulative** checkpoint totals within a same-lock resume chain; never sum resume rows together. Distinguish weighted planned mix shares (`mixture_capacity.csv`) from delivered/committed training exposure (`source_exposure.csv`, `consumption.csv`). Pass ratios divide by bounded selected capacity, not full-corpus epochs.
5. **Keep synthetic labels visible.**
   `training_curve.csv`, `merges.csv`, `training_configuration.csv`, `execution_attempts.csv`, and optional provenance/metric capture tables all carry `simulation: true` on CPU shims. They validate report capture contracts and table generation—never real model loss, packing numerics, or GPU compute cost.
6. **Unavailable never means zero.**
   In measurements, `null` (JSON), an empty cell (CSV), or `unavailable`/`--` (LaTeX) means **unavailable**, whereas numeric `0` remains zero. Check `availability.csv` to distinguish `missing_capture_contract` (older schema lacking spans/dimensions/metric facts) from `measurement_not_observed` (e.g., checkpoint-granularity run without row commitment) and genuinely unavailable GPU telemetry.
