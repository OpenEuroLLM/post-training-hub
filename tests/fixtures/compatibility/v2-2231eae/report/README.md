# Technical report data

**SIMULATION — CPU workflow evidence, not model quality.**

Start with metrics.csv, training.csv and availability.csv. Human release, experiment and arm labels accompany immutable IDs. All-language and per-language rows overlap; do not sum them. Empty values mean unavailable, never zero.

metric_observations.csv and the family-specific tables preserve classification, pairwise, translation, harness and likelihood facts. metric_aggregates.csv identifies recipes, cohorts, denominators and seeded item-cluster intervals; singleton cohorts have no interval. Language macros and pooled item means are separate. metric_differences.csv contains only verified controlled comparisons. Observational evaluations do not establish a treatment effect. Pairwise ratings identify their Bradley–Terry recipe; they are not Elo updates.

source_dimensions.csv, mixture_capacity.csv, source_exposure.csv and preparation_spans.csv distinguish typed declarations, planned weighted schedules, committed occurrences and actual token spans. Synthetic loss curves and execution receipts are not measured GPU cost. Training totals are cumulative within a resume chain; count unique committed occurrences for ancestry exposure. merges.csv retains coefficients and simulated model-state identity separately from optimizer state.

selections.csv records immutable root snapshots and decision histories. Local recommendations remain proposals; reviewed Git records establish team acceptance. No raw prompts, answers or private paths are exported. Reproduce using the pinned reporter and the exact selections in report.json.

tool_turns.csv retains validity, constraints, invocation outcomes and side-effect hashes for the optional isolated CPU tool profile. allocation_timeline.csv and allocation_units.csv keep requested, allocated and consumed units separate. Unknown reservation remains unavailable.

## Availability

- **allocated_resource_units** (unavailable; 4 affected subjects): The local process reserved no known hardware allocation; scheduler reservation remains unknown.
- **cleaning_selection_accounting** (available; 1 affected subjects): Bounded sample records reconcile cleaning and selection; rejection reasons may overlap.
- **component_task_dimensions** (unavailable; 2 affected subjects): Some retained rows have no explicit typed source-component or training-task declaration; arbitrary metadata is not inferred.
- **compute_accounting** (partial; 1 affected subjects): Typed requested/allocated/consumed units and scheduler timestamps separate actual local wall-time observations from synthetic scheduler fixtures; measured GPU allocation/utilization/cost remains unavailable.
- **context_diagnostics** (partial; 1 affected subjects): Budget/finish/empty-final diagnostics exist; fixture word counts do not qualify actual context positions or BOS/EOS behavior.
- **decontamination** (partial; 1 affected subjects): Selection retains fixture overlap rejections; fixture exact matching does not qualify real benchmark contamination coverage.
- **detected_source_language** (unavailable; 2 affected subjects): Declared/requested language does not establish detected content language.
- **detected_trace_language** (unavailable; 2 affected subjects): Requested item language is retained; generated-language detection was not performed.
- **effective_training_configuration** (available; 1 affected subjects): Submitted/resolved/effective/native parameter receipts retain explicit learning rate, batching, sequence and packing requests. Translation is CPU qualified; actual distributed/GPU behavior needs its real adapter.
- **generation_judging_mix** (partial; 1 affected subjects): Optional bounded generation capture retains pinned producer, every candidate, scan partition, eligible and delivered occurrence counts. Full upstream populations and unmeasured near-dedup remain unavailable.
- **latency_throughput_energy** (unavailable; 2 affected subjects): No measured GPU timing, throughput, memory or energy telemetry is retained.
- **likelihood_calibration** (available; 1 affected subjects): Complete candidate likelihood vectors retain sum/mean normalization, stable score normalization, explicit tie/prior policy, NLL, Brier and declared-bin calibration; missing vectors block cohort losses.
- **loss_learning_rate_curves** (partial; 1 affected subjects): Optional step curves are explicitly synthetic CPU observations. Missing historical telemetry and actual model losses stay unavailable.
- **measured_training_loss** (unavailable; 2 affected subjects): CPU telemetry is a synthetic reference curve without a model forward pass; actual model loss remains unavailable.
- **metric_reducers** (available; 1 affected subjects): Versioned micro and language-macro reducers retain class, corpus, pairwise, harness and likelihood denominators.
- **mixture_exposure** (available; 1 affected subjects): Versioned multi-source mix members/weights, per-source weighted prepared capacity and actual delivered/committed exposure remain distinct; original full-corpus epochs are not inferred.
- **mode_retention_effects** (partial; 1 affected subjects): Controlled comparisons remain separate and observed reasoning is explicit; cross-mode causal claims require a matched design.
- **model_token_lengths** (unavailable; 2 affected subjects): Evaluation counts are CPU fixture whitespace counts, not tokens from a model tokenizer.
- **original_corpus_totals** (unavailable; 2 affected subjects): Only the retained bounded sample was processed; sample counts are not original corpus sizes.
- **original_pool_epochs** (unavailable; 2 affected subjects): Prepared-example and token passes use selected sample capacity; original cleaned-corpus epochs are unavailable.
- **pairwise_judges** (available; 1 affected subjects): Opponent identities, answer order, ties/invalid outcomes, bias slices and connected-panel regularized Bradley–Terry fits retain explicit recipes.
- **per_item_evaluation** (available; 1 affected subjects): Every retained fixture attempt preserves item/task/language/sample/retry/status, scalar score and private trace hashes.
- **preselection_token_capacity** (unavailable; 2 affected subjects): Raw and rejected source rows have no retained prepared-token counts; selected preparation counts cannot stand in for them.
- **protocol_panels** (partial; 1 affected subjects): Exact retained protocols define separate panels; upstream model/task dataset qualification remains an adapter capability.
- **reasoning_language_lengths** (partial; 1 affected subjects): Actual CPU-tokenizer span offsets and loss-mask counts retain per-channel reasoning/answer lengths. Declared prompt/trace/answer languages remain separate from measured language detection.
- **replacement_transformations** (partial; 1 affected subjects): Optional transformation capture retains source row edges, actual before/after preparation and gross token additions/removals; absent historical captures remain unknown.
- **row_variant_occurrence_units** (available; 1 affected subjects): Source rows, selected rows, prepared variants and delivered/committed occurrences remain distinct.
- **safety_confusion_matrices** (available; 1 affected subjects): Typed expected/observed classes retain confusion matrices, macro-F1 and class denominators; actual safety labels require an appropriate producing suite.
- **source_component_inventory** (partial; 1 affected subjects): Pinned source versions, typed row-to-component/task declarations and separately attested license/review evidence are retained; missing historical declarations remain explicit.
- **stage_dag** (available; 1 affected subjects): Stage DAGs retain native/fork/resume state and worker-produced weighted merge coefficients, ordered parent states and simulated merged-model identity; no real tensor numerics are claimed.
- **table_regeneration** (available; 1 affected subjects): Exact evidence/exporter pins and granular deterministic JSON/CSV/LaTeX outputs support offline table regeneration.
- **tool_execution** (unavailable; 2 affected subjects): No optional tool profile was captured; tool text alone cannot establish successful invocation or side effects.
- **tool_multi_turn_correctness** (partial; 1 affected subjects): Optional reference-tools-v1 captures actual isolated CPU invocations, per-turn validity and active constraints, timeouts, resource failures and side effects; real model tool-use quality is unmeasured.
- **translation_code_estimators** (available; 1 affected subjects): Corpus clipped n-gram/length statistics, explicit BLEU variant and retry-aware independent-sample pass@k are implemented.
- **typed_metric_capture** (available; 2 affected subjects): Versioned sufficient statistics and reducers are retained; this simulation exercises capture and estimators, not model quality.
- **typed_source_dimensions** (missing_capture_contract; 2 affected subjects): Some retained rows lack explicit dimensions: answer_language, component, prompt_language, reasoning_language, task. Arbitrary metadata is not inferred.
- **uncertainty** (available; 1 affected subjects): Seeded item-cluster percentile intervals and paired deltas are available where at least two items have defined primary metrics; independent-run variation is separate.

Full per-artifact gap records remain in availability.csv.

Structured data identity: `sha256:97178db4f79c64631a8db5e39d81526649683b1be479a067108fbd6f2ad3da65`
