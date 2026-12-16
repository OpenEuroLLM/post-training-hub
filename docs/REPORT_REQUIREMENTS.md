# Evidence needed for technical reports

The report export should make tables and plots a mechanical projection of retained
evidence. A missing measurement stays missing; a CPU simulation stays a simulation.
The export must not recreate historical results from the draft or infer runtime
facts from the requested configuration.

This is a requirements audit of the supplied D4.1 technical-report draft, identified
by archive SHA-256
`f6642c1221fc503f6a2144cbc5c6fb42e05066c7ac352578b777788b3ab3ff81`.
Only selected text members were read with an archive reader. No TeX, scripts or
notebooks from the archive were executed. The archive, its prose and its result
values are not part of this repository. Member names and labels below identify
the evidence motivating a requirement; draft claims are not verified results.

## Which draft content is active

`main.tex` includes `posttraining_revised.tex` and `evaluation.tex`.
The former includes `posttraining_stages_revised.tex`; the latter includes
`evaluation_post-train_revised.tex`. The active appendices include
`appendix_instruction-evals.tex` and `appendix_eval_framework.tex`.

The original `posttraining.tex` and `evaluation_post-train.tex` are inactive.
In particular, the original post-training chapter's Propella composition,
language, reasoning-length and decontamination figures describe an earlier
mixture. They are useful requirements for future analysis, not evidence about
the active mixture. Comments in the revised chapter also identify unfinished
analysis; commented text is not an active report result.

`data.tex` mainly concerns pretraining. Its contamination and multilingual
accounting provide reusable requirements, but its population counts and methods
cannot be transferred to the post-training pipeline.

## Reading the implementation map

Paths such as `selection.preparation.receipt.input_tokens` mean fields in an
artifact's **payload**, not filenames. `bundle` refers to an evaluation payload's
`bundle`. A field marked **derive** can be computed from retained, validated
inputs. **Extend** means the current schema lacks the required measurement;
the exporter must expose an availability reason until the producing adapter
gains a versioned contract. These are capture capabilities, not claims that the
bounded samples establish population-level scientific results.

Relevant implementations are [data](../src/prelude_hub/data.py),
[preparation](../src/prelude_hub/preparation.py),
[training](../src/prelude_hub/training.py),
[evaluation](../src/prelude_hub/evaluation.py),
[service orchestration](../src/prelude_hub/service.py),
[execution](../src/prelude_hub/execution.py),
[lineage](../src/prelude_hub/lineage.py), and
[admission](../src/prelude_hub/admission.py).

## Data and post-training requirements

| ID | Required table, plot or supported claim | Draft citation | Retained fields and remaining gap |
| --- | --- | --- | --- |
| R01 | Source/component inventory: immutable version, content type, language scope, effective license and review outcome | `posttraining_revised.tex`, `tab:posttraining-sources-revised` | Typed canonical `dimensions` bind component/task and language declarations to source metadata or explicit constants; report `source_dimensions` retains that basis. Source/component licenses and admission are separate attested evidence. Missing historical dimensions remain explicit gaps. |
| R02 | Domain/language mix through generation, judging and deduplication; each pass/drop rate has its own denominator | `posttraining_revised.tex`, `tab:dist_euromultisynth-revised` | Optional data_generation v1 binds producer model/weights/prompt, every candidate attempt, explicit scan partitions, eligible candidates and delivered occurrences. Counts are independently rederived over retained bounded candidates. Missing upstream populations and near-dedup remain unknown. |
| R03 | Before/after cleaning by source, component, language and task, with reasons and sampled-population boundaries | `posttraining_revised.tex`, `tab:posttraining-cleaning-revised` and `post-training-filtering-revised` | `source.selected_rows`, `source.provenance.sampling`; `canonical.cleaning.{recipe,policy,input_count,selected_count,rejected_count}`, `canonical.rejected[].{record_id,reasons,record}`; selection accounting above. **Derive:** language counts from both accepted and rejected canonical records. Reason counts can overlap; their sum is not the number of rejected rows. Sampling, cleaning, selection and expansion need separate rows. |
| R04 | Scanned documents, unique selected documents, prepared variants and training occurrences are distinct units | `posttraining_revised.tex`, `post-training-filtering-revised` and `post-training-stage1-revised` | Rows, prepared variants and delivery/commitment occurrences remain separate. Generation captures count attempts and unique candidates separately from repeated delivery. Transformation edges preserve before/after row membership rather than treating replacement as a fresh unknown population. |
| R05 | Source/language/branch mixture shares, effective epochs and actual supervised exposure | `posttraining_revised.tex`, `tab:sft-stage1-mixture-revised`, `tab:sft-stage2-mixtures-revised`, `fig:sft-mixtures-revised` | Versioned mix members and weights retain per-source prepared capacity; `source_exposure` joins delivered/committed occurrences to their actual source. Resume ancestry counts unique occurrence IDs. Bounded capacity and scheduled exposure do not establish full-corpus epochs. |
| R06 | Reasoning/no-reasoning shares, language of prompt/trace/answer and length distributions | `posttraining_revised.tex`, `post-training-sft-revised`; inactive `posttraining.tex`, `fig:prelude-retained-reasoning-lengths`, `fig:propella-dolci-language-distribution` | Preparation v2 retains exact CPU-tokenizer channel spans and loss-mask counts. Prompt/trace/answer language declarations remain separate from detected language. Real-model token lengths and missing historical spans remain explicit gaps. |
| R07 | Decontamination coverage and removals by source, benchmark, split and language; unknown coverage stays visible | `posttraining_revised.tex`, `sub:context_length_extension-revised`; `data.tex`, `subsec:data-decontamination`, `tab:decont-results-prelude`; inactive `posttraining.tex`, `tab:decontamination-removals` | Optional annotation `scan_evidence` v1 retains canonical/sidecar/suite pins, exact matcher and normalization, complete scanned-row coverage and matched benchmark-item hashes. Protocol v2 supplies validated benchmark source revision/configuration/split; older suites retain an explicit upstream-provenance gap. The four decontamination tables independently reproduce whole-normalized-conversation equality against retained benchmark prompts. This detector declares no tokenizer or n-gram/fuzzy capability; those require a separately versioned producer. Bounded exact matches cannot establish the draft's broader contamination claims. |
| R08 | Transformations and replacements reconcile their input/output population and token changes | `posttraining_revised.tex`, `post-training-stage2-revised`, `tab:sft-stage2-mixtures-revised` | Optional data_transformation v1 retains before/after canonicals, explicit retain/replace/add/remove edges, actual preparation policy/receipts and per-edge pre/post token capacities plus gross additions/removals. Full-corpus changes cannot be inferred from bounded captures. |
| R09 | Stage DAG, fresh/resume/fork semantics, exposure across ancestors and merge ancestry | `posttraining_stages_revised.tex`, `fig:prelude-stages-revised`; `posttraining_revised.tex`, `post-training-stage2-revised`, `eq:sft-merge-revised` | Native checkpoint ancestry and weighted merge request/receipt retain normalized coefficients, ordered parent state IDs and simulated model-state identity. Weighted merges have no optimizer state and require a weights-only fork. Legacy ancestry-only merges cannot supply runnable model state. |
| R10 | Training configuration per stage: optimizer, LR schedule, context/RoPE, batch, masks, precision, kernels and parallelism | `posttraining_revised.tex`, `tab:ctxext-config-revised`, `tab:sft-config-revised` | Training result configuration receipts retain submitted, resolved, native and effective settings. The CPU adapters must validate native read-back against resolved intent; real distributed/GPU behavior remains unqualified. |
| R11 | Loss/LR curves with exact step and token axes, stage boundaries and stated smoothing | `posttraining_revised.tex`, `fig:ctxext-loss-revised`, `fig:sft-loss-curves-revised` | Optional `run.training.telemetry` v2 retains `simulation`, `optimizer`, `loss_definition`, `units`, `smoothing: {method: none}`, a declared observation clock and one row per committed step. Raw loss numerator/denominator binds that step's exact supervised-token count; timezone-aware timestamps must increase. `training_curve.csv` exports these facts alongside step, attempt-local token counters, loss and LR. The worker's clock and curve are explicitly synthetic. Historical telemetry v1 keeps its semantics and exports null new fields; absent telemetry stays absent. Partial/resume and independent packet-only reproduction are tested. Qualify a real producer before claiming measured model loss. Join lineage for cumulative token axes; retain any display-smoothing recipe. Different mixture losses are not direct model-quality comparisons. |
| R12 | Compute table by site and hardware unit, elapsed time, retries and allocated versus consumed resources | `posttraining_revised.tex`, `tab:ctxext-gpuhours-revised`; `data.tex`, Decontamination Processing | Execution receipt v2 carries allocation v1: explicit requested/allocated/consumed units, hardware identity, separate timestamps and retry links. Local observer measures process wall time only; reservation stays unknown. Optional simulated scheduler producer exercises device/die/cost tables without GPUs. See EVIDENCE_CONTRACTS.md. |

## Evaluation requirements

| ID | Required table, plot or supported claim | Draft citation | Retained fields and remaining gap |
| --- | --- | --- | --- |
| R13 | Per-item results grouped by checkpoint, task, language, mode, configuration and repeat, retaining failed attempts | `evaluation_post-train_revised.tex`, `tab:prelude-judgearena`, `tab:prelude-nonthink`, `tab:prelude-thinking` | `bundle.{checkpoint_id,lock_id,data_build,simulation}`; `effective.protocol`; `attempts[].{attempt_id,item_id,task,language,sample,retry,seed,status,finish_reason,token_counts,verdict,score,error}`. Full local evidence includes rendered input, raw output, channels and hashes. **Derive:** expected/present/scored/failed/rejected/truncated counters. Failed attempts contribute according to the frozen denominator; omission from the scored subset must not improve the mean. |
| R14 | Exact task/population and execution identity, with incompatibilities and missing cells visible | `evaluation_post-train_revised.tex`, `fig:prelude-ruler-instruct`, `tab:prelude-nonthink`; `appendix_eval_framework.tex`, `efsec:harness_audit`, `efapp:versiondrift` | Protocol `suite`, `items`, `metrics`, `adapter`, `code_revision`, `runtime_revision`, `fewshot`, tokenizer/template, budgets, stops and sampling, retained in submitted/resolved/effective layers. Protocol v2 adds typed population_provenance: immutable repository/revision/configuration/split pins, independently recomputed bounded source digests, exact item prompt/reference hashes and ordered retained few-shot rows. The reference-report-v2 suite exercises this capture with explicitly synthetic sources; older v1 protocols retain unavailable provenance. Likelihood evidence retains option order/normalization and BOS; checkpoint ancestry retains state identity. Upstream model capability qualification remains separate. Existing strict comparisons reject changed protocols; a broader report must separate incompatible cells rather than force them into a causal comparison. |
| R15 | Correct metric aggregation, denominators, directions and units; language macro means differ from pooled micro scores | `evaluation_post-train_revised.tex`, `fig:prelude-fluency`, `tab:prelude-safety`, `fig:prelude-reasoning` | Evaluation bundle v2 metric facts and versioned recipes cover confusion, corpus, pairwise, harness and likelihood estimators. Every recipe reduces retry zero once per item/sample; all attempts remain in failure counts. Micro/per-language/language-macro means and units remain separate. |
| R16 | Uncertainty and paired differences with a reproducible estimator and clear sampling unit | `evaluation_post-train_revised.tex`, `fig:prelude-elo`; `evaluation.tex`, `fig:retention`, `sub:shortctx_retention` | Seeded item-cluster percentile bootstrap retains cohort, sample unit, replicate count and confidence. Paired deltas require exact keys/strata and explicitly use treatment minus baseline. Undefined metrics and insufficient items have no interval. Nonprimary rows claim no bootstrap. |
| R17 | Pairwise judges, win rates, Elo/Bradley–Terry fits and position-bias diagnostics | `evaluation_post-train_revised.tex`, `fig:prelude-elo`, `fig:prelude-marena`, `fig:prelude-fluency`; `evaluation.tex`, `subsub:judgearena` | Typed candidate/opponent identities, response hashes, answer order, tie/invalid outcomes and judge/rubric/panel pins feed connected regularized Bradley–Terry fits. Candidates bind evaluated checkpoints; report-wide fits pool matching panels/recipes only. Disconnected/nonconverged panels stay explicit; no Elo claim. |
| R18 | Safety confusion matrices and multilingual paired-request analysis | `evaluation_post-train_revised.tex`, `tab:prelude-safety`, `fig:prelude-guard-errors`; `appendix_instruction-evals.tex`, `fig:prelude-eu-guard` | Safety classification facts retain expected/observed labels, translation-family/review and subgroup. Unknown predictions stay separate. Exact false-refusal/compliance rates become unavailable with unknown labels; expected-class lower/upper bounds and unknown rates remain. Optional reference-safety-code suite exercises the full CPU path. |
| R19 | Multi-turn constraints, tool-use correctness and execution side effects | `evaluation_post-train_revised.tex`, Instruction following and tool use; `appendix_instruction-evals.tex`, `tab:prelude-multi-if` | Optional reference-tools-v1 uses actual isolated no-network CPU subprocesses. Turn records bind raw/tool generation, active constraints, parse/schema/AST validity, invocation status, timeout/resource failures and pre/post state hashes. Replay preserves side effects without rerunning them; changed calls require regeneration. |
| R20 | Translation direction/granularity, candidate-likelihood scoring and repeated reasoning/code evaluation | `evaluation_post-train_revised.tex`, `fig:prelude-mt`, `fig:prelude-lfbx`, `tab:prelude-thinking` | Corpus clipped n-gram/length facts, translation direction/granularity, candidate likelihood vectors and independent-sample code outcomes are retained. Optional safety/code suite exercises harness pass@k end to end. Synthetic harness facts do not qualify real generated-code execution. |
| R21 | Nominal versus actual context, prompt/scorer diagnostic variants and premature stopping | `evaluation.tex`, `sub:long_context_evaluations`, `fig:ruler-groups`, `fig:oneruler`; `evaluation_post-train_revised.tex`, `fig:prelude-ruler-instruct` | Optional context_evidence v1 binds every attempt to actual CPU byte-BPE token IDs, tokenizer fingerprint/configured limit, declared reference position budget, typed nominal input/output lengths and units, generator identity/seed/variant, needle token placement, BOS/EOS policy and derived EOS-first observation. The reference-report-v2 producer captures fixed-text requests; a bounded seeded fixed-token/needle generator exercises alternate controls. Unsupported requests retain failed attempts and unavailable measurements. Repairs preserve generation facts, rebinding only protocol identity. Report v3 exports typed scalars/digests in context_diagnostics; all text/tokens remain private. Historical producers remain explicitly unavailable. These CPU facts do not establish upstream tokenizer or real model context capability. |
| R22 | Short-context retention, observed effects of mode and formatting, and attribution limits | `evaluation.tex`, `sub:shortctx_retention`; `evaluation_post-train_revised.tex`, `fig:prelude-elo`, `tab:prelude-nonthink` | Existing protocol equality, controlled-difference checks, training budgets, paired attempts and retained extraction/rejudge repairs support strict paired evidence. Release snapshots collect cross-stage observations in separate protocol panels; only eligible matched pairs yield controlled differences. Requested no-thinking mode does not prove the output complied; reasoning leakage requires a qualified diagnostic. A task-set, checkpoint-family or prompt change must stay visible when discussing apparent improvements. |
| R23 | Checkpoint progress plots and independent regeneration of every table | `evaluation.tex`, `fig:continuous-eval`, `fig:live-dashboard`; `appendix_eval_framework.tex`, `efapp:repro` | Report v2 binds immutable root selections plus exact included evaluation_snapshot IDs in both structured data and manifest. Snapshot regeneration ignores later store observations and local decisions. Deterministic CSV/JSON/TeX and private packet pins support independent byte verification. |
| R24 | Optional likelihood, calibration and abstention analyses remain reconstructable | `appendix_eval_framework.tex`, `efsec:metrics`, `efsec:efunique`, `efsec:idk`, `efsec:bayesian_audit` | Likelihood candidates retain option order, log-likelihood, length, target, BOS and normalization. Ties use first option; optional priors are retained but explicitly not applied. Mean-normalized distributions have score-normalized units. Missing first-attempt vectors make whole-cohort losses/calibration unavailable; byte-cost and abstention remain unimplemented capabilities. |

## Small reusable reporting contract

Keep the user interface to one command for pinned comparisons or observational release snapshots, followed by
ordinary CSV/JSON/LaTeX consumption. Reporting must read the same validated
closure used for independent review. It should not call a model, rerun training,
fetch a dataset, mutate a recommendation or ask users to hand-copy measurements.
The initial export is a CPU workflow report, not a regenerated historical D4.1.

The required logical tables are below. File names and renderer layout may evolve;
the exporter should version its manifest and publish exact columns and types.

1. **Manifest:** report schema/version, input comparison/lock/run/evaluation IDs,
   code/dependency/exporter identity, protocol digest, simulation/qualification,
   file hashes, row counts, counting/aggregation rules and availability records.
   Every output table and figure must identify its report and qualification.
2. **Data stages:** source/population/selection identity, arm, stage, language
   basis, unit, input/retained/rejected counts and reason. Prefix variants,
   replacement changes and selected occurrences use separate units. Unknown
   component/task/language stays unknown; named source metadata is not guessed.
3. **Training budgets and exposure:** planned versus committed steps, input and
   supervised tokens, prepared capacity, granularity, checkpoint ancestry and
   occurrence counts where available. Attach tokenizer/template/mask identity.
4. **Evaluation attempts:** stable hashed item identity, task/language identity,
   checkpoint/arm/protocol, sample/retry/seed, status, finish reason, token counts,
   score and retained trace hashes. Source text, prompts, completions, tool payloads
   and free-form errors remain in the private closure.
5. **Evaluation aggregates:** one metric/cohort/mode/configuration per row, explicit
   numerator/denominator and reducer, expected/present/scored/error counts, value
   and units; paired deltas only under verified comparability. Uncertainty remains
   unavailable unless a versioned estimator can regenerate it from retained data.
6. **Availability:** requirement ID, available/partial/unavailable/not-applicable,
   producing artifact or missing capability, reason and qualification. Empty CSV
   fields and LaTeX dashes mean unavailable; numeric zero remains zero. A reason
   must distinguish unsupported mode/length, absent measurement, failure and an
   intentionally omitted cohort.

Export only a reviewed allowlist of scalar fields and generated identifiers.
Arbitrary source/task names, free-form metadata, local paths, reviewer narratives,
credentials and human rationales are not automatically public just because they
occur in an artifact. A local private label map can preserve readability without
copying those strings into a committable table. Preserve CSV formula safety and
escape LaTeX independently. Exporting locally does not authorize publication.

The first exporter should materialize the observations already present, include
explicit availability rows for R01–R24, and supply machine-readable plot inputs.
See [optional evidence contracts](EVIDENCE_CONTRACTS.md) for implemented metric, tool and allocation schemas. Additional capture should be optional versioned adapter capabilities, not a large
new mandatory configuration file. Schemas must reject missing required facts;
new receipt versions must preserve the original raw evidence and migration history.

## Acceptance checks for reporting

These are reporting acceptance requirements, not a statement that all tests have
already passed. The exporter implementation owns their executable verification.

- Export the same retained comparison twice: JSON/CSV/LaTeX bytes and declared
  hashes match. Changing accepted immutable repairs changes the relevant evidence
  identity and derived tables. Missing/corrupt inputs prevent verified export.
- Recompute every aggregate from exported attempts using the declared denominator;
  exercise failed, rejected, truncated, repeated and retried attempts. No successful
  subset silently replaces the expected population; serving replicas add no samples.
- Reconcile input = retained + rejected at each filtering stage, account for
  overlapping rejection reasons, and keep selection/expansion separate. Show unknown
  language rather than inventing detection. Test prefix variants and repetition.
- Reconcile committed exposure after a partial run and resume; traverse a fork/merge
  DAG with a shared ancestor once. Checkpoint-only receipts produce no row-level
  exposure claim. Prepared capacity is not committed consumption.
- Export source, component, language and task axes only when bound to evidence;
  missing typed metadata becomes a documented gap. A tiny sample has no inferred
  full-dataset denominator or quality qualification.
- Refuse incompatible controlled comparisons; for a future multi-protocol report,
  keep mode/task-set/population mismatches and unsupported cells visible. Do not
  create Elo, confidence intervals, safety F1, corpus translation metrics or GPU
  costs from insufficient scalar data.
- Test hostile labels, spreadsheet formulas and TeX metacharacters; generated
  committable files contain no raw samples, local paths or free-form trace text.
  The private review packet retains the evidence needed to inspect them.
- Produce useful table data from the shim campaign while every output states that
  numerical results qualify CPU plumbing only. The optional synthetic training
  curve must retain its definition and simulation marker. A historical receipt
  without telemetry remains unavailable; synthetic values cannot fill that gap
  or be presented as actual historical Prelude loss.

Related references: [specification](SPEC.md), [sample coverage](SAMPLE_COVERAGE.md),
[dataset admission contract](DATASET_ADMISSION_CONTRACT.md),
[collaboration contract](COLLABORATION_CONTRACT.md), and
[upstream audit](UPSTREAM_AUDIT.md).
