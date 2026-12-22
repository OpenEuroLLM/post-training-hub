# Contract-to-test map

The schema-2 NCCL metadata handoff is covered by
`tests/test_prime_rl_transfer_evidence.py`: transfer inventory bytes and paths,
duplicate identities, missing joins, startup versus trained steps, unchanged
filesystem summaries, retained `null`/`false`/`true` provenance bytes, and rejection
of completion-added parent lineage. The separate native compatibility check
prepares/decodes the five-update example without executing it, then reverifies
a two-step CPU fixture: two transfers, ten files, four joined samples and two
trained samples. The [review ledger](reviews/prime-rl-nccl-handoff-20261222.json)
pins that evidence; neither suite qualifies GPU transfer or numerical behavior.
The [source guide](../integrations/prime-rl/ORDINARY_BF16.md) defines the three
provenance states separately from execution simulation and GPU qualification.

Run `uv run pytest --cov=prelude_hub --cov-branch --cov-report=term-missing` from a fresh checkout. The configured gate requires 100% statements and branches in first-party Python. Coverage is a necessary check, not proof of scientific correctness. The tests below assert outcomes and failure boundaries independently of the producing adapters.

A CPU shim qualifies orchestration and evidence contracts. It does not qualify actual GPU training, convergence, model scores, cluster compatibility, or a real framework's receipt hooks. Real dataset sample acquisition is a separate bounded, network-dependent qualification; unavailable inputs remain explicit gaps.

The ordinary BF16 public setup has focused checks in
`tests/test_prime_rl_operator_examples.py` (real profile/adapter boundaries,
immutable-source separation and the documented capture command) and
`qualification/prime_rl/test_ordinary_bf16_setup.py` (installed native preparation,
module CLI, schema-2 handoff, recipe controls and role environment equivalence).
The latter needs the reconstructed native/config packages in a separate CPU
environment; it uses inert synthetic assets. See the [source setup](../integrations/prime-rl/ORDINARY_BF16.md)
and [scoped results](reviews/ordinary-bf16-public-loop-20261221.json).

Final frozen qualification at `2f3aef3`: **2,220 tests passed**, with **100% of
9,300 package statements and 3,484 branches** covered. No tests were skipped and
no custom coverage exclusions were used. Coverage.py's default exclusions cover
ellipsis-only `typing.Protocol` declarations and adjacent blank lines, not
implementation logic. [QUALIFICATION.json](QUALIFICATION.json) retains exact pins
and hashes; the [original live matrix](AGENT_MATRIX_FINAL.json) separately passed
all 44 cells and all 74 stages under independent verification.

The actual Prelude tokenizer/template/TRL consumer passed six CPU cases, and the
32-command author/reviewer journey reproduced metrics and report bytes in separate
checkouts. Those checks use the same scientific implementation as the final
candidate. The initial [7fc6822 baseline](qualifications/7fc6822.json), later
[d5c4bb0 CPU baseline](qualifications/d5c4bb0.json), and historical agent ledgers
remain preserved; later corrections do not relabel their original grades.

| Version 2 contract | Independent tests |
|---|---|
| A1/A2 recursive population controls and recipe reproduction | `test_populations.py`, `test_materialization.py`, `test_iteration_workflows.py`: nested scan scope, shared-source fixed controls, exact private-input reproduction with zero judge calls, admission and weighted source accounting. |
| A3/A4 framework configuration and arm-specific decisions | `test_native_configuration.py`, `test_framework_controls.py`: native-file read-back, clamping, arbitrary native layout, retained recipe binding, actual framework differences and ambiguous shared-build rejection. |
| A5 observations and weighted merges | `test_observation.py`, `test_merging.py`: standalone model/merged/partial observations, repair without generation, explicit partial merge policy, weighted CPU state and fork ancestry. |
| A6/R01–R24 producer evidence and exports | `test_data_capture.py`, `test_execution_evidence.py`, `test_producer_evidence.py`, `test_reporting_metrics.py`, `test_tool_evidence.py`, `test_reporting_data.py`, `test_source_evidence.py`: bounded generation/replacement, allocation, task-specific metrics, failed attempts, tool receipts and exact source/token spans. |
| A7/A8 compatibility and exact restoration | `test_compatibility.py`, `test_lab_maintenance.py`: synthetic historical corpus remains readable, old clean worktree resumes after changed-code rejection. |
| A9/A10/A11 registration, discovery and judge iteration | `test_discovery.py`, `test_judging.py`, `test_lab_lifecycle.py`, `test_lab_data.py`: chronological scoped attempts, orphan visibility, registration ancestry, cache reuse/parser correction and redelivery. |
| Q1 Git decisions and immutable report cohorts | `test_decisions.py`, `test_delivery_cli.py`, `test_lab_iteration.py`: independent execution stores, explicit reconciliation/history union, Git-only reader, snapshot cohorts and repeated private-packet verification. |
| Complete game-master matrix | `test_agent_lab.py`, `test_lab_matrix.py`, `test_lab_iteration.py`: fresh isolated sessions, private evaluator, retained per-act snapshots and independent regrading. Live acceptance is separately required for every catalog cell. |

| Native integration contract | Independent checks |
|---|---|
| N01/N03 producer preparation and configuration ownership | `test_native_handoff.py`, `test_campaign.py`: pinned export/patch, native configuration references, no silently replaced binding-owned settings, site/science separation. `qualification/native/test_native_prepare.py` invokes the actual producer preparer. |
| N02/N05 concurrent attempts, collection and continuation | `test_native_handoff.py`, `test_native_training.py`: immutable attempts, run ownership, retained source and process evidence, refusal of incomplete claims. Actual shared-filesystem and distributed continuation checks have separate [LUMI evidence](../qualification/lumi/NATIVE_INTEGRATION.md). |
| N04 native supervision | `qualification/native/test_native_prepare.py`: actual packed and unpacked SFTTrainer datasets and TRL collator against independent expected labels. GPU training remains a separate check. |
| N06 independent SFT runs | `test_sft_run.py`: no campaign required, shared native preparation, copied runs, strict local references, unchanged collection and resume, and campaign notes excluded from run pins. `qualification/native/test_native_prepare.py` exercises the shipped standalone recipe through the actual producer and packed/unpacked trainer preparation. |
| N06 explicit native SFT implementation | `test_sft_implementation.py`: absent/explicit TRL yields identical native preparation data and source pins in both run schemas; exact Megatron fork/base/vendor/converter identity, unsupported-owner/layout/loss refusal, unmodified native argv and explicit missing preparation capability. These CPU contracts do not qualify Megatron execution. |
| Packed-document attention isolation | Native `workflows/tests/training/test_packed_document_isolation.py`: exact multi-document positions, shifted labels/EOS/padding, CP-independent middle-PP metadata regression and CPU SDPA sensitivity reference. Original source omission remains separate; corrected TP1 source passes. [Review and source pins](reviews/native-packed-pp-boundaries-20261222.json). Actual BF16 model/CP/PP/VPP perturbation remains required; assistant masks and singleton `[0,512]` controls do not qualify isolation. |
| N07/N08 everyday SFT execution and recovery | `test_sft_execution.py`, `test_native_cli.py`, `test_execution_logs.py`, `test_execution_terminal.py`: real preparation/collection with shimmed scheduling, immutable parent resume, Ctrl-C, accounting-only recovery in a new allocation, cached-evidence mismatch refusal, live Slurm log attribution and dependency-light bootstrap. `test_sft_collection_site.py`: collection-only profile/env snapshots, original identity preservation, pre/post input drift refusal, same-image and bind checks, failed retry preservation, native Megatron site checks and no retraining. `qualification/native/execution_trial.py` grades fresh isolated Terra/Luna users separately. |
| N11 optional native communication | `test_sft_communication.py`: exact native source reconstruction and preparation, immutable parent/site/source binding, unsupported reasons, run/status/finish lifecycle, accounting on original allocation, collection-only retry, retained failures, unknown monitor/lineage and lightweight CLI. `test_sft_communication_contract.py`: actual shared adapter under synthetic scheduler ports produces both single/multinode receipt shapes and terminal certificates; reconstructed native collector checks synthetic rank events and rejects source, identity and missing-rank faults. These CPU fixtures qualify contracts only. |
| N09/N10 native-scale data and evidence | `test_native_data.py`: streamed identity/receipt/export parity, cross-stream duplicate IDs, malformed late records, UTF-8, source mutation, cleanup and memory growth. `qualification/native/streaming_reference_test.py`: actual patched native verifier beyond 10,000 examples, exact duplicate/packed populations and every collator label. Native collection/evaluation tests cover large histories/samples/logs, more than 4,096 files, complete raw retention, empty controls and staged-copy mutation. Execution tests cover multi-day site budgets and lightweight status without dataset reads. |
| Native evaluation selection | Tests and qualification scripts live with `oellm-eval` in the [pinned integration](../integrations/oellm-eval/README.md): fixed subsets, paired arithmetic, independent floors, evidence failures, exact native function/control identities, export composition and real CPU harness/grade execution. The hub contains policies and their review, not a duplicate scorer. |
| EV21 — native LiveCodeBench preparation | Native `tests/test_posttrain_lcb.py`: exact source/config/compound-ID/date joins, byte preservation, four planned tuples, fresh outputs, failed attempts and before-publication mutations. [Reviewed integration](../integrations/oellm-eval/LCB.md); no hidden-test decoding or scoring. |
| EV22 — native LiveCodeBench development pipeline | Native `tests/test_posttrain_lcb_results.py`, `test_posttrain_lcb_pipeline.py`, `test_posttrain_lcb_worker.py`, `test_posttrain_lcb_boundaries.py`, `test_posttrain_lcb_recovery.py`, `test_posttrain_lcb_official_wrapper.py`, and `test_posttrain_lcb_subsets.py`: explicit 1/3/5-question population and denominator controls, frozen tuple joins, one-attempt recovery, raw wrapper fidelity under trusted stubs, typed attribution, integrity visibility and immutable partial/report evidence. [Pinned subset reconstruction and scoped validation](reviews/lcb-selectable-subsets-20261222.json); real runtime and four-question execution remain unqualified. |
| Native authoring usability | [Fresh Terra/Luna trial](reviews/native-v2-authoring.md): one-field scientific change, public check, truthful ownership/PR evidence and rejection of unsupported readiness claims. This does not qualify the complete runtime campaign. |
| EV23 — local isolated LiveCodeBench runner | Native `tests/test_posttrain_lcb_docker.py` and namespace-package boundary regression: image/source binding, typed kernel observations, complete frame retention, cleanup serialization/guard recovery and immutable first receipts. [256 focused tests and authored container qualification](reviews/lcb-native-docker-20261222.json); real-profile admission and model serving remain separate. |
| Independent native run authoring | [SFT trials](reviews/sft-authoring.md) and [Prime-RL trials](reviews/prime-authoring.md): fresh Terra/Luna actors copy native runs, preserve history, select explicit inputs and distinguish authoring/preparation from runtime evidence. The opt-in runners live in `qualification/native/authoring_trial.py` and `qualification/prime_rl/authoring_trial.py`. |

| Contract | Independent acceptance evidence |
|---|---|
| C01 — canonical identity | `test_core.py::test_canonical_identity_and_actionable_errors`, `test_nonstring_json_keys_cannot_collide_with_string_keys`: order-independent JSON identity, Unicode bytes, fixed known SHA, no NaN/unsupported values or string/non-string key collisions. |
| C02 — manifest-only verified reads | `test_core.py::test_artifacts_are_content_addressed_and_all_reads_verified`, `test_missing_invalid_corrupt_and_extra_bytes_fail_closed`, `test_returned_file_bytes_are_reverified`: unlisted files, modified bytes and a corruption race cannot be returned as verified data. |
| C03 — atomic finalization | `test_core.py::test_interrupted_artifact_publication_preserves_prior_state`, `test_concurrent_artifact_publication_converges`, `test_artifact_symlinks_are_not_accepted`, `test_file_paths_cannot_escape_or_shadow_manifest`. |
| C04 — attempts and failures | `test_service.py::test_run_failure_is_retained_and_fresh_retry_succeeds`, `test_unexpected_adapter_exception_is_retained_as_failed_attempt`, `test_unresolved_request_is_reported_as_unknown`; training/evaluation subprocess fault tests preserve attempt evidence. |
| C05 — scoped recommendations | `test_core.py::test_recommendation_cas_history_actions_and_scope_isolation`, `test_concurrent_recommendation_updates_one_wins`, `test_failed_recommendation_publication_is_retryable`: one winner under a race, stale updates rejected, pointer survives interrupted publication and identical retry succeeds. |
| C06 — dependencies and retention | `test_core.py::test_shared_ancestry_and_simulation_cannot_be_laundered`, `test_cycles_fail_even_for_custom_repository_adapter`; `test_training.py::test_archive_refuses_broken_retention`. Filesystem persistence is explicitly local, not a claim of consortium durability. |
| D01 — bounded source snapshots | `test_sampling.py::test_jsonl_sample_hash_and_locators`, `test_parquet_subset_and_original_row_locator`, `test_pin_validation`, `test_range_budget_seek_cache_and_readinto`: exact revisions, original locators, transport/retained byte limits and sample hashes. |
| D02 — strict formats and mappings | `test_data.py::test_bounded_formats`, `test_mappings_provenance_and_stable_ids`, `test_late_shard_precise_error`, `test_strict_adapter_failures`, `test_duplicate_json_and_tool_field_types`: JSON/JSONL/CSV/TSV/Parquet/Arrow with explicit dispositions and actionable field locations. |
| D03 — conversation/tool semantics | `test_data.py::test_tools_parallel_structured_reasoning`, `test_nullable_optional_tool_fields_from_real_intellect_schema`, `test_nested_tool_schemas`, `test_dolci_preserves_tool_targets`, `test_dolci_unsupported_never_drops`. |
| D04 — supervision policy | `test_preparation.py::test_exact_multiturn_supervision_and_prefix`, `test_reasoning_policies_and_empty_wrapper_regression`, `test_prefix_reasoning_history_and_end_turn_exact_labels`, `test_length_and_no_target`. |
| D05 — real CPU consumer path | `test_preparation.py::test_multibyte_terminal_character_exact_mask`, `test_tool_payload_and_answer_are_supervised`, `test_collator_padding_and_validation`, `test_corrupt_tokenizer_mask_fails_closed`: actual CPU tokenizer/template/collator with independently specified token labels. Offline reference tests are supplemented by the required `scripts/qualify_prelude.sh` job: exact Prelude Qwen tokenizer files, historical upstream template, and actual TRL 0.29.0 CPU collator with independently specified multilingual/tool/EOT labels. `test_consumer.py` covers bounded acquisition and adapter faults at 100%; GPU training/packing remain unqualified. See `PRELUDE_CONSUMER.md`. |
| D06 — join contracts | `test_data.py::test_annotations_reorder_and_reselection`, `test_join_failures`, `test_duplicate_sidecars_and_error_judgment`, `test_join_order_property`: independent shuffled joins, duplicates, missing IDs, changed views and failed judgments. |
| D07 — evidence versus selection | `test_data.py::test_dedup_decontam_and_unknown_language`, `test_duplicate_population_and_missing_scans`, `test_missing_observation`, `test_cleaning_preserves_repeated_answers_and_accounts_rows`, `test_cleaning_explicit_reasoning_and_answer_patterns`. Fixture scans do not prove corpus-wide decontamination. |
| D08 — common population / disclosed budgets | `test_service.py::test_plan_blocks_unusable_population_and_budget`, `test_plan_freeze_and_references_are_stable`, `test_plan_reports_scheduled_exposure_separately_from_capacity`, `test_equal_capacity_does_not_imply_equal_scheduled_token_budget`; CLI plan/compare stories show matched unit, membership disagreement and other quantities. |
| D09 — distinct records, variants and draws | `test_training.py::test_subprocess_training_consumption_and_site_portability`, `test_coarse_and_uncommitted_are_honest`; `test_core.py::test_remainders_branches_merges_and_duplicate_families`. |
| D10 — every considered source outcome | `examples/catalog/dataset-inventory.json` and bounded sample campaign reports from `scripts/sample_catalog.py`; `test_sampling.py` enforces budget, pin, redirect credential handling, unsupported format and HTTP failure contracts. Inventory membership alone is not a passed sample. |
| P01 — freeze resolved inputs | `test_service.py::test_plan_freeze_and_references_are_stable`, `test_missing_dependency_lock_blocks_freeze`, `test_code_or_dependency_drift_blocks_before_new_attempt`. |
| P02 — controlled changes / flat config | `test_core.py::test_flat_config_and_language_scalars`, `test_config_rejects_ambiguity`, `test_invalid_experiment`, `test_unused_diff_permission_requires_explicit_actual_experiment`; `test_service.py::test_plan_does_not_mutate_authored_prefix_references`, `test_an_alias_is_not_a_scientific_treatment`, `test_freeze_requires_model_and_evaluation_template_agreement`; config tests reject identical treatments and silent octal/sexagesimal seeds. |
| P03 — explicit job and site contracts | `test_execution.py::test_bad_site_fields_fail_closed`, `test_bad_jobs`, `test_bad_cwd_site_boundary_and_conflicts`, `test_local_environment_outputs_and_cached_wait`. |
| P04 — separate execution backends | `test_execution.py::test_slurm_render_quotes_site_and_command`, `test_slurm_shim_and_cpu_resource_guards`; `test_service.py::test_explicit_site_and_external_state_directory`. |
| P05 — effective execution evidence | `test_execution.py::test_local_environment_outputs_and_cached_wait`; `test_training.py::test_runtime_receipt_rejects_unsupported_claims`; `test_evaluation.py::test_malformed_import`. |
| P06 — real subprocess fault paths | `test_execution.py::test_process_failures_and_missing_output`, `test_async_cancel_while_waiting`, `test_timeout_exit_race_and_non_utf8_logs`, `test_symlinked_outputs_fail_validation`; training/evaluation tests inject nonzero exit, timeout, partial/missing files, ignored controls and corrupt JSON. |
| P06 — prepared completion status | `test_prime_rl_completion_status.py` exercises public postrun with active and stopped CPU fixture owners before an execution receipt exists, legacy provisional `failed` and new `incomplete` snapshots, schemas 1/2, explicit native failures and unknown records. Refusal creates no output or worker; recovery advice requires stopped ownership. Existing prepared/component boundary tests retain successful completion and full proof requirements. |
| P06 — offline RL status | `test_prime_rl_status.py`: public dependency-free human/JSON status, actual accepted CPU fixture execution, unchanged evidence, completion/input/receipt pins, provisional and explicit failures, absent/partial/unsafe controls, exact single/multinode step captures, conflicting handles and copyable read-only accounting queries. Saved metadata never proves current liveness or scientific qualification. |
| P06 — managed service consumption | `test_prime_rl_component_services.py`: original and extended schema-2 readers, colocated/remote policy replicas, optional judge parent/config, exact native commands and pinned replica configs, startup frontend ownership, closed engine roster, BF16 receipt population and cleanup. Rehashed inconsistent service/config/parent claims remain rejected. Synthetic records exercise contracts without qualifying a native GPU run. |
| P07 — portable scientific lock | `test_training.py::test_subprocess_training_consumption_and_site_portability`, `test_evaluation.py::test_cpu_process_and_slurm_site`, `test_service.py::test_fresh_demo_exercises_both_sites_evidence_lineage_and_rl`. |
| P08 — scoped environment qualification | `test_qualification_registry.py`: actual native-file projections, unknown settings, image/environment drift, architecture reuse, exact-case failure precedence, explicit resolution, workload differences, run/profile discovery and advisory CLI warnings. `test_native_runtime_review.py` and `test_native_runtime_review_cli.py`: collection-bound rank/stage attribution, historical traces, incomplete observations, changed or malformed receipts, privacy and immutable report output. Observation coverage never produces a registry pass; automatic qualification import and observed launch-time drift verification remain pending. |
| T01 — checkpoint input binding | `test_training.py::test_prepared_data_integrity_and_empty_selection`, `test_runtime_receipt_rejects_unsupported_claims`, `test_optional_source_and_variant_fields`. |
| T02 — committed consumption / unknowns | `test_training.py::test_coarse_and_uncommitted_are_honest`, `test_coarse_cannot_claim_row_precision_and_bad_top_level`; `test_service.py::test_unknown_commitment_never_becomes_remaining_rows`, `test_incomplete_training_is_retained_without_evaluation`, `test_evaluation_failure_retains_the_completed_training_checkpoint`. |
| T03 — checkpoint ancestry | `test_core.py::test_remainders_branches_merges_and_duplicate_families`, `test_lineage_bad_policies_kinds_records_and_parents`, `test_cycles_fail_even_for_custom_repository_adapter`. |
| T04 — resume versus fork | `test_training.py::test_resume_restores_sampler_and_optimizer_but_fork_resets`, `test_resume_state_requirements`, `test_request_and_continuation_guards`; application story confirms parent retention. |
| T05 — RL live-path preflight | `test_training.py::test_rl_preflight_runs_real_worker_and_verifies_archive`, `test_rl_reward_parser_failures_are_never_positive`, `test_unsafe_reward_fault_is_visible_from_worker`: positive, negative, empty, malformed, truncated and unavailable-resource controls. |
| T06 — independent rollout archive | `test_training.py::test_archive_refuses_broken_retention`, `test_archive_symlinks_extra_files_and_exact_bytes`: exact retained bytes, declared inclusion, summaries, no implicit cleanup. |
| T07 — honest simulation claims | `test_core.py::test_shared_ancestry_and_simulation_cannot_be_laundered`, `test_decisions_require_relevant_eligible_nonlaundered_evidence`; `test_cli.py::test_cli_full_demo_human_output`. |
| T08 — RL trainer/sampler agreement | `qualification/prime_rl/parity/test_check.py` and `test_collect.py`: exact token/mask/probability transport, numerical thresholds, export identity, weight-update continuity, stale cache/worker rejection and runtime settings. `test_native_capture.py` executes the native hook/exporter with GPU engines shimmed. The [bounded FP32/2048 TensorWave numerical smoke](reviews/connected-sft-rl-smoke-20261219.json) passed fixed, reloaded and rollout comparisons, with its teardown caveat retained. BF16, LUMI and production trainer/sampler qualification remain open. |
| E01 — three linked runtime layers | `test_evaluation.py::test_malformed_import`, `test_tampered_or_missing_receipts`, `test_runtime_ignored_setting_is_not_canonical_evidence`: missing fields, unknown controls, effective drift and wrong bindings fail closed. |
| E02 — every retained trial | `test_evaluation.py::test_protocol_explicit_counts_and_categories`, `test_failures_rejections_truncation_are_retained_and_in_denominator`: item/sample/retry IDs, distinct seeds, full failures, rejects and trace hashes. |
| E03 — mode/budget/count semantics | `test_evaluation.py::test_bad_protocol`, `test_repetitions_prompt_budget_and_prefilled_reasoning_regressions`: replicas do not add samples, repeated greedy decoding is rejected, input-before-truncation evidence is required. |
| E04 — comparison eligibility | `test_evaluation.py::test_comparison_replicas_do_not_affect_eligibility_or_metrics`, `test_unpopulated_metric_disclosed_and_real_import_not_simulation`, `test_failures_rejections_truncation_are_retained_and_in_denominator`: protocol/population parity, explicit tolerated infrastructure errors (default zero), paired outcomes and distinct task metrics. Application tests `test_comparison_rejects_uncontrolled_scientific_changes`, `test_comparison_requires_complete_matched_starting_evidence`, `test_comparison_records_actual_changes_and_preserves_replayed_binding` block unrelated/self/incomplete comparisons and retain immutable repair binding. |
| E05 — minimum safe repair | `test_evaluation.py::test_numeric_replay_immutable_and_rejects_unsound_repairs`, `test_extraction_rejudges_changed_views_and_requires_real_adapters`, `test_judge_replay_and_failure_preservation`, `test_repair_adapter_errors_are_actionable_and_preserve_parent`, `test_fixture_parser_retains_reasoning_and_tools`. |
| E06 — explicit categories and roles | `test_evaluation.py::test_protocol_explicit_counts_and_categories`, `test_bad_protocol`: screening/selection/holdout, think/no_think, languages and separate fluency/translation/drift/NLP task metrics. |
| E07 — evidence-backed decisions | `test_core.py::test_decisions_require_relevant_eligible_nonlaundered_evidence`, `test_recommendation_cas_history_actions_and_scope_isolation`; full CLI story exercises promote and retain with expected previous pointer. |
| E08 — use existing evaluation ownership | [`UPSTREAM_AUDIT.md`](UPSTREAM_AUDIT.md) audits oellm-eval interfaces and retention gaps. `test_evaluation.py::test_adapter_missing_bindings_and_real_boundary` exercises the strict command bridge; missing upstream hooks are not qualified by the shim. |

T08 explicit paged decode receipts add cases in `test_shared_fa2.py` for both
native cache layouts, exact per-layer call/token counts, stable geometry within
and between requests, missing/mixed receipt rejection, and three-phase
collection with unchanged numerical limits and raw journals.

T08 replicated multi-node collection adds `test_replicated.py`,
`test_replicated_receipts.py` and `test_blas_controls.py`: exact four-case/eight-rank
assignment, independent replica failure, unchanged checker bytes and limits,
full-runtime capture-view labels, no legacy collector bypass, trusted collection
and source authentication before native import, complete 27-journal gate joins,
and native BLAS/provider validator ports. Synthetic fixtures remain visibly
simulated. Native worker/lifecycle/normalization semantics belong to the native
multi-node receipt suite; these Hub tests do not qualify site execution.

## Human and agent acceptance

`test_cli.py::test_cli_full_edit_freeze_run_compare_repair_decide_story` exercises the public JSON CLI through initialization, plan/diff/validation, stale-lock rejection, freeze, both sites, comparison, remaining data, merge, numeric/extraction repair, decisions, recursive verification and retry. `test_human_story_stays_readable_through_failures_and_recovery` checks that the equivalent human workflow exposes the next step, quantities, simulation, unknown remainders and unresolved work in concise output.

`test_service.py::test_two_users_two_model_generations_share_repo_without_clobbering` runs concurrent users against the same repository and separates locks, attempts and results. It combines with filesystem and recommendation concurrency tests rather than claiming distributed storage correctness from local threads.

`scripts/run_agent_campaign.py` runs sandboxed user-story tasks; independently evaluated outcomes and retained transcripts belong in the ignored acceptance reports. A worker's success message is not a passing result. Include source errors, reconstruction after interruption, data ablations, extraction/rejudging repair, competing recommendation updates and multiple model generations. Terra/Luna task attempts and Opus/Gemini reviews are separately recorded review evidence; they do not replace the deterministic test suite.

## Portable review handoff

`test_review.py::test_complete_private_handoff_is_independently_verified_imported_and_rerun` exports a partial/resumed baseline and complete treatment, repairs both evaluations, transfers the private artifact closure to a fresh repository, independently verifies it, imports it idempotently and reruns the locks. Reports retain sanitized numeric outcomes, cumulative training budgets and exact identities without source text, traces or private paths.

`test_immutable_but_false_run_claims_fail_independent_validation`, `test_omitting_ancestor_receipt_cannot_hide_partial_training` and `test_failed_evaluation_ancestor_retains_validated_training_for_future_forks` reconstruct request, training, execution, checkpoint and evaluation bindings, including incomplete and failed ancestors. `test_repairs_must_reproduce_registered_transform_and_exact_parent` checks accepted repair identities without publishing verifier artifacts; `test_corrected_evidence_can_retain_superseded_unavailable_extractor` preserves historical defects while verifying their current correction.

The remaining review tests reject modified bytes, missing/extra files or directories, links, FIFOs, malformed schemas, altered reports, unrelated objects, invalid import identities and missing receipts. Competing publishers get one complete immutable packet; interrupted publication leaves prior evidence intact. Git metadata tests distinguish tracked changes, untracked scientific code and unavailable checkout information. No test publishes to GitHub or Hugging Face.

For opt-in maintainer qualification, `uv run --locked --offline python scripts/qualify_checkout.py --output NEW_DIRECTORY` runs the 32-command public-CLI author/reviewer journey in fresh local clones with separate locked offline environments and checks metrics and report-byte equivalence without modifying the source checkout or pushing/uploading.

## Admission, reporting and producer trust

`test_admission.py`, `test_admission_workflow.py` and
`test_collaboration_boundaries.py` cover component decomposition, every declared
language/group, quality findings, effective license pins, experiment-only
overrides, Llama lineage, human attestations and forged imported admission flags.
`test_ancestry_admission.py` checks clean and ineligible forks, shared merges,
cross-family imports, cycles, final-training rejection before launch, and the
current and inherited policy identities in a compact report.

`test_reporting.py`, `test_reporting_boundaries.py`, `test_report_cli.py` and
`test_training_telemetry.py` independently reconstruct all-attempt denominators,
failure/rejection/truncation counts, protocol panels, data-stage counts,
ancestor exposure and optional committed-step curves. They require byte-identical
exports from independent imported state, exclude private paths/text, distinguish
missing measurements from zero and verify JSON/CSV/LaTeX consistency. Report
verification explicitly does not authenticate its producer or fetch remote bytes.

The final review regressions reject unbound evaluation copies, forged intermediate
repairs and changed generation facts. Historical unavailable extraction cannot
become accepted evidence until a registered correction reproduces every judgment.
Separate fabricated-root tests preserve the trust boundary: a fully self-consistent
asserted history is not proof of authenticated execution. The packet reports that
limit; an independent rerun is a separate observation.

The sandbox report story independently regenerates all tables in a trusted app
snapshot and rejects even self-consistent forged exports. Publicly documented
report, packet, panel, protocol and file digest references are accepted only from
that trusted regeneration. Exact live trial outcomes and original grader failures
remain in `AGENT_RESULTS.md` and its JSON ledger.

## Report capture extensions and retained readers

`test_scan_evidence.py` rederives every normalized exact match and scan coverage
from canonical/suite bytes, rejects forged and stale captures, and reproduces
reports from a transferred private packet. The scan is whole-view equality;
these tests do not qualify an unimplemented fuzzy or semantic detector.

`test_training_telemetry_v2.py` checks raw per-step loss numerator/denominator,
committed supervised labels, ordered clocks, interrupted resume and historical
v1 null fields. Both receipt generations reproduce report bytes after import.
`test_evaluation_provenance.py` checks source revisions and bounded population
digests, item hashes, ordered few-shot bindings, cross-population rejection,
protocol comparison boundaries and packet-only report/snapshot reproduction.
`test_context_evidence.py` qualifies actual CPU reference tokenization, declared
length units, bounded token/needle fixtures, unsupported attempts, EOS/BOS facts
and immutable generation details through repairs. No upstream model capability
is inferred from those CPU facts.

`test_compatibility.py` runs verification, import, report, remainder and decision
history checks against the unchanged synthetic v1 and v2 evidence corpora. New
exports use report schema 3; old report columns and rendering remain versioned.
`test_store_descriptors.py` proves repeated rejected directory reads and stream
construction failures do not leak file descriptors.

## Megatron SFT adapter (explicit unqualified exploration)

`tests/test_sft_megatron_multinode_contract.py` joins the real shared adapter's
rank-ordered worker evidence and terminal reader to the reconstructed native
collector, including a compressed Slurm host list. Scheduler commands are
simulated. `test_sft_megatron.py` also checks explicit node/device counts,
native rendezvous budget, complete worker-step forwarding and invalid layout
bindings. The native owner's `test_prelude_sft_multinode.py` exercises two real
CPU Torchrun/Gloo workers, missing or changed followers, cancellation and cleanup
of workers that ignore SIGTERM. The [source-bound review](reviews/native-sft-multinode-20261222.json)
records coverage and its GPU, context-parallel and resume limits.

`tests/test_sft_megatron.py` exercises common canonical example retention,
public collection errors that identify the native exit code and retained log when
the collector produces no report, preservation of structured native failures,
tools transport without key reordering, every-row token/mask/boundary comparison,
pinned native source/patch preparation, producer identity and failed-output
retention, explicit original process/terminal receipt translation, collection
identity and simulation propagation. Regression cases join exact parent HF
weight-shard populations, preserve explicit false versus unknown simulation,
retain common provenance independently of the original handoff, reject broken
cross-record pins or changed copies, and reject overlapping collection output
before writes. Controller fixtures cross the ordinary
prepare/train/collect boundary with the same shared Site container and native
Torchrun ownership; default TRL regression tests remain unchanged. Native resume
is rejected. Public CLI preparation and the ordinary controller use the real
capability selector without a gate override, retaining false runtime/release
qualification fields. Actual parser,
tokenizer, packer and dataset-builder CPU evidence is separate from synthetic
controller tests; neither qualifies GPU training, loss, export or release.

`tests/test_native_cli.py` invokes the real module with `-S` for both TRL and
Megatron routes, retaining JSON controller errors without YAML/tokenizer imports
or scheduler calls. Missing/ambiguous owner paths fail before attempts;
`tests/test_sft_execution.py` exercises actual worker route mismatch before
snapshot/native mutation. `tests/test_native_data.py` checks the actionable
missing-tokenizer dependency error for advanced local preparation.

## Native ordered source materialization

`tests/test_source_materialization.py` covers pinned single-Parquet and explicit
ordered Parquet/JSONL manifests through the Hub producer port: repeated original
IDs/members, exact current manifest identity despite equal decoded rows, original
population freezing, changed member/control pins, resume/collection retention,
native CLI-result/source authentication and the TRL-only format gate. Direct
JSONL versus manifest tests compare rendered text, tokens, masks and labels with
conditioning disabled/enabled, including nonalphabetical tool JSON key order.
The native owner's same-named suite exercises actual streaming decoders, input
stability, invalid manifest/path/pin rejection and JSONL/Parquet nested order.
The [scoped review](reviews/native-source-materialization-20261222.json) binds
actual native CLI/Qwen-template parity and mixed-member packed/unpacked CPU
loader/collator evidence; it does not qualify attention, updates, corpus admission
or site runtime.


| Contract | Focused evidence | Scope |
| --- | --- | --- |
| P06 explicit native recovery, frozen parent and opaque rank/judge evidence | `tests/test_prime_rl_recovery_evidence.py` | Full Hub completion consumer with synthetic controls and negative joins |
| P06 resume preparation then ordinary run, fresh outputs, status and placement | `tests/test_prime_rl_resume.py` | Actual CPU subprocess/runtime adapter with explicit native shims; no model claims |
| P06 actual native stopped checkpoint to Hub preparation | `qualification/prime_rl/test_recovery_handoff.py` | Opt-in four-rank Gloo/DTensor/DCP native producer, native seal/preparation inside Hub runtime; pinned sitecustomize substitutes native `commands` with CPU fixture commands and filters installed site-packages through a read-only dependency view; local/simulated scheduler, policy/judge readiness fixtures, deliberately failed composed attempts; no GPU/NCCL/full completion claim |
