# LiveCodeBench development pipeline

The optional `lcb-pipeline.patch` connects retained preparation, native BF16 vLLM
generation, isolated official grading and per-question reporting in `oellm-eval`.
Apply it **after `lcb-prepare.patch`**, then apply `lcb-subsets.patch` to support
explicit nonempty question subsets. [LCB_SUBSETS_PIN.json](LCB_SUBSETS_PIN.json)
pins the complete eleven-patch order, hashes, native commit and resulting tree.
The evaluator owns all implementation. The Hub carries this temporary integration
until the native change is accepted upstream.

Start with the patched checkout's `docs/posttrain-lcb.md`, the reviewed native
guide for request/case examples, runtime admission and recovery. Installing the
patch does not provide or qualify an isolated runtime. A site owner must supply
the exact pinned runner/image/source profile and its accepted qualification
before decoding tests or grading model-generated code.

## Prepare and run

Use retained input bytes outside Git; no dataset download is part of this route.
`prepare`, `generate` and `run` accept an explicit nonempty cohort with four
completions per question. Select questions through the preparation request's
`selected_keys`; reports preserve all planned slots, including missing results.
Subset size support grants no new data or runtime admission. The request, case,
runtime profile and qualification must agree on the boolean `simulation` scope.

```sh
uv run python -m oellm.posttrain_lcb prepare prepare.json --output prepared-01
uv run python -m oellm.posttrain_lcb run case.json
```

The case names the prepared manifest's bare SHA-256, local HF artifact and
`sha256:` model identity, admitted runtime profile and its bare SHA-256, explicit
context/output budget, thinking mode, sampling/seed, DP/TP and positive integer
test timeout. Its output directory must be fresh and outside the model. Paths
resolve from the case file. Scientific settings in the native guide are examples,
not an adopted consortium protocol.

For separately scheduled phases:

```sh
uv run python -m oellm.posttrain_lcb generate case.json
uv run python -m oellm.posttrain_lcb grade lcb-run-01
uv run python -m oellm.posttrain_lcb report lcb-run-01
```

`run` stops before grading/reporting when generation is incomplete. Sampler
failures leave an unsealed observation because other workers may still write.
After the caller stops those writers, recover their retained bytes without
running the model again:

```sh
uv run python -m oellm.posttrain_lcb finalize lcb-run-01 --writers-stopped
```

Finalization is caller attestation and always produces a partial receipt.
`grade` resumes only untouched completions, reuses first records, and leaves
claims without records pending/interrupted. There is no regrade/repair retry.
Reporting requires a final generation receipt and preserves every planned slot.
For a later inspection, keep the first report and use a fresh path:

```sh
uv run python -m oellm.posttrain_lcb report lcb-run-01 --output lcb-run-01/report-02.json
```

Successful preparation and `complete`/`graded` phases exit zero. Other outcomes
exit one even when useful partial or integrity evidence was retained; a propagated
controller interruption remains an interruption. Inspect the receipts and report.

## Read the bounded result

Official extracted code, vectors, metadata and native pass@1 reduction over four
completions remain unchanged, including anomalous and truncated passes. Known
empty-extraction/imported-helper passes make grader integrity fail prominently;
ambiguous helper observations stay visible as unassessed. Runtime attribution
uses bound typed observations, never resource phrases in candidate or grader text.
Execution completeness is separate from integrity status.

The [subset validation ledger](../../docs/reviews/lcb-selectable-subsets-20261222.json)
records 153 focused CPU tests, including 20 subset cases, full coverage of the
four native modules,
actual Opus/Neon reviews and independent evidence verification. The patch stack
reconstructs the exact native tree. Earlier
[pipeline](../../docs/reviews/lcb-native-pipeline-20261222.json) and
[preparation](../../docs/reviews/lcb-native-preparation-20261220.json) evidence remains retained.

**Actual runtime admission and the initial real four-question/sixteen-generation run remain
unqualified.** Synthetic ports and trusted wrapper stubs do not qualify pickle
containment, candidate execution, model serving, native runtime score fidelity or
site cleanup. Dataset admission and the Taskboard date window remain open.
`decision_score` stays null, selection/release qualification stays false, and
this development route adopts no full-window, Taskboard or release score. The
native change has not been pushed upstream.
