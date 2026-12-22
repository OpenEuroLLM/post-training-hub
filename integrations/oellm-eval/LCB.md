# LiveCodeBench development pipeline

The optional `lcb-pipeline.patch` connects retained preparation, native BF16 vLLM
generation, isolated official grading and per-question reporting in `oellm-eval`.
Apply it **after `lcb-prepare.patch`**, then apply `lcb-subsets.patch` to support
explicit nonempty question subsets. The optional `lcb-docker.patch` follows
`lcb-subsets.patch` and supplies a local Linux Docker/systemd isolated runner.
Apply `lcb-stages.patch` last to decode on a CPU host and generate on a separate
GPU cluster. [LCB_STAGES_PIN.json](LCB_STAGES_PIN.json) pins the complete stack,
with hashes, native commit and resulting tree.
The evaluator owns all implementation. The Hub carries this temporary integration
until the native change is accepted upstream.

Start with the patched checkout's `docs/posttrain-lcb.md`, the reviewed native
guide for request/case examples, runtime admission and recovery. For the Docker
runner, also read `docs/posttrain-lcb-docker.md` for image/observer deployment,
site budgets and cleanup evidence. Installing these patches does not admit a
runtime. A site owner must supply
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

For a separate CPU grading host and GPU cluster, use **decode → copy → generate
→ copy → grade/report**. The native guide's “Generate on a separate GPU host”
section shows the commands and case fields. The decoded bundle carries the
prepared inputs, runtime receipts and prompt evidence; generation does not need
Docker or access to the CPU host's deployment paths. Return the complete run to
the original admitted runtime for grading. Keep the same pinned native source
throughout. This [portable-stage implementation](../../docs/reviews/lcb-native-stages-20261222.json)
has CPU and independent review; actual transfer and model generation remain
unqualified.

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

The [Docker runner ledger](../../docs/reviews/lcb-native-docker-20261222.json)
records the combined suite of 256 focused native tests across eight modules:
1,321 statements and 266 branches at 100%, with no exclusions. Actual Opus/Neon
reviews and independent audit accept the authored scope. It retains 33 original
and 24 corrective authored container attempts, with no real benchmark inputs or
model generation,
including ordinary-image decode/grading/reduction, typed resource events,
interruption and guard recovery, and complete large frames. The namespace-package
loader correction leaves the pinned official source tree unchanged. Cleanup
recovery preserves failed first receipts and grants no grading retry.

A separately admitted [real decode-only trial](../../docs/reviews/lcb-native-real-decode-20261222.json)
parsed the four retained questions and verified worker cleanup. **Model generation
and grading remain unqualified.** The authored container evidence covers its
named source, image, host and profiles; it does not admit another host, grading
budget or model-serving configuration. Protocol protection does not make official in-process grade vectors,
candidate integrity diagnostics or pickle semantics tamper-proof. A residual or
stopped candidate can withhold the cohort's reduction through an infrastructure
failure. Dataset admission and the Taskboard date window remain open.
`decision_score` stays null, selection/release qualification stays false, and
this development route adopts no full-window, Taskboard or release score. The
native change has not been pushed upstream.
