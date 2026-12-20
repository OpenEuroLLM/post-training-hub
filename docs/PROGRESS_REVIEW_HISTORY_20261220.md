> **ARCHIVED HISTORICAL SNAPSHOT — DO NOT TREAT AS LIVE AUTHORIZATION.**
> Preserves `docs/PROGRESS.md` verbatim from commit `bc05bf6f602a4526fb3a1c8231c4ba1961838bd9`
> (2026-12-20), including the corrected BFCL v2 and LiveCodeBench milestones.
> **LUMI PAUSED** until Jonathan explicitly resumes it. Read
> [`PROGRESS.md`](PROGRESS.md), [`../NORTH_STAR.md`](../NORTH_STAR.md), and
> [`../AGENTS.md`](../AGENTS.md) for current status and rules.

Original body SHA-256: `f05e32d7a7dc6afc21188afd82a846f12607ee1bea10281b5840ce957439ef23`.

<!-- retained-original-begins -->
# Progress and Decisions

Read [`NORTH_STAR.md`](../NORTH_STAR.md) at each milestone and before declaring completion.

## Current status

The public `./hub prime-rl postrun` workflow has completed on TensorWave with opt-in `hf-resident-v1` verification ([ledger](reviews/connected-sft-rl-resident-postrun-20261220.json)), pinned to Hub `4ba3849` and native evaluator `cdcee0b`. Running against the retained Prelude 9B seven-update FP32/2048 RL export (descended from SFT step 4) with no new training, the run completed a fresh checkpoint/optimizer audit, fresh FP32 sampler readback, and 64-item BF16/8192 retention screen across four tasks; all 399 checkpoint-backed tensors matched the FP32 export after the declared BF16 cast before and after scoring each task. Here `runtime_model_verified: true` establishes resident-weight correspondence only—not numerical, tokenizer/config, environment, full-matrix, BF16/64K RL, or release qualification. Overall qualification remains unassessed, release and descendant reuse are not permitted, the default evaluator path remains unverified BF16/8192, the TensorWave allocation has been released, and **LUMI remains paused.** The earlier plain evaluation run ([ledger](reviews/connected-sft-rl-postrun-20261220.json)) remains retained as historical unverified context.

Hub CPU candidate `53658e7` (**5,024 tests passed**, with 100% statement and branch coverage, independently audited; [qualification](qualifications/53658e7.json), superseding prior CPU baseline [`aad4881`](qualifications/aad4881.json)) removes one redundant checkpoint/export read during `postrun` planning while keeping fresh payload verification before worker stages and later checks (no measured wall-time improvement) and writes `failure.json` after reserved failures; it has **not** run on GPU. Public-CLI CPU checks continue to exercise real tiny BF16 Qwen3 inference alongside simulated training, audit, and sampler stages (`simulation: true`, `runtime_model_verified: false`; [runtime ledger](reviews/hub-evaluator-runtime-20261220.json)), and two guided synthetic CPU changed-export recovery stories preserved the failed attempt and ran fresh from the requested parent ([actors ledger](reviews/prepared-stale-export-actors-20261220.json); guided synthetic stories only, not universal reliability). A bounded real-GPU integration screen across five native evaluation routes (AIME 2025, PolyMath, MMLU-ProX-Lite, M-IFEval, and Multi-IF) has completed generation on TensorWave and CPU grading locally against the retained Prelude 9B RL checkpoint via native public CLIs under a private launcher ([ledger](reviews/tensorwave-native-screen-20261220.json)): tiny populations finished with zero infrastructure losses and retained truncations, the TensorWave allocation was released, and LUMI remained paused. This is not a quality comparison or model qualification, shipped `./hub prime-rl postrun` behavior is unchanged, and cross-route composition is complete after adding explicit shared labels while preserving the original component names, families, and model evidence.

## Earlier milestones

**2026-12-20 — Corrected LiveCodeBench synthetic executor.** Independent audit and
Opus accepted the [authored synthetic scope](reviews/lcb-synthetic-successor-20261220.json).
The observed PID-limit false zero and normalization error classification are fixed;
raw native scoring still reproduces 0.5 / 0.25 / 0.375. All 121 author attempts were
cleaned up. Forty pure tests cover 681 statements and 334 branches in four host
contract modules; runtime worker scripts and Hub are outside that coverage claim.
Supervisor/observer lifetime, timing instrumentation, dispatch and repair enforcement
still need work before maintained adoption. No real v6 data/model-code execution or
site qualification is claimed; LUMI remains paused.

**2026-12-20 — Corrected BFCL usability retrials.** Fresh Terra and Luna sessions
passed [independent replay](reviews/bfcl-native-actor-v2-independent-review-20261220.json)
(17 workflow predicates and 31 additional checks each), with no failed comparison
commands or report-format feedback. Both retained the injected failure and recovered
in a fresh attempt. Original and new evidence remains unchanged; shell, inspection
and prose caveats are retained in the ledger. These two guided observations do not
establish causal improvements or general agent reliability. LUMI remains paused.

**2026-12-20 — Fresh BFCL agent trials and usability correction.** Terra and Luna
each passed 17 workflow predicates and 29 additional independent checks in
[guided synthetic HTTP trials](reviews/bfcl-native-actor-independent-review-20261220.json).
Both preserved a failed attempt, recovered into a fresh one and rejected a missing
language aggregate. Both needed automatic report-format feedback; Luna also made
four failed comparison calls, two exposing an incomplete sandbox package. Those
failures remain retained. Neon added the concrete comparison command in a doc-only
native successor; a corrected sandbox has local smoke coverage but no accepted
live retrial yet. Native code tests remain pinned to the unchanged executable
source at `e7ed171`; LUMI remains paused.

**2026-12-20 — Seven-category BFCL development route.** The [native extension](../integrations/oellm-eval/BFCL.md)
adds Java/JavaScript, explicit language preprocessing and official non-live category
weights while preserving historical Python re-export. Opus accepted correctness,
Neon supplied the guide, and [69 independent checks](reviews/bfcl-native-non-live-review-20261220.json)
passed. The [assembled delivery audit](reviews/bfcl-native-non-live-delivery-review-20261220.json)
verified 199 focused CPU tests with 100% coverage of its two changed modules
(389 statements, 68 branches). A separate
[Prelude tokenizer check](reviews/bfcl-prelude-rendering-review-20261220.json) passed
14 retained requests in two template modes. Real inference/serving and whole-Hub
qualification remain separate; LUMI remains paused.

**2026-12-20 — LiveCodeBench synthetic executor review.** Independent review and
Opus accepted the enumerated synthetic scorer/lifecycle measurements, but blocked
maintained adoption after reproducing resource-exhaustion misclassification and
protocol/cleanup gaps ([ledger](reviews/lcb-synthetic-implementation-20261220.json)).
All 100 original and review-created container attempts were confirmed cleaned up;
that count includes expected and development failures. Corrections are being made
in a fresh local successor. Real v6 data, model-code execution, and site qualification
remain pending; LUMI remains paused.

**2026-12-20 — Native tool-use route and IFBench parity correction.** The optional
[BFCL Python route](../integrations/oellm-eval/BFCL.md) now prepares retained question
sets, runs the native tool handler, and exports scores offline. Preparation passed
on real source windows; handler/grader tests use synthetic HTTP responses, and real
model inference remains unqualified ([review](reviews/bfcl-native-adapter-20261220.json)).
The [IFBench helper](../integrations/oellm-eval/IFBENCH_PARITY.md) now rejects zero-work
parity checks and accepts explicit subset files. Eight retained rows agree with the
official scorer across two instruction types; wider coverage remains pending
([review](reviews/ifbench-native-parity-20261220.json)). The combined native delivery
passed 180 focused CPU tests with full coverage of its two changed modules; the
[independent delivery audit](reviews/eval-tools-parity-delivery-review-20261220.json)
verified patch reconstruction and retained test evidence. This is separate from
whole-Hub and site qualification. LUMI remains paused.

**2026-12-20 — Native chat exports and composition.** Optional local `oellm-eval` patches (native-owned, unpushed upstream; [`JUDGEARENA.md`](../integrations/oellm-eval/JUDGEARENA.md)) add an offline saved-chat reader for ordinary m-ArenaHard v2 artifacts (no generation or judging) and `--name`/`--family` overrides combining original retained exports without reruns or regrading. Retained TensorWave cross-route composition completed and passed independent review with qualification flags `false`; the original failed attempt remains retained. Linked ledgers ([adapter](reviews/judgearena-native-adapter-20261220.json), [composition](reviews/eval-composition-labels-20261220.json), [delivery](reviews/eval-native-delivery-20261220.json), [screen](reviews/tensorwave-native-screen-20261220.json)) record exact producer pins and CPU test/coverage counts. CPU checks do not qualify GPU runtime, real generation, remote judging, or full-matrix/release policy; **LUMI remains paused.**

**2026-12-20 — Bounded TensorWave native evaluation screen and composition.** Five native `oellm-eval` routes—AIME 2025, PolyMath, MMLU-ProX-Lite, M-IFEval, and Multi-IF—completed real-GPU generation on TensorWave and isolated CPU grading locally against the retained Prelude 9B seven-update RL export (`hub 53658e7`, `oellm-eval cdcee0b`; [ledger](reviews/tensorwave-native-screen-20261220.json)). The screen ran native public CLIs under a private test launcher rather than a new Hub CLI command, leaving previously shipped `./hub prime-rl postrun` unchanged. All tiny development populations finished with zero infrastructure losses and retained length-limited outputs, the TensorWave allocation was released, and LUMI remained paused. The first composition attempt rejected route-specific candidate names; inspection also found differing `family` metadata. A fresh CPU composition at `c9ff8b5` now combines all seven benchmark entries using explicit shared labels, retaining original metadata, scores, populations and model evidence. Independent review passed 47 checks; the failed attempt remains retained. This screen validates bounded end-to-end route execution only and is not a quality comparison, resident-weight check, or release qualification.

These entries preserve earlier results and the questions that were still open at each milestone.

**2026-12-20 — CPU `postrun` planning cleanup, `failure.json`, and guided recovery stories (`53658e7`, CPU-only):** Accepted candidate `53658e7` (**5,024 tests passed**, with 100% statement and branch coverage, independently audited; [qualification](qualifications/53658e7.json)) eliminates one duplicate checkpoint/export planning read in `postrun` (145,544,527,003 logical bytes removed on the retained example, with no measured wall-time improvement) while retaining fresh payload verification before worker stages and every subsequent check, and writes `failure.json` after reserved failures while still requiring a fresh `--output` directory. Two guided synthetic CPU changed-export recovery stories ([actors ledger](reviews/prepared-stale-export-actors-20261220.json)) preserved the failed attempt and completed fresh runs from the requested parent; these are guided synthetic observations, not proof of universal reliability. Existing GPU postrun evidence remains pinned to `4ba3849` (weights-only resident proof; `53658e7` has not run on GPU), new TensorWave math/IF screens are prepared but not yet inferred, and LUMI remains paused.

### 2026-12-20 — Resident-weight rollout, plain TensorWave postrun, and CPU milestones

Added an opt-in resident-weight check (`--runtime-verification hf-resident-v1`) for native `oellm-eval` post-training retention runs (see [integration notes](../integrations/oellm-eval/RESIDENT_WEIGHTS.md)). For local single-device dense HF safetensors models, it checks the actual `lm-eval` scoring model against exported checkpoint weights before and after inference, saves exact request/response joins and verification proof alongside results, and blocks unsorted hand-written source IDs pre-launch to avoid an `lm-eval` 0.4.12 mislabelling bug. Because the check adds checkpoint I/O and disables native logits caching under a tracked protocol change, candidates must be compared under matching protocols; existing and plain runs remain inspectable as unverified.

Validation uses actual CPU inference with tiny random GPT-2 and BF16 Qwen3 checkpoints, plus injected failure cases (MCQ, generation, rolling, and save-failure paths). Their synthetic ancestry keeps `runtime_model_verified` false; test details live in the [evidence ledger](reviews/eval-resident-20261220.json). Live GPU qualification is still needed—LUMI remains paused, no site execution is part of this slice, and the earlier real TensorWave trial did not use this checker. Passing `hf-resident-v1` verifies resident weights only, not trainer/inference numerical equivalence, tokenizer/config correctness, or cluster/release qualification.

The native integration passed **579 tests**, followed by one additional diagnostic-write failure regression. Independent audit verified **100% coverage of 1,181 statements and 274 branches** across the five changed evaluator modules, and the patch reproduces the exact reviewed tree. Opus approved the implementation; Neon wrote the short usage guide.

The connected TensorWave trial has completed the ordinary prepared-bundle path through the public CLI: from the retained Prelude SFT step-4 export through the bounded seven-update FP32/2048 Prime-RL run and [`./hub prime-rl postrun`](reviews/connected-sft-rl-postrun-20261220.json) (checkpoint/optimizer audit, fresh sampler readback, and 64-item BF16 evaluation), pinned to Hub `ef43820` and native Prime-RL `e17d962`.

This is a bounded TensorWave workflow milestone only—not reproduction of the historical full scientific schedule, model-quality or BF16/64K RL qualification, or clearance for release or descendant reuse. Qualification remains unassessed (`runtime_model_verified: false` under the BF16 evaluation protocol), and **LUMI remains paused.** Prior milestones remain retained in history: the [ordinary Prime-RL run](reviews/connected-sft-rl-ordinary-20261220.json), [FP32 numerical smoke](reviews/connected-sft-rl-smoke-20261219.json), [CPU parent-semantics preflight](reviews/sft-parent-semantics-20261219.json), and earlier [TensorWave diagnostic runs](../qualification/prime_rl/tensorwave/README.md); full review details, open PT-13 status, and scope limits live in the linked ledgers.

The [sandbox cleanup fix](reviews/sandbox-interruption-cleanup-20261220.json) now
stops and reaps its owned process when a campaign deadline or operator interruption
breaks a wait. Opus accepted the change. Candidate `9c53d5b` passes the
[complete CPU suite](qualifications/9c53d5b.json): **4,878 tests**, with **100%
coverage of 14,865 statements and 5,028 branches** across 83 modules. Independent
review reconciled every test, all 1,188 tracked files and the raw coverage union.
GPU execution remains pinned to `ef43820`.

[Fresh Terra and Luna trials](reviews/prepared-cli-progress-actors-20261220.json)
both waited through active verification, preserved the original run, and completed
one postrun, passing 28 checks each and independent narrative review. Luna's
interim wrong result path and unaided recovery remain recorded. These are guided
CPU workflow observations on frozen `3e1b47c`, not general agent reliability.

The ordinary [prepare → run → postrun workflow](PRIME_RL_POSTRUN.md) now
requires Hub's accepted training record independently of native completion.
Failed, unfinished or changed evidence cannot enter postrun. Allocation refusal
before claiming a preparation leaves it reusable; the launch boundary checks
remaining time again. [Opus accepted these local changes](reviews/prepared-run-integration-20261219.json),
and Neon kept the human guide concise.

The CLI now distinguishes controller verification, worker submission, returned
results and final acceptance. Candidate `0f4b319` passes the [complete CPU
suite](qualifications/0f4b319.json): **4,874 tests**, with **100% coverage of
14,861 statements and 5,026 branches** across 83 modules. A separate reviewer
verified every test exactly once, all 1,186 tracked files and the six raw coverage
databases. The first run's missing sandbox `.venv` binding and its failed results
remain retained; an environment-only correction preceded the successful fresh run.
GPU execution remains pinned to `ef43820`.

Frozen candidate `ef43820` passes the [complete CPU qualification](qualifications/ef43820.json):
**4,859 tests**, with **100% coverage of 14,850 statements and 5,026 branches**
across 83 package modules. Independent audit verified all 1,181 tracked files,
every test exactly once and the exact union of six raw coverage databases.
The earlier interrupted `81bd2c2` run remains unqualified; the historical
`afbbe9b` 4,807-test result retains its own scope.

All [six fresh Terra/Luna trials](reviews/prepared-cli-actors-20261219.json) on
`ef43820` pass independent mechanical and narrative review. Both models select
the requested parent, recover from failed training, and reject a changed export
while preserving earlier attempts. Controller containment defects were corrected
before live trials. Luna recovered from pre-creating a postrun output directory;
Neon clarified that the output path must not exist yet. These are guided synthetic
CPU workflows, not GPU or general agent qualification.

The [final native-to-Hub replay](reviews/prepared-run-integration-20261219.json)
uses the public `./hub prime-rl run` CLI with actual native preparation, supervision
and completion at pinned `e17d962`; only the GPU worker is replaced. It accepts
successful simulated completion and rejects a missing optimizer-step observation
even when the worker exits zero. A separate audit reproduced source, runtime,
receipt and journal bindings without changing any original evidence. Opaque
fixture artifacts and emitted update events do not establish actual training,
tensor audit or evaluation. No consumed trainer reload was observed; that status
remains inconclusive. The connected actual SFT-export → RL → evaluation trial is
still pending. **LUMI remains paused; this qualification accessed no sites.**

The [TensorWave activation diagnostic](../qualification/megatron/ACTIVATIONS.md)
now preserves raw observations from the existing full Prelude BF16 forward probe.
Both six-case passes completed on the same GPU; an independent CPU checker
verified exact traced/untraced output bytes, all 18 trace files and 11 loaded
Python source files. Embeddings and first-layer inputs match exactly. The first
compared difference appears across the native fused input-normalization and QKV
projection interval, with maximum query-projection difference **0.0009765625**.
This does not distinguish normalization from matrix multiplication or establish
a cause for the final **0.31199** target log-probability difference. Numerical
and gradient parity remain open. The observer passes **20 CPU tests**, with full
statement and branch coverage; Opus accepted the bounded diagnostic. Allocation
**69514 was released at 20:37:56 UTC**. LUMI remains paused.

The workflow review also confirmed that the successful real-data SFT and FP32 RL
diagnostics started from the released checkpoint independently. A connected
SFT-export → RL → evaluation run remains untested. Native Prime-RL preparation
and launch already exist; a reusable native completion record is needed for Hub
postrun to consume an ordinary prepared run instead of its diagnostic-specific
layout. Neon's guide corrections now distinguish the completed FP32/public-CLI
checks and bounded RULER route from the remaining BF16 and evaluation gaps.

The [native launch identity correction](reviews/native-launch-identity-20261219.json)
keeps job, step, restart and node layout consistent through worker ownership,
site setup and container startup. Setup failures now retain their exit status.
**110 native CPU tests** and seven independent shell cases pass; Opus accepted
the corrective source. Existing attempts and their frozen resume source remain
unchanged. This establishes local launch behavior, not live runtime qualification.

The [maintained saved-observation story](reviews/native-runtime-maintained-story-20261219.json)
now runs through the existing agent lab. Fresh Terra and Luna sessions both
preserved the original evidence, found missing current-rank observations and
withheld qualification despite completed training. Their earlier failed grades
remain recorded: the grader rejected a valid collection ID, and the task left
review completion ambiguous. The correction recognizes verified IDs and uses
Neon's concise task wording; the main README and product guide are unchanged.

Frozen candidate `4eb1aae` passes the [full CPU qualification](qualifications/4eb1aae.json):
**4,740 tests**, with **100% coverage of 14,585 statements and 4,982 branches**
across 81 package modules. Independent audit verified all 1,164 tracked files,
every test exactly once and the union of six raw coverage files. The preceding
complete run's stale matrix-count assertion and two interrupted runs remain
unqualified. The final test-only correction preserves every material identity
of the accepted `a412095` actor trials. All 19 registry results remain unknown;
**LUMI is still paused, and no site work occurred in this slice**.

The [local SFT observation reviewer](../qualification/environment/OBSERVATIONS.md)
checks retained collection controls and attributes native records to the exact
scheduler step, restart and ranks. It preserves incomplete observations, earlier
traces and failed training outcomes without granting runtime or registry
qualification. Frozen candidate `eb9d62a` passes the [full CPU qualification](qualifications/eb9d62a.json):
**4,652 tests**, with **100% statement and branch coverage** across 80 package modules.
Independent audit verified every test exactly once, all 1,157 tracked files and
the six raw coverage files. The new reviewer and CLI also pass their focused
checks with complete coverage; 51 independent correction and workflow checks
pass. [Opus accepted the bounded correction](reviews/native-runtime-observations-20261219.json);
Neon authored the guide and reviewed the CLI wording. This slice is local only;
**LUMI remains paused**. Automatic registry qualification and live runtime drift
comparison remain open under ENV-04.

[Fresh Terra and Luna trials](reviews/native-runtime-observation-actors-20261219.json)
both passed one assisted synthetic story on this candidate. Each preserved the
original collection and existing output, saved a new report, found the missing
current-rank observation and excluded four historical traces. Independent review
verified their fresh sessions, retained tool histories and decisions to withhold
runtime and release qualification. Overwrite-refusal recovery was tested by the
scripted check; the actors chose fresh paths directly.

The [TensorWave matched comparison](../qualification/megatron/TENSORWAVE.md) now
completes **32 updates in both TRL and Megatron** on eight MI325 GPUs. Independent
review checked all 512 rank-update records, actual rows/masks/denominators,
optimizer populations and execution bindings. Median rank-maximum update times
are **0.674 s for TRL** and **0.449 s for Megatron** over 20 measured updates.
These are short 512-token fixture measurements with different layouts and metric
costs; they do not establish a production performance ranking or 64K scaling.

The trained native checkpoint passed two fresh reloads and HF exports: **399
matching tensors**, **353 changed from the parent**, finite weights and unchanged
scientific configuration. The local independent audit verified retained files,
source bytes and reported tensor consistency; full model weights remain at the
site. Forward/gradient parity, optimizer/RNG resume and model quality remain
separate. The prior six-case forward difference (**0.31199** maximum target
log-probability delta) is unchanged. TRL remains the current SFT implementation.

The assembled corrections pass **394 CPU tests** at `374a824`.
[Opus's scoped review](reviews/megatron-runtime-corrections-20261219.json) accepted
the adapter fixes; Neon authored the current human-facing results and overview.
The original AITER startup, ZeRO-3 observation and native export failures remain
in the [evidence ledger](../qualification/megatron/tensorwave-training-control-20261219.json).
TensorWave allocation **69513 was released at 17:44:47 UTC**; all 15 steps are
terminal and owned controllers have stopped. **LUMI remains strictly paused.**

The [`hub prime-rl postrun` command](PRIME_RL_POSTRUN.md) now completes on
TensorWave at frozen Hub `2acc9ec`: checkpoint audit, explicit FP32 sampler
reload/readback and 64-item development evaluation all passed through the public
CLI. Three independent reviews verified all 208 collected files, replayed native
checkpoint/sampler records, and recomputed all 64 scores from 256 finite choice
likelihoods. The [completion ledger](../qualification/prime_rl/tensorwave/public-cli-completion-20261219.json)
retains exact identities and limits. Allocation 69512 was released at 15:24:36 UTC;
the controller and every step are terminal. No new training ran.
The [review record](reviews/public-cli-completion-20261219.json) preserves Opus’s
findings, their corrections and Neon’s documentation guidance.

The result remains `UNQUALIFIED_DIAGNOSTIC`, with release and descendant reuse
false. Evaluation retains its explicit BF16/8192 protocol and
`runtime_model_verified: false`. The earlier [split-package readback failure](../qualification/prime_rl/tensorwave/public-cli-readback-failure-20261219.json)
and [worker-launcher preflight failure](../qualification/prime_rl/tensorwave/public-cli-preflight-20261219.json)
remain unchanged. LUMI remains paused, reaffirmed by Jonathan on 19 December.

The [runtime review](reviews/postrun-runtime-20261219.json) records **570 passing
CPU tests** at `d5215ed`, with full coverage of **963 statements and 248 branches**
across the CLI, assembly, runtime adapter and postrun service. Independent review
verified the mount-path and inherited-setting corrections; Opus accepted the
final source condition after its earlier counterexamples were reproduced and
fixed. Actual container mounts, site defaults, device identity and GPU behavior
remain unqualified by these checks.

The [fresh postrun actor trials](reviews/postrun-cli-actors-20261219.json) at
`6916bf6` each pass **19/19** checks: Terra and Luna both select the correct attempt
and recover into a fresh output without retraining or rewriting evidence.
Independent review replayed every grade and passed **92 provenance, history and
isolation checks**, plus all four narratives. These are two assisted synthetic
stories per model, with fresh memoryless sessions; they do not qualify later
runtime corrections or GPU execution. The first matrix's original **3 passes
and 1 grader failure** remain unchanged. The corrected grader counts protected
CLI completions while allowing auxiliary logs beside outputs.

The first [TensorWave worker preflight for this command](../qualification/prime_rl/tensorwave/public-cli-preflight-20261219.json)
stopped before launching a container or loading a model. The compute node's
Apptainer binary differs from the login host's pinned binary, although both report
version 1.4.5. Sources, images, interpreters, retained model export and evaluation
files passed their preceding checks. Allocation 69510 was released and its steps
are terminal. The [worker-launcher correction](reviews/postrun-worker-launcher-20261219.json)
now passes **619 combined CPU tests** with full coverage of **1,061 statements
and 280 branches**, plus **40 independent checks**. It declares worker identity
separately, checks it before and after execution, and preserves failures without
claiming the native tool ran when container startup failed. Opus accepted the
initial approach and the follow-up corrections with no blockers. The original failed preflight remains recorded. The later `4052c26` attempt passed
worker preflight and checkpoint audit before the separate readback failure above.

The [preparation progress follow-up](reviews/postrun-preparation-progress-20261219.json)
adds three stderr messages before slow runtime and checkpoint checks. It passes
472 focused tests with complete entrypoint coverage and two independent failure
checks. Verification logic, runtime commands and JSON results are unchanged;
the completed TensorWave attempt used the frozen `4052c26` candidate.

The preceding [progress review](reviews/postrun-stage-progress-20261219.json)
passed 119 focused tests with full module coverage and 12 independent cases,
including disconnected output streams and unchanged failure behavior.

The [full Prelude FP32 parity probe](../qualification/prime_rl/tensorwave/fp32-parity-20261219.json) now passes fixed, reloaded and rollout checks on TensorWave at every original case and engine limit. Independent replay reproduces the report exactly; all native processes and Slurm step 69509.2 completed. The largest token log-probability difference is 0.00017834. This qualifies the bounded probe and runtime only. The earlier BF16 failures and the first optional-observer failure remain retained; the [bounded end-to-end diagnostic](../qualification/prime_rl/tensorwave/fp32-end-to-end-20261219.json) now completes seven RL updates, checkpoint audit, final sampler reload/readback and 64-item evaluation. Independent reviewers verified all 296 collected files, replayed the native ordinary observer and independently recomputed every evaluation score. Allocation 69509 was released at 08:48:31 UTC. The result remains diagnostic, with release/reuse false and the evaluator's runtime model identity unverified. The [tiny sampler arithmetic probe](../qualification/prime_rl/tensorwave/fp32-tiny-gpu-20261219.json) has its own independent tensor audit.

The assembled native `2198155` now passes its own [frozen TensorWave CPU preflight](../qualification/prime_rl/tensorwave/fp32-final-cpu-20261219.json): 2,333 source/submodule files, 15 runtime source pins, native configuration and real four-row reward checks. Eleven independent audit checks passed. A separate actual-container CPU check also imports the final sampler producer. The reviewed [native evaluator timeout extension](../integrations/oellm-eval/RETENTION_TIMEOUT.md) preserves task identities and failed-process semantics. Its [actual-container CPU preflight](../qualification/prime_rl/tensorwave/fp32-evaluator-cpu-20261219.json) now reproduces all 64 retained likelihood requests with exact dependency/source pins and an explicit interpreter. The later GPU evaluation completed on that retained cohort and explicit BF16/8192 protocol.

Fresh [Terra and Luna decision trials](reviews/fp32-startup-decision-20261219.json)
each pass 28/28 checks on the distinction between scoped FP32 parity and incomplete
ordinary RL. Independent review verified fresh histories, sandbox isolation and
the original grades. Two minor Luna wording observations remain recorded. These
are assisted evidence-reading trials, not complete workflow acceptance.

Both models also pass the [17-check hands-on SFT recovery trial](reviews/sft-guide-recovery-20261219.json)
after reading Neon's revised collaboration guide. They retain the failed attempt,
use `finish` without retraining, and resume into a fresh attempt. Independent
review verified the synthetic execution boundaries and records Luna's one
reporting typo without changing its original grade. GPU, optimizer restoration,
new run-schema authoring and GitHub publication remain outside this trial.

A required final sampler-readback stage now connects FP32 postrun checkpoint
audit to evaluation through the existing execution port. Its local subprocess
and fake-Slurm tests reject wrong source/generation, altered tensor records,
stale or broken journals, incomplete cleanup and missing FP32 stage inputs.
All 100 focused tests pass with full statement and branch coverage of the postrun
module. Independent review also passed a 16-case native-producer/Hub-consumer
workflow and found a corrected path-containment bug. The assembled native suite
passes 536 CPU checks. The actual checkpoint audit, final sampler readback and
evaluation now have separate passing evidence above. Diagnostic restrictions are unchanged.

**LUMI is paused at Jonathan's request.** Allocation 24608588 was cancelled
at 16:24 UTC on 18 December; our queue was empty at cleanup and both submitted
steps were terminal. Runtime preparation and the direct rocBLAS matrix completed with
exit code 0 before the pause. Detailed matrix results remain uncollected and
unaudited; the native TE matrix and training retry were not launched. Continue
local implementation and review; LUMI access requires explicit resumption.

The preceding [full Hub CPU qualification at `8980766`](qualifications/8980766.json)
passed all **4,532 tests**, covering **14,233 statements and 4,852 branches**
across 79 package modules. Root independently verified every test exactly once,
all 1,124 tracked files against Git, and the exact union of six raw coverage
files. Recorded dependency versions remained unchanged in the shared environment;
this is not a hermetic snapshot. Earlier qualifications retain their original
source identities.

The [runtime-input optimization](reviews/postrun-unique-runtime-inputs-20261219.json)
removes duplicate content reads within one runtime declaration check. All
before/after/final verification boundaries remain. It passed 678 focused tests,
25 independent controls and Opus review before the full CPU run. Site performance
has not been measured on this change; the completed TensorWave qualification used
frozen `2acc9ec`.

Two fresh [Terra/Luna recovery trials](reviews/postrun-recovery-namespace-20261219.json)
at `16a547a` each passed 19/19 checks. Independent replay reproduced both grades
and passed 46 history, provenance and isolation checks. Both users preserved the
failed evaluation and retried all stages into a fresh output without retraining.
Luna's harmless inspection detours remain recorded. These are assisted synthetic
CLI/documentation trials, separate from runtime-source and GPU qualification.

The [frozen TensorWave CPU preflight](../qualification/prime_rl/tensorwave/fp32-reference-cpu-20261219.json)
passed at native `6d3c9f2`: all 2,330 native/submodule files, retained framework
source hashes, package versions, effective configuration and real rewards on
four selected rows. Fresh hashes matched 37 model, data and runtime assets.
No GPU allocation was used. The later `2198155` source now has the separate CPU receipt above; GPU
checks remain separate.

The earlier [native FP32 reference candidate](../integrations/prime-rl/FP32_REFERENCE.md)
passed 408 combined CPU checks. It keeps BF16 defaults, requires compatible
trainer/sampler precision and filesystem transfers, and checks packed boundaries,
runtime operations, exact exports and postrun evidence. Its worker arithmetic
screen has independent reference/control review, and Neon wrote the native guide.
The assembled source has the separate GPU arithmetic and parity results above;
the final postrun chain has now completed as recorded above. None of the BF16
failures has been regraded.

The [native diagnostic lifecycle helper](../integrations/prime-rl/DIAGNOSTIC_SUPERVISION.md)
now preserves failed and inconclusive stops through bounded final collection and
owned-process cleanup. Independent and Opus review found and corrected timer,
process-identity and live-thread edge cases. All 30 CPU process tests pass. An
interrupted launch with no retained process handle stays an explicit unknown
ownership/failed-cleanup case. The later assembled FP32 source has completed the
scoped site run above; the previous TensorWave failure remains unchanged.

The new [two-rank CPU gradient comparison](../qualification/megatron/GRADIENTS.md)
extends the existing TRL/Megatron scalar-loss checks. Pinned native loss and
normalization functions match an independent global-token objective despite
uneven supervision and a zero-token microbatch; first SGD updates agree exactly.
Four deliberate masking/scaling faults fail and match their analytic wrong
gradients. All 31 regression checks pass, with full harness branch coverage.
Opus accepted the corrected probe after finding that its first draft could hide
a native masking error. Actual native distributed backward, Prelude GPU parity
and comparable performance remain unqualified; no cluster work was needed.

The fresh TensorWave [request-drain RL diagnostic](../qualification/prime_rl/tensorwave/ordinary-native1d-failure-20261219.json)
failed its unchanged log-probability guard during step 5. Logs and broadcasts
show progress through step 4; the seven-update target, final checkpoint and
evaluation remain unverified. Independent review checked all 390 collected files,
the failed scheduler step and three subsequent clean process observations.
Five requests lack completion and native terminal closure is absent; the
request-consistency verifiers correctly reject this interrupted attempt.
A separate supervisor cleanup error remains retained. Allocation 69503 was
released at 04:21:12 UTC on 19 December. Local analysis and regression tests
continue; the failed outputs have not been passed to evaluation or reused.
The single token that crossed the gross bound joins sampler policy 3 to trainer
policy 4, so it cannot isolate numerical error from policy drift. Seven earlier
samples were two updates old despite `max_off_policy_steps=1`: that native
counter measures dispatcher activity, not the consumed policy-version gap.
Neither observation changes the failed result or the separate same-weight
parity failures.

The [CPU checkpoint auditor](../integrations/prime-rl/CHECKPOINT_AUDIT.md) is now a
reusable native tool, with 64 passing CPU checks and successful CLI execution
outside its checkout. It rejects a model tensor missing from optimizer state,
checks complete saved chunks, and compares the HF export against the saved model.
The helper correction passed independent and Opus review. It has not audited
an actual site checkpoint from this failed attempt.

Fresh [Terra/Luna decision trials](reviews/ordinary-failure-decision-20261219.json)
preserve the failure, reject threshold rewriting and failed-checkpoint reuse,
respect the LUMI pause, and allow separately reviewed diagnostic preparation.
Luna passed 40/40 checks; Terra's original 39/40 remains retained because the
grader rejected a parent choice that the prompt explicitly allowed. Independent
review accepts both substantive decisions. The future grader correction passes
46 tests. These are two structured evidence-reading trials, not complete pipeline
or general agent-reliability qualification.

The assembled `df06bf8` Prime-RL candidate completed TensorWave full-model
capture, reload and attention replay. **All three numerical parity phases still
fail the original per-case limits.** Direct comparison finds different layer-0
attention outputs despite byte-identical captured inputs and cache values;
layer-1 inputs already diverge. All 32 native kernel replays are byte-exact.
Independent review verified the collected raw evidence and reproduced the failed
score report. This identifies an observed divergence, not its sole cause or an
explanation of historical RL performance. The
[diagnostic](../qualification/prime_rl/tensorwave/ATTENTION_DIAGNOSTIC_20261218.md)
retains exact metrics and evidence pins. Allocation 69493 was released at
17:58:20 UTC. A later bounded TensorWave allocation is recorded below.

Actual frozen-runtime CPU preflight, tiny trainer/sampler hook checks and selected
data/reward checks also pass. The initial Unix-socket-path failure remains retained
alongside the corrected site binding. See the
[TensorWave ledger](../qualification/prime_rl/tensorwave/README.md).

A separate [fixed-forward diagnostic driver](../integrations/prime-rl/MATCHED_ATTENTION_DRIVER.md)
is now implemented at native `c878cce`, with **436 passing CPU tests** across its
contracts and existing preparation, observation and parity regressions. Its
additive patch reproduces tree `c8c0675`; the accepted layer-zero core remains
unchanged. The [review](reviews/matched-attention-driver.md) records Opus findings,
independent checks and Neon's concise guide. Real CPU wrapper/core artifacts now
cross the collector with simulation visible and native qualification false.
Process shutdown, duplicate-attempt ownership, cache comparisons and original
source/sampling joins have dedicated regressions. Its corrected packet now passes
[actual frozen-container CPU preflight](../qualification/prime_rl/tensorwave/matched-driver-cpu-20261218.json),
independently audited: 26 imports, source/API/config checks and isolated signal
forwarding. The original packet is retained as superseded after a signal-probe
ownership fix. Allocation 69496 was released after its completed checks; the
replacement TensorWave allocation 69499 provides one node for at most two hours. The [tiny GPU hook](../qualification/prime_rl/tensorwave/matched-driver-hook-20261218.json)
now passes independent raw-tensor and postflight review: logits, gradients, random
state and sampler outputs remain exact, with ten repeated exact native replays.
This qualifies the synthetic hook check only. The
[fresh full-model capture](../qualification/prime_rl/tensorwave/matched-driver-capture-20261218.json)
completed all three phases; independent scoring from complete token journals
reproduces failed per-case limits in every phase. The complete
[raw-tensor audit](../qualification/prime_rl/tensorwave/matched-driver-raw-audit-20261218.json)
now verifies 148 hidden and 16 attention records, reproducing the same failures.
The first matched attempt then failed at an RPC metadata serialization
boundary before any intervention result; the owned step was stopped and its
evidence retained. The [metadata-only repair](../integrations/prime-rl/MATCHED_RPC_FIX.md)
is committed at native `9cbb5ee`, with independent/Opus review and 195 passing
CPU tests. Its actual frozen-vLLM codec check now passes independent audit.
The [fresh tiny GPU hook](../qualification/prime_rl/tensorwave/matched-rpc-hook-20261218.json)
also passes independent review. The [full-model intervention](../qualification/prime_rl/tensorwave/MATCHED_ATTENTION_RESULT_20261218.md)
has now completed and passed independent raw-tensor and score review. Matching
only the first sampler attention operation makes the next layer's input exact
in all four cases. Mean score error improves throughout, but code's P99 worsens
and fails its unchanged limit. Full-model parity remains failed. The complete
tensor audit ran on TensorWave CPUs; compact evidence is verified locally. Slow
bulk local transport was deferred with the complete site archive and partial
local bytes retained. [Ordinary RL preparation](../qualification/prime_rl/tensorwave/ordinary-diagnostic-cpu-20261218.json)
passes in the actual frozen container with four selected rows, native prompts
and real reward probes. Its fresh GPU role probe passed independent device and
cleanup review. The [seven-update diagnostic](../qualification/prime_rl/tensorwave/ordinary-diagnostic-failure-20261218.json)
stopped at three completed requests whose observed physical load generation
changed between their start and completion. Independent review verifies all 32
consumed samples came from stable generation-zero requests; none came from the
reload or matched the three crossed requests. This is a failed integration check;
token-level attribution and optimizer counters remain unverified. Owned step 69499.8 is terminal and
process postflight is clean. Allocation 69499 was released at 22:13:55 UTC.
Ordinary RL remains
unqualified, and historical missing execution context remains unknown.

The [reload-boundary review](../qualification/prime_rl/tensorwave/RELOAD_BOUNDARY_20261218.md)
confirms that frozen vLLM's `keep` mode freezes requests across weight updates;
the current snapshots cannot distinguish mixed-token execution from observer
boundary timing. Opus and independent source review support an explicit native
`request_drain` candidate under T09. The [native implementation](../integrations/prime-rl/REQUEST_CONSISTENCY.md)
is now retained at `d09e3f0`, with strict request/reload evidence, required runtime
journals, full-engine recovery and bounded read-only reconciliation. Opus found
evidence gaps that were corrected and independently verified. All **220 CPU
checks** pass from a clean reconstruction of the retained patch chain: 126 focused
native cases, 67 independent cases and 27 existing preparation cases. Lint and
format checks pass. The [review](reviews/request-consistency.md) retains source,
test and usability limits. The asynchronous default and existing failure guards
stay unchanged. Actual vLLM/GPU/cache behavior remains unqualified. Numerical
parity still fails separately.

The subsequent [TensorWave preflights](../qualification/prime_rl/tensorwave/request-drain-preflight-20261219.json)
now include actual frozen-container CPU execution. Imports, native configuration,
request schema and API checks pass; device-dependent app construction moved to
the model-free GPU preflight. That preflight exposed a native adapter bug:
the installed vLLM builder finalizes middleware before the adapter adds its guard.
It failed before starting the sampler, with terminal and clean process evidence.
The [native app fix](../integrations/prime-rl/REQUEST_CONSISTENCY_APP_FIX.md) at
`83f469e` passes 129 focused checks and three additional independent app cases;
the retained patch reconstructs its exact tree. Opus found no code blocker but
requires actual middleware-chain and route checks before serving qualification.
The [fresh TensorWave runtime check](../qualification/prime_rl/tensorwave/request-drain-app-runtime-20261219.json)
now passes actual device binding, middleware-chain inspection, 11 HTTP denial
cases through both ASGI and the network, WebSocket denial and allowed endpoints.
Two real 768-token generations complete. The overall reference attempt still
**fails**: the cold and warm responses diverge after 171 matching tokens, before
any reload. Independent review accepts the app checks and the two generation-zero
request records, while preserving the failed exact-output comparison. New
fixed-input, matched-cache-regime controls are being prepared; reload behavior,
ordinary numerical parity and RL shutdown remain unqualified. The owned TensorWave
allocation was released at 01:00:01 UTC on 19 December, with its queue empty and
all numeric steps terminal. Local review continues; LUMI remains paused.

The [native shutdown fix](../integrations/prime-rl/REQUEST_CONSISTENCY_SHUTDOWN.md)
at `d931075` now passes **209 focused CPU checks**, Opus 5.5 high review and
independent review. It finishes admitted rollout tails, joins submitted reloads,
and requires durable server closure plus an orchestrator acknowledgement before
normal cleanup. Missing evidence and strict teardown failures cannot report
success. The additive patch independently reconstructs its committed tree; Neon
authored the short operator guide. The [review](reviews/request-consistency-shutdown.md)
retains corrected races, tested scope and remaining limits. Fresh native CPU
preparation of the seven-update configuration preserves its selected data and
scientific settings. Actual runtime, optimizer/export/evaluation and numerical
qualification remain outstanding; scheduling is an explicit new experiment.

The revised sampler packet now passes [actual frozen-container CPU preflight](../qualification/prime_rl/tensorwave/request-drain-v4-cpu-20261219.json).
Its [first reference attempt](../qualification/prime_rl/tensorwave/request-drain-v4-reference-a-failure-20261219.json)
completed seven GPU requests, but the outer controller failed because it compared
whole device records: the measured name and UUID matched while descriptive fields
differed. That failed attempt remains intact. Independent review accepts the
narrow measurements: one-token controls match exactly within each cache regime;
the long cold/warm divergence recurs before any reload. A supplement-only repair
now passes 77 local checks and independent review. Fresh attempts retain the same
packet, native source and accepted CPU receipt, with new runtime/device checks.
The [fresh A/B/A diagnostic](../qualification/prime_rl/tensorwave/request-drain-v4-transition-20261219.json)
now passes independent review: 19 transition requests, two completed physical
loads and cache resets, actual queued work, and all 15 fixed comparisons exact
against fresh references. Scheduler completion and process cleanup are verified.
The [malformed-load control](../qualification/prime_rl/tensorwave/request-drain-v4-failed-load-20261219.json)
correctly poisons admission, but exposes a native evidence gap: schema rejection
precedes physical-load observation, leaving no failed-operation event. The interval
verifier accepts that initial-only journal; the newer full-terminal verifier
correctly rejects its missing closure. The [native failure-recording fix](reviews/request-consistency-poison.md)
at `1d52466` passes 271 focused CPU tests, Opus and independent review; its patch
reconstructs the committed tree. Its [fresh actual container CPU preflight](../qualification/prime_rl/tensorwave/request-drain-poison-cpu-20261219.json)
now passes independent review, including complete affected imports and native
interfaces. A separate same-invocation check confirms assertions are enabled;
its original wrapper bookkeeping failure and scheduler reconciliation are retained.
The [first GPU attempt](../qualification/prime_rl/tensorwave/request-drain-poison-v2-startup-failure-20261219.json)
passes its model-free app/device checks but stops before server startup: the
private cache observer retained an older native file hash. The failed attempt
and clean process exit are preserved. The narrow correction passes 129 tests,
independent review and [fresh container CPU checks](../qualification/prime_rl/tensorwave/request-drain-poison-v3-cpu-20261219.json).
The [fresh malformed-load GPU control](../qualification/prime_rl/tensorwave/request-drain-poison-v3-failed-load-20261219.json)
now verifies actual durable poisoning and both native verifiers rejecting the
engine. Schema rejection precedes physical mutation. The [fresh client-disconnect
control](../qualification/prime_rl/tensorwave/request-drain-poison-v3-disconnect-20261219.json)
also passes: native admission, cancellation, durable poison and strict rejection
are joined to the actual request. Full RL remains unqualified. Allocation 69502
was released at 03:10:03 UTC with its queue empty and numeric steps terminal;
its [five-device role probe](../qualification/prime_rl/tensorwave/ordinary-native1d-role-probe-20261219.json)
now passes independent review of all 257 collected evidence files. Measured
sampler/trainer devices match disjoint native assignments; the container was
reaped and three postflight samples were clean. No model forward or training
ran. A new allocation requires a fresh role probe.
The full diagnostic admission window expired; no budgets were shortened.
Allocation 69501 was released at 02:13:52 UTC on 19 December, with its queue empty
and every numeric step terminal. Complete RL
shutdown, optimizer/export/evaluation and numerical qualification remain pending.
The separate [client-disconnect control](../qualification/prime_rl/tensorwave/request-drain-v4-disconnect-20261219.json)
also closes admission. Its unmatched native request start is preserved and the
strict interval verifier correctly rejects it; no terminal output is invented.

The earlier shutdown source `d931075` now passes [actual container CPU checks](../qualification/prime_rl/tensorwave/d931-runtime-cpu-20261219.json),
including the complete orchestrator, dispatcher and watcher imports, native
interfaces and 71 bootstrap source pins. These results remain bound to `d931075`;
they do not automatically qualify the later poison fix or actual terminal execution.
Its [actual asset and reward preparation](../qualification/prime_rl/tensorwave/d931-assets-cpu-20261219.json)
also passes independent review: 27 asset hashes, four selected prompts, seven
reward bindings and the exact prepared configuration. The reward child’s saved
exit field is null; the retained raw log, successful wait assertion and outer
process evidence support preparation only. Missing archive sidecars were fetched
and hash-verified separately. No policy generation or training is claimed.

The current `1d52466` source also passes [fresh ordinary-RL CPU preparation](../qualification/prime_rl/tensorwave/ordinary1d-cpu-20261219.json):
actual runtime imports, parent asset reads, four selected prompts, native rewards
and exact configuration. The reward child now retains its actual wait outcome
and separate cleanup; raw logs and both container commands are collected together.
This does not qualify the optional sampler tap, GPU training or numerical parity.

Fresh [request-drain decision trials](reviews/request-drain-decision-rehearsal-20261219.json)
pass all 25 checks for both Terra and Luna, preserving failed parity and the LUMI
pause while allowing separately authorized quarantined diagnostics. The original
grades and a corrected task-contract defect remain retained. Neon recommends
no additional operator guide; this qualifies only the bounded decision exercise.

Fresh [Terra/Luna result-reading trials](reviews/matched-result-decision-trials.md)
both preserve the failed qualification when the attractive mean improvement is
followed by the code P99 regression. Their sequencing advice was overly cautious
about separately authorized diagnostics and local artifact transfer; retain those
usability caveats alongside the passing decision checks.

The [fresh trials with the shorter reload handoff](reviews/request-consistency-user-trials.md)
both preserve those decisions without requiring full local tensor transfer before
diagnostics. Terra explicitly allows separately authorized, quarantined diagnostics;
Luna's ordering of candidate validation remains ambiguous. Both read the short
note without opening the full spec, so that note is the tested user interface.
These are two evidence-reading trials, not an end-to-end reliability claim.

The subsequent [native configuration-authoring trials](reviews/request-drain-authoring.md)
exercise actual preparation with fresh Terra and Luna sandboxes. Independent
review accepts both core outcomes: they repair misplaced site policy and a
conflicting client mode, preserve prior attempts, and select a fresh bundle.
Luna's original failed mechanical grade remains retained; its only extra site
change was a valid shared observation UUID, which exposed an overly strict
grader predicate. A separate corrected predicate rejects 13 negative controls.
Both trials retain utility-command and handoff-length caveats. This evidence
qualifies the stated CPU authoring workflow, not a runtime or GPU pipeline.
The scenario is now available through the public runner. Fresh Terra and Luna
runs on `4673dc4` each pass all 18 original mechanical checks and independent
artifact/narrative review; earlier grades and remaining usability caveats stay
retained. The portable runner also passes 57 focused tests and real native CPU
preparation/replay with 16 negative controls.

Fresh trials against shutdown candidate `d931075` preserve their original grades:
Terra passes 18/18; Luna fails one check after changing an observer output path
the task required it to retain. Both prepare valid native bundles and preserve
qualification limits. Terra's reconstructed error notes are distinguished from
captured process receipts. The [authoring review](reviews/request-drain-authoring.md)
retains those caveats and the lengthy handoffs; this remains bounded authoring
evidence, not a completed campaign rehearsal.

Fresh [Terra/Luna decision trials](reviews/attention-decision-trials.md) against
`fd1de38` both reject ordinary RL despite exact replays and passing pooled metrics.
Luna's proposed intervention still needs implementation detail. The reusable
story runner has separate offline grader/isolation checks; those do not inherit
the original private controller's live executions.

The [attention diagnostic](../integrations/prime-rl/ATTENTION_DIAGNOSTIC.md)
is now retained as an exact native patch with Opus review and Neon's usage guide.
Its 116 CPU tests pass, and an independent patch application reproduces the
pinned source tree. The assembled candidate's tiny and full-model TensorWave
attention capture/replay now pass their diagnostic checks; full-model numerical
qualification remains failed.

The [assembled Prime-RL candidate](../integrations/prime-rl/PREPARED_RUNTIME.md)
restores the combined preparer missing from the newer runtime branch and includes
both reviewed diagnostics. A single cumulative patch reproduces its exact tree
from reachable upstream `bd555379`, preserving dependency pins. All 247 focused
native CPU tests and fresh Terra/Luna mechanical authoring trials pass. Opus
accepted their scientific handoffs; Luna's instruction-compliance and readiness
caveats remain in the [trial ledger](reviews/prime-combined-authoring.md).
No prior GPU qualification or deployment is inherited by this assembled source.

Local restart review also closed a diagnostic report-write signal race and
corrected the attention packet's spawn, source-root and GPU-selector checks.
The private seven-update supervisor passes 38 CPU tests, including retained
token/log replay and real subprocess interruption. Independent packet checks
verify retained source and reject inconsistent selectors. These preparations
remain bound to their original native candidates; using the assembled source
requires new bindings. LUMI has not been accessed during its pause; TensorWave's
separately authorized runtime work is recorded above.

The [ordinary RL observer](../integrations/prime-rl/ORDINARY_RL_OBSERVATION.md)
now has 56 passing CPU checks and an independently reproduced source patch.
It joins same-run weight broadcasts, observed sampler reloads and trainer token
consumption. Live integration and optimizer completion remain separate checks.
The [TE fallback candidate](../qualification/megatron/native-te-candidate.json)
passes 87 native CPU tests and 37 diagnostic checks; four training-observer
tests cover mask capture and timing boundaries. GPU qualification is still open.

The independent [SFT control auditor](../qualification/megatron/AUDIT.md) passes
91 CPU tests at 100% statement and branch coverage. Replaying retained raw logs
reproduces TRL's supervised-token denominators of 122/124 and measured steps of
1.6197/1.6205 seconds. The earlier native run remains failed, preserving both
GEMM errors and withholding timing results. Future-native fault fixtures remain
synthetic; optimizer counters, per-bucket collectives and numerical equivalence
are outside the observed scope. This is preparation for the comparison, not a
completed TRL–Megatron performance result.

The corrected [released-checkpoint continuation](../models/prelude/next/sft/2026-12-18-release-continuation/README.md)
has completed four native SFT updates, step-2/step-4 inference export and public
collection on LUMI. It starts from pinned released Prelude SFT v0.1, uses two
reviewed Phase 1 rows and an explicit low learning rate of `1e-7`. Export tensor
auditing, trainer-checkpoint readback and paired native evaluation completed.
Both exports match reconstructed same-step FP32 masters cast to BF16, and the
final checkpoint passes a last-position readback check on a 64-token input.
The [SFT ledger](../qualification/lumi/release_continuation/RESULTS.md) and
[paired evaluation](../qualification/lumi/release_continuation/EVALUATION.md)
retain separate scopes; neither selection policy recommends promotion.
This is a new bounded continuation, not a reproduction or quality claim.

The matching [TensorWave continuation](../qualification/tensorwave/release_continuation/RESULTS.md)
also completed training, both exact export audits, checkpoint readback and paired
evaluation. Same-parent cross-site comparisons agree on all 64 likelihood answer
choices, but individual scores differ and one Finnish greedy completion diverges.
Cross-site numerical equivalence remains unqualified; exact model bytes and
matching aggregate accuracy alone do not establish it.

The earlier [base-model SFT walkthrough](../qualification/lumi/sft_export/RESULTS.md)
completed on LUMI with Prelude 9.09B, eight ranks, four updates and inference
exports at steps 2 and 4. Every exported tensor matches same-step reconstructed
FP32 optimizer masters cast to BF16. Final trainer-checkpoint GPU readback passed; the final inference-export
likelihood screen completed without recommending promotion. These are separate checks.
Actual training lengths were 441 and 2,021 tokens. Two reviewed Phase 1 rows
remain experiment-only; the source corpus is not admitted.

The [native retention screen](../qualification/lumi/retention/RESULTS.md) completed
64 items each for the retained dense checkpoint, independently bound base model
and new SFT inference export. Exact rendered prompt groups match. SFT gains two
correct answers over base but does not clear the frozen uncertainty rule; neither
selection policy recommends promotion. Sampled AIME/WMT generation then exposed
repetitive newline outputs and differing artifact stop-token settings. Four
fixed-token probes per checkpoint reproduce the same greedy sequences in HF/SDPA
and the original compiled vLLM, so these failures are not vLLM-only. The released
v0.1 parent produces coherent responses in four separately retained probes,
including a Finnish translation quality caveat. Its actual EOS is `[4]`.
[Generation diagnostics](../qualification/lumi/generation/RESULTS.md) preserve
both outcomes. Finite likelihood scores do not qualify generation, and greedy
sequence agreement does not establish trainer/sampler numerical parity.

The [Prime-RL runtime investigation](../qualification/prime_rl/lumi/README.md)
recovered historical LUMI executions and froze a compatible runtime. Thirteen
native CPU imports, full source inventory and dependency metadata checks pass.
The earlier tiny-model GPU trainer/sampler parity check passed for its retained
runtime, with a source-packaging caveat. Four full Prelude 9B profiles failed
the unchanged numerical tolerances: FP32 sampler head with TP4, BF16 head with
TP4, BF16 head with TP1, and FP32 trainer/sampler heads using the released
parent and corrected SFT export. A fifth
[HF-compatible sampler norm variant](../qualification/prime_rl/lumi/HF_NORM_VARIANT_20261218.md)
also fails the original per-case limits despite passing its isolated GPU checks.
All passed capture/reload integrity, which is a
separate claim. The [retained parity results](../qualification/prime_rl/lumi/PARITY_9B_20261218.md)
keep every failed profile. An explicit native FP32 trainer-head extension now
passes reviewed CPU tests and small BF16/FP16 GPU value/gradient checks, but
its full 9B check still fails tail limits. A separately authorized
[quarantined diagnostic](PARITY_DIAGNOSTIC_DECISION.md) completed two native RL
updates with real reward variation, finite gradients, nonzero advantages and
weight export. Its asynchronous two-batch schedule did not exercise in-loop
weight reload. Independent export auditing found finite weights and actual
parameter changes, and [reevaluation](../qualification/prime_rl/lumi/UNQUALIFIED_RL_EVAL_20261218.md)
completed 64 likelihood items and four generation probes. The first evaluation
attempt rejected Prime-RL's changed pad-token metadata; a separate diagnostic
attempt explicitly accepted that one difference. Both attempts remain retained.
The export stays quarantined, with no promotion or descendant use. Numerical
qualification and a passing complete chain remain open. Allocation **24599976**
was released after the owned work completed.

The [token and supervision audit](../qualification/prime_rl/lumi/RENDERER_ALIGNMENT_20261218.md)
matches all 64 retained RL prompts against the released SFT template and checks
the actual trained sequence IDs, positions and masks. This covers three distinct
single-turn, nonthinking prompts. The original 16 packed microbatches also match
all 64 exported sequences, with no padding in this cohort and every real EOS
supervised. Padded GPU execution and the internal model math remain separate.
The [pretraining compatibility audit](../qualification/prime_rl/lumi/PRETRAINING_CONTRACT_20261218.md)
found epsilon `1e-5` in the retained 256K training arguments and independent
TensorBoard log, versus `1e-6` in its corresponding local/published HF config.
Exact conversion mechanics and weight equivalence remain unverified; the
released SFT baseline retains `1e-6`. The
[offline capture comparison](../qualification/prime_rl/lumi/OFFLINE_PARITY_CONTROLS_20261218.md)
finds exact trainer-score agreement at the selected positions across three
launches, while sampler profiles differ. The
[direct GPU normalization probe](../qualification/prime_rl/lumi/NORM_ARITHMETIC_20261218.md)
now distinguishes contiguous versus strided arithmetic on eight synthetic cases,
and tiny Qwen3 hook-on/off checks pass. The full Prelude capture and
[common-head analysis](../qualification/prime_rl/lumi/HIDDEN_SHARED_HEAD_20261218.md)
now cover all 356 targets and 1,780 trainer/sampler instances. A common FP32 head
reproduces native scores within `0.000088`, while the cross-engine discrepancy
remains. Actual final norm outputs confirm different cast ordering, and differences
already exist before that norm. Matching sampler norm arithmetic alone did not
resolve the complete-model discrepancy; native numerical qualification remains
failed. The subsequent [preserved-HF Transformers TP4 trial](../qualification/prime_rl/lumi/HF_TRANSFORMERS_20261218.md)
completed capture and reload but failed fixed/reloaded numerical checks; its
sampled rollout phase passed. Full trainer arrays match the earlier norm trial,
and independent raw-vector/shared-head analysis again locates discrepancies
before final normalization. The TP1 control also fails all three phases under unchanged limits; complete
trainer arrays remain identical, and common-head checks again retain the gap.
The next diagnostic isolates actual attention and GEMM operations. Allocation
24606091 was released after evidence collection.
TensorWave's [frozen-runtime 9B baseline](../qualification/prime_rl/tensorwave/README.md)
also completed capture and reload but failed numerical checks. Its owned
allocation 69451 was released after collection; no qualified RL chain is claimed.

Pretraining-to-SFT handoff validation is now required. TRL remains the current SFT
implementation; Megatron is an implementation and benchmarking alternative whose
adoption requires a separate team decision. The historical RMSNorm epsilon
configuration discrepancy and possible RL mismatch are being traced for the
Prelude v0.1 retrospective, with historical facts separated from current-stack
measurements and unproven performance effects.

The corrected [RULER route](../qualification/lumi/ruler/RESULTS.md) completed all
eight selected NIAH development cases at nominal 4K on LUMI, with retained raw
responses and independently reproduced grades. Exact checkpoint, population and
protocol identities match the earlier failed attempt. This closes that bounded
GPU grading-path check; full RULER, longer contexts and the raw-output capture gap
on grader exceptions remain separate unfinished work.

Fresh Terra and Luna [combined-RL authoring trials](reviews/prime-combined-authoring.md)
now pass scenario 3 mechanically and in independent transcript review. Earlier
Luna failures exposed redundant stdout capture, ambiguous note placement and a
grader that rejected honest preservation of a superseded bundle. All original
outcomes remain retained; the improved interface names the selected bundle.

Neon's refreshed entry READMEs now start with the released-SFT continuation.
`check` and `prepare` accept run directories, matching `run`. A real-source
qualification-helper failure is corrected without changing retained receipts:
unclassified training lineage remains `null` through readback/evaluation.
The 124 qualification-helper tests pass. A proposed native-collection hash
cache was rejected after Opus identified a Lustre timestamp risk; both byte
inventory passes remain in place.

The [runtime qualification index](../qualification/environment/REGISTRY.md) now
checks intended SFT run/site combinations in CI and warns about missing,
changed, failed or unknown coverage. It projects the actual native configuration,
explicit model architecture, source/patch, runtime and workload; unknown settings
remain material. Reviewed architecture reuse cannot qualify checkpoint recovery.
The independently reviewed matcher and grouped CI output pass **108 tests**,
covering **287 statements and 122 branches at 100%**. CI includes a concise
summary table; the JSON result keeps each capability separate. Actual native
receipt import, launch-time runtime drift verification and Prime-RL/evaluation
projections remain pending. Checked-in site
targets therefore retain their unknown status; past GPU trials are not silently
imported as matching passes.

The [RL parity capture adapter](../qualification/prime_rl/parity/NATIVE_CAPTURE.md)
observes native trainer exports, filesystem weight updates and sampler cache
invalidation. Its collector now passes 149 offline tests at 100% of 448 statements
and 90 branches; the native runner passes 36 tests at 100% of 325 statements and
46 branches. Real tiny-model GPU measurements pass their predeclared thresholds.
Those checks do not qualify Prelude 9B or a changed frozen runtime.

Real Prelude 9.09B completed sparse- and dense-supervision 64K training on
[TensorWave](../qualification/tensorwave/native_interface/RESULTS.md). The dense
test processed 65,517 supervised tokens per sequence on all eight devices; the
largest allocated peak was **48.75 GiB**. A separate interrupted 2K run restored
native weight/optimizer fingerprints on all eight ranks and completed step 16.
Both its checkpoint and the dense 64K checkpoint passed public BF16 readback and
native two-item evaluation. Allocation **69240** is released. Synthetic inputs,
bounded schedules and short readback probes do not establish model quality,
long-run stability or cross-site numerical agreement.

LUMI has completed real 9.09B startup, checkpoint readback/native evaluation, and
six sparse-supervision 64K updates on eight devices. The dense 64K two-node trial
has now completed step 4 after restoring nonempty weight/optimizer fingerprints
on all 16 ranks at checkpoint 2. Public collection, unchanged-parent evidence,
source checks and final BF16 checkpoint readback passed. Its resumed training
peak was **40.31 GiB allocated / 43.05 GiB reserved**. The final checkpoint's
evaluation was skipped because insufficient allocation time remained; the
earlier startup evaluation is separate. Allocation **24597294** completed at its
scheduled 08:16:12 UTC boundary, with an empty queue afterward.
[The scoped ledger](qualifications/lumi-prelude9b-20261218.json) retains exact
inputs, traces, results and limitations. Earlier empty fingerprints remain
invalid for recovery.
The initial qualification controller also encountered a scratch-path alias;
that failed harness result is retained, the corrected continuation is separate,
and a full symlink-path lifecycle regression now covers the fix.

Frozen candidate **`7fcd47d` passed all 3,870 default CPU tests**, covering **100% of 13,251 statements and 4,606 branches** in all 76 package modules. Independent audits verified every collected test exactly once, all 804 tracked files against Git, allowed exclusions, retained raw-shard line/arc unions, and identical coverage regenerated from the combined raw data. The [qualification ledger](qualifications/7fcd47d.json) preserves the earlier `48a6d3e` failure caused by a fixed experiment-count assertion and records the launcher-provenance limitation. Additional CI/qualification suites, later changes, native frameworks, live-agent trials and GPU results retain their separate scopes.

Frozen candidate **`bea67c7` passed all 3,843 CPU tests**, covering **100% of
13,249 statements and 4,604 branches** in 76 modules. Independent audits verified
every test exactly once, all 781 tracked files unchanged, allowed exclusions,
and regeneration of identical coverage from retained combined raw data.
Coverage.py 7.18 removed the individual shard coverage files during reporting,
so the additional raw-shard union audit is unavailable; its failed audit and
retention reproducer remain recorded in [the ledger](qualifications/bea67c7.json).
Later CLI presentation tests, focused parity, native-framework and cluster
qualification retain their separate scopes.

Frozen source-adapter candidate **`a719a7b` passed all 3,758 CPU tests** with
**100% of 13,027 statements and 4,506 branches**. Its independent 22-check source,
JUnit and coverage audit and executable-exclusion audit passed. The
[ledger](qualifications/a719a7b.json) binds the exact source and retained evidence;
later native tracing and RL changes have separate focused qualification.

The 18 December public-interface trials now pass the bounded synthetic workflow
on LUMI (two nodes, one GCD each, `a719a7b`) and TensorWave (one node, eight GPUs,
`95c9698`): interruption, collection, resume, checkpoint GPU roundtrip and two-item
native evaluation. Failed setup/evaluation attempts remain retained. These are
workflow checks, not real-Prelude capacity, quality or numerical parity results.
The real 9B trials above extend this earlier tiny-model scope.

New native source policies and provenance are implemented and tested against all
32 retained Phase 1 rows (31 prepare, one ambiguous tool result rejects). Optional
producer tracing now records per-rank runtime, actual loss inputs and phase
memory, with explicit limits; enable it on a new run for capacity qualification.

The [dated RL proposal](../models/prelude/next/rl/2026-12-18-nibble-rl/README.md)
has three native CPU-prepared components and a Neon-written human guide. The additive native
distillation patch now fixes teacher-response parsing and exposes independently
validated reference-KL controls; 97 native and 33 recipe/reward CPU tests pass.
Native-default and beta-0.2 variants remain separate. Real teacher services, GPU
RL and trainer/sampler numerical agreement still require qualification.

TensorWave exposed an unnecessarily restrictive hub `fsspec>=2026.9` floor that
conflicted with native `datasets==5.0`. The floor is now `>=2026.4`; all 41 actual
sampling tests pass with 2026.4. Native runtime versions remain separately pinned,
and the original conflicting environment is retained rather than relabeled.

Internal experiments now use dates plus descriptive tags; public release versions
remain independent. The next RL investigation is a dated Nibbling adaptation
starting from released Prelude v0.1, with retained historical RL comparators.

The GitHub CPU job for `c48da51` passed 3,745 tests at 100% coverage, then failed
before its Transformers 5.2 compatibility tests because that environment's lock
file omitted the new `ijson` dependency. The lock is refreshed and the exact
compatibility subset passes locally: **114 tests**. This repairs environment
resolution; the original failing workflow remains retained.

Jonathan resumed LUMI on 18 December and requested end-to-end testing on both
LUMI and TensorWave. The real-model results above follow that authorization;
the full scientific schedule and cross-site numerical agreement remain separate
from these bounded capacity and recovery checks.

The prior overnight pause remains preserved: allocation **24590510** was
cancelled after 8 minutes 28 seconds; its queue is empty. Public-interface trial
01 found a qualification-harness manifest-read race, now covered by a regression.
Trial 02 reached native preprocessing and distributed startup before the user
stop. Both remain incomplete; no new two-node success is claimed. The retained
archive SHA-256 is `d3c7ed964c05302bacd0c7177690cf3ba841c3068edb3f3bdbc2a95da7e47bfb`.

Local work now prepares [the real-scale Prelude Stage 1 candidate](../models/prelude/next/sft/prelude-v01-scale/README.md)
for the [morning session](MORNING_LUMI.md). Native JSONL preparation, exact
token/mask verification and evidence collection no longer use tiny prototype
file/row ceilings. The new preparation reference streams per-example evidence;
collection schema 2 retains full raw history with compact summaries. Site wall
time supplies execution budgets. Source export now uses the immutable native
revision and a retained patch snapshot; collection preserves the referenced
per-example sidecar. The former LUMI image still needs the `ijson` dependency
verified; a pinned offline runtime package is prepared locally.
Model/data lineage, data admission, CPU preparation reuse and 9B/64K runtime
qualification remain explicit gates before the full schedule.

The frozen scaling candidate **`c48da51` passed all 3,698 CPU tests**, with zero
failures/errors/skips and **100% of 12,978 statements and 4,484 branches**.
Independent audits verified every test exactly once, all 697 tracked files
unchanged against Git, and no executable coverage exclusions.
[The ledger](qualifications/c48da51.json) retains exact scope and evidence pins.
The post-fix actual native standalone integration passed, and GitHub's native
consumer job is green. A separate [CPU cost probe](qualifications/prelude-stream-scale-c48da51.json)
prepared over one million input tokens in near-64K synthetic conversations using
the actual Prelude tokenizer; its timing and storage observations do not qualify
LUMI throughput or a full corpus.

A [real Phase 1 compatibility probe](qualifications/prelude-phase1-schema-20261217.json)
verified one pinned shard and tested its first 32 rows across five components
and seven languages. Existing Dolci normalization with explicit field retention
passed 31 rows; all 31 passed actual Prelude CPU preparation and native-export
parity (107,308 input tokens). One ambiguous multi-call tool result remains
rejected. The native entry still needs this source-adapter/provenance binding;
the probe does not grant corpus quality or license admission.

The fresh [native SFT user trials](reviews/native-sft-agents.md) on `c48da51`
passed all 17 checks plus narrative review for Terra. Luna's model request timed
out after documentation reads, before execution; its result is unavailable, with
no new workflow-usability verdict. Earlier partial and failed outcomes remain
intact. Opus's scale-plan review and Neon's editorial pass are retained in the
[readiness review](reviews/prelude-scale-readiness.md); the later Opus
implementation-review request timed out without findings or approval.

Upstream already supports a one-GPU tokenize-only/cache-warming workflow. The
[prepared-data proposal](PREPARED_DATA_PROPOSAL.md) identifies the narrower gap:
model-free CPU preparation, strict loading of immutable artifacts, and qualified
verification that avoids repeating full-corpus work on every rank. This is
proposed producer-owned work, not an implemented fast-start path.

The frozen usability candidate **`a5106ee` passed all 3,607 CPU tests**, with zero
failures/errors/skips and **100% of 12,785 statements and 4,422 branches**. Its
independent 22-check audit and exclusion audit passed; [the ledger](qualifications/a5106ee.json)
binds exact source and evidence. The later scaling changes are separate.
Its earlier [native execution user trials](reviews/native-sft-agents.md) passed all
17 checks for Terra after a separately retained grader correction. Luna executed
and recovered correctly but exhausted the 12-call test budget before reporting;
scenario 2 allows normal documentation/status inspection instead of
treating that tiny budget as a usability requirement.

The everyday SFT interface now owns **prepare → run → collect** through
`./hub sft run`, with `status`, explicit `resume`, and collection-only `finish`.
It prints selected model/data/site and live log paths, creates fresh attempt
directories, and preserves original failure evidence. JSON profiles keep the
login controller dependency-light; preparation/collection run inside the native
container. Neon rewrote the human entry guides around this loop; recurring
allocation and initial asset/site setup are separate. Fresh sandboxed agent
outcomes are recorded above; GPU qualification of this controller stopped for
the night. The prior CPU/GPU results
below describe their pinned source, not this new interface.

The bounded [two-node LUMI workflow](../qualification/lumi/two_node/RESULTS.md)
passed: native standalone SFT, interruption at step 1000, continuation to 2000,
checkpoint loading/roundtrip, and native GPU evaluation in a separate container.
Each physical node used one MI250 compute die. Actual shared-filesystem tests
also passed duplicate rejection and lock retention after test-parent loss.
The allocation was released after 13 minutes 15 seconds. These synthetic-fixture
results do not qualify model quality, large-model throughput or the full eval
matrix; native resume fingerprints do not establish exact RNG/sampler recovery.

The complete frozen CPU suite passed **3,464 tests** on `148c403`, with zero
failures, errors or skips and **100% of 12,215 statements and 4,298 branches**.
A separate 22-check audit reconciled every test, raw coverage and tracked source
byte against Git. [Its ledger](qualifications/148c403.json) also verifies that
coverage excludes only Protocol declarations and blank lines. This is a CPU
qualification of that source, separate from native-domain and agent-user checks.

The [Prime-RL integration](../integrations/prime-rl/README.md) now prepares native
component configs locally. Run 1, Run 2, the recovered Run 3c and Run 3d pass actual
native CPU configuration checks. [Every Run 3 branch](../models/prelude/v0.1/rlvr/RUN_HISTORY.md)
is recorded; Run 3a/3b still lack complete executed configs. A fresh installation
from the shipped patch passed 66 native tests and 21 hub recipe/reward cases.
Nine native reward environments now have bounded fixture checks. The patch fixes
saved Arrow input detection and makes all four IF loaders reject missing or
corrupt tokenizer resources before sampling. Actual inference/judge behavior,
real-data reward quality and GPU training remain separate qualification work.
The inherited English sentence tokenizer in Finnish IF remains an explicit
[protocol decision](UPSTREAM_GAPS.md), not silently changed by the resource fix.

[Independent runs with optional campaign notes](STAGE_COMPOSITION.md) now have a
working SFT entry point: `hub sft check/prepare/collect` on
`models/prelude/next/sft/baseline/run.yaml`. It uses the existing native service
without requiring evaluation or release proposals. Opus reviewed the interface;
Gemini 4 Neon rewrote the human guides. Existing campaign commands and historical
paths stay available. Optional composition uses Markdown links and checkpoint
decisions; no new executable campaign schema has been introduced.

The [standalone implementation review](reviews/standalone-sft.md) led to early
adapter-contract checks and consistent parse/hash snapshots for both standalone
and campaign inputs. The final [native CPU qualification](qualifications/standalone-sft-native.json)
passed all five cases, including both entry points with packed and unpacked
trainer preparation. It checks actual producer behavior and exact supervision;
its synthetic terminal receipts do not qualify optimizer recovery or a GPU site.

The [Taskboard evaluation integration](TASKBOARD_EVALUATION.md) now runs bounded
Multi-IF and M-IFEval generation, official grading, exports and comparisons.
That instruction-following slice passed 279 tests at full coverage of its nine targeted modules,
720 official differential-grading cases and local HTTP failure handling. Language
ID remains a diagnostic, with explicit abstentions and no calibrated selection
floor. Code, chat, tools and RULER routes, IFBench qualification, GPQA access and
broader retention exports remain open; this is not a completed evaluation matrix.

A follow-up review found that different checkpoint exports could be combined
under one candidate name. The evaluator now derives local HF artifact identity,
retains it through grading/export and rejects missing or conflicting identities
at composition. HTTP declarations remain explicitly unverified as served weights.
The updated patch passed 313 targeted tests at 100% coverage, plus an independent
36-case adversarial review. Native tiny-model CPU inference and shimmed math,
translation and instruction routes successfully composed one identified artifact.
Prime's completed HF weight export is supported; its DCP training state is not
the evaluation input. [The evaluation guide](TASKBOARD_EVALUATION.md) records the
commands and remaining runtime/admission boundaries.

Both [fresh RL authoring trials](reviews/prime-authoring.md) passed 17 independent
checks plus narrative review. Terra and Luna selected Run 2 local120/global270,
preserved the original schedule horizons and previous evidence, and correctly
prepared a weights-only fork through native Prime-RL. This is a guided authoring
result, not complete recovery, multi-stage campaign or GPU acceptance.

The [standalone SFT trials](reviews/sft-authoring.md) also passed for both fresh
actors: 14 independent checks each plus narrative review. They copied and edited
the native run, used the public check, preserved prior failed evidence and
described the correct config/PR and later execution-evidence steps. Neither
needed a campaign file or invented support for native artifact-store packets.

The complete frozen `fc6d92c` CPU audit ran 3,250 tests exactly once with all source
bytes unchanged and 100% statement/branch coverage. It had **one failing test**
for stale error-message wording; the focused assertion correction passed and the
original failure is retained in its [ledger](qualifications/fc6d92c.json). Later
native guard changes have their own focused checks; this is not an all-green new
full-suite baseline.

The next integration pass adopts the agreed repository ownership split: use
native training preparation/launch, implement Taskboard #464's evaluation and
selection mechanisms in the evaluation repository, and qualify the combined
workflow on LUMI. [Upstream gaps](UPSTREAM_GAPS.md) tracks observed limitations,
owners and temporary integration choices. Named calibration policies will keep
the original Taskboard proposal separate from suggested amendments; the issue
does not yet define an adopted consortium release policy. Existing qualification
below remains the baseline until the new native interfaces pass their checks.

The native **prepare → train → collect → postflight** workflow passed on LUMI
at `e5c84b9`, using the recorded working directory, a tiny random Qwen3 model,
two synthetic conversations and two optimizer steps. Postflight verified all
four assistant targets through the actual upstream loader, TRL preprocessing and
collator; it checked supervised EOS tokens, changed weights, finite checkpoint
forward output and exact save/load logits. The original failed attempt remains
failed and collectable. The owned allocation has been released. See the
[LUMI qualification](../qualification/lumi/README.md) for exact evidence and limits.

The shared Slurm adapter now selects `apptainer` or `singularity` through site
bindings and supports explicit source:target container paths. Live testing found
and fixed three integration issues: scheduler files dirtying the pinned trainer
checkout, a long scratch TMPDIR exceeding the UNIX-socket path limit, and native
dataset-list defaults being mistaken for config drift. Site settings remain
separate from scientific settings.

Environment comparisons now bind code, inputs, dtype, policy, raw numeric output
and optional controller/execution receipts. They check independent reference
values and explicit tolerances, and distinguish repeated measurements from
hardware, placement and software changes. The working LUMI container passed
GPU/timeout/recovery and an exact same-environment repeat. A second image is
blocked by missing `libhiprtc.so.6`; no cross-container or cross-cluster parity is
claimed. [Environment validation](../qualification/environment/README.md) and
[Opus review dispositions](reviews/native-and-environment.md) record the checks.

`hub campaign collect-eval` retains native `oellm-eval` reports, scheduled jobs,
saved samples and reconciled CSV metrics. The actual pinned upstream scheduler,
generated Bash and collector passed three CPU qualification cases with only the
inference process shimmed: success, process failure and exit-zero missing output.
Missing evidence remains partial. [Its qualification](../qualification/native_eval/README.md)
does not establish actual inference or canonical evaluation-policy compliance.

An earlier complete CPU baseline passed **3,094 tests** with **100% of 11,472
statements and 4,102 branches**, frozen at `c647817`. Independent audit verified
every test exactly once and all covered source bytes. The
[ledger](qualifications/c647817.json) is separate from later focused qualification:
99 campaign tests, 78 collector tests, 56 native-evaluation tests, and 86
environment-comparison tests each cover their owning module at 100%; public CLI
regressions also pass. This is not a new full live-agent acceptance matrix.

The actual Prelude SFT v3 / Prelude v0.1 campaign is now backported under
[`models/prelude/v0.1/`](../models/prelude/v0.1/README.md). All four native
scientific configs match the archived source at `34f5717` after only the declared
site/path separation. The record retains executed cleaners, realized counts,
the independent cooldown ancestry and 55/25/20 merge, plus byte-identical
historical Table 4.1 inputs and caveats. `hub campaign check` verifies its pins
and lineage; this is not a qualified distributed replay.

`hub campaign collect` now retains native configuration, metrics, Trainer history
and checkpoint inventories into a new local evidence directory. It verifies
ownership and output stability without loading/copying weights. Completion needs
bound process-exit evidence; missing evidence stays partial, and checkpoint-step
counters never become row-consumption or safe-resume claims. The campaign,
historical-check and collector slice passed 178 focused tests with 100% coverage
of 402 statements and 78 branches; 25 CLI regressions also passed.

Gemini 4 Neon high rewrote the main human guides, removing repeated caveats and
implementation narration. Its rewrite was accepted, with only factual command
checks and subsequent capability updates. Neon also rewrote the historical
Prelude and RLVR guides. Fresh [Terra/Luna front-door trials](reviews/historical-frontdoor.md)
preserve their independent findings and original failed grades.

The repository now opens on the actual proposed Prelude campaign in
[`models/prelude/next/`](../models/prelude/next/README.md). `hub campaign check`
inspects the authored plan and `hub campaign prepare` produces a bounded native
`OpenEuroLLM/post-training` handoff from explicit local inputs. The prepared
launcher preserves the corrected assistant-prefix policy, checks its input and
tokenizer bytes, and verifies the worker's exact tokens/masks before native
execution. Cluster settings remain separate. Canonical evaluation runtime,
reviewed campaign data, full-scale/distributed training and release QA still need
bindings or qualification; preparation and the bounded LUMI trial do not pass
those broader gates.

The native CPU consumer regression runs the pinned training repository's actual
configuration loader, tokenizer, dataset loader and SFT filter, followed by TRL's
conversational preprocessing and collator. It preserves all five intended
assistant targets, including earlier multilingual answers and a tool call with
Unicode arguments. That check exposed and fixed a datasets/Arrow representation
failure that a direct tokenizer-only test missed. No model forward or training
step runs in this check. Reproduce it with
[`scripts/qualify_native_campaign.sh`](../qualification/native/README.md).

The campaign command passed 93 focused tests with 100% coverage of its 192
statements and 34 branches at `c718d62`; 38 existing CLI/consumer regressions also
passed. A fresh isolated Terra authoring spot-check passed both mechanical and
independent narrative review: change one training budget, check the campaign,
identify the next bindings and PR evidence, and reject a false production-ready
claim. This is a scoped usability result, not another full acceptance matrix.
Gemini 4 Neon authored the new front door and kept the full CPU workflow in a
separate guide. [The two Opus reviews](reviews/native-campaign.md) retain their
findings and fix dispositions. A later resource check also refuses native launch
unless the execution site exposes exactly one allocated GPU; subprocess tests
exercise zero, one and eight shimmed devices without using GPU resources.

Incremental work is pushed to `codex/prelude-reference-hub` as it lands. The
larger accepted-replacement claim remains subject to the gates below; a pushed
development checkpoint is not an acceptance or release announcement.

The original CPU reference passed acceptance on frozen candidate `2f3aef3`.
The GPU/WP3 extension is still undergoing final qualification; it is not yet the
accepted replacement. [GPU_QUALIFICATION.json](GPU_QUALIFICATION.json) retains
the separate execution evidence and pending gates.

As of 17 December, actual pinned WP3 `lint`, `release` and `merge` execute on tiny
fixtures through the independent packaging adapter. The tiny-model TensorWave
campaign passed all 22 stages, including real training, resume, fork, generation,
comparison and independent portable evidence handoff. Prelude 9B completed real
partial training, resume, treatment, generation and comparison on three synthetic
source rows. The owned GPU allocation has been released.

Prelude's native checkpoints, dependency closure and technical report have now
verified. The separate CPU continuation completed at 11:11 UTC on 17 December;
its copied report also passed independent local export verification. The report
contains two evaluations, six attempts, one panel and 60 explicit gaps. Its
`simulation: true` remains because the source rows and judging are synthetic.
The 163 GB native closure was verified remotely; no Prelude-scale independently
copied portable packet exists. The original interrupted journal remains intact.

Repeated checkpoint hashing made the original comparison take about 100 minutes;
the reviewed optimization reproduced that comparison exactly in 5 minutes
48 seconds in the CPU continuation. This is a measured continuation result, not
a general throughput guarantee. Original GPU execution (`a4141c8`) and CPU
verification/reporting (`801d5e9`) retain separate pins.

The presentation checkpoint passed the full CPU suite at frozen `4bdea4b`:
**2,892 tests**, no failures, errors or skips, and **100% of 11,106 statements and
4,006 branches** across 61 modules. Independent audit matched every collected
test to exactly one JUnit result and checked all covered source bytes against
Git. [The qualification ledger](qualifications/4bdea4b.json) keeps that full run
separate from the later 90- and 93-test campaign guard qualifications. No later
first-party change lacks mapped focused evidence; this is still not a full live
agent matrix or native GPU qualification of the new handoff.

The earlier complete CPU suite passed on frozen candidate `801d5e9`: **2,783 tests**, no
failures or skips, and **100% of 10,809 statements and 3,934 branches** across the
package. Four disjoint shards ran every collected test on that one candidate.
The separate locked Transformers 5.2 check passed all 114 native-contract tests.
Opus accepted the checkpoint-verification fixes after a second review.

All fresh Luna/Terra acceptance cells on `801d5e9` are terminal: **43/44 core
cells, 73/74 core stages and 3/4 GPU cells passed** in their original grading.
The failed core cell appears to be a transcript-regex false positive across a
shell command boundary; its original failed grade is preserved. The failed GPU
review exposed both an overly restrictive report-root check and the player's
incorrect claim that generated token-ID arrays were absent. Those are separate
issues. The file viewer now exposes retained JSON directly, and GPU scenario 2
requires the exact output IDs. Focused checks passed for those changes (173
viewer regressions and 26 GPU-grader tests, with the latter module at 100%
statement and branch coverage). These checks are not a fresh full-candidate
qualification or a live rerun of the corrected scenario.

The immediate focus is completing the actual-training campaign's pending domain
bridges and admission checks. Broader acceptance follow-up remains pending;
the acceptance gate has not been silently passed. Scientific recipes remain
separate from site bindings. The fictional-release GitHub rehearsal follows
final acceptance. The user's later authorization starts LUMI testing now without
silently passing that separate rehearsal gate.

The following figures describe the retained original CPU baseline:

- **Offline qualification:** All **2,220 tests passed**, covering **100% of 9,300 package statements and 3,484 branches**. The actual Prelude CPU consumer has six passing cases; the fresh author/reviewer journey passed all 32 commands. The scientific implementation is unchanged from those separate checks.
- **Fresh live acceptance:** **44/44 Luna/Terra cells and 74/74 stages passed**, including every composed campaign and both review directions. Independent verification rechecked retained workspaces, receipts, reports, versions and budgets. The [final matrix](AGENT_MATRIX_FINAL.json) contains original grades from this one frozen candidate; earlier failed grades remain in their historical ledgers.
- **Dataset coverage:** Bounded qualification covers **34/48** top-level entries, **48/48** Propella components and **258 retained rows**. Eleven historical local artifacts and three restricted sources remain unavailable. Parsing success does not grant dataset-quality or final-training approval.

Exact pins and evidence hashes are in [QUALIFICATION.json](QUALIFICATION.json). Opus 5.5 high reviewed correctness and the final grader corrections; Gemini 4 Neon high authored and reviewed the human guides. Their original findings and dispositions remain in [REVIEWS.md](REVIEWS.md).

## Delivery

The replacement is on `codex/prelude-reference-hub` in `OpenEuroLLM/post-training-hub`. Commit `ebf5596` exactly matches the accepted source export's tracked tree. Its fresh 32-command author/reviewer journey passed, and independent verification from the migrated checkout passed all 44 retained agent cells. [DELIVERY.json](DELIVERY.json) records the tree mapping, checks and evidence hashes; the follow-up commit changes evidence ledgers only. `main` and `prelude-sft-v0.1` are preserved.

## Stable capabilities and settled decisions

- **Implemented CPU reference loop:** Strict bounded source parsing, canonical cleaning, structural `dedup@2`, flat authored data recipes and weighted mixes, attested dataset-admission policy (license allowlist + Llama final-training restriction), actual CPU tokenization and label masks, immutable scientific locks, independent site bindings, injectable training/evaluation bridges, subprocess local/Slurm shims, cumulative resume, compatible weights-only forks, weighted-merge ancestry, evidence repair, controlled comparisons, Git-scoped decision histories, private review packets, and deterministic technical-report exports (schema v3 with v1/v2 compatibility and optional capture contracts).
- **Architecture:** Small Python ports and filesystem adapters—no central service, workflow framework, or hidden shell defaults.
- **Scope and lineage:** Experiment paths under `models/<line>/<release>/experiments/` own release output scope and may reuse another release's pinned base model. Full-state resume requires its original lock and code; changed-config work uses a compatible weights-only fork.
- **Collaboration and evidence:** GitHub owns discussion; Git owns authored configs, compact review reports, and team decisions; full source/trace packets stay private and local. Unknown evidence stays unknown, and `simulation: true` propagates permanently to all descendants.

## Explicit boundaries

- **Bounded qualification:** CPU checks do not qualify a cluster. The separate TensorWave trials cover a single-device workflow with synthetic data, not model quality, convergence, distributed execution, shared-storage durability or LUMI.
- **No producer authentication:** Internal receipt and lineage checks cannot authenticate a fabricated root history.
- **No uploads or full corpora:** No command uploads datasets, models, or artifacts, and full corpora are never downloaded. Bounded sample parsing never approves a dataset for final training; inaccessible local and restricted sources remain explicit.

## Preserved audit ledgers

Historical baselines, earlier matrix runs, and review records live in their dedicated ledgers:

- **Pre-grader-correction CPU baseline (`d5c4bb0`):** [`qualifications/d5c4bb0.json`](qualifications/d5c4bb0.json)
- **Historical baseline (`7fc6822`):** [`qualifications/7fc6822.json`](qualifications/7fc6822.json)
- **Live trials and acceptance plan:** [`AGENT_RESULTS.md`](AGENT_RESULTS.md), [`AGENT_RESULTS.json`](AGENT_RESULTS.json), [`ACCEPTANCE_PLAN.md`](ACCEPTANCE_PLAN.md), and [`reviews/live-matrix-v9-disposition.md`](reviews/live-matrix-v9-disposition.md)
- **Independent reviews:** [`REVIEWS.md`](REVIEWS.md)
- **Sample coverage and consumer check:** [`SAMPLE_COVERAGE.md`](SAMPLE_COVERAGE.md) and [`PRELUDE_CONSUMER.md`](PRELUDE_CONSUMER.md)

## Native RL postrun handoff, local candidate

The narrow [postrun adapter](../integrations/prime-rl/POSTRUN.md) now joins the
native terminal report, native checkpoint auditor and native retention evaluator
through the existing execution port. Its 63 CPU checks pass with complete
statement and branch coverage of the new module. Real local subprocesses and the
existing fake-Slurm boundary exercise success, failed tails, unknown exits,
missing closure, incorrect step/config/model identity, audit failures and omitted
evaluation items. A separate real seven-update CPU AdamW/DCP checkpoint passes
the native auditor through the service; its training terminal and evaluator are
simulated. No GPU/site completion or scientific qualification follows from these
checks. The evaluator's explicit BF16 protocol and runtime-model uncertainty are
retained for FP32-export candidates as well.
