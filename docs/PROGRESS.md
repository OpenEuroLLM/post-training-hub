# Progress and Decisions

Read [`NORTH_STAR.md`](../NORTH_STAR.md) at each milestone and before declaring
completion. **Updated 2026-12-23; tested commits are identified below.** Complete
chronological history, superseded baselines, and earlier audit ledgers are
preserved verbatim in [`PROGRESS_REVIEW_HISTORY_20261220.md`](PROGRESS_REVIEW_HISTORY_20261220.md).

## Scope correction, 23 December

The [agreed scope](VALIDATION_SCOPE.md) puts our experiment tooling, checkpoint
merger and environment qualification in the Hub, using existing native commands.
Qualification remains required before training; deeper diagnostics and performance
work remain separate. Preserve existing code and evidence while simplifying the
active path. This records the decision, not a completed code migration or GPU pass.

At Jonathan's request, [Prime-RL #10](https://github.com/LumiOpen/prime-rl/pull/10),
[Prime-RL #11](https://github.com/LumiOpen/prime-rl/pull/11) and
[post-training #85](https://github.com/OpenEuroLLM/post-training/pull/85) are closed
without merging or deleting their branches. The focused
[epsilon-export fix](https://github.com/OpenEuroLLM/Megatron-Bridge-utils/pull/5)
remains open. Future external PRs, issues, comments, pushes and other writes require
Jonathan's explicit confirmation; pushes to this Hub branch remain authorized.

The [checkpoint merger](CHECKPOINT_MERGING.md) now lives in the Hub, with
`./hub merge-checkpoints` and the optional `checkpoint-merge` CPU dependencies.
The v3 trio guide uses that command and preserves the closed PR's source as
historical provenance. All 196 focused merger/CLI tests pass; the merger and
dispatch have 100% statement and branch coverage. The
[migration review](reviews/hub-checkpoint-merge-20261223.json) records Opus
acceptance and the independently reviewed module-entrypoint fix. Arithmetic and
compatibility checks are preserved. The subsequent full-size engineering merge
is recorded below; the complete Hub suite has not been rerun for this migration.

## Scoped qualification evidence, 23 December

The separate [head-only Prime-RL #4474 `c7bb8678` ordinary comparison](../qualification/prime_rl/tensorwave/prelude-head4474-ordinary64-20261223.json)
completed one zero learning rate native forward/backward batch on four TensorWave
GPUs (MI325X per a same-allocation unit step): 64 cases, 849,784 selected action
tokens of 886,264 sequence tokens,
including two actual 32,768 token sequences. Matched-weight trainer exports were
compared with retained stock HTTP prompt scores; no new sampler call or learning
occurred. Pooled K3 was `0.00018015` for retained mode `true` and
`0.00039323` for mode `false`: both exceed the tightened `0.0001` target while
meeting the original descriptive `0.002` limit. Mode `true` exceeded the
original maximum absolute-delta limit; mode `false` exceeded the p99 and maximum
absolute-delta limits. Numerical agreement failed against the current target;
this is not a result for the combined `1a380732` candidate.

The [optional Prime-RL numerical backports](../integrations/prime-rl/numerical-fixes/README.md)
reconstruct the combined local `1a380732` candidate from historical `bd555379`
without changing the active engineering recipe's stock source pin. On one
TensorWave MI325X, [scoped native unit evidence](../qualification/prime_rl/tensorwave/prelude-numerical-fixes-units-20261223.json)
passed 31 GPU-selected loss cases and 17 head cases (four GPU), with no failures,
errors or skips in those selections. The CPU-only loss/config cases were not
rerun in this GPU step. This does not establish full-model behavior, optimizer
updates, 32K context or trainer–sampler agreement. The separate `c7bb8678` case
comparison remains outside this result.

The Hub's [TRL packing check](../qualification/trl/README.md) passed on
TensorWave with the selected Prelude base and BF16 FlashAttention/Liger runtime.
An [independent audit](../qualification/tensorwave/trl-packed-isolation-20261223.json)
verified all 12 retained tensor files and reproduced all 14 comparisons exactly:
changing document A preserved document B's loss and retained gradients, while
merging attention boundaries made the negative control detect interference.
This covers two documents totaling 252 tokens on one GPU, with no optimizer or
gradient checkpointing. It does not qualify the distributed SFT rehearsal,
64K capacity, recovery, RL or a release.

The separate [Stage 1 engineering rehearsal](../qualification/tensorwave/trl-sft-resume-export-20261223.json)
completed three training steps with eight TensorWave GPUs, BF16 TRL and ZeRO-3. An
intentional interruption after checkpoint 2 exercised ordinary `sft resume`:
all eight ranks passed native weight/optimizer fingerprint checks before the
last step. Fractional warmup gives the first step a derived learning rate of zero;
the logged learning rates are post-step rates for the next step. All 399 final
checkpoint/export tensors match exactly, epsilon
remains `1e-6`, and a 64-token BF16 save/reload check preserved logits exactly.
Actual packed rows reached 65,532 tokens; individual documents reached 32,429,
so this is not dense 64K attention evidence. The receipt retains per-step metrics
and flags misleading native aggregate loss/throughput after resume.

The [three independent cooldowns and merge](../qualification/tensorwave/trl-cooldowns-merge-readback-eval-20261223.json)
now complete the engineering SFT workflow through evaluation on TensorWave.
Safety, short-think and long-context each use a fresh optimizer from that same
Stage 1 export, then merge with weights 0.55/0.25/0.20 through the Hub's CPU
merger. All 399 checkpoint/export tensor pairs match for each arm. The merged
9.09B model passes a 64-token BF16 save/reload check with exact final-position
logits. Ordinary `lm_eval` completes 16 items each for Belebele EN/FI and Global
MMLU-Lite EN/DE; independent review checks all 256 choice likelihoods, reproduces
item and aggregate scores, and verifies unchanged model files after evaluation. These are small
workflow checks: cooldown packs contain only 1,620–3,432 tokens, with one zero-LR
warmup step followed by one nonzero-LR step. They do not establish long-context
capacity, historical replay, model quality, RL, Megatron or the two-site pipeline.

The [public merged-export readback](../qualification/tensorwave/public-hf-export-roundtrip-20261223.json)
at Hub `52cfcd4` now passes through the existing postflight command's `--export`
option on TensorWave. One MI325X runs a 64-token BF16/SDPA load/save/reload check
with exact final-position logits; the reference tokens, export inventory and
logit digest match the earlier private readback. The 63 focused CPU tests cover
input binding, mutation, output confinement and simulation scope. Actual GPU
execution is recorded separately from the export's unclassified ancestry.
This establishes the public command for that checkpoint/runtime, without
trainer-logit agreement, full-context, model-quality or release qualification.
The [engineering recipe](../models/prelude/next/sft/2026-12-23-v3-engineering/README.md)
packages the native configs, input pins and ordinary evaluation commands; private
data/runtime assets and a newly audited common cooldown parent remain required.

The separate [Megatron PP1 export check](../qualification/tensorwave/megatron-pp1-export-readback-20261223.json)
retains three actual four-GPU updates at TP1/PP1/CP4 on 16 synthetic S512
conversations. One ordinary export and one fresh GPU export from the same native
checkpoint report 399 exact BF16 tensor pairs: 330 changed from the parent and
69 remained unchanged. The local audit verifies the collected metadata, source
pins and native reports; the 18 GB weight files were not transferred or locally
rehashed. Saved configuration retains epsilon `1e-6`, with no historical epsilon
repair. Simulation stays true despite actual GPU execution. This is serialized
checkpoint evidence, not HF forward parity, optimizer recovery, multi-document
isolation, dense long-context capacity, a selected layout or serious-training
qualification. The final scheduler accounting record was not collected.

The [TRL S512 counterpart](../qualification/tensorwave/trl-s512-pp1-comparison-20261223.json)
completed three four-GPU updates with the same parent, 16 synthetic conversations
and global batch as the Megatron PP1/CP4 arm. Each update contains 5,588 input
tokens and 1,998 supervised targets; prepared token/mask/label arrays match
across frameworks. All three TRL logged losses and gradient norms are finite,
and the on-site helper reports 399 exact BF16 checkpoint/export tensor pairs.
Independent review verifies 364 collected metadata files and the report
assertions; full weights remain on site. Step-two losses differ (`0.3112093`
TRL, `0.3562104` Megatron). Different kernels, parallelism and gradient arithmetic
remain explicit, and numerical agreement, performance and export finiteness
are unqualified. This short synthetic fixture does not establish multi-document
isolation, recovery or dense long-context capacity.

The [dense 64K comparison](../qualification/tensorwave/trl-dense64-pp1-comparison-20261223.json)
now completes three updates in both TRL and Megatron on four TensorWave MI325X
GPUs. Both use the same parent and eight synthetic conversations of exactly
65,536 tokens, with matching prepared tokens and supervision. Each update covers
524,288 input tokens and 523,532 supervised targets. TRL's 399 saved
checkpoint/export tensor pairs match exactly. Independent review verifies the
collected metadata and records memory and timing measurements, including the
final export time inside TRL's throughput log. The different layouts, timing
boundaries and concurrent CPU/I/O work prevent a framework performance ranking.
This establishes full-length synthetic capacity; numerical parity, multi-document
isolation, export finiteness/forward and recovery remain unqualified by this check.

The subsequent [Megatron dense64 export check](../qualification/tensorwave/megatron-pp1-dense64-export-readback-20261223.json)
reports 399 exact BF16 tensor pairs between the ordinary export and a fresh
export of that checkpoint. All parent/export tensors are finite; 335 tensors
changed from the parent and 64 remained unchanged. The saved-configuration audit
preserves epsilon `1e-6`. Independent review verifies the reports, source and
metadata against successful scheduler records; full weights remain on site.
This adds serialized export evidence for Megatron, with synthetic ancestry still
visible. HF forward parity, optimizer recovery and comparative performance remain
unqualified; the TRL export-finiteness check remains outstanding.

Shared Slurm `Site` configurations now support explicit [read-only container
overlays](../qualification/tensorwave/readonly-eval-overlay-20261223.json). All 314 focused checks pass, with 26 independently repeated cases and
unchanged identities/rendering for sites without overlays. A real CPU step using
`871714f` mounts the existing evaluation overlay and loads all four local tasks.
This closes the missing-overlay setup failure observed during the rehearsal;
native SFT bindings and the historical LUMI evaluation controller retain their
existing container interfaces.

The [64-case stationary BF16 score](reviews/captured-rollout-64case-bf16-20261223.json)
completed native computation but failed the original numerical tail gates.
Independent audit reproduces all 849,784 token deltas from retained normalized
captures: pooled maximum absolute delta is 0.454607 (limit 0.2) and p99 is
0.101934 (limit 0.1), while mean absolute delta and sampled-action K3 pass. Failures affect 63 of 64 cases and all eight
engine pairs. The trainer was configured for BF16-rounded head outputs; both
sampler receipts show FP32 head output from BF16 operands. That asymmetry is a hypothesis
for part of the disagreement. The subsequent
[stock head comparison](../qualification/prime_rl/tensorwave/stock-head-comparison-20261223.json)
finishes both fresh inference engines and reuses both retained trainer-head
captures over the same 64 cases, including two complete 32,768-token sequences.
Matching FP32 output heads with BF16 model computation improves mean retained-action
K3 to 0.000179434, but still exceeds the practical 0.0001 target and leaves
38 cases failing the original maximum-error limit. Independent review reproduces
all metrics and checks the captured runtime and cleanup evidence. These are
fixed-prefix diagnostics on retained actions, not fresh rollout or training
qualification. Original thresholds and failures remain unchanged; Poro historical
settings and full-pipeline qualification remain separate.

The subsequent [stock Transformers-backend experiment](../qualification/prime_rl/tensorwave/stock-transformers-backend-20261223.json)
changes only inference `model_impl` from native Qwen3 to `transformers`, with
BF16 model computation and an FP32 output head. Against the retained corrected
FP32-head trainer capture, mean retained-action K3 falls from `0.000179434` to
`0.000150710` over the same 64 cases and 849,784 selected positions, including
two complete 32K sequences. This is a 16.0% improvement but remains above the
central `0.0001` target; 35 cases still fail the original maximum-error limit,
with 103 selected positions above `0.2`. The retained trainer at `c8cd109`
differs from stock inference at `499fb3d`; stock `499fb3d` does not expose the
corrected trainer FP32-head option, so this does not qualify a stock pair.
The Transformers integration still uses vLLM attention and substituted
operations. These fixed-prefix measurements do not establish fresh-rollout,
optimizer-update, serious-training or historical-run behavior. Original tail
failures remain unchanged; fresh trainer/runtime and update evidence is required.

The [disposable merged-SFT native RL trial](../qualification/prime_rl/tensorwave/native-merged-sft-updates-20261223.json)
retains three completed stock `499fb3d` trainer updates, while the overall worker
failed during shutdown. All 48 shipped samples (24 per arm) join their native
traces, transport and token exports; 24 sequences reached 32,768 tokens and 20
had nonzero, unmasked training signal. Completed trainer history retains finite
losses and gradient norms; step 2 includes eight zero-advantage samples. With the
intentional BF16 trainer-head/FP32 sampler-head asymmetry, first-batch same-weight
K3 is `0.000312238`, above the practical `0.0001` target, and maximum absolute
log-probability delta `2.12937` fails the original `0.2` limit. Later batches have
dispatch-label lag 1/2 and remain separate from this arithmetic comparison.
Stock termination waited for an extra unshipped batch before draining; that drain
and final-checkpoint writing began before the operator signal, but orchestrator
teardown completion is unobserved. The supervisor retained a `pidfd_open` EINVAL
cleanup failure. A later check found no non-zombie process among 122 retained
owned identities and no role listeners; it does not rewrite the failed result.
Checkpoint ranges and the final HF index are structurally consistent with remote
file-size observations, without tensor-byte or restore verification. The planned
resume and final-export postflight/evaluation were not executed. Numerical parity,
learning quality and full-pipeline qualification remain open.

A later [standalone step-3 export readback and evaluation](../qualification/prime_rl/tensorwave/native-step3-export-readback-eval-20261223.json)
completed six scoped steps on a fresh allocation, then released it. All 399
serialized tensor headers declare BF16 despite the export config declaring
float32; epsilon remains `1e-6`. The existing public command reports exact
last-position logits for a 64-token BF16/SDPA save/reload check; only the digest
and equality/finiteness results are retained. Paired evaluation of the same 64
questions gives 50 correct for the merged SFT parent and 49 for the RL export,
with one German MMLU prediction changing from correct to incorrect. The exported
tokenizer changes padding from 262144 to EOS 4 while model config padding stays
262144; CPU reconstruction with the pinned evaluator source yields identical
token inputs for all 256 requests, without padding or truncation. This preserves
the metadata discrepancy and does not capture actual GPU inputs. The original
failed run stays unchanged, export ancestry remains unclassified, and these
observations establish neither learning gain nor trainer/export correspondence,
recovery or pipeline qualification.

A separate [checkpoint-3 → step-4 recovery](../qualification/prime_rl/tensorwave/native-step4-resume-readback-eval-20261223.json)
completed one native update, final save and clean shutdown on TensorWave. All
399 saved Adam counters advanced 3→4; optimizer groups stayed unchanged and
scheduler/progress changes matched native behavior. The 16 English-math samples
include three useful 32K sequences and 225,059 useful loss tokens. Mean sampled-action
K3 `0.000428306` remains above the practical `~0.0001` aim; maximum absolute log-probability error
`0.374171` and 58 positions above `0.2` preserve numerical failure. Actual packed
tokens total 227,107 with no padding; native progress reports 262,144 because
its first-microbatch estimate overcounts variable lengths. The separate 64-token
BF16/SDPA export readback passed, and the same 64-item evaluation scored 49
versus the SFT parent's 50. The allocation was released. Original receipts stay
unchanged; resident tensor equality, RNG/cursor replay, learning gain and
full-pipeline qualification remain unverified.

The separate [saved RL checkpoint-to-export comparison](../qualification/prime_rl/tensorwave/native-step4-saved-model-export-20261223.json)
passes on TensorWave with Hub `9a90fe7` in the stock writer's Torch 2.11 ROCm
runtime. All 399 saved FP32 model tensors are finite and match the HF export
byte-for-byte after the native BF16 cast. Four CPU controls pass, including
corruption and misleading dtype/shape metadata. The full check takes 186 seconds
and 6.85 GiB peak host memory; the initial missing-timing-tool failure is retained.
HF config still declares FP32 while serialized tensors are BF16. Full weights
remain on site; independent local review covers metadata, reports and tiny
fixtures. Saved-model correspondence is now checked. Optimizer/RNG recovery,
resident equality and the previously failed numerical parity remain unqualified.

Four eligible subsets of the [original Prelude v3 data](../qualification/tensorwave/v3-data-subsets-20261223.json)—
long-context, safety, short-think and the separate FinePDFs diagnostic—now pass
CPU-only native token/mask checks on TensorWave, with 12 rows yielding 14 matching
assistant-prefix examples. The first native run failed on an overlong temporary
socket path; a fresh retry using a short private temporary directory passed.
Independent audit verified all 133 collected retry files and compared their
sealed token/mask outputs. All 153 selected rows remain preserved, but Stage 1
(141 rows) initially remained blocked without native preparation due to two ambiguous
tool-result associations; one affected row also uses an unsupported hyphenated
tool name. The later engineering Stage 1 selection explicitly excludes those two
records and passes preparation and GPU workflow checks above; the originals stay
preserved. Broader corpus quality, licensing and coverage remain unqualified.

The [complete CPU qualification at frozen `99b11a3`](reviews/hub-full-cpu-99b11a3-20261223.json)
passed **6,151 tests with no failures, errors or skips** in 4,591.17 seconds.
Independent reanalysis confirms 100% configured statement and branch coverage
across 97 modules (17,070 statements and 5,686 branches), with all 1,569 tracked
files unchanged. The receipt discloses 11 tool-default excluded lines. Removing
all exclusions leaves no missing statements and five unexecuted `Protocol`-stub
return arcs, so the literal zero-exclusion gate is not satisfied; no implementation
statements or branches are missing. The later read-only bind change has separately
recorded author-reported focused counts and independently covered changed branches; this full run does not qualify later
`b7c052f`, actual mounts, GPU execution or the full training pipeline.

The [qualification registry](../qualification/environment/REGISTRY.md) now imports
scoped observations without promoting them into eligible coverage assertions.
Three historical LUMI scopes are visible beside the unchanged 27 unknown entries;
source/fork, site, workload and host/runtime gaps remain explicit. Public ledger
import pins its reviewed assertions and does not replay private GPU artifacts.
Stopped native collections use the existing sanitized observation reviewer.
Ordinary SFT check/run commands show declared coverage advice, with effective
configuration and the current host, worker runtime and workload unverified.
Existing native source/site pin refusals remain independent of that advice.
This adds no current FSDP2, new-host, RL or release qualification.
The implementation reports 478 distinct CPU cases across the focused run and
subsequent pairing repair, including 258 pairing-repair cases and coverage of all
143 statements and 34 branches in the two new modules. Its initial changed-path
audit reports no missed changed first-party statements or branches. These focused
counts retain author-report attribution; native source/site checks are unchanged.
The registry implementation at `9350771` and pairing repair at `99b11a3` are both
included in the independently audited frozen qualification above.

A [fresh Luna user trial](reviews/qualification-import-cold-luna-20261223.json)
at frozen `99b11a3` completed in 11 turns and 14 tool calls, with 22/22 mechanical
checks, 11/11 sandbox checks and independent narrative acceptance. The actual
response model was `dvue-aoai-006-gpt-6-luna`. The actor imported the three public
receipt scopes, kept the original run/site advice unknown, and correctly kept a
copied site unknown without inheriting its original pairing or observations.
It rejected successful import and exit code 0 as coverage proof. A setup-only
failure with zero model requests and one recovered actor shell error remain
preserved. This is one bounded local CLI trial, with source/evidence hashes in
the ledger; it adds no whole-Hub CPU, GPU, live-runtime or release qualification.

## Delivery focus, 22 December

The [default CPU qualification at `c15fe73`](reviews/hub-full-cpu-c15fe73-20261222.json)
has passing results for all 6,107 cases across two invocations: 6,104 in the full
run, then three initially skipped reconstruction checks with native inputs bound.
Implementation statement and branch coverage is 100% across 95 modules; the report
discloses coverage.py's default exclusion of five `Protocol` stubs. All 1,531
tracked files remained unchanged. The later [timing integration at `0e13683`](reviews/native-sft-timing-20261222.json)
has 334 focused Hub checks plus 100 TRL and 484 native Prelude checks; the full
suite has not been rerun on that source. Native/GPU execution and release
qualification remain separate.

Jonathan's current priority is a reusable real Prelude SFT v3 → RL run on both
sites, with repeatable validation when the environment changes. Optional evaluator
and sandbox expansion is deferred. Existing bounded TRL and BF16 Prime-RL passes
on both clusters establish useful building blocks; they do not establish the
full historical campaign.

Full SFT v3 includes Stage 1, three independent cooldown arms and the 55/25/20
merge. The current scale candidate is a Stage 1 derivative: full corpus bindings,
historical FinePDFs supervision and conditioning differences remain explicit.
Final historical RL Run 3d continues Run 2 global step 300; its nine-arm reward
mix, judge, multiple rollout endpoints, NCCL transfer and resume exceed the
current ordinary seven-update IFEval launch scope. These are concrete replay
limits, not evidence that the bounded runs failed. Native implementations own
the missing execution capabilities; the Hub retains recipes and their evidence.

## TensorWave 32K RL target, 22 December

The current public recipe pins `594ce6aa`, which removes repeated runtime-file
hashing during a resumed launch while retaining the complete verification. The
[reviewed change](reviews/prime-async-runtime-io-20261223.json) passed 133 focused
native tests and a simulated CPU workflow, with independent tests and Opus review.
The GPU receipts below retain their actual earlier revision `239dd0d3`; the
successor has not yet run on GPUs. Hosted CI remains failed for the separately
recorded dependency and style issues.

The [public Poro-source async command](../qualification/prime_rl/tensorwave/public-stock-async-execution-20261223.json)
completed four real updates, two policy reloads, final optimizer checkpoint and
HF export, followed by a matched native audit and owned cleanup. All 110 files
in its private evidence packet were independently checked against the collected
manifest. The executed revision and published revision have identical source
trees and remain separately identified. This establishes native-command execution;
the 32,768-token setting alone does not establish actual full-length training or
numerical agreement. Its complete training-population analysis and supported
step-2 recovery have separate acceptance requirements.

The [complete population audit](../qualification/prime_rl/tensorwave/public-stock-async-population-20261223.json)
reconciles all 128 actual training samples and 1,249,368 loss-mask tokens, with
no padding or unshipped effective overflow. Maximum trained length is 20,505
tokens, including a 20,399-token supervised span; no trained sample reaches
32,768. First-batch p99 difference is 0.123734 and maximum is 0.457118, exceeding
the unchanged 0.1/0.2 limits. Sampled-action K3 is 0.000488623. Independent replay
and a separate numerical recomputation agree. Later batches are off-policy;
missing per-call sampling controls and processed-score conventions remain explicit.

The [same native command's bounded recovery](../qualification/prime_rl/tensorwave/public-stock-async-resume-20261223.json)
also passed: step-2 model/optimizer/scheduler/Progress restoration, five matched
load receipts, startup policy-v2 reload, updates 3/4, final artifacts and native
audit. Independent replay of the retained native receipt checks agrees on 1,596
tensor-state entries and 24 scalars, without rereading tensor payloads. All four
roles exited zero and cleanup completed. This covers recovery from the completed
parent's retained checkpoint; it does not establish interrupted-parent recovery,
RNG/data-cursor/trajectory replay, numerical agreement or full-length 32K behavior.

While LUMI is unavailable, prioritize the end-to-end Prelude path on TensorWave
and a separately pinned Poro-source async baseline. RL context is at least 32,768
tokens; shorter smoke cases do not qualify that target. The [fixed math screen](../qualification/prime_rl/tensorwave/math-32k-timeout-20261222.json)
finished all 64 outcomes and met its yield targets, but failed with nine model
errors and two poisoned policy engines. The retained source path and exact
one-hour timing identify a hidden HTTP timeout in the legacy environment bridge.
Its outer budget was 9,600 seconds. Missing token records and native terminal
closure block full-population numerical scoring; failed cases remain retained.

The [Poro-source stationary diagnostic](../qualification/prime_rl/tensorwave/PORO_STATIONARY_20261222.md)
completed native generation and trainer scoring on the released SFT checkpoint.
Both actual rollouts fail the existing p99 and maximum log-probability limits;
this is not numerical qualification. It uses stock source and differs from the
math screen's four-step SFT parent. The [fresh Poro-source async retry](../qualification/prime_rl/tensorwave/PORO_ASYNC_RETRY_20261222.md)
completed four updates, two policy reloads and final checkpoint/export writes.
Independent review verified all 159 retained files and owned cleanup. Its first
32 training samples give sampled-action k3 `0.000371945`, but p99 `0.119034`
and maximum `0.495427` still exceed the existing limits. The original failed
execution and the retry's initial collection failure remain retained separately.
Configured 32K does not establish a full-length 32K sample, recovery or learning
quality.

The retry's follow-up population audit joins all 128 actual training samples
and 1,237,862 loss tokens. One zero-advantage sample bypassed filtering because
a monitoring check ended the stock filter loop. The existing native correction
at `78baef28`, included in `42498a67`, excludes that exact retained case in replay.
The original trained cohort and first-batch metrics remain unchanged. Its longest
trained sequence was 22,642 tokens, below the full 32K input boundary.

The [first full-length capacity attempt](../qualification/prime_rl/tensorwave/full-32k-capacity-protocol-failure-20261223.json)
stopped before training because its client expected a bare request UUID while
the native endpoint prefixes that ID. One request's native journal records
32,736 prompt tokens and 32 generated tokens; attention receipts reach a consumed
context of 32,767. The HTTP response was not saved before the assertion, so this
is partial journal evidence. The original attempt remains failed, with no
four-case or trainer-capacity pass. A CPU-only check in the actual container
confirms the installed request/response protocol for the correction.

The [corrected 32K math screen](../qualification/prime_rl/tensorwave/math-32k-complete-yield-20261223.json)
completed all 64 rollouts in 16 groups with no native errors. It produced 24
pre-batch eligible payloads per language, without training. Numerical scoring
remains blocked: the screen saved policy-close responses but omitted the durable
controller acknowledgement journal records required by the native reader. Both
independent readback and actual scoring preparation refused this capture. The
original 178-test source review did not catch this producer/reader integration gap;
its yield result remains separate from scoring acceptance.

The [full-length capacity retry](../qualification/prime_rl/tensorwave/full-32k-capacity-20261223.json)
completed finite forward/backward on four nonpadding 32,768-token inputs. Each
contained **32,736 prompt tokens and only 32 generated/supervised tokens**, with
learning rate zero and unit diagnostic advantages. The logged 49.2 GiB peak per
rank applies to this workload; full 32K-response training memory remains untested.
The sampler returned 32,768 tokens and consumed at most 32,767. This establishes
bounded input capacity, with the earlier failed attempt retained separately.

The [observed Poro checkpoint resume](../qualification/prime_rl/tensorwave/poro-observed-resume-20261223.json)
restored step-2 trainer and orchestrator state with five matched load receipts,
completed updates 3 and 4, and joined the startup policy-v2 transfer. All four
roles exited successfully, native cleanup completed, and the original checkpoint
hashes remained unchanged. This does not establish RNG/cursor/trajectory recovery,
numerical parity, inference-weight identity or export equivalence. The new public
async CLI has separate execution qualification.

The [48K judge-capacity probe](../qualification/prime_rl/tensorwave/judge-48k-capacity-20261222.json)
completed on two MI325X GPUs: the server accepted the exact 37,594-token native
rubric prompt and generated 93 tokens. This addresses the measured request-size
overflow of the 36,864-token budget for that synthetic Finnish case. It does not
qualify all possible answers, rubric quality or the full mixed training workload. The original
prepared bundles stayed unchanged; a fresh larger-capacity judge config is needed
before the full mixture. Worker UUIDs, owned process identities, ports and the
original Slurm terminal record support scoped cleanup; raw warnings remain retained.

The [serial/grouped attention comparison](../qualification/prime_rl/tensorwave/grouped-attention-32k-20261222.json)
passed 80 synthetic cases through 32K, plus 34 malformed-input cases and 16
mutation checks, with bitwise-equal outputs. For batch 16, long-context decode
measured 10.324 ms versus 9.772 ms median wall time; full prefill was nearly flat.
These single-layer results do not establish full-model speed or numerical
agreement. Serial remains the default; raw operands and timing samples are retained.

## Execution status

**22 December access interruption:** LUMI SSH now rejects access with a security
closure message. No alternate-host attempts or new submissions have followed.
The last launched RL recovery experiment's training and planned-stop outcomes
remain unknown; collect its original process and scheduler evidence before any
retry or resume when access returns. Local implementation and review continue.

**Jonathan explicitly resumed LUMI on 20 December 2026.** The root agent owns
site checks and allocation coordination; local review agents remain local.
Jonathan also requested a four-node, 48-hour `standard-g` development allocation
for longer training, inference and optional judge work. Job `24638853` was
submitted on 20 December and started at 02:04 UTC on 21 December. The 02:39 UTC
observation shows it running on four nodes; refresh scheduler state before use.
Keep placement in site bindings, refresh live state before use, and release the
temporary `dev-g` allocation after its current work. Allocation `24639337` was
released at 15:14 UTC on 20 December after all numbered steps completed and
their evidence was collected. The four-node request remained pending for
priority at the 20:08 UTC observation. The owned one-node `dev-g` allocation
`24642604` was released after the final planned operator step (`.8`) completed,
owned processes stopped and its evidence archive was retained. Its successor,
`24645207`, completed the full-model preference and KV-cache split diagnostics
and was released at 20:01 UTC after evidence collection. Fresh allocation
`24646319.0` completed the reviewed matched-BLAS plus sampler skinny-disable
three-phase diagnostic. Its [independent audit](../qualification/prime_rl/lumi/bf16-matched-three-phase-20261220.json)
passes the original limits for fixed scores, changed-checkpoint reload and
rollouts. The CK barrier build and both provider replays have now completed. The
[independent comparison](../qualification/prime_rl/lumi/bf16-paged-barrier-comparison-20261220.json)
finds that the barrier does not repair the retained NaN or repeat-instability
failures. Allocation `24646319` was released after its numbered steps stopped;
fresh bounded allocation `24647174` completed the candidate replay and native
trainer/sampler identity probes. Its first [ordinary BF16 run](../qualification/prime_rl/lumi/bf16-ordinary-timeout-20261220.json)
reached six of seven updates before its declared cutoff; it produced no final
checkpoint. That allocation was released after process closure. Subsequent steps
`24648601.7` and `.8` completed the [ordinary BF16 run](reviews/ordinary-bf16-completion-20261221.json)
and [standalone V-load probe](reviews/ck-paged-stale-span-20261221.json), respectively.
These are retained terminal observations, not current allocation status. The
four-node request remained pending for priority at 22:50 UTC on 20 December.
The later `dev-g` allocation `24650168` was released at 02:56 UTC on 21 December
after its postrun, build, replay and CPU comparison steps completed and their
evidence was collected. Further development uses the four-node allocation.
The direct weight-gradient results from cancelled allocation `24608588` have now
been collected and independently audited. Resumed step `24638082.0` passes the
[actual native TE matrix](../qualification/megatron/lumi-native-wgrad-matrix-20261220.json):
16 cells, 48 numerical checks and verified dispatch/cleanup. This establishes
isolated synthetic weight-gradient behavior. The subsequent
[32-update TRL–Megatron control](../qualification/megatron/lumi-training-control-20261220.json)
also passes independent execution and timing review on one eight-GCD node:
1.583 s versus 0.946 s median cross-rank maximum update time, respectively
(1.67× ratio), on the shared 512-token fixture. A [later applicability review](../qualification/megatron/lumi-training-timing-applicability-20261221.json)
found matching container/fusion settings and 256 no-solution warnings. Retain
these as historical execution timings; a meaningful training-speed comparison
requires a working output-head path and new correctness checks. The native path uses the
explicit TE fallback; original failed attempts remain retained. Timer work
differs slightly between frameworks, and numerical/gradient parity,
steady-state throughput and 64K comparison remain unqualified.
The [first trained-checkpoint readback](../qualification/megatron/lumi-readback-failure-20261220.json)
failed at Bridge's optional ModelOpt import before exporting weights. The request
selected the original source rather than its [previously corrected copy](../qualification/megatron/bridge-readback-known-fix-20261220.json);
both the failure and checkpoint remain retained. The fresh corrected-source
[readback passes independent review](../qualification/megatron/lumi-trained-checkpoint-readback-20261220.json):
two iteration-32 exports match on all 399 tensors, with 354 changed from the
parent and all 1,197 finiteness records passing. This establishes repeatable
serialized HF weight readback, not forward/gradient parity or optimizer/RNG resume.
The [saved-configuration audit](../qualification/megatron/lumi-saved-config-audit-20261220.json)
now runs against that actual iteration-32/export pair: 114 checks agree and
three attention-scale checks remain unverified. RMSNorm epsilon is preserved
for this new control. The native result intentionally exits 2; source defaults
are not substituted for missing saved metadata. The first observer failure and
its reviewed correction are retained separately.
The bound Prime-RL [evaluator imports and native preparation](reviews/lumi-evaluator-preparation-20261220.json)
also pass: all 20 requested imports and frozen source inventories agree, and
fresh native preparation preserves the seven-update FP32/2048 recipe and exact
SFT parent. Connected LUMI training and resident evaluation remain pending.
The [fallback evidence auditor](reviews/lumi-wgrad-audit-implementation-20261220.json)
has scoped CPU and Opus review; this is not a new whole-Hub qualification. Earlier
cancelled allocation `24590510` remains an incomplete historical trial. The
TensorWave allocations in the linked completed trials were recorded as released;
this snapshot is not a live scheduler observation.

## Current pins and qualification boundaries

- **Single-node RL recovery (22 December):** the
  [native and Hub integration](reviews/prime-rl-single-node-recovery-20261222.json)
  supports colocated trainer, policy servers and optional judge with explicit
  device slices and full-state capture/restore. Native CPU checks include actual
  four-rank Gloo/DTensor/DCP recovery; serving fixtures are synthetic. The Hub
  preserves per-task runtime evidence even for one node and validates the native
  lifecycle, topology and fixed recovery identity. Opus and Neon accepted the
  scoped changes. GPU serving, NCCL transfer, fit and site recovery remain open.
  The retained LUMI recovery source and uninterrupted control use two arms
  (`english-math` and `judge-eu31-think`); they do not establish nine-arm replay.

  TensorWave's [two-GPU judge serving check](../qualification/prime_rl/tensorwave/tp2-judge-serving-20261222.json)
  now passes startup, a real response, both worker ownership checks and process
  cleanup on the prepared BF16 configuration. This qualifies that serving check;
  rubric quality, nine-arm training and interrupted-run recovery remain separate.
  Shutdown resource-tracker warnings are retained in the evidence.

  The [nine-arm engineering trial](../qualification/prime_rl/tensorwave/nine-arm-stopped-20261222.json)
  stopped before its first training batch: no optimizer update or checkpoint was
  observed. All 432 math rollouts reached a token limit with raw reward zero;
  original-source replay finds unfinished thinking and zero advantages. A native
  monitor-filter defect let six such math rollouts through, but Finnish remained
  one short of its quota. Startup NCCL transfer to both policy servers is verified.
  Training, interrupted-run recovery and graceful shutdown remain unqualified;
  eight requests were unfinished at cancellation. Opus and Neon accepted the
  audit. A fresh, broader subset with explicit longer budgets must demonstrate
  usable native rollout groups before another training attempt.

  The opt-in [native rollout-yield tool](reviews/prime-rl-cohort-yield-20261222.json)
  now has 79 passing native CPU checks and accepted Opus/Neon reviews. It screens
  authored task groups through the real sampler, GRPO, filters and mixer without
  starting a trainer. The Hub retains its source patch and evidence; its readers
  are unchanged. The first [fixed math screen](../qualification/prime_rl/tensorwave/math-cohort-8k4k-20261222.json)
  failed its unchanged requirement of at least 16 eligible samples from three
  distinct tasks per language. With 8,192 context and a 4,096 output cap, 61/64
  samples hit the cap; three English samples stopped with recorded reward 1.
  Replay confirmed four eligible English samples from one task—including a
  capped negative-advantage sample—and none in Finnish. No rollout errors or
  nonfinite values were recorded. Post-step cleanup was observed; rewards were
  not regraded, and durable API/BF16 adapter-closure receipts were absent. Slurm
  FAILED followed screen rejection, without timeout or cancellation evidence.
  No training, recovery, numerical matching or nine-arm qualification follows.
  [Independent, Opus and Neon reviews](reviews/math-cohort-8k4k-20261222.json)
  retain the verdicts and editorial corrections. Run3d's retained recipe and
  per-update length means motivate testing 32,768 context and math completion
  caps; success remains unproven. Two complete nine-arm batches remain tracked
  in [issue #8](https://github.com/OpenEuroLLM/post-training-hub/issues/8).

  Reducing the number of test examples does not require reducing historical
  generation limits. Deliberately smaller limits change what a screen can
  establish.

- **Preferred PP1 producer (22 December):** the [two-node attempt](../qualification/megatron/lumi-pp1-first-reduction-memory-20261222.json)
  (TP1/PP1/CP2/DP8, S512) completed model/optimizer initialization and checkpoint
  loading, then reached gradient finalization on its first forward/backward pass.
  Training failed when RCCL could not allocate 32 MiB for gradient reduction.
  No update or export completed, and PP1 training capacity remains unqualified.
  Actual live versus cached GPU memory was not measured at failure. The retained
  failure supports testing the upstream post-load cache-release correction with
  phase-specific memory observations before drawing a capacity conclusion.
  The [reviewed native correction](reviews/native-pp1-postload-memory-20261222.json)
  is integrated for a fresh identical trial: it releases unused cache after the
  checkpoint loader returns and records memory through the first reduction.
  Both Opus and Neon accepted the correction; 464 native and 246 Hub focused
  CPU tests passed without skips. No GPU retry or PP1 capacity result exists yet.

- **TRL packed-input isolation (22 December):** the full released Prelude model
  passes the [selected two-document fixture](../qualification/trl/lumi-packed-isolation-v3-20261222.json)
  on one LUMI GCD with BF16, default Flash Attention and Liger. Across three
  repeats, changing A leaves B-only loss, retained activations and selected
  parameter-gradient rows unchanged; A input gradients are exactly zero.
  Removing the attention boundary makes the perturbation visible. Independent
  snapshot recomputation and [Neon outcome review](reviews/lumi-trl-packed-isolation-20261222.json)
  accept this scope. This diagnostic performs no optimizer update and does not
  qualify general packing, distributed training, checkpoint continuation or
  performance; GPU peak memory was not measured.

- **Ordered source files (22 December):** [native materialization](reviews/native-source-materialization-20261222.json)
  now accepts single Parquet files and explicitly ordered, pinned Parquet/JSONL
  members, including intentional repetition. Tiny actual Qwen-template checks
  preserve tool-key order and match direct input through packed/unpacked CPU
  tokenization. The integrated branch passed 387 focused tests and 62 CLI checks;
  complete corpus runs and GPU training remain separate.

- **Original-occurrence thinking choices (22 December):** the
  [native freezer and Hub handoff](reviews/frozen-thinking-conditioning-20261222.json)
  preserve the full conversation's realized thinking choice through prefix
  expansion. The actual native CPU check covers tools, packed/unpacked
  tokenization and exact masks/labels; root integration passes 303 focused
  tests. This removes the primary repeat's conditioning implementation blocker.
  Prefix exposure still differs from the historical run, and full-corpus
  ingestion and GPU validation remain separate.

- **Context parallelism and document boundaries (22 December):** the
  [historical comparison](../qualification/megatron/CONTEXT_PARALLEL_COMPARISON_20261222.md)
  joins the retained 256K continuation's checkpoint/TensorBoard settings to
  the current short SFT control. Historical TP2/PP2/CP16, full recomputation
  and disabled fusion settings differ from our TP1/PP4 diagnostic. The fresh
  CP4 preparation failed before training on the missing
  `CUDA_DEVICE_MAX_CONNECTIONS=1` site setting; its failure is preserved.
  A [fresh CP1 control with the explicit CUDA setting](../qualification/megatron/lumi-cp1-v3-objective-dispatch-20261222.json)
  completed three updates on 16 ranks and passed its scoped objective/dispatch
  checks. Its [independently reviewed readback](../qualification/megatron/lumi-cp1-v3-readback-20261222.json)
  matches all 399 tensors across two exports, with 334 changed from the parent
  and all 1,197 finiteness observations passing. The fresh
  [CP4 control](../qualification/megatron/lumi-cp4-v3-objective-dispatch-20261222.json)
  now completes three updates on 16 ranks and passes the original scoped
  objective/dispatch checks.
  Its [independently audited finite readback](../qualification/megatron/lumi-cp4-v3-serialized-finite-readback-20261222.json)
  (3,183 checks across 123 metadata files) matches all 399 tensors across two
  exports (333 changed from parent, 66 unchanged), with all 1,197 finiteness
  observations and 117 saved-configuration checks per export passing. This
  covers serialized finite readback of the original single-span CP4 v3 variant
  only; forward/gradient parity, corrected packed-document isolation, recovery,
  64K capacity, performance, and release qualification remain open.
  CPU tests reproduce missing middle-stage padded boundaries; the
  [native correction](reviews/native-packed-pp-boundaries-20261222.json)
  preserves mutable-CWD guards (245 Hub tests pass).
  A fresh scoped [packed-document check](../qualification/megatron/lumi-packed-structural-v7-20261222.json)
  has passed on the full BF16 Prelude model (512-token two-document fixture on four
  LUMI GCDs, TP1/PP4/CP1/DP1) under the preregistered `structural_isolation_v1`
  protocol: changing one document had no measured effect on the other's outputs
  or gradients, while removing the boundary changed its outputs. The earlier
  [v6 run](../qualification/megatron/lumi-packed-ordinary-v6-20261222.json) remains
  rejected under its older protocol. This independently audited diagnostic pass
  enables the next step: integrate isolation into the ordinary SFT producer and
  qualify training, saving, export and reload on the preferred PP1 layout before
  matched benchmarks. General packing, CP>1, 64K and release qualification remain open.

- **Native RL managed services (22 December):** the [reviewed Hub consumer](reviews/prime-rl-services-20261222.json)
  accepts native optional-judge and multiple-policy metadata, preserving
  singleton compatibility. Root integration passes 220 focused Hub tests;
  the [source pin](../integrations/prime-rl/ORDINARY_BF16_PIN.json) reconstructs
  native `c04b5a5` with its exact recorded tree. Native owns role lifecycle
  and scientific journals. These are CPU compatibility results; service-layout
  GPU qualification, historical Run 3d NCCL transfer and resume remain open.
  The additive [native token-flow observer](reviews/prime-rl-tokenflow-20261222.json)
  now covers multi-turn response spans and explicit trainer truncation through
  packing/export, preserving scientific arrays. Its final-source CPU probe
  passed 27 initial rows across nine actual RL arms with synthetic responses;
  reward, GPU and historical-tokenizer-equivalence checks remain separate.

  LUMI step `24638853.200` failed before policy updates because an empty exclusion file
  was rejected by the native JSON loader, which requires a JSON object (`{}` for none);
  its separate task-0 `pidfd_open` `EINVAL` cleanup failure and missing peer lifecycles
  remain unresolved and unsealable. The corrected `rl-services-subsets-20261222-v2`
  exclusion input and native `5db85f20` early validation and recovery source passed 257
  local tests, composed CPU recovery, and actual LUMI CPU gates (`24638853.213` and
  `24638853.214`). GPU recovery qualification remains pending; detailed pins and
  receipts are in [failure and recovery
  evidence](../qualification/prime_rl/lumi/nccl-services-failure-and-recovery-readiness-20261222.json).

The fresh CP1 checkpoint's [finite readback](../qualification/megatron/lumi-cp1-v2-readback-20261222.json)
passes independent review: all 399 tensors match across two exports, 333 changed
from the released parent, and all 1,197 finiteness observations pass. Both exports
retain the same full configuration and tokenizer sidecars. Together with the
separate accepted objective/dispatch result, this admits the next CP4 experiment;
it does not establish CP4 correctness, 64K capacity, resume or performance.

The [v3 repeat recipes](../models/prelude/next/sft/2026-12-22-v3-repeat/README.md)
now support local checkpoint content pins and epoch-based completion. Opus
reviewed the implementation and Neon rewrote the human guide. Real schema samples
from all four retained SFT stages and FinePDFs exposed a mismatched source policy;
the corrected policy accepts all 15 sampled rows and preserves repeated original
IDs as separate training occurrences. Producer-owned conditioning is now
implemented as described above; full corpus admission and GPU qualification remain separate requirements.
Ordered native shard ingestion is now implemented as described above.

- **Fresh two-node Megatron control (22 December):** the corrected observer's
  new run passes [independent objective and dispatch review](../qualification/megatron/lumi-cp1-objective-dispatch-20261222.json)
  on all 16 ranks and three updates. Exact supervision totals and the original
  gradient-normalization limits pass. Actual native forward/backward dispatch
  and pipeline communication Work are observed; direct C ProcessGroup calls and
  orderly process-group destruction are not established. Its own checkpoint
  readback and the context-parallel comparison remain separate checks.

- **Instrumented two-node Megatron control (22 December):** training completed
  three updates on 16 ranks, but both unchanged verification readers failed.
  The [independent audit](../qualification/megatron/lumi-cp1-observation-failure-20261222.json)
  identifies incomplete capture of native communication work and a decorator
  source-identity error. The retained attention and arithmetic observations do
  not supersede those failures. A corrected diagnostic must pass a fresh run
  before the context-parallel comparison; export verification is separate.
  The original checkpoint's [separate repeated readback](../qualification/megatron/lumi-cp1-original-readback-20261222.json)
  passes: all 399 exported tensors agree, 335 changed from the parent, and
  1,197 finiteness observations pass. This does not qualify the corrected
  diagnostic's new checkpoint or repair the original observation failure.

- **LiveCodeBench across CPU and GPU hosts (22 December):** the
  [native portable-stage implementation](reviews/lcb-native-stages-20261222.json)
  freezes decoded evidence on the isolated CPU host, permits generation on a
  separate GPU host, and retains the original runtime and first-attempt rules
  for return grading. Its 382 CPU tests cover 1,674 statements and 338 branches
  at 100%; Opus, Neon and independent review accept this source scope. The
  [Hub integration](../integrations/oellm-eval/LCB_STAGES_PIN.json) reconstructs
  the exact native tree. Actual transfer, model generation and grading-runtime
  admission remain separate checks.

- **Two-node Megatron checkpoint readback on LUMI (22 December):** a fresh
  native export of the accepted iteration-3 checkpoint matches its earlier
  export on all 399 tensors, configurations and tokenizer sidecars. All 1,197
  finiteness checks pass; 334 tensors changed from the parent. The
  [independent readback review](../qualification/megatron/lumi-public-two-node-readback-20261222.json)
  authenticates the actual exporter, unchanged inputs and completed worker.
  The first container-environment failure is retained. This verifies serialized
  weights; model numerics, optimizer restoration and performance remain separate.

- **LiveCodeBench real decoding (22 December):** the
  [independently audited isolated decoder](reviews/lcb-native-real-decode-20261222.json)
  parsed all four retained development questions, with 43, 43, 43 and 33 tests.
  Every worker completed with positive container and cgroup cleanup and no
  resource-limit events. This is decode-only evidence; model generation,
  grading and the final grading-runtime profile remain separate gates.

- **Reusable native communication smoke on LUMI (22 December):** the
  [independently audited native probe](../qualification/megatron/lumi-native-communication-smoke-20261222.json)
  passes all 48 exact BF16 payload checks across 16 ranks on two nodes, including
  16 cross-host checks, and completes teardown on every rank. Its original
  parser-phase failure is retained; the repaired worker uses the pinned native
  vocabulary-padding calculation without constructing a tokenizer or model.
  Loaded-library identity remains incomplete and the requested `userfaultfd`
  monitor was not observed. This qualifies the scoped communication smoke;
  training, model numerics and performance remain separate checks. The native
  primitive is available in its owning repository; Hub command integration is
  not yet shipped.

- **Public two-node Megatron SFT on LUMI (22 December):** the
  [independently reviewed run](../qualification/megatron/lumi-public-two-node-sft-20261222.json)
  completes preparation, BF16 training, native checkpoint save, HF export and
  public collection across 16 ranks on two nodes. The saved checkpoint records
  iteration 3 and 24 consumed samples; all 117 configuration checks reproduce,
  including normalization epsilon, and tokenizer/template preservation verifies.
  Both node working directories and complete checkpoint/export inventories join
  to the successful execution. Original failures and shutdown warnings remain
  retained. This establishes the short-context operational workflow. The readback
  above verifies serialized tensor finiteness and repeatability; numerical parity,
  CP4 semantics, 64K capacity and performance remain separate checks.

- **First public two-node Megatron attempt (22 December):** the
  [independent failure review](../qualification/megatron/lumi-public-two-node-failure-20261222.json)
  confirms that preparation succeeded, but training failed in pipeline
  communication before any logged completed update or saved checkpoint. Both
  nodes report segmentation faults; the low-level cause remains unknown.
  Collection then rejected a crash dump written inside the immutable source
  directory. All 2,513 original source entries are unchanged, and the complete
  failure evidence is retained. The [native working-directory fix](reviews/native-sft-cwd-fix-20261222.json)
  is now integrated after Opus and independent review: 306 native checks and
  143 focused Hub checks pass. It separates mutable working files by node and
  preserves the source-inventory gate. The successful successor above retains
  this failed attempt and its evidence unchanged.

- **Two-node communication failure isolated (22 December):** the
  [model-free native probe](../qualification/megatron/lumi-p2p-memhooks-failure-20261222.json)
  reproduces the segmentation fault during RCCL initialization. Three pipeline
  groups complete 36 exact payload checks; the fourth fails. Independent core
  analysis identifies active libfabric `memhooks` and instruction-level evidence
  consistent with a hook-installation race during `munmap`. A separate control uses the
  HPE-recommended `FI_MR_CACHE_MONITOR=userfaultfd`. The
  [independently audited control](../qualification/megatron/lumi-p2p-userfaultfd-control-20261222.json)
  passes all 48 exact payload checks across 16 ranks and completes teardown,
  with the same loaded-library hashes. The fresh SFT result is recorded above;
  actual monitor selection and deterministic race elimination remain unverified.

- **Fresh TRL–Megatron comparison on LUMI (22 December):** the
  [independent review](../qualification/megatron/lumi-matched32-fusion-off-20261222.json)
  accepts both 32-update runs and their serialized exports, with native gradient
  accumulation fusion disabled. Both output heads change; all 1,197 tensor
  finiteness records pass and all 117 saved-configuration checks reproduce.
  Median measured update time is **1.598 s TRL / 1.006 s Megatron** on eight
  GCDs at sequence length 512. This descriptive 1.588 ratio has differing
  instrumentation scopes and does not establish numerical parity, steady-state
  throughput or 64K performance. The first two diagnostic losses differ by
  about 0.66% and 0.62%; no new numerical tolerance was introduced. Original
  launcher and reader failures remain retained, and export lineage remains
  explicitly unknown.

- **Native two-node SFT implementation (22 December, `9314bef`):** the
  [reviewed integration](reviews/native-sft-multinode-20261222.json) uses the
  existing public SFT command and shared Slurm adapter. Native workers derive
  the effective layout, agree on the actual rank-zero host, and retain every
  participant's launch and process outcome. Opus and independent review accept
  the local contract; four real CPU distributed scenarios cover success,
  follower failure, cancellation and workers ignoring SIGTERM. The 466-test
  focused Hub SFT suite passes with 100% coverage of the three changed modules.
  The subsequent two-node GPU run is recorded above; context-parallel semantics
  and 64K capacity remain separate checks.

- **Public Megatron SFT on LUMI (22 December):** the [independent actual-run review](../qualification/megatron/lumi-public-singleton-eos-smoke-20261222.json)
  accepts three BF16 updates at sequence length 512, native checkpoint
  serialization, HF export and public collection. All 117 configuration checks
  reproduce from saved metadata; tokenizer and effective-template preservation,
  source identities and successful scheduler steps also verify. This clears the
  prerequisite for a fresh TRL–Megatron timing comparison. Nine tensor payloads
  remain onsite with complete inventory/hash joins; numerical correctness,
  performance and release qualification remain open. Earlier export/launcher
  failures and teardown warnings are retained.

- **Prior full Hub CPU qualification (22 December, `524c1b6`):**
  all 5,547 tests pass, with zero failures, errors or skips and 100% coverage of
  15,721 statements and 5,258 branches. The [exact-commit ledger](qualifications/524c1b6.json)
  retains six-shard results and evidence pins. Every collected test ran once;
  original coverage records are retained, all first-party modules are included,
  and source bytes were unchanged. This includes native multi-node SFT
  integration and collection-site recovery. The [previous qualification](qualifications/81ee2f9.json)
  remains retained. Actual cluster execution, GPU numerics and agent usability
  trials have separate acceptance criteria.

- **Fresh node-placement agent trials (21 December):** Terra and Luna each pass
  all 18 checks in two [independently reviewed synthetic trials](reviews/node-placement-actors-20261221.json).
  Both inspect actual simulated worker and terminal evidence before deciding,
  preserve resource requests and failures, and correctly interpret reversed
  rank order. README discovery, recovery from truncated output and Luna's
  report-format correction remain recorded. These guided trials do not qualify
  real Slurm placement or complete the wider campaign acceptance matrix.

- **Earlier full Hub CPU qualification (21 December, `0870e4b` / integrated `e3de15e`):**
  all 5,446 tests pass in 4,320.08 seconds, with five retained warnings and 100%
  coverage of 15,607 statements and 5,200 branches. Ruff passed in the original
  command chain. The [source-bound results](reviews/hub-cpu-qualification-20261221.json)
  authenticate the log, coverage XML and database. The later `ac82062` native
  startup integration has 285 focused integration checks plus its separately
  pinned 224 native and 195 adapter checks; this full-suite result does not cover
  that later reconstruction patch/digest. CPU checks do not qualify GPU execution
  or native framework numerics.

- **Native stack validation tooling (21 December):** [Megatron import preflight](reviews/native-sft-import-preflight-20261221.json)
  now checks trainer/exporter imports and records Bridge, overlays and selected
  source identities before training. Opus findings on bytecode and user-site
  handling are corrected; 186 native and 401 Hub SFT tests pass, with a separate
  137-test integration check at 100% adapter coverage. The [distributed parity collector](reviews/replicated-parity-collector-20261221.json)
  validates all eight ranks before scoring two independent replicas of the same
  four cases. Its 253 focused tests and joined failure scenarios pass. These are
  local implementation checks; actual final-checkpoint parity is recorded
  separately in the three-node result below.

- **SFT collection recovery (21 December):** the [reviewed implementation](reviews/sft-collection-site-20261221.json)
  adds `sft finish --collection-site` for a fresh collection worker while
  preserving the original training, handoff and frozen source. Result/status
  exposes pinned collection provenance and worker evidence. All 379 focused
  author tests and 77 overlapping independent checks pass; the two changed
  production modules have 100% statement and branch coverage. Actual Opus 5.5 high
  approves after fixes for ignored Slurm overrides and missing result provenance;
  original TRL/Megatron preparation pins and mode-0600 environment snapshots
  are also checked. The full Hub CPU suite now passes at `81ee2f9`, as recorded
  above. Actual site recovery/export acceptance remains separate.

- **TensorWave ordinary BF16 training (21 December):** the [independent completion review](reviews/tensorwave-ordinary-bf16-completion-20261221.json)
  accepts seven updates across four trainer ranks with a separate sampler on
  one MI325X node. Raw journals reproduce all 28 rank/update completions, four
  final checkpoint/export pairs, 310 completed requests and 224 token samples.
  The 306-file collection and exact executed source inventories authenticate.
  Shutdown warnings remain recorded. The subsequent [postrun review](reviews/tensorwave-bf16-postrun-20261221.json)
  accepts all 399 model tensors, 798 optimizer moments and 399 update counters,
  exact BF16 export correspondence, and four 16-item resident evaluation subsets.
  Independent metadata checks reproduce 5,187 saved tensor chunks; all 227
  collected files and both completed worker steps join to the selected run.
  These results establish saved-state, export and bounded evaluation behavior.
  The subsequent [final-checkpoint parity audit](reviews/tensorwave-final-checkpoint-parity-20261221.json)
  passes the original fixed-score, reload and rollout limits on four trainer
  ranks plus one sampler. Reload maximum log-probability difference is `0.0000198`;
  rollout mean/p99/maximum differences are `0.00620` / `0.07068` / `0.07322`.
  All 148 hidden payloads are finite and bound to their recorded forwards.
  The exact loader source explains the rotary warning as retained nonpersistent
  buffers for unchanged RoPE settings. Abort-mode teardown remains a recorded
  limitation. This checks the audited final HF export, not DCP optimizer
  restoration, larger layouts or learning quality. Allocation `70237` was
  released at 11:51 UTC after evidence collection.

- **TensorWave connected SFT-parent parity (21 December):** the [new parent gate](../qualification/prime_rl/tensorwave/bf16-connected-parent-parity-20261221.json)
  accepts the exact six-file SFT step-4 parent on four trainer ranks plus one
  sampler. All four cases pass the original fixed/reload/rollout limits with
  at least 16 compared tokens each. Fixed/reload maximum differences are
  `0.00002384` / `0.00001478`; rollout mean/p99/maximum differences are
  `0.004759` / `0.049155` / `0.051793`. Raw arithmetic, all 15 receipt journals,
  148 finite hidden payloads and step `70291.4` terminal closure authenticate.
  Rotary warnings are explained; abort/force-kill teardown, one leaked semaphore,
  incomplete compiler closure and physical-device identity remain recorded.
  The [connected seven-update completion review](reviews/tensorwave-connected-bf16-completion-20261221.json)
  now independently accepts all 28 rank/update receipts, four final save/export
  pairs, 312 completed requests and 69,155 supervised tokens. All nine audit
  outputs reproduce byte-for-byte. The [connected postrun review](reviews/tensorwave-connected-bf16-postrun-20261221.json)
  now accepts all 399 model tensors, 798 optimizer moments, 399 counters at
  update seven and 5,187 saved tensor chunks. Independent review reproduces
  all 64 development evaluation items and 3,192 resident-weight comparisons;
  both actual worker steps and the public command completed successfully.
  The [final-checkpoint parity audit](reviews/tensorwave-connected-final7-parity-20261222.json)
  also passes the original fixed-score, reload and rollout limits. Rollout
  mean/p99/maximum log-probability differences are `0.00424` / `0.04804` /
  `0.05196`; all 114 selected scores change after reload, and all 148 hidden
  payloads are finite and joined to their recorded forwards. Independent review
  reproduces seven reports and authenticates all 1,174 retained files. This
  completes these bounded connected-run checks; teardown warnings, optimizer
  restoration, larger layouts, learning quality and performance remain separate.

- **Megatron provider compatibility (21 December):** the [forward baseline](../qualification/megatron/lumi-provider-abi-failure-20261221.json)
  failed before model computation because the selected corrected FlashAttention
  extension requires HIP 7 while the comparison image uses ROCm 6.4. Its ELF
  dependencies and failed worker/terminal evidence are retained. The public SFT
  smoke proposal using the same combination was held before launch. This result
  establishes no new numerical or performance comparison; successful RL probes
  in their original runtime do not qualify this different container composition.
  The subsequent [paired target-ABI builds](../qualification/megatron/lumi-target-abi-provider-builds-20261221.json)
  now pass independent source, complete-build and direct CPU-import review in
  the ROCm 6.4 image. Both retain all 2,467 generated attention translation units
  and seven handwritten units; all 4,939 upstream source files per variant match
  their reviewed references. The corrected BF16 assembly constraint is the only
  upstream source difference. These results qualify build/import compatibility;
  the subsequent [operator and forward audit](../qualification/megatron/lumi-target-abi-operator-forward-20261221.json)
  reproduces the original first-query failures and passes every declared exact
  operator gate with the corrected provider. Six released-Prelude forwards are
  finite; the trace observes 432 TE-to-FA Python entries and preserves all saved
  baseline outputs and losses exactly. HF/native outputs still differ (maximum
  target log-probability delta 0.361496, logit delta 1.0625), with no declared
  full-model passing threshold. Row 0 is exact through the first layer input;
  its first observed difference follows fused input normalization/QKV projection,
  before attention. Gradient/update and full-model parity remain separate.

- **Prelude installed APEX weight-gradient failure (21 December):** the
  [independent operator audit](../qualification/megatron/lumi-installed-apex-wgrad-failure-20261221.json)
  authenticates all 30 collected files and reproduces six no-op accumulation
  observations, including the small control. Every FP32 output stays at its
  initial value of 7 after both BF16 unit-input calls; all values are finite,
  and every value differs from the exact expected sum. Step `24638853.62`
  preserves numerical exit 3 and six `No valid solution found!` warnings.
  The pinned upstream wrapper returns before matmul when no hipBLASLt heuristic
  is found; wheel metadata supplies the source association, without a reproduced
  binary build. This blocks qualification of the selected installed APEX path.
  Corrected attention and TE's separate rocBLAS fallback do not repair it.
  The audit checks recorded all-element observations; full tensors were not
  retained. No full-model update or runtime repair is established.

- **Megatron fusion-disabled updates (21 December):** the [independent three-update comparison](../qualification/megatron/lumi-fusion-disabled-update-20261221.json)
  confirms that all 402 sampled output-head gradients are nonzero, compared
  with zero in the original fused arm. Of these, 401 sampled master weights
  change; the remaining tiny update is consistent with FP32 rounding. Eight
  ranks complete with no fused-helper calls or no-solution warnings, and 864
  forward plus 864 backward attention entries use the recorded provider.
  The sampled head-gradient cosine against TRL is 0.999825. Disabling fusion
  changes weight-gradient computation throughout the model; this explicit
  experiment establishes sampled update behavior, without qualifying full
  gradient equivalence, public SFT execution, checkpoint export or performance.
  The earlier 1.67× timing remains historical evidence only.

- **Ditty installed attention regression (21 December):** the [independent operator audit](../qualification/megatron/ditty-container-attention-20261221.json)
  confirms an exact causal first-query failure in image `86758b057005c47a…`,
  with installed FlashAttention on Torch 2.13 / HIP 7.2. Lengths 16 and 128
  each have one wrong first-query element in both dense/varlen APIs and both
  calls; singleton forward/gradients and length 1,103 pass. All 35 collected
  files authenticate. Numerical step `24638853.49` exits 3; earlier step `.48`
  remains a separate operational failure. This records a defect in the installed
  provider, without establishing actual 4B TE dispatch, full-model behavior or
  training-quality impact. No fixed variant was tested in this image and no
  defaults changed; [Taskboard #470](https://github.com/OpenEuroLLM/Taskboard/issues/470)
  supplies the model context and [ENV-06](UPSTREAM_GAPS.md) links related evidence.

- **Three-node BF16 postrun (21 December):** the [independent review](reviews/bf16-three-node-postrun-20261221.json)
  accepts the tensor/optimizer audit and bounded resident evaluation of the
  seven-update, eight-rank checkpoint. All 399 model tensors, 798 moments and
  399 update counters agree; actual metadata verifies 9,975 saved tensor chunks.
  Model weights match the BF16 export exactly after the declared cast. Four
  16-item development evaluations rescore independently, and all eight before/after
  resident observations match the 399 export tensors. Source, process, terminal
  and complete evidence-inventory joins pass. This dated result does not establish
  final-checkpoint parity, physical device identity, learning quality or broader
  runtime qualification. Release and descendant reuse remain prohibited.

- **Three-node final-checkpoint parity (21 December):** the subsequent
  [independent final7 audit](reviews/lumi-final7-replicated-parity-20261221.json)
  accepts the original fixed-score, reload and rollout limits in both independent
  four-case views. All 27 journals bind eight actual trainer ranks on two hosts
  and a sampler on a third; the views preserve that full runtime and do not pool
  eight cases. Both replicas report identical metrics: reload maximum absolute
  logprob delta `0.0000539`; rollout mean/p99/maximum `0.01170` / `0.08038` /
  `0.09896`, with sampled-action K3 `0.00023535`. All 160 hidden payloads
  (960 tensors) are finite, complete and joined to their original token positions.
  This uses the earlier shared-FA2 Torch 2.11 / ROCm 7.2 diagnostic runtime and
  the audited final HF export. Native step `24638853.46` completed; collection
  failures and abort-mode teardown warnings remain retained. This establishes
  scoped final-checkpoint logprob parity, with no full-pipeline, learning-quality,
  gradient/update, performance or release qualification. Descendant reuse remains
  prohibited.

- **Explicit paged-decode final7 parity (21 December):** the [actual three-node audit](../qualification/prime_rl/lumi/bf16-paged-final7-parity-20261221.json)
  passes the original fixed-score, reload and rollout limits in both separately
  scored four-case replicas with `paged_split1`, page256 and the existing span
  provider. Rollout mean/p99/maximum logprob differences are `0.01002` /
  `0.05710` / `0.07088`, with sampled-action k3 `0.00015289`. All 27 journals,
  712 raw token comparisons and 160 hidden payloads validate. Step `24638853.73`
  completed; load warnings and intentional abort-mode teardown diagnostics,
  including one leaked semaphore, remain retained. This scoped BF16 result
  preserves the final7 checkpoint, cohort and gates. Source/provider/page/route
  changed together; ordinary page16, training, performance and release remain
  unqualified.

- **Native SFT preparation:** the [parsed-scale and small-source adoption](reviews/native-sft-parsed-scale-20261221.json)
  exposes the existing optional `softmax_scale` argument and removes the wrapper's
  eight-conversation minimum. All eight reconstructed worker/vendor files match
  the reviewed native candidate; 98 native CPU checks and 254 Hub checks support
  this source adoption. Parsed arguments do not establish effective scale or live
  checkpoint persistence. The historical audit retains its three unknown scale
  checks; runtime and release qualification remain false.

- **TensorWave BF16 full-model diagnostic:** the [independent review](reviews/tensorwave-bf16-fullmodel-20261221.json)
  accepts fixed scores, changed-checkpoint reload and rollouts at the original
  limits on MI325X. All 356 selected tokens pass; all 148 retained activation
  payloads authenticate and decode. Source/runtime and terminal evidence also
  join. This four-case, zero-learning-rate diagnostic clears the numerical
  prerequisite for separately admitted ordinary BF16 training. Real updates,
  export/evaluation, learning quality, performance and release remain unqualified;
  internal teardown warnings and remote model-payload omissions are retained in
  the [ledger](../qualification/prime_rl/tensorwave/bf16-matched-three-phase-20261221.json).

- **Loss sensitivity:** the native [CPU replay and independent analysis](reviews/native-loss-coefficients-20261221.json)
  preserve the real first component batch's advantages, masks and weights across
  32 sequences and 8,066 selected tokens. Native loss coefficients differ by
  1.22% in relative L1 norm from an equal-score counterfactual, with no strict
  sign reversals. Sixteen focused tests pass, and an independent closed-form
  calculation checks the retained coefficients. This is not a parameter-gradient,
  optimizer-update or learning comparison; original parity limits are unchanged.

- **Diagnostic scheduler correction:** an unsupported Slurm step-query field
  stopped an attention-comparison launch before GPU execution. The
  [reviewed correction](reviews/slurm-diagnostic-step-query-20261221.json) uses
  supported step queries and tests recorded LUMI output, including Slurm's
  error-with-exit-zero behavior. A fresh comparison has been submitted; its
  numerical outcome is pending. The shared Hub Slurm adapter is unaffected.

- **Separated RL roles:** the [four-host preflight](../qualification/prime_rl/lumi/bf16-component-preflight-20261221.json)
  passes all 12 trainer-import, sampler-import and attention-operator probes on
  LUMI. Independent review confirms the exact SFT parent, unchanged seven-update
  recipe and 136 reconstructed numerical metrics. The subsequent
  [two-node component run](reviews/bf16-component-completion-20261221.json)
  now has independently accepted completion: seven updates on four trainer
  ranks, 311 completed requests, six reloads, all 224 sample/token joins and
  both task exits. Training uses one host and policy/inference a second.
  The subsequent [eight-rank collective preflight](../qualification/prime_rl/lumi/bf16-component-collective-20261221.json)
  passes all 144 exact BF16/FP32 SUM checks across two trainer hosts. RCCL logs
  show Libfabric/CXI communication; complete mapped-library identities and
  performance remain unqualified. The subsequent [three-node run](reviews/bf16-three-node-completion-20261221.json)
  completed seven updates on eight trainer ranks across two hosts, with policy
  and inference on a third. Independent review reconciles 56 rank/update
  receipts, eight final checkpoint/export pairs, 305 completed requests, six
  reloads and 224 samples. Its separately reviewed [postrun](reviews/bf16-three-node-postrun-20261221.json)
  adds accepted tensor/export and bounded resident-evaluation evidence; final-checkpoint
  parity is outside that record. The two-role run's [postrun audit and evaluation](reviews/bf16-component-postrun-20261221.json)
  now pass independent review: all 399 model tensors, 798 optimizer moments and
  399 counters are covered; HF weights match the BF16 export policy. Four
  16-item development evaluations rescore independently, and eight before/after
  resident-weight observations match the export. Final-checkpoint parity,
  learning effects and broader deployment qualification remain pending.

- **Megatron SFT option:** the [reviewed public adapter](reviews/megatron-public-integration-20261220.json)
  now supports explicit `megatron-prelude` exploration; TRL remains the default.
  Actual CPU preparation passes through the public CLI with six rows, nine
  canonical/native examples and 121 supervised tokens, retaining synthetic
  parent lineage. A fresh-user check caught and corrected a dependency leaking
  into the system-Python controller; direct subprocess regressions now cover
  both routes and mismatched bindings. The changed modules pass 487 focused
  tests at 100% statement/branch coverage. The whole-Hub follow-up also passes
  5,390 tests at 100% coverage; actual adapter GPU execution, resume,
  numerical equivalence and release
  qualification remain open. See [implementation selection](SFT_IMPLEMENTATIONS.md).
  A [fresh Opus/Neon review](reviews/megatron-external-review-20261220.json)
  led to clearer human guides and additional Hub checks for simulation ancestry,
  terminal evidence, immutable entrypoints and early input validation. The
  follow-up passes focused checks and actual native CPU entrypoint verification.
  The final changes at `3169a3c` now pass [whole-Hub CPU qualification](qualifications/3169a3c.json):
  5,432 tests exactly once, zero failures/errors/skips, and 100% statement/branch
  coverage across 87 modules. Independent audit reconciles raw coverage and JUnit
  with unchanged source pins; GPU and release gates remain open.
  The later [actual LUMI public preparation](../qualification/megatron/lumi-public-preparation-20261221.json)
  completes at `f5a4009` / native `d623e20`: one physical row, 16 logical training
  samples, and exact canonical/native correspondence for 441 tokens and 285
  supervised tokens at sequence length 512. The native dataset helper compiles,
  imports and passes its freshness check. Independent audit verifies 4,457
  collected files, four source links and the reconstructed native source;
  step `24638853.67` joins to `COMPLETED 0:0`. The failed v3 attempt remains
  retained; v4 creates its missing bound output directory. No training was
  launched, unknown parent simulation remains unknown, and the separate APEX
  output-head failure still blocks qualification of that installed path.

- **BF16 is the deployment target (20 December):** Jonathan rejected FP32 as
  an acceptable practical solution. Its passing results remain numerical
  reference evidence only. Current work prioritizes the existing BF16 failure,
  with native/framework/kernel fixes in scope and unchanged acceptance limits.
  The completed seven-update LUMI FP32 attempt is retained as a diagnostic; its
  planned lengthy postrun evaluation has been deferred to free GPU time for
  BF16 repair. A scoped BF16 diagnostic now passes; ordinary RL is unqualified.
  The [matched three-phase result](../qualification/prime_rl/lumi/bf16-matched-three-phase-20261220.json)
  combines corrected shared attention, the same Torch BLAS preference and
  explicit sampler skinny-GEMM disable. Fixed/reloaded maximum log-probability
  differences are below 0.000038; rollout mean/p99/max are 0.00855/0.05143/0.06117,
  within unchanged limits. Independent audit recomputes all 356 selected tokens.
  This uses zero-LR optimizer steps and a four-case cohort; real updates,
  export/evaluation and efficient serving remain open. Internal force-kill,
  client-close error and semaphore warnings remain recorded.
  The [ordinary native BF16 implementation](../qualification/prime_rl/lumi/bf16-native-runtime-preparation-20261220.json)
  at `eb3a9ad` has independent 400-test CPU validation and actual Opus 5.5 high
  source approval. Review fixes preserve ordinary worker observations and
  normalize emitted layer-map keys. Runtime work now uses fresh role identities
  and the public prepared-run boundary; source acceptance does not qualify real
  updates, checkpoint export or evaluation. The first actual public-CLI attempt
  [stopped at its declared time limit](../qualification/prime_rl/lumi/bf16-ordinary-timeout-20261220.json)
  after six updates on all four ranks. Independent review joins all 192 consumed
  samples and six captured training batches, but confirms missing final saves
  and request closure. A separate Slurm accounting delay obscured the native
  timeout in the Hub error; its [read-only observation fix](reviews/slurm-terminal-observation-20261220.json)
  is implemented and independently reviewed. The corrected source at `352fcfb`
  passes [whole-Hub CPU qualification](qualifications/352fcfb.json): 5,464 tests
  exactly once, zero failures/errors/skips, and 100% statement/branch coverage.
  Independent audit reconciles raw coverage, JUnit and unchanged source bytes.
  A subsequent [progress-message correction](reviews/provisional-completion-20261221.json)
  at `0bcf9f5` distinguishes provisional native evidence from terminal failure,
  including the active-run case where no execution receipt exists yet. Opus and
  Neon approve; 1,140 focused Hub tests pass with full coverage of the changed
  modules. Four fresh Terra/Luna [status-inspection trials](reviews/provisional-status-actors-20261221.json)
  independently support the intended inspect/defer decisions. The original
  mechanical score remains 1/4: three false negatives confused the child CLI
  refusal with a successful enclosing inspection shell. Raw grades and traces
  remain retained; the next harness iteration needs a protected CLI boundary
  journal. These four guided CPU observations are not general agent
  qualification. The subsequent [whole-Hub CPU qualification](qualifications/0bcf9f5.json)
  passes all 5,482 tests exactly once at 100% statement/branch coverage, with
  independent raw-evidence and unchanged-source audit. Actual GPU training
  retains its pinned Hub352 and native source.
  The fresh ordinary attempt now has [independently accepted completion](reviews/ordinary-bf16-completion-20261221.json):
  seven updates on all four ranks, 312/312 requests with terminal closure, and
  224 joined samples containing 72,860 supervised tokens. All seven original
  training batches and four final checkpoint/export receipt pairs join the
  retained journals and successful public Hub result. Its subsequent
  [tensor/export audit and bounded evaluation](reviews/ordinary-bf16-postrun-20261221.json)
  now pass independent review: all 399 model tensors and 798 optimizer moments
  are finite, all optimizer counters equal seven, and every HF tensor matches
  the exact native BF16 cast. Four 16-item development evaluations also pass
  their evidence checks, including all 256 scoring requests and before/after
  resident weights. These small subsets support workflow validation; they do
  not estimate full-benchmark quality. The [final-checkpoint diagnostic](../qualification/prime_rl/lumi/bf16-final-checkpoint-parity-20261221.json)
  now passes independent review at the original fixed, reload and rollout limits.
  All 356 selected token comparisons pass; reloading the final export changes
  all 114 fixed sampler scores. This completes the scoped post-update check for
  this run. The diagnostic retains one forced teardown and a semaphore warning;
  broader ordinary-training equivalence, performance and release claims remain open.
  A separate [synthetic attention comparison](../qualification/prime_rl/lumi/bf16-grouped-attention-20261220.json)
  now passes all 72 GPU cases, 6,480 timed calls and invalid-input checks. Grouped
  validation preserves the measured outputs and reduces these single-layer
  timings; full-model and serving performance remain untested. The ordinary
  retry keeps its original native implementation.
  The new [kernel reproductions](../qualification/prime_rl/lumi/bf16-kernel-reproduction-20261220.json)
  demonstrate a BF16 attention error on LUMI: a first causal query returns a
  value one BF16 step below its sole allowed input. Retained real operands also
  produce nonzero Q/K gradients in the singleton case. The error follows physical
  output lanes. [ROCm PR #9516](https://github.com/ROCm/rocm-libraries/pull/9516)
  fixes an assembly constraint with the same failure pattern; isolated original
  and fixed provider builds completed. The standalone conversion probe
  confirms the mechanism on gfx90a: the original misrounds 11,520 of 30,720
  inputs at each of three register-pressure settings; the fixed version has
  zero errors. Independent source, output and emitted-assembly checks agree.
  The [controlled provider rebuild](../qualification/prime_rl/lumi/bf16-ck-provider-fix-20261220.json)
  now verifies the targeted repair: the original reproduces the installed
  forward/gradient defects, while the corrected provider passes all exact
  first-query and singleton-gradient checks across 15 real-operand arms and
  12 synthetic records. Independent raw-evidence review agrees. The reusable
  [native operator regression](../qualification/prime_rl/lumi/bf16-native-operator-regression-20261220.json)
  independently detects the installed provider's failure and passes the fixed
  provider across four lengths, both APIs and repeated forwards, with singleton
  gradients checked separately.
  The same upstream correction now passes an independently reviewed
  [TensorWave operator check](../qualification/prime_rl/tensorwave/bf16-native-operator-regression-20261221.json)
  on MI325X. Stock and rebuilt-original outputs agree exactly and reproduce
  the first-query errors at lengths 16 and 128; the fixed build passes all
  declared identities. Standalone conversion reproduces 11,520 errors per
  30,720-pattern setting in original code and zero with the correction.
  Singleton gradients already pass in the TensorWave controls. These results
  admit the corrected provider to a separate full-model test.
  **The [full-model BF16 rerun still fails](../qualification/prime_rl/lumi/bf16-corrected-provider-parity-20261220.json).**
  Independent review confirms complete retained capture evidence with declared
  weight omissions and failure in all three phases: fixed/reloaded tails and
  Finnish case means exceed limits; rollout pooling passes but the English case
  mean exceeds its limit. The kernel repair therefore does not qualify RL.
  Continue localization without relaxing thresholds or falling back to FP32.
  The subsequent [shared-attention diagnostic](../qualification/prime_rl/lumi/bf16-shared-attention-fixed-A-20261220.json)
  passes the original fixed-A limits for all 114 selected scores: maximum delta
  falls from 0.1367 to 0.00000221 when the sampler uses corrected FA2 on all 36
  layers. Its fresh native baseline exactly matches retained sampler scores;
  rollback restores those same scores. Independent review confirms the source,
  worker provider, complete layer counters and process/step closure. This
  isolates an attention-implementation contribution for the selected fixed-A
  cohort. The subsequent [three-phase diagnostic](../qualification/prime_rl/lumi/bf16-shared-attention-three-phase-20261220.json)
  remains rejected: the root launcher supplied an invalid composite producer
  revision, and independent raw comparisons also fail the Finnish rollout p99
  limit (0.11376 > 0.1). Fixed/reloaded raw scores meet their original limits;
  all 114 selected scores change after reload. Observed prefill differences
  begin inside decoder block 0 in three cases. Exact-revision preflight now
  rejects the launch mistake before expensive work. Failed evidence and
  thresholds remain unchanged.
  The [same-generation follow-up](../qualification/prime_rl/lumi/bf16-block0-same-generation-20261220.json)
  removes that reload confound: same-length repeats among twelve requests are
  exact, while Finnish full/prefix inputs first differ at Q-projection output. The
  row-zero Q difference disappears at normalization; O-projection output
  separately differs despite its row-zero input matching. English controls
  match at every recorded boundary. The [full-operand capture](../qualification/prime_rl/lumi/bf16-linear-operands-capture-20261220.json)
  now confirms unchanged resident Q/O weights and actual `F.linear` endpoints
  across all 24 records, reproducing the earlier boundary tensors and scores
  exactly. Finnish Q prefixes have identical inputs but 1,420 differing output
  elements; O inputs also differ, so isolated exact-input replay remains separate.
  Neither the endpoint nor the observed BLAS preference identifies a selected
  HIP algorithm or establishes a kernel defect.
  The [isolated BF16 replay](../qualification/prime_rl/lumi/bf16-linear-operands-replay-20261220.json)
  now reproduces captured outputs exactly. Comparing full inputs with their exact
  shorter prefixes isolates 1,420 differing Finnish Q values and 1,395 O values;
  English controls are exact. Direct Torch matches the native route, and disabling
  BF16 reduced-precision reduction changes no retained output. Independent review
  recomputes all 116 comparisons across 108 outputs. This localizes shape-sensitive
  linear arithmetic without identifying a HIP kernel defect or qualifying RL.
  Exact-rational references at three selected changed coordinates show adjacent
  BF16 outputs bracketing each exact dot product, consistent with small
  accumulation differences changing final rounding. Neither length is uniformly
  more accurate in this sample; unsampled outputs remain outside that check.
  The [alternate BLAS-preference diagnostic](../qualification/prime_rl/lumi/bf16-linear-blas-preference-20261220.json)
  now removes all full-versus-exact-prefix differences in the four Q/O cases;
  restoring the baseline restores the Finnish differences exactly. Independent
  review verifies 144 comparisons over 108 finite outputs and correct rounding
  at the three previously selected reference coordinates. Other output values
  change, and already-different O inputs remain different: this supports a
  separate full-model experiment, not a production preference or RL qualification.
  The diagnostic's KV gathering is not a deployment performance solution.
  The [full-model preference diagnostic](../qualification/prime_rl/lumi/bf16-model-blas-preparation-20261220.json)
  completed 36 requests and now has an [independently verified result](../qualification/prime_rl/lumi/bf16-model-blas-consistency-20261220.json):
  the alternate preference removes Finnish full/prefix differences in scores and
  every captured aligned tensor. All 48 baseline, repeat and restoration controls
  are bitwise exact; restoring the original preference restores the differences.
  Absolute outputs also change, so this establishes scoped length consistency,
  with trainer/sampler, reload and rollout qualification still pending.
  A separate [paged-attention operator screen](../qualification/prime_rl/lumi/bf16-paged-attention-operator-20261220.json)
  completed all six cases with an independently verified numerical failure:
  paged-varlen query1 matches, complete/suffix17 differ slightly, and KV-cache
  query1 returns NaNs in both layouts. The reporting-only retry preserves the
  incomplete first attempt and all overlapping raw outputs. No serving backend
  or failure cause is qualified by this screen.
  The [KV-cache split follow-up](../qualification/prime_rl/lumi/bf16-paged-kvcache-20261220.json)
  preserves a zero-call runtime failure and completes the corrected 20-call
  collection. Splits 1/18 remain NaN; split36 is finite but differs from the
  reference and between repeats. Final LSE is finite throughout, yet split18/36
  LSE also varies between repeats. This confirms a native-route qualification
  failure ([ENV-07](UPSTREAM_GAPS.md)); upstream root cause remains unproved and
  split36 is not an accepted workaround.
  The subsequent [standalone V-load probe](reviews/ck-paged-stale-span-20261221.json)
  reproduces a stale full-page buffer span after movement onto a short page in
  both HND and NHD layouts. All 3,072 active values match; each direct tail has
  29,696 positive zeros, while each moved tail reads the inactive cache's NaN
  bits. Repeats agree. The subsequent [controlled span-repair replay](../qualification/prime_rl/lumi/bf16-paged-span-comparison-20261221.json)
  removes the retained NaNs and makes all four single-split outputs byte-exact
  to the gathered reference. All eight varlen controls remain unchanged.
  Split18 and split36 outputs are finite but still incorrect and unstable
  between repeats. This is a scoped single-split forward repair; broader
  geometry, full-model behavior and serving performance remain unqualified.
  Related upstream fixes, including the negative combine-barrier result and
  the separate high-split compatibility change, remain recorded.
  The broader [split-1/page256 operator matrix](../qualification/prime_rl/lumi/bf16-paged-span-matrix-20261221.json)
  now passes its exact invariance and singleton gates across 2,520 calls, with
  independent raw-byte review and exact-runtime native CPU recomputation.
  Gathered-versus-paged output comparisons remain descriptive: 576 of 1,260
  are nonexact, with maximum absolute difference `0.00048828125`; no tolerance
  was added. Split18/36 remain wrong and unstable. This accepts the retained
  BF16/Q32/KV8/head128/context≤2048 operator scope; ordinary page16, native
  cache-writer integration, full-model and serving/performance qualification
  remain separate. The accepted BF16 baseline and final7 gates are unchanged.

- **LUMI FP32 trainer/sampler parity (`e17d962`):** independent archive,
  collector/checker and raw score-array review passes fixed A, reloaded SFT B and
  B rollouts on one MI250X node (four trainer GCDs and one sampler GCD). Maximum
  absolute log-probability differences are 0.0000629, 0.0001030 and 0.0002913,
  respectively; 96 sampler score positions change after reload. The
  [scoped ledger](reviews/lumi-prime-fp32-parity-20261220.json) retains the exact
  runtime and original tolerances, including their historical BF16 wording and
  unverified preregistration. Configured context is 2048; observed sequences are
  1101–1125 tokens. This clears the bound connected-preparation prerequisite,
  not ordinary RL, BF16/64K, resident evaluation or multi-node qualification.
- **Deployment design:** the [Opus/Neon-reviewed direction](reviews/deployment-architecture-20261220.json)
  separates native recipe, explicit native deployment profile and site binding
  without adding a Hub training language. One trainer job differs from serving
  replicas; hardware adaptation remains explicit and qualified. The current
  combined/schema-1 prepared route is single-node; [RL-17](UPSTREAM_GAPS.md) inventories native
  capabilities needed for separated roles and multi-node completion.

The [upstream action plan](UPSTREAM_PLAN.md) groups correction work by native
owner, distinguishes integration bugs from capability and numerical gaps, and
links the 44-patch/one-workaround retirement inventory. No upstream submissions
are implied.

- **Latest full Hub CPU qualification (`11acc14`, CPU-only):** Passes **5,594 tests** with zero
  failures/errors/skips at 100% statement and branch coverage: 15,721 statements
  and 5,258 branches across all 87 modules. Independent review reproduces every
  collected test exactly once across six shards and verifies the raw coverage
  database union ([qualification](qualifications/11acc14.json)). All 1,419
  tracked files stayed unchanged. The qualification discloses Coverage.py's
  default exclusions for five longstanding Protocol declarations and adjacent
  blank lines; no custom exclusions or omitted modules were introduced.
  The prior [5,390-test baseline](qualifications/6c777f3.json) and this run's
  initial source-guard failure remain retained.
  CPU coverage does not qualify GPU execution. Public-CLI CPU checks run real tiny
  BF16 Qwen3 inference with simulated training, audit, and sampler stages
  (`simulation: true`, `runtime_model_verified: false`;
  [ledger](reviews/hub-evaluator-runtime-20261220.json)). Two guided synthetic
  changed-export recovery stories passed
  ([actors ledger](reviews/prepared-stale-export-actors-20261220.json); guided
  synthetic observations only, not universal reliability).
- **Connected Prime-RL postrun on TensorWave (`hub 4ba3849`, `oellm-eval cdcee0b`):**
  `./hub prime-rl postrun` completed with opt-in `hf-resident-v1` on the
  retained Prelude 9B seven-update FP32/2048 RL export (descended from SFT step
  4; no new training): fresh checkpoint/optimizer audit, fresh FP32 sampler
  readback, and 64-item BF16/8192 retention screen across four tasks, with all
  399 checkpoint-backed tensors matching after declared BF16 cast
  ([ledger](reviews/connected-sft-rl-resident-postrun-20261220.json)).
  `runtime_model_verified: true` proves **resident-weight correspondence
  only**—not numerical, tokenizer/config, environment, full-matrix, BF16/64K
  RL, or release qualification. Overall qualification remains unassessed,
  **release and descendant reuse are prohibited**, the default evaluator path
  remains unverified BF16/8192, and the earlier plain postrun (`ef43820` /
  `e17d962`; [ledger](reviews/connected-sft-rl-postrun-20261220.json)) remains
  retained as historical unverified context.
- **Native `oellm-eval` TensorWave screen and composition (`hub 53658e7`,
  `oellm-eval cdcee0b`, composition `c9ff8b5`):** Five native routes (AIME 2025,
  PolyMath, MMLU-ProX-Lite, M-IFEval, Multi-IF) completed tiny-population GPU
  generation on TensorWave and local CPU grading via native public CLIs under a
  private launcher ([ledger](reviews/tensorwave-native-screen-20261220.json);
  zero infrastructure losses, truncations retained, shipped `./hub prime-rl
  postrun` unchanged). Fresh CPU composition combines all seven entries via
  explicit shared labels after an initial retained failure
  ([composition](reviews/eval-composition-labels-20261220.json),
  [saved-chat reader](reviews/judgearena-native-adapter-20261220.json),
  [delivery](reviews/eval-native-delivery-20261220.json)). This checks bounded
  route execution only—not quality comparison, resident-weight proof, or release
  qualification.
- **Recent native evaluation and agent trials (20 Dec, local CPU):**
  - *BFCL and IFBench:* Seven-category non-live BFCL extension
    ([`BFCL.md`](../integrations/oellm-eval/BFCL.md); 199 focused CPU tests,
    100% coverage of two modules; Opus correctness, Neon guide;
    [delivery](reviews/bfcl-native-non-live-delivery-review-20261220.json)),
    Prelude tokenizer check
    ([review](reviews/bfcl-prelude-rendering-review-20261220.json)), and IFBench
    parity helper ([`IFBENCH_PARITY.md`](../integrations/oellm-eval/IFBENCH_PARITY.md);
    [delivery](reviews/eval-tools-parity-delivery-review-20261220.json)) are
    retained. Initial Terra/Luna HTTP trials on `e7ed171` kept report-format
    feedback and Luna's four failed comparison calls
    ([v1 review](reviews/bfcl-native-actor-independent-review-20261220.json)).
    Corrected v2 retrials passed 17 workflow predicates and 31 additional checks
    each with no format feedback or failed comparison calls, while retaining all
    original evidence and shell/inspection/prose caveats
    ([v2 review](reviews/bfcl-native-actor-v2-independent-review-20261220.json);
    guided synthetic observations only—not causal proof or general agent
    reliability). Real serving/inference and whole-Hub qualification stay
    separate.
  - *LiveCodeBench:* The original reviewed synthetic executor blocked maintained
    adoption ([ledger](reviews/lcb-synthetic-implementation-20261220.json);
    all 100 attempts cleaned up). Opus and independent audit accepted the
    corrected successor's [authored synthetic scope](reviews/lcb-synthetic-successor-20261220.json):
    the observed PID-limit false zero and normalization error classification are
    fixed, and native scoring still reproduces 0.5 / 0.25 / 0.375. All 121 author
    attempts were cleaned up. Forty pure tests cover 681 statements and 334
    branches in four host contract modules; runtime worker scripts and Hub are
    outside that coverage claim. The later [runtime review](reviews/lcb-synthetic-runtime-review-20261220.json)
    accepts lifecycle, timing-instrumentation, dispatch and repair corrections
    for the exact authored synthetic scope: 84 tests cover 1,128 statements and
    478 branches in 11 modules; all 156 launched attempts were cleaned up.
    Independent audit and actual Opus review retain broader-use blockers: text-based
    resource detection can produce false nulls, and policy precedence, repeated
    attempt admission and identity-bearing aggregation still need work.
    Maintained adoption, real v6 decoding/model-code execution and site
    qualification remain unclaimed.
    The [bounded v6 input review](reviews/lcb-v6-retained-inputs-20261220.json)
    passed 370 integrity checks for four privately retained questions and 16
    planned completions. Tests remain opaque; dataset admission, decoding,
    generation and the native route remained open at that input review. No full
    dataset was acquired. The [native preparation command](../integrations/oellm-eval/LCB.md)
    now passes 96 focused tests at 100% module coverage, actual Opus review,
    Neon guide review and independent preparation of those same four questions.
    It preserves opaque tests and creates 16 planned IDs. The later
    [native development pipeline](reviews/lcb-native-pipeline-20261222.json)
    connects generation, isolated official grading, first-attempt recovery and
    raw reports for exactly four questions/four completions each. Its 133 focused
    CPU tests pass with 100% coverage of 670 statements and 134 branches in the
    four new native modules, with Opus, Neon and independent acceptance. The
    [thin integration](../integrations/oellm-eval/LCB.md) pins the native commit
    and reconstructs its exact tree after `lcb-prepare.patch`. Actual isolated
    runtime admission, real cohort execution and selection/release qualification
    remain open; no Hub scorer was introduced.
    The subsequent [selectable-subset change](reviews/lcb-selectable-subsets-20261222.json)
    removes the prototype's four-question limit: any explicit nonempty cohort
    retains four completions per question, with plan-derived totals and unchanged
    first-attempt and integrity rules. All 153 focused CPU checks pass, including
    20 subset cases; Opus, Neon and independent reviews accept the native change.
    The initial real execution scope remains the same four retained questions.
    The [owner-native Docker runner](reviews/lcb-native-docker-20261222.json)
    adds exact image/source binding, independent cleanup with a per-attempt guard,
    complete frame retention and typed resource/residual facts. Its 256 focused
    CPU checks cover 1,321 statements and 266 branches at 100%; the retained
    authored container evidence includes ordinary-image official operations and
    interruption/guard recovery. It also corrects loading of the unchanged
    official namespace package. Real-profile admission, actual four-question
    execution and model-serving/site qualification remain separate.
    [Fresh Terra/Luna trials](reviews/lcb-preparation-actors-20261220.json)
    passed 19 checks each for fixed-window recovery and compound source IDs;
    both initial harness defects and their corrections are retained.
- **Retained SFT, Megatron, and RL boundaries:** Bounded 4-step
  released-checkpoint SFT continuations completed on LUMI and TensorWave
  ([LUMI](../qualification/lumi/release_continuation/RESULTS.md),
  [TensorWave](../qualification/tensorwave/release_continuation/RESULTS.md);
  incumbent retained, cross-site numerical equivalence unqualified). Dense 64K
  Prelude 9.09B training/recovery passed on 1-node TensorWave
  ([results](../qualification/tensorwave/native_interface/RESULTS.md)) and
  2-node LUMI ([ledger](qualifications/lumi-prelude9b-20261218.json)); the full
  scientific schedule is unqualified. **TRL remains the current SFT
  implementation**; TensorWave's 32-update 512-token TRL–Megatron fixture check
  ([results](../qualification/megatron/TENSORWAVE.md),
  [activations](../qualification/megatron/ACTIVATIONS.md)) leaves full-model
  forward parity (`0.31199` max target log-prob delta) and 64K scaling open.
  Scoped TensorWave FP32 Prime-RL parity passed
  ([ledger](../qualification/prime_rl/tensorwave/fp32-parity-20261219.json)),
  while the original full Prelude 9B BF16 trainer/sampler configurations remain
  failed on both sites; the corrected LUMI diagnostic above has a separate scoped pass ([LUMI](../qualification/prime_rl/lumi/PARITY_9B_20261218.md),
  [TensorWave](../qualification/prime_rl/tensorwave/README.md)).

## Optional SFT communication check

The [advanced communication command](SFT_COMMUNICATION.md) accepts an existing
Megatron handoff for one fresh native synthetic-payload check; `finish` only retries
original accounting and collection. Candidate `5907536` passed all 5,692 CPU tests
with 100% first-party statement and branch coverage. Its 98 focused cases also
pass under the dependency-light controller's Python 3.11 minimum. Native source
symlinks and single/multinode receipts retain their original contracts; training
source and older attempts remain unchanged. Actual Opus and Neon reviews are
retained in the [review ledger](reviews/sft-communication-20261222.json).
This is local implementation/CPU qualification, with real-site orchestration and
model/runtime/performance qualification separate.

## Branch, acceptance gates, and provenance

Development commits live on `codex/prelude-reference-hub` while preserving
`main` and `prelude-sft-v0.1` ([`DELIVERY.json`](DELIVERY.json)). The original
CPU reference passed acceptance at `2f3aef3`
([`QUALIFICATION.json`](QUALIFICATION.json),
[`AGENT_MATRIX_FINAL.json`](AGENT_MATRIX_FINAL.json)); final GPU/WP3
replacement acceptance and the fictional-release devtest rehearsal remain open
([`GPU_QUALIFICATION.json`](GPU_QUALIFICATION.json)). Opus 5.5 high reviews
correctness and Gemini 4 Neon high owns human guides
([`REVIEWS.md`](REVIEWS.md)); earlier baselines, trial ledgers, and full
chronological records remain in
[`PROGRESS_REVIEW_HISTORY_20261220.md`](PROGRESS_REVIEW_HISTORY_20261220.md).
