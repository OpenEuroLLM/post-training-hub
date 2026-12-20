# Prime-RL on TensorWave

**Current status (19 December): the bounded FP32 diagnostic and public postrun CLI both complete on TensorWave.**
The full Prelude 9B [reference](../../../integrations/prime-rl/FP32_REFERENCE.md)
passed parity, seven native RL updates, checkpoint audit, explicit sampler reload
and 64-item evaluation. Independent reviewers reproduced the evidence joins and
every evaluation score. The [complete result](fp32-end-to-end-20261219.json)
retains exact source, runtime, artifact and review identities. Allocation `69509`
was released after the work finished.

This remains `UNQUALIFIED_DIAGNOSTIC`: it does not qualify the BF16 recipe,
64K RL, LUMI or a release. Evaluation used its explicit BF16/8192 protocol;
the FP32 sampler audit does not verify the evaluator's loaded runtime weights
(`runtime_model_verified: false`). The 64 development items are a workflow screen,
not evidence of improvement over the parent. Release eligibility and descendant
reuse remain false.

The first seven-update ordinary native RL attempt (`69509.3`) stopped during
sampler startup: the monitor required trainer and orchestrator logs before
inference initialization had finished. The [startup failure](fp32-ordinary-startup-failure-20261219.json)
and successful owned-process cleanup are retained.

Prior BF16 parity failures and the earlier BF16 ordinary RL attempt retain their
failed classifications, and the bounded BF16 recipe remains unqualified. That
earlier ordinary RL attempt reached step 5 before breaching its fixed
log-probability limit (`1.075 > 1.0`), with incomplete requests and no native
terminal closure, while comparing sampler policy 3 with trainer policy 4 (so
policy drift cannot be separated from numerical disagreement); no checkpoint
audit or evaluation ran, and its outputs cannot be promoted or reused for
descendant training. See the [failure ledger](ordinary-native1d-failure-20261219.json).
Earlier reload and fault-injection probes passed their own scopes. LUMI is paused.

**Public postrun CLI:** On allocation `69512` (Hub `2acc9ec`),
the public `prime-rl postrun` workflow completed checkpoint audit, FP32 sampler readback, and
64-item BF16/8192 development evaluation on the existing seven-update FP32
checkpoint with no new training. All steps finished terminally, the owned queue
emptied, and allocation `69512` was released at `2026-12-19T15:24:36Z`.
Independent audits passed on the retained evidence (verifying retained bytes,
hashes, native record joins, and rescoring without rereading remote bulk weights
or independently attesting remote execution). See the
[public CLI completion ledger](public-cli-completion-20261219.json) for full
source/runtime pins, check counts, and scope limits. This run remains
`UNQUALIFIED_DIAGNOSTIC` (release eligibility and descendant reuse false;
`runtime_model_verified: false`), covers only the retained reference layout
(arbitrary `prepare_rl` bundles remain unsupported), and applies only to its
pinned `2acc9ec` execution—later CPU-only changes (such as `8980766`) retain
separate source identities and have no GPU qualification or measured site
speedup. The two earlier CLI failures—the [worker-launcher preflight
failure](public-cli-preflight-20261219.json) (`69510`) and the
[split-package readback failure](public-cli-readback-failure-20261219.json)
(`69511`, Hub `4052c26`, addressed in the
[split-namespace correction](../../../docs/reviews/postrun-split-namespace-20261219.json))—remain
retained history alongside the separate underlying-service diagnostic above.
LUMI remains paused.

## FP32 reference diagnostic (19 December)

The assembled `2198155` [frozen CPU checks](fp32-final-cpu-20261219.json) and
[actual tiny MI325X probe](fp32-tiny-gpu-20261219.json) pass independent review.
All five adversarial arithmetic cases meet their original FP32 bound, including
the native decode/prefill linear path and Triton attention, and four captured
forwards match checkpoint embeddings, positions and generated tokens. That probe
verified a synthetic two-layer model ahead of the full-model runs below.

The first full-model attempt (`69509.1`) failed before trainer scoring because
its optional raw-attention observer requires FlashAttention, while this diagnostic
uses eager attention. That failure is retained. An independently reviewed retry
omitted that optional capture while keeping hidden vectors and every numerical
gate; its CPU check preserves logits, gradients, weights and RNG exactly, and no
attention operand/replay evidence is claimed for it.

The full Prelude 9B retry (`69509.2`, native `2198155`) passed all three parity
phases and all original numerical gates ([reviewed evidence](fp32-parity-20261219.json))
using eager HF training and the preserved
HF operations/Triton sampler. Across four cases and 356 scored tokens, the
maximum absolute log-probability difference was `0.000178337`. The parity probe
alone does not establish universal parity across future containers or profiles,
qualify the earlier BF16 recipe, or establish production readiness or end-to-end
RL completion. The subsequent run above has its own completion evidence.

The [ordinary run and checkpoint audit](fp32-ordinary-checkpoint-20261219.json)
verified all 399 optimizer counters at seven and exact saved-model/export equality.
The final sampler then verified all 399 persistent model tensors after explicit
reload. Evaluation completed all four 16-item tasks, and independent replay
reproduced their scores from 256 finite choice likelihoods. The successful retry
used a longer bounded startup allowance and unchanged numerical guards; the
original failure remains retained.

## Historical parity baseline (18 December)

In this earlier zero-learning-rate capture, every native process completed
trainer scoring, sampler generation and a checkpoint reload, but **numerical
parity failed the unchanged limits**. The separately identified
[TP1 attention diagnostic](ATTENTION_DIAGNOSTIC_20261218.md) reproduces all 32
native kernel replays exactly and also fails all three numerical phases.

The baseline uses four trainer GPUs and four sampler GPUs, explicit FP32 output
heads and the released model's epsilon (`1e-6`). The experimental HF norm variant
is off. It compares the released Prelude v0.1 parent with the independently
trained [TensorWave SFT export](../../tensorwave/release_continuation/RESULTS.md),
using the original LUMI cases and tolerances.

| Capture | Tokens | Mean absolute difference | Maximum | P99 |
|---|---:|---:|---:|---:|
| Released parent, fixed continuations | 114 | 0.01507 | 0.12735 | 0.11752 |
| SFT export after reload, fixed continuations | 114 | 0.01552 | 0.12082 | 0.10673 |
| SFT export, sampled continuations | 128 | 0.00776 | 0.12328 | 0.07349 |

The same limits apply to pooled tokens, individual cases and trainer/sampler
pairs. The mean limit is 0.02 and the P99 limit is 0.1. Finnish fails both in the
fixed captures; the reloaded code case also exceeds them. The rollout's pooled
values pass, but its Finnish P99 is 0.12328 and fails. No limit was widened.

The native collector accepts all observer journals and the same-process reload
chain. All 114 fixed sampler scores change after loading the SFT export, and
fresh load receipts are present. The three trainer phases execute native
optimizer steps at zero learning rate; this checks the scoring path without
claiming useful RL learning. The whole capture took 458.73 seconds, with a
464-second scheduler step.

## The retained runtime

The initial evaluator image's vLLM 0.23 lacks Prime-RL's current serving API.
We instead froze an existing TensorWave Prime-RL dependency tree into a read-only
7.49 GB overlay, keeping native source `0eab9a2` separate. Its stack contains
PyTorch 2.11.0 with ROCm 7.2, vLLM 0.26.0, Transformers 5.14.1 and FlashAttention
2.8.3.post1. The container is the pinned Primus 26.2 image already used for SFT.

An empty Python interpreter environment keeps implicit container packages and
editable-install hooks out of both the controller and its children. This resolved
an import failure caused by an unrelated Mamba package inspecting GPU properties
during a CPU check. All 15 checked native modules import from their intended
locations, and 152 native CPU observer, parity and FP32-head tests pass against
the frozen snapshot.

A separate, unchanged native serving test still imports an obsolete vLLM module
path and fails collection on 0.26. Production code uses the current path and the
actual GPU endpoint completed this capture. The test gap remains explicit.

The [machine-readable ledger](baseline-20261218.json) records exact runtime and
source identities, every numerical failure, process evidence and retained setup
failures. Its private control packet contains 3,038 independently verified files.
Local replay regenerates all 13 collected artifacts and the numerical report
exactly. Model weights, dependency images and full hidden tensors remain on site;
their controls and raw token journals are archived.

These four short synthetic cases do not establish release quality, full-context
capacity or equivalence with LUMI's different runtime. The completed
[SFT–export–evaluation path](../../tensorwave/release_continuation/RESULTS.md)
and this failed numerical qualification remain separate results.

## Testing the assembled runtime

Candidate `df06bf8` passed actual CPU preflight in the same frozen TensorWave
container: 22 module imports, pinned source/API and package checks, native
configuration, and signal forwarding. An independent reviewer verified the
collected controls and successful process exit.

Its first tiny GPU diagnostic passed trainer hook checks and repeated byte-exact
replay of both observed attention layers. vLLM then failed before loading the
sampler: the long scratch-based temporary path exceeded Linux's Unix-socket
pathname limit. The 65-second step failed with exit 1; its raw tensors, logs and
failed status are retained. Three postflight observations found no remaining
workers belonging to that step.

The corrected site binding exposes each attempt's temporary directory through
a short container path. The fresh retry completed: trainer logits, gradients and
random state stayed exact; sampler tokens and log probabilities stayed exact;
all two trainer and eight sampler attention captures replayed byte-for-byte twice.
Independent review verified raw tensors, source pins and terminal process evidence.
Three postflight samples found no remaining workers or unknown process identities.
The [hook ledger](attention-hook-20261218.json) preserves both attempts and their
scope: a tiny synthetic model on real GPUs. Full Prelude numerical qualification
remains separate, and the original failed baseline above still applies.

The [real data/reward check](REWARD_READINESS_20261218.md) also passed in the
frozen CPU runtime. Four selected training rows load, seven instruction bindings
instantiate, and three handwritten reward probes match local execution exactly.
The data remain experiment-only; this is preparation for RL, not a trained policy.

The full-model diagnostic and raw collection are complete. Allocation 69493 was
released at 17:58:20 UTC on 18 December, with successful steps and the original
failed attempt retained. The next controlled attention experiment has passed
[actual frozen-container CPU preflight](matched-driver-cpu-20261218.json) with
native `c878cce`. Independent audit verified imports, exact runtime/source/API
bindings and in-container signal forwarding. The subsequent
[tiny GPU hook check](matched-driver-hook-20261218.json) also passes independent
raw-artifact review: logits, gradients, random state and sampler outputs remain
exact, and ten native kernel replays repeat exactly. Three postflight observations
find no matching or unclassified workers for its completed step. The fresh
[full-model baseline](matched-driver-capture-20261218.json) completed all three
phases. Independent token-journal scoring again fails the unchanged case limits;
pooled statistics alone pass and must not override those failures. The first
controlled intervention attempt stopped at a metadata serialization error before
producing a numerical result. The [RPC repair](../../../integrations/prime-rl/MATCHED_RPC_FIX.md)
now passes local tests and the actual frozen-vLLM [CPU codec check](matched-rpc-cpu-20261218.json).
The original and corrected source identities remain separate. The [full-model
intervention result](MATCHED_ATTENTION_RESULT_20261218.md) now passes independent
evidence review: the next layer's input becomes exact in every case, but code's
P99 regresses and final parity still fails. The full tensor audit ran on site;
slow local bulk transport was deferred with partial bytes retained. The [complete baseline raw
audit](matched-driver-raw-audit-20261218.json) now reproduces all original failures,
and the [fresh tiny GPU hook](matched-rpc-hook-20261218.json) passes independent
review. Separate [ordinary RL preparation](ordinary-diagnostic-cpu-20261218.json)
verifies four selected rows, native prompt budgets and real CPU rewards in the
frozen runtime. A fresh role probe verified sampler/trainer device separation
and cleanup. The [seven-update diagnostic](ordinary-diagnostic-failure-20261218.json)
stopped at three requests observed across two physical weight-load generations.
Independent review verifies that all 32 consumed samples came from stable
generation-zero requests, and none matched those three outputs. Their token-level
weight provenance remains unresolved. Cleanup completed and allocation 69499
was released at 22:13:55 UTC.

The [reload-boundary note](RELOAD_BOUNDARY_20261218.md) explains the observed
failure and the proposed opt-in request-drain protocol. The asynchronous default
stays unchanged. The [native request-drain implementation](../../../integrations/prime-rl/REQUEST_CONSISTENCY.md)
has passed CPU contract checks, and the [corrected app runtime](request-drain-app-runtime-20261219.json)
passes actual device, middleware and endpoint checks. Its first no-reload reference
attempt failed because cold and warm long generations differed; that failure stays
retained while fixed-input controls are prepared. GPU reload behavior and complete
RL shutdown remain unqualified.

The revised [CPU preflight](request-drain-v4-cpu-20261219.json) passes in the
frozen runtime. Its [first GPU reference](request-drain-v4-reference-a-failure-20261219.json)
completed seven requests but failed an outer device-record comparison. The
measured GPU identity matched; extra descriptive fields caused the rejection.
That failure is retained while a reviewed correction is tested in fresh attempts.
Fixed one-token controls match exactly within cold and warm cache regimes;
long cold/warm trajectories still differ. Neither result qualifies numerical
parity or complete RL training.

The fresh [A/B/A reload diagnostic](request-drain-v4-transition-20261219.json)
passes independent review: queued work drains before loading, cache resets are
acknowledged, and all 15 fixed comparisons exactly match fresh references.
The [malformed-load control](request-drain-v4-failed-load-20261219.json) correctly
closes admission, but its journal omits the pre-mutation failure. The native
interval audit can therefore accept an initial-only journal despite the known
HTTP failure. The full-terminal audit rejects the missing closure. A durable
failure record is being added; full RL and numerical qualification remain pending.
The [client-disconnect control](request-drain-v4-disconnect-20261219.json) also
poisons admission; its incomplete native request remains visible and correctly
fails strict interval verification.

The [durable poison fix](../../../docs/reviews/request-consistency-poison.md)
at `1d52466` passes 271 focused CPU checks, Opus and independent review. Its
[fresh container CPU preflight](request-drain-poison-cpu-20261219.json) also passes
independent review. The [first GPU attempt](request-drain-poison-v2-startup-failure-20261219.json)
stops before server startup at a stale diagnostic source pin. Its failure is
retained. The corrected packet passes [fresh CPU checks](request-drain-poison-v3-cpu-20261219.json)
and the [actual malformed-load control](request-drain-poison-v3-failed-load-20261219.json):
durable poison now binds the failed request, and both native verifiers reject it.
The [actual client-disconnect control](request-drain-poison-v3-disconnect-20261219.json)
also verifies durable poison joined to the admitted request and rejection by
both native verifiers. This does not qualify full training or numerical parity.
Allocation 69502 was released at 03:10:03 UTC. Its
[five-device role probe](ordinary-native1d-role-probe-20261219.json) now passes
independent review of all 257 collected files: measured sampler/trainer devices
match disjoint native assignments, and process cleanup is verified. This checks
device visibility only; no model forward or training ran. A new allocation needs
a fresh probe. The earlier `d931075` shutdown candidate
passes [actual container CPU imports and interfaces](d931-runtime-cpu-20261219.json).
Its [asset, prompt and reward preparation](d931-assets-cpu-20261219.json) also
passes independent review, with a missing reward-child exit field and separately
collected raw control logs retained as evidence limits. These are CPU preparation
results for that exact source, not training or policy-generated reward results.
Allocation 69501 was released at 02:13:52 UTC on 19 December; all its numeric
steps are terminal and the owned queue is empty. LUMI remains paused.
