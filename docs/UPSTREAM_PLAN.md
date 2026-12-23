# Upstream action plan

**Historical proposal, superseded on 23 December.** The
[agreed scope](VALIDATION_SCOPE.md) keeps our experiment tooling in the Hub and
limits native changes to demonstrated bugs or necessary observation hooks.
The batches below are preserved for context, not an instruction to implement or
publish them. Jonathan must explicitly confirm external PRs, issues, comments,
pushes or other writes. [UPSTREAM_GAPS.md](UPSTREAM_GAPS.md) retains the evidence.

## 1. Start with PR-sized correctness batches

For each batch, refresh the owning repository, reproduce the defect on current head, keep the pinned failure intact, and split mixed overlays by behavior.

| Priority & owner | Batch and classification | How to close |
| --- | --- | --- |
| 1 · `oellm-eval` | **Failed evaluations stay failed (EV-01).** *Pinned native scheduler bug*: a failed child can leave a successful parent. Fix the zero-check IFBench bug separately as a *defect in our added helper*. ([Evidence](../qualification/native_eval/README.md), [parity review](reviews/ifbench-native-parity-20261220.json)) | Nonzero exits, timeouts, and missing jobs/outputs stay failed; empty parity checks fail; valid runs complete. |
| 2 · `oellm-eval` | **Evaluation integrity (EV-06/12/13/15).** *Local integration defects and missing integrity checks.* Split into two PRs: checkpoint/helper/protocol composition first; raw/filtered finite likelihood and request validation second. Optional resident-weight observation is a separate capability. ([Review](reviews/eval-resident-20261220.json)) | Tampered model/helper/sidecar bytes, conflicting identities, and NaN likelihoods fail while valid native metrics remain intact. |
| 3 · `lm-evaluation-harness` | **Selected sample IDs (EV-19).** *Pinned native harness bug* (unsorted selection mislabels documents). Test possible overlap [PR 4089](https://github.com/EleutherAI/lm-evaluation-harness/pull/4089) on current head before proposing duplicate work. | Unsorted `[5,2]` binds documents to true IDs. Keep our sorted-selection guard until the native pin passes; never relabel old evidence. |
| 4 · `post-training` | **Resident ZeRO-3 resume fingerprints (PT-11).** *Pinned native bug.* Separate PR for Stage3 subgroup ownership and empty-state refusal. ([Evidence](../qualification/native/ZERO3_RESUME.md)) | Corrupt moments, steps, layout, or weights fail; save/load/next-update passes across ranks; FSDP holds. Aggregate fingerprints do not prove exact RNG or sampler restoration. |
| 5 · `post-training` | **All-rank ZeRO-3 inference export.** *Pinned native bug* (separate PR from PT-11). Isolate all-rank consolidation and missing/empty-state refusal. ([Contract](../qualification/native/ZERO3_INFERENCE_EXPORT.md)) | Periodic/final exports reload completely and match same-step FP32 masters cast to BF16; missing state refuses export. |

**Later correctness slices:** `post-training` incomplete-checkpoint selection (**PT-07**), plus three separable `Prime-RL` fixes—saved dataset/Punkt validation (**RL-04/05**), PAD preservation (**RL-08**), and strict teacher-response parsing (**RL-07**). Reproduce each on the current Prime-RL fork head before porting; do not bundle Finnish tokenization policy (**RL-06**) or new KL objectives.

## 2. Separate integration fixes, capabilities, and Bridge/Megatron work

- **Our integration defects (not upstream bug claims):**
  - *Prime-RL request-drain (RL-12–14):* Opt-in app-hook, poison, and shutdown bugs are ours, not blanket vLLM defects. Preserve the asynchronous default and close with pending, preempted, tail-work, failure, and durable-cleanup controls.
  - *LCB executor (EV-21):* Source, tuple/frame binding, and cleanup defects were ours, not official grader defects. Scoped synthetic review does not qualify real-v6 execution or native adoption.
- **Missing native capabilities (grouped, independently shippable):**
  - *Recoverable evaluation outputs (EV-17, EV-05):* Persist identified raw responses before grading can fail—distinct from offline rescoring and EV-05 cross-root relocation. Possible overlap [PR 4711](https://github.com/EleutherAI/lm-evaluation-harness/pull/4711) only rescores retained answers and cannot recover lost outputs.
  - *Preparation and routes:* Split training inputs/receipts, Prime-RL prepared-run completion, and evaluation routes. Narrow LCB preparation stands independently at [`de5397e`](../integrations/oellm-eval/LCB_PREPARE_PIN.json); real generation, decoding/scoring, executor qualification, and dataset admission remain pending.
- **Bridge and Megatron:** Reproduce missing embedding-sharing metadata (**MG-04**) on canonical `NVIDIA-NeMo/Megatron-Bridge` before porting (ModelOpt imports stay separate). Keep mask policy (**MG-01**) explicit until native support matches tools, reasoning, EOS, padding, and packing contracts.

## 3. Qualification failures and scientific decisions

- **Environment qualification failures:** BF16 trainer/sampler mismatch (**RL-09**) and TRL–Megatron numerical drift are failed qualifications, not proven upstream bugs. Qualify them with matched operator, dtype, and accumulation controls on a supported build plus a bounded native run, keeping original tolerances and failed evidence ([observations](../qualification/environment/OBSERVATIONS.md), [qualification gaps](UPSTREAM_GAPS.md#environment-qualification)).
- **Scientific decisions:** Date cutoffs, Finnish sentence tokenization (**RL-06**), LCB helper-collision scoring, supervision masks, and consumed-policy lag remain explicit comparator-backed choices—never alter them silently.

## 4. Overlaps and overlay retirement

**Possible overlaps (20 December targeted checks):** Beyond `lm-eval` PRs 4089 and 4711, check `oellm-eval` [PR 187](https://github.com/OpenEuroLLM/oellm-eval/pull/187) and [PR 190](https://github.com/OpenEuroLLM/oellm-eval/pull/190), `post-training` [PR 61](https://github.com/OpenEuroLLM/post-training/pull/61), `Megatron-Bridge` [PR 6197](https://github.com/NVIDIA-NeMo/Megatron-Bridge/pull/6197), and `Megatron-LM` [PR 8468](https://github.com/NVIDIA/Megatron-LM/pull/8468). These are **possible overlaps, not reviewed fixes** or an exhaustive search; refresh live source, reviews, and dependencies before acting.

**Retiring overlays:** The [patch inventory](reviews/temporary-native-patches-20261220.json) is a fixed, sanitized snapshot of **44 patch files (9 eval) and 1 inline Bridge workaround**—not an apply script or deployment list. Retire a replaced overlay **for new runs** only after a reviewed exact native pin passes scoped regressions and Hub consumer compatibility; update producer and Hub pins, and preserve all frozen source, patch, pin, and receipt bytes. Follow pin patch order: `prepared-runtime.patch` is cumulative and must not be stacked over historical components it already includes. Keep diagnostic experiments opt-in; never promote them into default production repairs.
