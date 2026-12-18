# What this experiment implements

This is a **new text-only Prelude adaptation**, authored 18 December 2026. It is not an exact Nibbling reproduction or a continuation of historical Run 3d. The native configurations parse and prepare on CPU; real training, teacher inference and scientific results remain unqualified.

All four config pairs start from the released SFT model, `openeurollm/prelude-sft-v0.1@facb28df6367b7b60da08343903be29f6905f744`. The historical URL `OpenEuroLLM/prelude-v0.1` resolves to that repository. Bind `POLICY_MODEL` to a retained, verified snapshot of those weights and its tokenizer. The distillation student starts from SFT again; teacher exports are separate inputs, never implicit latest checkpoints.

## Native components

| Component | Inputs and purpose | Proposed settings |
|---|---|---|
| `math-teacher/` | Reviewed English math train split; native symbolic reward | GRPO, full-completion penalty 0.05, batch 128, group 8 |
| `if-teacher/` | Reviewed English instruction train split; native IFEval constraints | Same GRPO settings; language reward disabled |
| `distill/` | Same two train splits; each teacher scores only its own domain's student rollouts | Native-default OPD control, equal mixture, batch 128, group 8 |
| `distill-beta02/` | Same student initialization, train splits and teachers | Opt-in β = 0.2, mismatch coefficient 0, probability-drop mask disabled, explicitly uncapped IS |

Each proposal uses 50 optimizer steps, constant LR `2e-6`, seed 301, 32,768-token context, temperature 1, maximum lag 1, and checkpoint interval 10. These are explicit pilot choices, not hardware-fit claims. Trainer and inference execution still require site bindings and qualification. Filesystem weight broadcast assumes shared storage; no account, partition, cluster paths or GPU counts live in the scientific recipes. New preparation outputs are required and `resume_step` is omitted, so native defaults select a fresh run.

## Article versus adaptation

Source: [Nibbling technical report](https://labs.baseten.co/articles/nibbling-open-source-post-training), including its appendix, refreshed 18 December. Its final MOPD run is distinct from its domain-teacher training.

| Method detail | Article | This pinned Prime-RL adaptation |
|---|---|---|
| Student | Original Inkling 2 Small | Released Prelude SFT v0.1; different architecture, tokenizer and prior training |
| Teachers | Three domain experts; knowledge expert itself combines three sub-experts | Two proposed Prelude teachers, not yet trained |
| Environments | Ten, including multimodal, agentic code and knowledge work | English symbolic math and IFEval; different tasks and reward distributions |
| Sampling signal | Teacher log probability of each student-sampled token | Native `opd` scores each sample's full token context; action mask selects the loss tokens |
| Final MOPD scale β | 0.2 | Native control uses 1; `distill-beta02` explicitly sets `[ref_kl] beta = 0.2` |
| Final MOPD LR/temperature | Constant `2e-6`; 1.0 | Same authored values; this does not make the objectives equivalent |
| Final MOPD batch | First 48 completed groups × 8 = 384 episodes | Native 128-rollout batching; no claim of first-48 completion semantics |
| Lag/context | Maximum lag 16; 262,144 context with compaction | Lag 1; 32,768 context; no compaction |
| Score centering | Used for domain-teacher training; disabled in final MOPD | Absent in the pinned Prime implementation |
| Importance weighting | Report describes weights capped at 2 for teacher training | Control uses uncapped IS, probability-drop mask 0.2 and mismatch coefficient `1e-3`; beta02 disables the mask/penalty and explicitly retains uncapped IS. The report does not fully restate final-stage cap choices |
| Length objective | Domain/effort-specific budgets or token costs; SWE input tokens cost 0.2 output tokens and tool seconds cost 50 | Native GRPO subtracts `mean_reward × 0.05 × output_tokens/group_max`; no tool-time cost and no calibrated effort policy |
| Precision and layout | Inkling MoE QAT, NVFP4/MXFP8, pipeline/context/expert parallelism on B200s | Dense Prelude HF model; native distributed/runtime behavior still requires qualification |

Prime's `[loss]` config only controls its `rl` component. Changing `kl_tau`, `adv_tau` or DPPO fields does **not** change `ref_kl`. The separate `[ref_kl]` controls in the chained producer patch are wired into the actual trainer loss dispatch. Existing defaults are preserved; the beta02 variant overrides them explicitly. Global action-token normalization remains unchanged. Optional IS capping truncates estimator weights while retaining a gradient above the cap; it is not a zero-gradient clipping region.

## What blocks an exact replay

- The Nibbling model and environment repositories are gated. Public metadata identifies model revision `4b271c9529b73ba3484acb405b89848383a62454` and environment revision `1f90bb9aef6666fb26f723e45877530646db1b33`; unauthenticated README requests returned 401. No gate terms were accepted and no weights or task archives were downloaded. The model declares a non-commercial research license; environment metadata says per-environment licensing. Each component needs its own review before use.
- The article does not identify a commit/config for its modified MILES deployment. Current [MILES](https://github.com/radixark/miles/tree/8c1b4fc5240216c9dcbf0dd02ab6291584a11c04) exposes sampled-token OPD, per-sample teacher routing, score centering and Inkling support. These are evidence of relevant upstream capabilities, not proof that the article's whole recipe or its NVIDIA kernels work on ROCm.
- No qualified Prelude domain teachers, admitted train/held-out splits, calibrated length budgets or serving runtimes are supplied by this draft. The article's cross-model “effort” levels do not map automatically to Prelude's thinking mode.
- The teacher parser is now corrected and tested through a real local HTTP server and SDK. Actual teacher/student vocabulary, tokenization, BOS behavior, frozen weights and serving numerics still require the [producer/runtime checks](PRODUCER_GAPS.md). CPU fixtures supply no trained teachers or empirical result.

## Audit the environments before training

Retain a separate training and held-out manifest with source revision, task IDs, component license and every exclusion. Review representative samples for each language/domain; exercise reward positives, negatives, malformed responses, truncation and equivalent answers. Keep the verifier outside the agent sandbox. Log failures and missing grades; never silently drop them from the evaluation denominator.

For tasks requiring expert review, adapt the article's audit: five attempts, three independent arguments per attempt (reward too high, too low, or correct), then adjudication with access to the task and sandbox evidence. Keep disagreements and resulting fixes. This is a proposed audit procedure, not an audit performed by these CPU tests. HealthBench, MultiChallenge or any other training benchmark must not later be presented as an uncontaminated headline evaluation.
