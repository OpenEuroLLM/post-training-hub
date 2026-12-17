# Upstream integration gaps

This ledger records limitations encountered while integrating native tools.
It is a preparation aid for upstream discussions, not a claim that issues or
pull requests have been filed. Update an entry when its workaround or evidence
changes; keep resolved entries so old campaign pins remain understandable.

The hub owns campaign choices and evidence checks. Processing and scoring fixes
belong with the producer. A local patch is an explicit dependency, not an
unrecorded change to a pinned checkout.

## Training

Audited source: [`post-training@dc94ffc`](https://github.com/OpenEuroLLM/post-training/tree/dc94ffcd228bf504d74449dfb1d77ea52f2870c2).

| ID | Observed limitation and effect | Owner / integration action | Status |
|---|---|---|---|
| PT-01 | `build_tokenizer` resolves a registry name; the qualified assistant-prefix policy needs an explicit native template input. | `post-training`: explicit template-file input with its identity retained. Keep prefix expansion an explicit campaign supervision policy; upstream Qwen's final-exchange policy is intentional. | Implemented in the [local integration patch](NATIVE_INTEGRATION.md); native packed/unpacked CPU checks pass. Upstream acceptance and runtime qualification remain separate. |
| PT-02 | The external allocation launcher hardcodes `singularity exec --nv`. Site selection cannot express explicit Singularity/Apptainer and ROCm/NVIDIA binding choices. | `post-training`: parameterize native container invocation. The site adapter owns allocation and the outer step; the producer owns container and distributed launch. | Implemented in the local patch; native launcher rendering passes. |
| PT-03 | `PREPARE_RUN_RESULT` is unversioned and does not bind file identities. Continued preparation regenerates `launch.sh` and `launch.env`. | `post-training` can expose versioned preparation facts; the hub hashes and retains generated files per attempt. Never infer launch identity solely from unchanged training config. | Native patch adds an explicit per-attempt launch directory; adapter retains hashes. Broader producer receipt versioning remains open. |
| PT-04 | Native checkpoint counters do not establish row-level optimizer commitment. | `post-training`: optional sampler/commit evidence. Use existing counters and native resume checks; block row-exclusion claims that need unavailable evidence. | Open capability gap; not a blocker for bounded training. |
| PT-05 | Preparation runs asset prefetch when `offline` **or** `prefetch_assets` is true. A no-submit operation is not by itself a no-download operation. | Hub validates explicit local model/tokenizer/data paths and supplies offline environment settings; native prefetch skips these local assets. | No producer patch needed for this bounded path; actual native CPU preparation passes offline. General remote-prefetch behavior is unchanged. |
| PT-06 | Native configuration equality does not prevent two concurrent continuations writing one run. | The bounded one-node adapter uses the same per-run `flock` for preparation, worker execution and collection. Multi-node ownership needs separate qualification. | Enforced by the new native handoff; shared LUMI scratch contention probe passes across two login hosts. Worker qualification is pending. |
| PT-07 | An interrupted tiny-model checkpoint had ordinary Trainer/model files but incomplete per-rank resume-verification fingerprints. Native automatic selection chose it; the verification callback then correctly refused the continuation. | `post-training`: checkpoint completeness should include the optional verification artifacts when requested. Keep the refusal and interrupted attempt; never treat a later step number as proof of safe resume. | Reproduced in [native LUMI testing](../qualification/lumi/NATIVE_INTEGRATION.md); a fresh, correctly gated roundtrip is being qualified separately. |

Sources: [preparation](https://github.com/OpenEuroLLM/post-training/blob/dc94ffcd228bf504d74449dfb1d77ea52f2870c2/scripts/prepare_run.py),
[prefetch condition](https://github.com/OpenEuroLLM/post-training/blob/dc94ffcd228bf504d74449dfb1d77ea52f2870c2/scripts/submit.py),
[tokenizer construction](https://github.com/OpenEuroLLM/post-training/blob/dc94ffcd228bf504d74449dfb1d77ea52f2870c2/src/post_training/methods/common.py),
[allocation launcher](https://github.com/OpenEuroLLM/post-training/blob/dc94ffcd228bf504d74449dfb1d77ea52f2870c2/src/post_training/slurm/launch_trl_container.sh.jinja).

## Evaluation

Policy source: [Taskboard #464](https://github.com/OpenEuroLLM/Taskboard/issues/464),
refreshed 17 December 2026. The issue remains open. Its original selection rule,
Jonathan's proposed amendments and the release-policy decisions are distinct.

| ID | Evidence and effect | Owner / integration action | Status |
|---|---|---|---|
| EV-01 | The qualified scheduler at `oellm-eval@70a81d6` returns normally after a failed harness subprocess. Process success cannot establish complete evaluation. | `oellm-eval`: reliable status/attempt reporting. Hub reconciles expected jobs, native outputs and saved samples. | Reproduced by [native qualification](../qualification/native_eval/README.md); importer preserves incomplete attempts. |
| EV-02 | Native aggregate reports do not establish every runtime-effective setting or actual checkpoint use. | `oellm-eval` and harnesses: emit observed runtime/configuration facts. Retain native evidence; missing facts remain unavailable for dependent claims. | Open evidence gap. |
| EV-03 | #464 points to a development `posttrain_eval` branch; its listed follow-up work includes weighted pooled slots, thinking settings, language compliance, native BFCL, sentence-level chrF++, RULER and parity checks. | `oellm-eval`: reuse/extend that implementation. Track support per benchmark and scoring policy; do not implement a competing hub scorer. | Local integration implements bounded subsets, proposed selection arithmetic, native scalar imports and composition. Several specialized routes remain incomplete; see the [workflow and support table](TASKBOARD_EVALUATION.md). |
| EV-04 | Mode choices, cohorts, judge, code date window, release thresholds and proposed practical/efficiency margins are not all settled by #464. | Campaign/evaluation owners: explicit named calibration policies and fixed subsets; record exact source discussion. | Implement proposals without presenting them as adopted consortium policy. |
| EV-05 | Sampled generation binds absolute case paths. Copying a LUMI attempt to another CPU host cannot be graded by editing those paths without invalidating the retained case. | `oellm-eval`: add an explicit evidence-root relocation interface that preserves logical case and receipt identities. | Current cross-host qualification uses an isolated filesystem mapping of the original paths; no artifact edits or host filesystem aliases. A user-facing relocation command remains open. |
| EV-06 | Hashing task YAML alone misses native `!function` Python prompt/grader changes. Declared protocol labels also cannot establish equivalent controls. | `oellm-eval`: derive protocol/population identities from retained controls and pin task-local Python modules/helpers. | Implemented and tested in the local integration; actual native CPU inference and custom-function grading pass. Installed dependency/runtime qualification remains separate. |
| EV-07 | The sampled Danish mAIME 2026 exam I item 0 mixes `km` and `mil`, while retaining the source answer. A revision-only source pin does not make that item scientifically sound. | Evaluation/data owners: retain the source, bind a proposed quarantine to the exact revision and question bytes, and review the cohort change explicitly. | Captured in the native mAIME integration and bounded source qualification; no external issue or source correction has been published. |
| EV-08 | Official Multi-IF (`1cdb53e`) and M-IFEval (`10b874d`) require separate Python/NLP resources; M-IFEval attempts an import-time NLTK download. Unpinned resources or swallowed checker failures invalidate strict-score comparisons. | `oellm-eval`: prepare one pinned CPU grader runtime per site, fetch bounded official source files, run offline and verify official per-instruction parity on every grade. | Implemented in the local patch; real CPU grading on 50 Multi-IF conversations and 30 M-IFEval prompts passes. The unused Multi-IF bootstrap is omitted from parity because it rejects singleton language cohorts. Its strict check code is unchanged. |
| EV-09 | The bounded Multi-IF source window contains a French conversation without T3 (`3243:3:fr`). Complete-three-turn filtering changes T1/T2 populations as well. | Evaluation owners: retain structural exclusions and use T3 as the development metric; keep T1/T2 as diagnostics. M-IFEval stays a separate single-turn policy. | Explicit manifest exclusion, stable bounded source populations and four-response golden parity qualification; no full official-score equivalence claimed. |
| EV-10 | `langdetect` 1.0.9 has no Serbian profile and is unreliable on short or related-language text. Treating its output as a calibrated floor would silently penalize abstentions or misclassifications. | Evaluation owners: review calibration samples per language and thinking mode, choose supported mappings and thresholds. | Local final-answer diagnostic retains abstentions, coverage and identified-correct share of all answers. Serbian is omitted; selection/floor use is blocked pending calibration. |
| EV-11 | OpenAI-compatible endpoint metadata does not prove served checkpoint bytes. The isolated IF grader pin covers interpreter, stdlib, installed packages and NLP resources but not the external native shared-library closure. | Serving/site and evaluator owners: bind effective serving/runtime evidence and qualify each environment separately. | Immutable checkpoint identity is declared, served model names and response metadata checked/retained, parser/thinking modes cross-checked. Current bounded CPU qualification does not establish cross-container or GPU parity. |

## Prime-RL

Audited source: `LumiOpen/prime-rl@bd555379`, with the pinned submodules in
the [native integration](../integrations/prime-rl/README.md).

| ID | Observed limitation and effect | Owner / integration action | Status |
|---|---|---|---|
| RL-01 | Combined `RLConfig` rewrites weight-broadcast settings and can switch to filesystem when inference is absent. It is not a transparent wrapper for separately launched historical components. | Prime-RL: use actual component classes and shared validators in a small native preparer. | Implemented in the explicit local patch; four archived recipes pass native CPU preparation. Inference/site launch remains pending. |
| RL-02 | Exact initial Run 1 and Run 3a/3b configs and historical input/runtime identities remain missing. The original dashboard omitted rejected branches. | Campaign record: preserve every fork, known field and source gap. Never fill missing history from the final recipe and call it executed. | [All branches recorded](../models/prelude/v0.1/rlvr/RUN_HISTORY.md); exact Run 3c files recovered separately. |
| RL-03 | Native prompt exclusions apply to the first epoch; excluding all finite tasks falls back to the full pool. They do not establish permanent row consumption or never-reuse. | Prime-RL owns sampling semantics; the hub must retain the declared scope and require stronger evidence for stronger claims. | Actual native sampler checks pass and retain the limitation. |
| RL-04 | English Dolci IFEval's local loader checks `dataset_state.json`, but current `Dataset.save_to_disk` writes `state.json`; a one-row saved fixture fails to load. | Prime-RL environment adapter: recognize the actual saved dataset format and regress both saved-directory and repository routes. | Corrected in the explicit local patch. Fresh installation from the shipped patch passes saved Arrow and Parquet-directory regressions; [bounded reward qualification](../qualification/prime_rl/README.md) remains separate from real-data/GPU qualification. |
| RL-05 | Missing NLTK Punkt assets raise in native sentence checks, but both multi-turn `_check_all_rounds` helpers catch checker exceptions and return zero, conflating a broken verifier with a bad response. | Prime-RL: verify the current sentence/word tokenizer resources at environment construction; provision pinned assets in each runtime image. | Corrected in the local patch: all four EN/FI loaders reject missing/corrupt assets before sampling, with no auto-download. Actual NLTK positive and three failure cases pass per loader. Resources changing after startup and other checker failures remain outside this preflight. |
| RL-06 | Registered Finnish `NumberOfSentencesFinnishChecker` inherits English `check_following`; the separately defined Finnish tokenizer helper is unused. | Reward/protocol owners: explicitly decide whether to retain English tokenization or qualify a Finnish-tokenizer protocol, recording comparable before/after scores. | Observed native behavior preserved and documented; resource repair does not silently change the historical scoring protocol. |

## Environment qualification

| ID | Evidence and effect | Owner / integration action | Status |
|---|---|---|---|
| ENV-01 | The second retained LUMI image fails importing Torch because `libhiprtc.so.6` is absent. | Image maintainer / site integration: use a compatible image or produce a reproducible corrected image; retain original failure. | Recorded in [LUMI qualification](../qualification/lumi/README.md); cross-container parity remains unqualified. |
| ENV-02 | Existing native LUMI qualification covers a tiny single-device profile, not distributed throughput, full-state resume or a production benchmark suite. | `post-training`, evaluation tools and site adapter: bounded native tests and comparable distributed trials. | Current integration work; FSDP performance concern remains a hypothesis until measured. |
| ENV-03 | Singularity's ROCm binding injected host `libdrm` requiring glibc 2.38 into a glibc 2.35 evaluation image. | Site binding: prefer the image's compatible ROCm/userspace libraries through its explicit library path. | Corrected modern image completes native four-question generation. Cross-container fixed numeric probes pass; broader trajectory/evaluation parity remains unqualified. [Evidence](../qualification/lumi/NATIVE_INTEGRATION.md). |
| UX-01 | Long native startup/compilation has no live logs through the execution API. Asynchronous callers must also drain captured pipes while polling. | Hub execution adapter: optional owned attempt logs with simultaneous stream capture, final hashes and bounded tails. Keep logs outside scientific configuration. | Concrete [contract and failure tests proposed](../qualification/lumi/NATIVE_INTEGRATION.md#developer-loop-improvement-live-logs); current qualification controller drains concurrently. |

For each new gap, include the exact producer revision, smallest reproducer,
observed behavior, affected claim, owner, temporary workaround and the evidence
needed to close it. Keep private paths, datasets and credentials out of this
ledger. Link an upstream issue/PR only after it actually exists.
