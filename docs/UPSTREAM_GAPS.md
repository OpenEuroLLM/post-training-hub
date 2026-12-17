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
| EV-03 | #464 points to a development `posttrain_eval` branch; its listed follow-up work includes weighted pooled slots, thinking settings, language compliance, native BFCL, sentence-level chrF++, RULER and parity checks. | `oellm-eval`: refresh that branch and reuse/extend its implementation. Track support per benchmark and scoring policy; do not implement a competing hub scorer. | Live code and benchmark audit underway; issue checklist alone is not current capability proof. |
| EV-04 | Mode choices, cohorts, judge, code date window, release thresholds and proposed practical/efficiency margins are not all settled by #464. | Campaign/evaluation owners: explicit named calibration policies and fixed subsets; record exact source discussion. | Implement proposals without presenting them as adopted consortium policy. |

## Environment qualification

| ID | Evidence and effect | Owner / integration action | Status |
|---|---|---|---|
| ENV-01 | The second retained LUMI image fails importing Torch because `libhiprtc.so.6` is absent. | Image maintainer / site integration: use a compatible image or produce a reproducible corrected image; retain original failure. | Recorded in [LUMI qualification](../qualification/lumi/README.md); cross-container parity remains unqualified. |
| ENV-02 | Existing native LUMI qualification covers a tiny single-device profile, not distributed throughput, full-state resume or a production benchmark suite. | `post-training`, evaluation tools and site adapter: bounded native tests and comparable distributed trials. | Current integration work; FSDP performance concern remains a hypothesis until measured. |

For each new gap, include the exact producer revision, smallest reproducer,
observed behavior, affected claim, owner, temporary workaround and the evidence
needed to close it. Keep private paths, datasets and credentials out of this
ledger. Link an upstream issue/PR only after it actually exists.
