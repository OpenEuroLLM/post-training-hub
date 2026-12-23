# Independent reviews

The [head-only #4474 ordinary comparison receipt](../qualification/prime_rl/tensorwave/prelude-head4474-ordinary64-20261223.json)
received actual Opus 5.5 high review on 23 December. The first pass found that
the progress wording overstated mode `true`'s tail failure and omitted the
original `0.002` K3 limit. The second pass requested precise units for limit
exceedance records and evidence for hardware and resolved configuration fields.
The third pass approved the corrected receipt and progress wording. It confirmed
that both modes miss the current `0.0001` mean K3 target while meeting the older
`0.002` descriptive limit, with the original tail failures retained. Gateway
receipts and full responses are retained privately.

The [optional Prime-RL numerical package](../integrations/prime-rl/numerical-fixes/README.md)
received an actual Opus 5.5 high review on 23 December. Its first pass requested
an explicit patch/tree identity in the GPU receipt, the selected pytest commands,
clearer ownership of current documentation and accessibility review, and an
evidence-retention description. The receipt and guidance now address those
findings. The current package includes the proposed historical-source front door
correction and the primary-agent/Sol/Opus division of work; these are part of
the reviewed delivery. The raw review responses are retained privately with
gateway receipts confirming `claude-opus-5-5` at high effort. The second review
approved the corrected source identity, test selection, ownership and retention
claims. It found one wording error: all 17 head tests reran on the GPU host,
including 13 CPU head controls, while CPU-only loss/config cases did not. The
package and progress wording now says this exactly. The second review also
requested replacing its pending status here; both findings are resolved before
this commit.

The [Hub checkpoint-merger review](reviews/hub-checkpoint-merge-20261223.json)
records actual Opus 5.5 high acceptance of the migration, reuse of the prior
Neon-edited guide, and independent review of the restored direct module entrypoint.
All 196 focused merger/CLI tests pass with complete statement and branch coverage
of the merger and dispatch. The v3 campaign now uses the Hub command; historical
source and review records remain preserved. Full-size merging and the complete
Hub suite were not run for this change.

The [native rollout-yield review](reviews/prime-rl-cohort-yield-20261222.json)
records Opus 5.5 high acceptance of the tool and final finite-signal checks, plus
Gemini 4 Neon high authorship and acceptance of its operator guide. Independent
CPU checks confirm the 27 new cases, four native-to-Hub preparation layouts and
all eleven reconstruction trees. The first ten patches remain unchanged. Config
producer compatibility does not permit changed runtime source in old completion
evidence; actual cohort and GPU acceptance remain separate.

The [default CPU audit at `c15fe73`](reviews/hub-full-cpu-c15fe73-20261222.json)
records 6,104 passing tests and three skips in the full run, followed by all three
reconstruction checks passing with native inputs bound. All 6,107 cases therefore
passed across two invocations on unchanged source. Implementation statement and
branch coverage is 100%; the audit discloses five `Protocol` stubs excluded by
coverage.py defaults, including the literal zero-exclusion result. This full-suite
evidence predates the timing integration below.

The [native SFT timing review](reviews/native-sft-timing-20261222.json) records
Opus 5.5 high and Gemini 4 Neon high acceptance of opt-in synchronized windows.
Native producers own the timers and token counts; the Hub pins their sources.
At `0e13683`, focused validation covers 334 Hub, 100 TRL and 484 native Prelude
checks; a full-suite run on that source remains separate. GPU timing, numerical correctness,
capacity and the final Prelude layout remain separate qualification decisions.

The [single-node recovery review](reviews/prime-rl-single-node-recovery-20261222.json)
records native CPU lifecycle/recovery, Hub runtime and consumer checks, and actual
Opus 5.5 high and Gemini 4 Neon high reviews. Public patches reconstruct every
intermediate native tree. Site execution, real serving and GPU recovery remain
separate qualification steps.

The [TRL packed-isolation review](reviews/lumi-trl-packed-isolation-20261222.json)
retains actual Opus 5.5 high and Gemini 4 Neon high source/packet acceptances,
followed by Neon's acceptance of the independently audited GPU result. The audit
recomputes the fixture criteria from all 12 saved snapshots. Equality covers
retained activation tensors and selected parameter rows; finite summaries for
all trainable parameter tensors do not establish full-gradient equality.

The [native recovery integration review](reviews/prime-rl-recovery-20261222.json)
records actual Opus 5.5 high correctness and Gemini 4 Neon high human-guide
acceptance for explicit `prime-rl resume`. The bounded recovery stage delegates
native seal/preparation, freezes science and parent, supports explicit replacement
placement, and then calls ordinary run. Rejected preparations stay blocked.
The record retains four-rank native CPU producer/Hub runtime evidence, full
synthetic completion and absolute-horizon audit checks, and source-aware 100%
coverage of the touched modules. CPU fixture substitutions are explicit; no
GPU, site, NCCL, model-fit or full successful composed-completion claim follows.


The [ordered native source review](reviews/native-source-materialization-20261222.json)
records actual Opus 5.5 high and Gemini 4 Neon high reviews, preserved findings
and tiny CPU qualification. It includes the serialization-order correction in
both native decoding and the conditioned-record spool; corpus/site qualification
remains separate.


The [frozen thinking-conditioning review](reviews/frozen-thinking-conditioning-20261222.json)
records actual Opus 5.5 high and Gemini 4 Neon high acceptance after template-probe,
seeded-sample and provenance corrections. All 481 related Hub checks pass at 100%
statement/branch coverage across four affected modules; 108 native checks pass,
with both new native policy modules at 100%. Actual tiny-model CPU preparation
passes packed and unpacked native token/mask/collator checks, including tools.
Choices are preserved per original occurrence before prefix expansion; historical
full-conversation exposure equivalence, Parquet ingestion and site qualification
remain separate.

The [offline Prime-RL status review](reviews/prime-rl-status-20261222.json)
records actual Opus 5.5 high and Gemini 4 Neon high review of the retained-evidence
query and operator guide. All 315 focused CPU checks pass with 100% statement and
branch coverage across the changed modules, including the shared Slurm writer
under synthetic scheduler ports. Scheduler ambiguity and retained Hub acceptance
remain separate; current liveness stays unknown. Full integrated qualification
is a separate check, and this query adds no launch or native resume capability.

The [v3 repeat authoring review](reviews/prelude-v3-repeat-20261222.json)
records local checkpoint inventory pins, epoch completion and independent stage
authoring. Actual Opus 5.5 high accepted the corrected source, and Gemini 4 Neon
high supplied the concise human guide. The 734 related CPU tests cover all five
affected modules at 100% statement and branch coverage. That slice left primary thinking conditioning pending; the follow-up below
implements its producer-owned freeze/export boundary. GPU execution, data
admission and release are separate.

The [optional SFT communication review](reviews/sft-communication-20261222.json)
records native source reconstruction, immutable prepared inputs, single/multinode
receipt contracts and collection-only recovery. Candidate `5907536` passed all
5,692 CPU tests at 100% first-party statement and branch coverage, plus 98 focused
checks on Python 3.11 and 3.12. Actual Opus 5.5 high and Gemini 4 Neon high approved
the code and concise guide. Real-site front-door execution remains unqualified.

The [owner-native LCB Docker runner review](reviews/lcb-native-docker-20261222.json)
retains the original findings, corrective dispositions, actual Opus/Neon reviews
and independent raw source/image/lifecycle audit. Its authored scope covers local
container execution and 256 focused CPU checks; real-profile admission, model
serving and the first retained four-question run remain separate.

The [selectable LCB subset review](reviews/lcb-selectable-subsets-20261222.json)
accepts plan-derived question totals while retaining four completions per question,
first claims and integrity gates. Its 153 focused CPU checks and reviewed guide
support arbitrary nonempty explicit subsets; actual data/runtime admission stays separate.

The [22 December native LCB pipeline review](reviews/lcb-native-pipeline-20261222.json)
records actual Opus 5.5 high and Gemini 4 Neon high acceptance, independent source
and validation audit, and exact patch-stack reconstruction. Its scope is the
local native development implementation: 133 focused CPU tests and separate
integrity/runtime attribution. Actual runtime admission, model-generated cohort
execution and selection/release scores remain unqualified.

The first architecture review used the specification at `1aa5578` before code
implementation. Both requested models completed real tool-using review sessions:

- [Opus 5.5, high](reviews/opus-design.md)
- [Gemini 4 Neon, high](reviews/gemini-design.md)

## Disposition during MVP integration

Applied: explicit attempt work directories separate from the artifact store;
three identities (scientific lock, execution binding, receipt); simulation
propagation; strict YAML keys/anchors and preserving `no`; exact tool/answer/EOT
supervision; UTF-8 offset regression; explicit no-packing policy; fixed expected
eval population and failure denominators; explicit repeated-draw policy;
steps honored by the worker; full-state sampler/counter resume; full receipt
checks; resource enforcement limits; Slurm no-requeue rendering; error rewards
distinct from legitimate zero rewards; safe argv/environment handling; scoped
CAS recommendations; typed artifact prefixes; JSON errors; unknown requests
after controller interruption; ancestry with duplicate-family overlap reporting.

Scope clarifications: filesystem repository qualifies local POSIX rename/flock
semantics only, not arbitrary shared storage. Real Slurm is render-only. Current
worker resource requests do not imply kernel CPU/memory reservations. A local
artifact store is a reference, not consortium durable storage. Unknown real
framework receipt hooks block real qualification. No garbage collection in v1.

The subsequent implementation completed bounded real dataset sampling, pinned
Prelude consumer qualification, subprocess/CLI end-to-end tests, complete
coverage, sandbox campaigns, fresh Terra/Luna sessions and Gemini's human
documentation. Exact final results are in PROGRESS.md and QUALIFICATION.json.

Recommendations are not automatically requirements: timestamped receipt IDs
remain distinct from scientific lock IDs, and we retain the smallest useful
interfaces rather than implementing every proposed mechanism.

## Code review dispositions

The entries below describe each review's state at the time. Final CPU acceptance
and migrated-checkout validation are recorded at the end and in
[DELIVERY.json](DELIVERY.json); historical review verdicts remain unchanged.

[Opus code 10](reviews/opus-code-10.md) found no blocker but suggested tighter
decision-export preservation. [Opus code 11](reviews/opus-code-11.md) then caught
that correction rejecting two legitimate sequential exports. The
[code 11 disposition](reviews/opus-code-11-disposition.md) retains the red/green
regression and the corrected history rule. The original reviews are unchanged.
[Gemini editorial 11](reviews/gemini-delivery-editorial-11.md) kept the human
entry guides unchanged and placed the portable qualification command in the
maintainer reference. Its [adapter task clarification](reviews/gemini-adapter-task-12.md)
and [report wording](reviews/gemini-report-task-13.md) address observed task
misreadings without changing the scientific acceptance predicates.

[Opus code 09](reviews/opus-code-09.md) found no blocker and confirmed the prior
corrections. Its four remaining findings were fixed before the final freeze;
[their disposition](reviews/opus-code-09-disposition.md) records the scope and
tests. The full offline qualification and live matrix remain independent gates.

The original review text is retained unchanged. Later fixes do not turn an old
review into an approval. The first three code rounds were read-only source
reviews; validation is reported separately in the contract test matrix.

The expanded version 2 implementation is undergoing another full qualification.
[Opus code 07](reviews/opus-code-07.md) correctly rejected readiness for the final
live matrix. Its H1–H8 findings now have implementation corrections and independent
negative tests: recursive population/scan controls, isolated zero-call rebuild,
failure-preserving metric denominators, capture identity, Git history reconciliation,
and actual native-file read-back. Source/reporting dispositions are recorded in
[the source response](reviews/opus-code-07-source-disposition.md). A new independent
review and the frozen Luna/Terra matrix remain separate gates.

Three review recommendations were deliberately narrowed: the scientific code
digest remains conservative (A7); observations of partial checkpoints remain
useful when explicitly labeled (M6); authored recipe defaults remain provenance
while metadata-only treatment is rejected (M11). Effective training settings are
rederived from the recipe, validated against native bytes and shown explicitly in
comparisons. This makes a second unreachable mismatch guard unnecessary. New
tests also caught incorrect recipe binding and loss of the selected arm when
deferring a data proposal after a checkpoint recommendation.

[Gemini docs 07](reviews/gemini-docs-07.md) owns the human guide restructuring.
Its CLI findings led to registrable starter model specs, typed recommendation
labels, actual doctor subprocess probes, review scaffolds and clearer rejected-row
summaries. The next Gemini walkthrough covers explicit reconciliation and report
snapshot reproduction. Historical reviews and counts below remain unchanged.

| Review | Reviewed state | Disposition |
|---|---|---|
| [Opus code 01](reviews/opus-code-01.md) | `0e36066` | Added service/store/CLI tests; incomplete runs no longer evaluate; plans use actual scheduled exposure; comparisons bind experiment, controls, starts and checkpoints; model/preparation/eval templates agree; retry preserves its exact start/site; init refuses overwrites; Slurm shim executes the actual rendered script; simulation defaults conservative; CAS recovery and returned-byte verification fixed; RL archives retained; merge families checked; empty/stale treatments rejected; reserved control tokens rejected. Catalog scans remain linear and small reference data remains inline: the explicit production scale limit is documented in OPERATIONS, not claimed solved by local tests. |
| [Opus code 02](reviews/opus-code-02.md) | `6144964` | A1–A5: grader validates full execution chains and recomputes comparisons, binds new-release evidence and setup controls, preserves authored/pointer history, rejects links/FIFOs/devices and hides evaluator code. C1–C4: pinned source namespaces and honest unknown re-deliveries; recomputed scope-bound recommendations; registered extractor identity; exact cumulative resume. G1: both arms of previously accepted evidence are repaired/rejudged/recompared and the decision is explicitly revisited. G2: model/recipe/suite registration. G3/G4: real evidence queries, resolved report IDs, transcript write flags and exact scenario/application/evaluator hashes. G5: checkpoint body lock binding. Live-story limits remain explicit in AGENT_RESULTS. |
| [Opus code 03](reviews/opus-code-03.md) | `6144964` plus the then-current working tree | Findings 1,2,3,5,6,7 fixed: independently validate injected adapter results and protect expected inputs from callback mutation; same-lock resume; mixed key-policy/namespace unknowns; compatible-family forks; registered judge/scorer identities; typed grader references and exact late-delivery source preservation. Finding 4 deliberately not adopted: release experiments may reuse a pinned base model from an earlier release. The experiment path owns output scope; the model's home is an API default. This is documented and tested, avoiding mandatory duplicate model registrations. |
| [Gemini docs 03](reviews/gemini-docs-03.md) | Working tree with registration/resume/namespace changes | Adopted its README and WORKFLOWS edits. Fixed unknown-remainder recovery hint, terse typed IDs, status IDs, left/right comparison labels, schema examples, site-relative paths and catalog command references. |
| [Gemini workflows 04](reviews/gemini-workflows-04.md) | Working tree with review handoff and admission | Adopted its human developer/PR/storage and dataset-review guides. Fixed import output to expose rerunnable locks, register help and concise replay output. Full digest authoring uses `--json`, documented by the reviewer. |
| [Opus code 04](reviews/opus-code-04.md) | Working tree with report exporter | Reproduced and closed unbound evaluation and forged intermediate-repair acceptance. Comparisons, recommendations, packets and exports now validate the full run/repair chain. Unavailable historical extraction is retained only when a later registered extraction fully restores verified judgments without changing generation facts. Final eligibility and model-family checks follow every checkpoint ancestor, and reports expose current and inherited policy identities. Built-in policy content cannot change under the same policy ID. |
| [Gemini reports 05](reviews/gemini-reports-05.md) | Working tree with report export CLI | Authored REPORTS.md and discoverability links, then exercised a fresh CPU export/packet/verification journey. Explains protocol panels, all-attempt denominators, cumulative resume accounting, private evidence, missing measurements and synthetic telemetry. Independent checks corrected three format-wording details; no production issue found in that authoring run. |
| [Opus code 05](reviews/opus-code-05.md) | Corrected evidence/admission implementation | Accepted all code-04 corrections. Made the remaining producer-authentication boundary explicit in verification results, compact reports and SPEC: internal consistency cannot authenticate a fabricated root history. Tests demonstrate that limit. Kept evaluator semantics behind its port rather than implying a registered rejudge authenticates generation. Removed the unsafe default runtime-root set, distinguished built-in/custom policies and exposed plan policy IDs/digests. Re-registering a model with a different home still changes its immutable identity; reuse its original artifact to fork across release homes. |

Native independent reviews also reproduced and fixed: actual Prelude consumer
masking/tokenizer mismatch; family loss across target subsets; content-only dedup
collapsing tool traces (replaced by structural `dedup@2`); store FIFO hangs;
prepared-tokenizer relabeling; false adapter completion; imported final-training
admission laundering; and weak remote location descriptors. Corresponding
adversarial tests retain the reproductions.

Review packets, dataset admission, report exports and their fresh agent tasks
passed the final CPU qualification. Location metadata does not prove remote retrieval;
quality/license admission does not authenticate an agent or establish legal
rights. No review, PR, artifact, dataset or model has been published by this work.

## Report capture and submission review

[Opus code 13](reviews/opus-code-13.md) found a cross-site comparison gap in the
relaxed duplicate-run acceptance rule; [its disposition](reviews/opus-code-13-disposition.md)
records the counterexample and focused corrections, including bounded syntax-only
submission feedback. The [delivery audit](reviews/delivery-readiness-final.md)
identified R07/R11/R14/R21 capture schemas as implementation work, separate from
real GPU measurement limits. The resulting optional contracts are being reviewed
and qualified as a new candidate. [Gemini's report-guide review](reviews/gemini-report-capture-15.md)
keeps the usual workflow short and adds one optional independent-evaluation example.

[Opus code 14](reviews/opus-code-14.md) found a real few-shot runtime binding gap.
[Its disposition](reviews/opus-code-14-disposition.md) records the subprocess red
reproduction, exact-input validation, target-content exclusion, tokenizer digest
consistency and focused validation. [Gemini's follow-up](reviews/gemini-report-capture-16.md)
adds the smallest context-capture and compatibility guidance.
[Opus15](reviews/opus-code-15.md) confirmed B1 and S1–S3 resolved and found no
new blocker in its source review. It did not execute tests: full frozen offline
and fresh Luna/Terra qualification remain separate gates. The
[report-capture disposition](reviews/report-capture-disposition.md) records the
unreleased context-contract boundary and a subsequent independent reproduction
and correction of a lock-only scan-validation gap. Four report regressions retain
the failing cases; all 50 focused scan tests now pass with full module coverage.
The original review is preserved unchanged; its verdict is not a claim that the
later-discovered gap was reviewed, and full qualification remains a separate gate.

[Opus16](reviews/opus-code-16.md) reviewed source exactly at `d5c4bb0` and found no
confirmed bug or regression in the correction. It explicitly corrects Opus15's
initial assessment: the disguised capture was reachable and failed open. Both
original responses remain unchanged. The reviewer read code without executing
tests and could not review the documentation delta; this is a source-review
verdict on the correction, not full qualification. The frozen offline suite,
fresh Luna/Terra matrix and independent workflows remain separate gates.

## Frozen matrix v9 follow-up

The [live-matrix disposition](reviews/live-matrix-v9-disposition.md) records three
Luna false rejections observed on `d5c4bb0`: a separately named failed resume
probe, valid human CLI errors printed by subprocess wrappers, and separate report
exports covering the prescribed comparisons. Corrections retain scientific,
identity, privacy and exact-byte predicates. Original failed grades stay intact;
copied diagnostic regrades are not fresh acceptance or final matrix totals.


[Opus17](reviews/opus-code-17.md) found no confirmed blocker in that grader delta
in a static review of the version-9 snapshot, before the mechanical version-10
bump. It did not run tests or regrade original players. Its additional finding,
a pre-existing false rejection of the public structured `report_data_id`, has a
small separately tracked follow-up subsequently validated in Opus18; it was not
part of the Opus17-reviewed implementation. The disposition preserves this boundary and the
remaining coarse-error/layout limitations.

## Grader follow-up and progress editorial review

[Opus18](reviews/opus-code-18.md) confirms the independently derived report data identity closes the citation gap without changing the evidence gate. The two actual CLI citation regressions pass. Evaluator 10 retains unchanged scenario 8 and player-visible application bytes. [Gemini17](reviews/gemini-progress-editorial-17.md) rewrote the progress guide; its editorial structure is adopted. Final frozen qualification remains separate.

## Final CPU acceptance

Frozen candidate `2f3aef3` passed all 2,220 offline tests with 100% of 9,300 statements and 3,484 branches, plus the fresh original 44-cell/74-stage Luna/Terra matrix. Independent matrix verification passed every cell. The scientific implementation and human-facing application bytes are unchanged from the prior checkout/consumer checks; exact evidence is in [QUALIFICATION.json](QUALIFICATION.json). Static review findings, original failures and diagnostic regrades remain separate from this final acceptance.

The replacement commit `ebf5596` has the identical tracked tree to source export
`99731b3`. Its fresh 32-command author/reviewer journey and independent verification
of all 44 retained cells passed. Two additional read-only delivery audits confirmed
the tree mapping, saved test and matrix hashes, bounded sample counts, and absence
of a migration blocker. These checks do not qualify real cluster deployments or
authenticate external producers. Exact evidence is in [DELIVERY.json](DELIVERY.json).

## 20 December: upstream ownership and resumed LUMI checks

Actual Gemini 4 Neon high shaped the [upstream action plan](UPSTREAM_PLAN.md);
[editorial decisions](reviews/upstream-action-plan-editorial-20261220.json) retain
its scope and the initial incomplete request. The fixed patch inventory has 44
patch files and one inline workaround with checked content pins and native owners.
No upstream issues or PRs are announced. Independent review accepts the
[isolated LUMI native TE matrix](../qualification/megatron/lumi-native-wgrad-matrix-20261220.json),
while actual Opus 5.5 high and a separate audit accept the
[LCB runtime's authored synthetic scope](reviews/lcb-synthetic-runtime-review-20261220.json).
The latter still blocks general text, model-generated code and maintained adoption.

## 20 December: Megatron adapter and human guide follow-up

Actual Opus 5.5 high reviewed the adapter/controller boundary; actual Gemini 4
Neon high reviewed the human guides. The [review and disposition ledger](reviews/megatron-external-review-20261220.json)
retains their findings, initial incomplete requests and source-specific limits.
Neon’s guidance is applied. Hub follow-up checks preserve simulation ancestry,
reject conflicting completion evidence, invoke immutable native entrypoints and
reject invalid output placement/context values earlier. Native-context checks
and focused regressions are separate from the original static model reviews;
GPU qualification remains open.

- 20 December: Gemini 4 Neon high shortened the Prime-RL status bullets in both
  human entrypoints and corrected stale LUMI-pause wording. Root adopted the
  complete response unchanged after checking the scoped BF16 result; the first
  truncated response remains retained ([review](reviews/neon-bf16-readmes-20261220.json)).

- 21 December: independent review accepts the ordinary BF16 checkpoint's
  [complete tensor/export audit and bounded retention evaluations](reviews/ordinary-bf16-postrun-20261221.json).
  All 399 model tensors, 798 optimizer moments and 399 counters agree; the
  four 16-item subsets retain all 256 likelihood requests and resident-weight
  checks. This admits the checkpoint to its separate post-update parity test;
  numerical parity and release acceptance remain open.

- 21 December: the [diagnostic scheduler correction](reviews/slurm-diagnostic-step-query-20261221.json)
  passes 64 author tests and 30 independent checks, including executable CLI
  fixtures from recorded LUMI output. Review found the same earlier TensorWave
  symptom and confirmed the shared Hub adapter avoids it. The correction
  preserves placement and numerical controls; fresh submission is not numerical
  qualification.

- 21 December: the TensorWave [full-model BF16 diagnostic](reviews/tensorwave-bf16-fullmodel-20261221.json)
  passes independent source, runtime, terminal, numerical and retained-activation
  review at the original limits. Actual Gemini 4 Neon high guided the concise
  cluster READMEs; final status was refreshed from the accepted review. The main
  quickstart stays unchanged. Ordinary training and postrun checks remain separate.

- 21 December: actual Opus 5.5 high accepts the native [parsed-scale and small-source
  change](reviews/native-sft-parsed-scale-20261221.json) for its explicit standard
  dense smoke scope. The required wording correction makes clear that recipe
  exclusions are not enforced by preparation code. Independent Hub reconstruction
  matches all eight native files; 254 focused Hub tests pass with full coverage of
  the adapter module. Native CPU fixtures and parsed args do not qualify GPU
  execution, real checkpoint persistence or the Bridge loader; the old audit stays
  unchanged.

- 21 December: the [ordinary BF16 public setup review](reviews/ordinary-bf16-public-loop-20261221.json)
  retains exact native source reconstruction and separately named seven-update
  recipes. Actual Gemini 4 Neon high authored the human guides. Actual Opus 5.5
  high identified operator installation, export placement and capture-environment
  requirements; the follow-up conditions were addressed with source checks and
  focused tests. Seventeen new native/operator checks, three BF16 postrun checks,
  and the retained component/runtime checks pass. This source/config packaging
  does not qualify new GPU setups or reconstruct private historical images.

- 21 December: actual Opus 5.5 high and independent CPU review accept the
  [optional Slurm node selection](reviews/slurm-node-selection-20261221.json).
  All 374 execution tests pass with full statement and branch coverage of the
  execution module; 76 independent focused tests also pass. Existing site
  identities are preserved when the field is absent. Actual requested-versus-
  observed placement and paired benchmark results still require site evidence.

- 22 December: actual Gemini 4 Neon high refreshed the
  [TensorWave BF16 guide](../qualification/prime_rl/tensorwave/README.md)
  from the accepted connected-training, postrun and final-checkpoint reviews.
  Root adopted its complete concise text after checking facts and links
  ([provenance](reviews/neon-tensorwave-connected-guide-20261222.json)).
  Broader runtime, performance and release qualification remain separate.

- 22 December: the [independent LCB packaging audit](reviews/lcb-native-runner-hub-packaging-20261222.json)
  passes all 447 checks and reconstructs the exact native tree from twelve
  patches. Its guide now distinguishes accepted real decoding from pending
  generation and grading; native authored qualifications remain unchanged.

- 22 December: actual Opus 5.5 high, Gemini 4 Neon high and independent review
  accept the [native LCB portable stages](reviews/lcb-native-stages-20261222.json)
  for their CPU source scope. Root reconstructed the exact native tree from all
  thirteen integration patches. The native guide owns the CPU/GPU transfer
  instructions; runtime admission and actual model execution remain separate.

- 22 December: actual Opus 5.5 high and Gemini 4 Neon high accept the
  [native-managed services consumer](reviews/prime-rl-services-20261222.json)
  for its CPU metadata scope. The final native judge and replica fixtures pass
  in colocated and separate-policy layouts; retained LUMI schema-2 and
  TensorWave schema-1 singleton evidence remains compatible. The 228 focused
  tests cover all 330 statements and 82 branches in the three changed modules;
  a separate 60-test follow-up includes the Hub launch/config enumeration check.
  Native orchestration and journals retain their owner; new GPU and numerical
  qualification and integrated CPU qualification remain separate.

- 22 December: actual Opus 5.5 high and Gemini 4 Neon high accept the native
  [middle-PP padded-boundary correction](reviews/native-packed-pp-boundaries-20261222.json)
  and document-isolation execution plan for their CPU source scope. The native
  TP1 constructor now preserves both padded vectors; preparation records patch
  and entrypoint pins and rejects TP>1. All 147 focused native tests pass, with
  four corrected diagnostic checks and the original source's separate expected
  failure retained. GPU attention/RoPE/CP isolation remains unqualified; the
  frozen single-span controls retain their earlier source.

- 22 December: actual Opus 5.5 high and Gemini 4 Neon high accept the
  [NCCL metadata handoff](reviews/prime-rl-nccl-handoff-20261222.json). Hub retains
  native transfer inventories and sample references separately from checkpoint
  contents, and rejects completion-added parent lineage. All 1,201 selected
  Prime-RL tests pass; both changed modules have full statement/branch coverage.
  Native preparation/decoding and retained CPU journals pass independent checks;
  the five-update recipe was not executed. GPU, numerical, site and resume
  qualification remain separate.

- 22 December: actual native Opus 5.5 high and Hub Gemini 4 Neon high accept the
  [NCCL services recipe pin](reviews/prime-rl-nccl-services-recipe-20261222.json).
  All six patches reconstruct its exact native tree; 174 native configuration
  tests and the actual native-to-Hub preparation checks pass. Runtime source is
  unchanged. Three hosts reserve four devices each for a 4/2/1 role layout;
  five updates are authored, with model fit and GPU behavior still unqualified.

- 23 December: actual Opus 5.5 high and independent review accept the
  [public stock-async native workflow](reviews/prime-rl-stock-async-public-20261223.json).
  All 119 focused CPU checks and the explicit simulated CLI campaign pass. A
  fresh, isolated Luna trial completed the lifecycle and recovery task in 17
  turns and made the expected failure/refusal decisions. The published commit
  has the exact tested code tree. GitHub CI fails in unchanged base installation
  and lint paths; GPU outcomes and numerical qualification remain separate.
