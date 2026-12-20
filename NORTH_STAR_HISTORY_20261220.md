> **ARCHIVED HISTORICAL SNAPSHOT — DO NOT TREAT AS LIVE AUTHORIZATION.**
> Preserves `NORTH_STAR.md` verbatim from commit `bc05bf6f602a4526fb3a1c8231c4ba1961838bd9`
> (2026-12-20). Historical resume permissions and execution orders below are
> superseded. **LUMI PAUSED** until Jonathan explicitly resumes it. Read
> [`NORTH_STAR.md`](NORTH_STAR.md), [`AGENTS.md`](AGENTS.md), and
> [`docs/PROGRESS.md`](docs/PROGRESS.md) for current rules and status.

Original body SHA-256: `a2242e33ccd326b34dc384b671377bf09295be9ecdcd9d04f3b938c486547d9f`.

<!-- retained-original-begins -->
# North star

Build a corrected, usable post-training hub with Prelude as the first campaign.
Follow the revised 17 December 2026 Post-Training Hub design proposal, adding an
independent execution environment layer for multiple clusters. Learn from actual
OpenEuroLLM/post-training-hub incidents rather than copying its accumulated
structure. Work toward an end-to-end MVP; the proposal's rollout phases are
guidance rather than a delivery constraint.

## Current product direction

Execution update, reaffirmed 20 December: LUMI work is paused until Jonathan explicitly
resumes it. Continue local implementation, testing, reviews and preparation;
do not access or run work on LUMI during this pause. Retain allocation 24608588's
completed work and uncollected results without turning process completion into
qualification. Earlier LUMI execution instructions below are historical.

Deliver working SFT and RL pipelines on both LUMI and TensorWave, including
initial LUMI performance optimization and a measured TRL–Megatron SFT comparison.
Inspect the LumiOpen Megatron branch used for Poro 3 for its assistant-masking
fixes. Compare actual token IDs, shifted labels, assistant/EOS/tool supervision,
padding, packing boundaries and loss normalization before interpreting runtime
differences. Record unresolved scientific differences as decisions about expected
behavior; do not silently alter supervision to make a backend run. Separate
like-for-like measurements from each backend's tuned configuration, and retain
context, effective batch, supervised-token counts, device count, memory and timing
scope. A TRL capacity test or cross-container numerical probe does not substitute
for a TRL–Megatron comparison. Native frameworks own training implementations;
the hub owns recipes, site bindings and the comparison evidence.

Decision boundary, 18 December: TRL remains the current SFT implementation.
Getting the current tooling working reliably has priority. Implement and benchmark
Megatron as an alternative; adopting the pretraining framework for SFT is a broader
team decision, not an approved replacement. Keep that option separate from the
required pretraining-to-SFT validation below.

Validate the pretraining-to-SFT handoff across actual frameworks: identify source
checkpoint, conversion code and configuration, preserve declared architecture and
numerical settings, verify converted weights, and compare identical token IDs,
positions and attention boundaries through source and destination forwards before
an update. Separately verify chat rendering, assistant supervision and training
loss behavior. Record exact invariants, numerical tolerances and unsupported or
unobserved behavior explicitly. A current Megatron roundtrip configured from an
HF export does not reconstruct the historical pretraining runtime. Capture the
historical epsilon discrepancy and possible RL training/inference mismatch for
the Prelude v0.1 retrospective, distinguishing measured facts from suspected
performance effects. Do not silently change released semantics or claim that a
failed numerical smoke gate proves the cause of mixed historical RL results.

Check compatibility with Prelude's original training conventions as well as
trainer/sampler agreement. Audit the released SFT tokenizer, rendering, supervision
and stop/padding behavior against actual RL sequences, and trace architecture,
RoPE and normalization conventions back to the identified pretraining/conversion
sources. Equal model JSON or rendered text alone cannot establish equal model
computation. Keep observed differences, historical-source gaps and proposed
corrections separate; changing a released checkpoint's model semantics is an
explicit experiment, never a silent metadata repair.

Earlier 18 December objective (LUMI execution is now paused): deliver the full pipeline on LUMI.
Close the real-data preparation, native SFT, periodic/final inference export,
evaluation/scoring, Prime-RL rollout/reward/update/export, trainer/sampler parity
and reevaluation path using explicit bounded subsets and identified artifacts.
Preserve the existing two-node/64K qualification while exercising the complete
campaign and its human/agent workflow. Recover earlier successful LUMI Prime-RL
jobs, source and containers as a baseline, then verify compatibility with the
current stack. A historical successful run is evidence for its own versions.

Environment qualification belongs to a combination of framework, authored model
architecture, runtime/container, cluster and effective execution settings. Keep
concise, versioned evidence manifests so CI can warn when a proposed configuration
has no matching validation, including new architectures, images or parallelism.
Use explicit internal model definitions rather than guessing architecture from a
checkpoint name. Retain the exact test checkpoint separately from any reviewed
architecture-level reuse claim. Distinguish untested, failed and changed setups;
passing a small probe qualifies its stated scope only. Account for overlays,
libraries, host drivers and resolved settings. Unknown numerical/runtime settings
must not be silently ignored; keep clearly operational settings separate so paths
and job names do not cause needless requalification. CI checks declared inputs;
launch-time verification must detect differences in the actual runtime. This is a
warning for exploratory authoring, not a reason to prevent new experiments.

RL training/inference agreement belongs in reusable environment smoke and
verification tests. Re-run it for a new site/runtime pairing or a material
container, backend, precision, kernel or distributed-layout change before RL
training. Compare the actual training and inference paths on the same identified
checkpoint and token sequences. Check tokenizer, template,
positions, masks, weight version and probability conventions before numerical
comparison. Use fixed continuations and a small varied rollout cohort, then
repeat after a checkpoint update to detect stale weights or caches. Reuse native
mismatch metrics and retain per-token evidence with explicit scoped tolerances.
CPU fixtures must inject contract and synchronization failures; only actual
runtime measurements can qualify GPU trainer/sampler agreement. This is a
preflight and ongoing diagnostic, not a requirement for a large rollout campaign.

Naming decision, 18 December: use UTC dates plus descriptive tags for new internal
experiments, for example `2026-12-18-nibble-rl`. Public release versions such as
`v0.1` identify released artifacts independently of experiment ordering. Keep
historical SFT v3 and RL Run 3 names as explicit aliases, preserve their original
records, and record checkpoint ancestry by immutable identity. Dates provide
browsing order; they do not imply lineage, scientific priority or release status.

Explore the Nibbling RL methods from Baseten starting from the released Prelude
v0.1 checkpoint. Compare against the retained Prelude RL variants using the same
held-out evaluation choices; record exact settings and differences from the
article. Prefer Prime-RL where it supports the method. Keep unsupported trainer,
teacher, environment and hardware features explicit rather than calling an
adaptation an exact reproduction.

Earlier direction, 18 December (superseded by the pause): resume LUMI testing and get the same end-to-end
workflow working on LUMI and TensorWave. Refresh live scheduler/runtime/assets;
exercise public preparation, training, recovery, collection, checkpoint loading
and native evaluation. Measure real Prelude 9B/64K fit and performance rather
than assuming FSDP or ZeRO-3 is suitable. Keep native science separate from site
settings, use one owned allocation per active site, and retain comparable inputs
and environment evidence. Context reductions or strategy changes are explicit
variants. This supersedes the overnight execution pause below.

Prior direction, 17 December evening: stop LUMI for the night and continue
locally. Allocation 24590510 was cancelled and its queue is empty; the interrupted
new-interface trial remains incomplete. Do not resume cluster work without a new
instruction. Remove prototype restrictions such as tiny input files, row counts
and output-file counts from the actual training path. Keep bounded datasets as
test fixtures and explicit sampling choices. Process data and evidence in a way
that scales with real runs; do not replace small arbitrary caps with larger ones
or silently discard provenance, failed examples or native supervision checks.
Scientific choices such as context length remain explicit training settings;
operational budgets belong to the execution environment.

Morning objective: prepare a full real-scale Prelude SFT test using the captured
Prelude v0.1/SFT v3 campaign as the scientific starting point, with corrected data
preparation and an explicit LUMI execution profile. Prepare configs, local
integration tests, capacity assumptions and a concrete launch/readiness plan.
Keep missing assets, scientific changes and unqualified runtime choices visible.
This preparation does not authorize restarting LUMI tonight.

## Prior decisions and retained milestones

The entries below record earlier instructions and results. The execution status
at the top of this document controls permission; LUMI is currently paused.

Usability correction, 17 December: the everyday SFT loop is **edit a run → run it
→ inspect or resume its attempt**. The public command owns preparation, native
execution, process/scheduler evidence, logs and collection. Researchers must not
read generated `command.json`, assemble `srun`, or manufacture receipts to use
the default path. Keep `check/prepare/collect` as advanced interfaces. Private
profiles select local model assets and site settings; make the dataset explicit
and show selected inputs before work. Use the existing native site schema and a
small orchestration service, not another workflow/config framework. Separate
initial cluster setup from the daily loop, and verify recovery with fresh,
isolated Terra/Luna users before calling the interface usable. Allocation remains
an explicit prerequisite. Qualification of the earlier manual path does not
qualify this new controller.

Current execution authorization, 17 December: Jonathan explicitly resumed LUMI
work after the offline pause. Refresh live access and scheduler state; use one
centrally owned, bounded allocation to qualify actual training on two physical
nodes, recovery, checkpoint loading and native evaluation. Keep scientific and
site inputs separate, preserve failed attempts, and release owned resources when
the bounded checks finish. Earlier one-node results do not qualify this path.

Progress, 17 December: the bounded two-node SFT, interruption/continuation,
checkpoint and native evaluation path passed, and its allocation was released.
Keep this [qualification](qualification/lumi/two_node/RESULTS.md) distinct from
large-model throughput, complete eval-matrix/Prime-RL coverage and release
readiness. Native resume fingerprints do not prove exact RNG/sampler recovery.

Extend the runnable campaign toward the full Prelude v0.1 pipeline, including
the unreleased RLVR continuation. Prioritize the final Prime-RL configuration and
its important SFT/RL ancestry; every intermediate exploratory configuration need
not become a maintained recipe. Native Prime-RL owns the implementation, while
the hub owns campaign choices, bindings and evidence/review. Exercise native
CPU config/data/reward behavior and shim inference/training boundaries locally;
record GPU/runtime qualification separately.

Iteration direction, 17 December: capture Run 1, Run 2 and **every Run 3 variant**,
including abandoned or faulty branches. Recover exact configs where possible;
keep partial records and unknown inputs explicit elsewhere. Use this history to
test choosing checkpoints, changing schedules, finding defects and returning to
earlier parents. Historical records and corrected new experiments stay distinct.
Explore independent `sft/`, `rl/` and evaluation runs with an optional campaign
index above them. Native configs must remain independently usable; the index
should record discovered relationships without requiring future decisions to be
known or duplicating native settings. Iterate on this interface with reviewers
and concrete user journeys before treating its schema as settled.

Independent-run decision, 17 December: the default new SFT experiment lives in
`sft/<run>/`, with a small `run.yaml`, native training YAML and model pins.
`hub sft check/prepare/collect` reuses the existing native handoff and collection
services without requiring evaluation, experiment or release proposals. Prime-RL
keeps its independently usable native component configurations. Optional campaign
notes link runs, explicitly chosen checkpoints, evidence and decisions; start
with Markdown until an actual consumer needs a composition schema. Do not add
campaign overrides, automatic latest-checkpoint selection or a new workflow
engine. Leave historical files and existing campaign commands usable. Preserve
the distinction between a new run and another execution attempt, and ensure
editing a campaign note cannot change a standalone run's resume inputs.

Further direction, 17 December: after the current one-node LUMI workflow is
solid, qualify actual training across at least two nodes. This explicitly
supersedes the earlier single-node allocation limit for that next test. Use one
owned allocation at a time, keep allocation settings separate from native
distributed launch, and qualify cross-node ownership, failures and continuation.
Complete runnable adapters for every Taskboard evaluation slot so the proposed
selection methods can be exercised across the full matrix; a support catalog or
generic scorer is not completion of that work.

Integration direction, 17 December: adopt the agreed division of responsibility
while the revised design draft is prepared. Native repositories own preparation,
training/RL, evaluation/scoring and checkpoint transformations; the hub owns
campaign choices, small adapters, independent evidence checks and review. Reuse
the native `post-training` prepare/launch interface and record concrete upstream
limitations with reproducible evidence and an owner in `docs/UPSTREAM_GAPS.md`.
Local integration patches remain explicit and pinned until accepted upstream.

Implement Taskboard #464's evaluation matrix and proposed scoring mechanisms in
the evaluation repository, with fixed shared subsets for rapid decisions. Keep
original and proposed policies separately named and versioned: implementation
does not imply that the consortium has adopted an unresolved policy. Retain raw
per-item outputs, failures, budgets and cohort identities needed to reproduce
scores, and keep development subsets separate from held-out release evidence.

Qualify the integrated path on LUMI, including native distributed alternatives
to FSDP. Compare supported options with the same bounded workload before making
performance recommendations. Preserve the existing CPU fixtures and historical
evidence while consolidating the human-facing production path. The user will
provide a revised proposal; continue within these decisions without waiting.

Meeting preparation, 17 December: keep the current human-facing entry point clean
while continuing implementation and pushing tested slices. Gemini 4 Neon has
editorial ownership of the main READMEs; verify its facts and commands without
restoring unnecessary detail. Backport the actual Prelude SFT v3 / Prelude v0.1
campaign, preserving executed science and historical gaps separately from future
corrections. Prime-RL RLVR execution is the next extension.

The user now explicitly authorizes beginning LUMI testing. This supersedes the
earlier sequencing gate below, while leaving the separate devtest rehearsal gate
intact. Inspect dev-g limits early and use one owned allocation; consider short
standard-g requests when useful for backfill. Keep environment settings separate
and release resources promptly after bounded testing.

Keep `codex/prelude-reference-hub` current with incremental pushes as work
proceeds, as requested on 17 December. A pushed development checkpoint does not
imply final acceptance. This supersedes the earlier publication-after-acceptance
timing for that branch; preserve main, the historical Prelude branch, runtime
artifacts and the separate devtest acceptance gate.

The hub is the thin T4.6 coordination, configuration, contract and QA layer.
Domain repositories own data processing, training/RL, weight conversion and
canonical evaluation. Reuse those implementations through pinned interfaces;
the SFT canonicalizer and released-checkpoint verifier can start here and move
later without changing their contracts. Keep exploratory authoring lightweight
and enforce strict evidence at canonical build, launch, comparison and release
boundaries.

The main human entry point is a proposed actual training campaign under
`models/prelude/next/`, with native training configuration and explicit model,
data, evaluation and release choices. CPU fixtures remain accessible tests and
walkthroughs. Presentability is an immediate priority: avoid making users learn
the simulator to understand how they would train a model. A runnable diagnostic
and a prepared native configuration are useful capabilities; neither establishes
final-training eligibility or a qualified release.

Canonical evaluation belongs to `oellm-eval` and the consortium evaluation
policy, including Taskboard #464. The policy is still under discussion; pin its
adopted settings for each campaign instead of silently inventing a hub policy.
The local GPU generation screen is diagnostic. Release QA must cover config/RoPE
and Transformers 4/5 compatibility, tokenizer/GGUF compatibility, LICENSE and
model-card hygiene, and configurable behavior/identity probes. Track the checks
as requirements until actual validators and receipts demonstrate they passed.

Presenting the working front door need not wait for every agent rehearsal.
Keep the stricter accepted-replacement and devtest gates, failed trial history,
and remaining integration work visible. Never rename simulated lineage to real
lineage to make the interface appear finished.

The priorities are usability, reliability, simplicity, coverage,
reproducibility, and especially simplicity for users. Humans should find a
clear entry point; agents should have explicit, machine-checkable workflows
and safe recovery instructions. No software can guarantee that an agent
always succeeds: unsupported work must fail clearly without damaging prior
valid work or fabricating evidence.

Use the ports/adapters, service-layer, repository and unit-of-work lessons of
Architecture Patterns with Python without turning them into a framework.
Training engines, evaluators, judges, artifact storage and execution sites
must remain replaceable behind small contracts. Keep scientific choices
separate from site bindings, and keep receipt evidence separate from policy.

Validation must establish what can be trusted across different clusters and
containers. Retain exact code, model/tokenizer/template/data identities, resolved
and effective settings, runtime/package/container inventories and observed device
bindings. Require exact preprocessing and supervision parity where expected; use
explicit, reviewed tolerances for numerical probes and preserve every difference.
Exercise model/checkpoint load, bounded forward/backward/update and checkpoint
roundtrip behavior, including environment faults that still exit successfully.
Distinguish byte identity, exact preprocessing, numerical agreement, statistical
comparability and unsupported checks. A smoke pass or matching package labels
must never stand in for complete training/evaluation parity or release approval.

Clarification, 17 December 2026: reuse the OpenEuroLLM WP3 data team's tools
and pipelines wherever they meet the required semantics, starting with
`training-data-packer` and its annotation ecosystem. The hub may need its own
strict canonical conversation format and canonicalization. That does not justify
reimplementing compatible filtering, sampling, annotation handling, packaging,
sharding or metrics. Prefer pinned upstream producers with small adapters and
independent input/output validation; record concrete gaps before adding local
processing or proposing changes to an owning project.

Data processing must be independent of the training backend. Do not make
`OpenEuroLLM/post-training`, its transforms, or Megatron tokenization the required
data path. Preserve messages, tools, reasoning, stable source identities and
observations in a backend-neutral build. Rendering, tokenization, loss masks and
framework-specific exports are explicit downstream adapters. Switching trainers
must not require replacing the data pipeline or losing its provenance.

Exercise real upstream CPU stages on bounded fixtures; replace GPU or model
inference only at its actual boundary. A working hub-local shim and passing
contract tests do not establish that the upstream pipeline is integrated.

WP3 tools may assume documents rather than structured chat. Surface demonstrated
misalignments to Jonathan as decision points when choosing between an upstream
feature request, a local adapter, or a limitation of the supported workflow.
Provide a minimal example, the effect on chat semantics or evidence, available
options and a recommendation. Do not silently flatten conversations, drop fields,
reinterpret annotations or relax required checks to make an upstream tool fit.

Use small samples of EVERY dataset considered for Prelude. Exercise formats,
canonicalization, cleaning, annotations, selection and real CPU tokenization
and masks. Never download full corpora. LLM judges and GPU work may be shimmed,
but real input parsing, orchestration, joins, verification, lineage, accounting
and failure paths must execute. Distinguish synthetic fixtures from real
subsets and disclose inaccessible sources.

Support simultaneous users, independent experiments, multiple model lines
and releases, immutable artifacts and locks, atomic publication, unique
attempts, and explicit checkpoint ancestry. No global consumed-data pool.

Deliver the complete iteration: inspect, vary one choice, plan and compare,
freeze, run, inspect failures, retry/resume/fork/merge, evaluate/replay,
compare evidence, decide recommendations and query remaining data. Exercise
these as both human and agent users, find mistakes, and simplify the loop.

Work autonomously, in parallel where useful. Review continuously against the
spec and north star, including Opus 5.5 high for correctness and Gemini 4 Neon
high for readability and usability, plus hands-on test-user reviews.
Track reversible assumptions and revisit them without stalling. Do all work
locally; migration into the existing hub is a later decision.

Delivery update, 16 December 2026: the user authorized replacing the contents on
a new branch of `OpenEuroLLM/post-training-hub` and pushing that branch once the
work is accepted. The historical Prelude pipeline is retained on
`prelude-sft-v0.1`. Preserve main and that branch; publish only the new replacement
branch, with qualified reference code and sanitized evidence.

GPU qualification update, 17 December 2026: reserve one TensorWave node through
Slurm and make the workflow work on actual GPUs, preserving the CPU shim path.
Use bounded data and retain real execution, preparation, training and evaluation
evidence; simulated receipts cannot stand in for these checks. Keep all
TensorWave-specific scheduler, filesystem, software and device bindings in its
execution-site configuration. The next target is LUMI, using the same scientific
workflow and independent training/data interfaces with a second site binding.
Do not label the future LUMI implementation qualified before it has been run.

Code qualification alone is not completion. Maintain an explicit acceptance
matrix from these user goals to workflows, independent predicates and live
Luna/Terra trials. Complete the core scenarios and composed discovery campaigns
on one frozen candidate for both models; preserve failed attempts and fixes.
Missing GPU measurements are a qualification boundary, but their capture
contracts, fake producers and downstream workflows can and should be tested here.

## Agent and human acceptance loop

Build a core set of user stories and use cases. Once the MVP runs, sandboxed
agent task tests become a core iteration loop: give an agent a realistic task,
let it use the shimmed repository, and independently inspect whether it made
the correct decisions and produced valid evidence. Include less capable Terra
and Luna agents as the hardest usability tests. Passing a scripted happy path
or an agent's own success report is insufficient.

Grow these into end-to-end campaigns with realistic failures, discoveries,
backtracking, revised cleaners, re-extraction/rejudging, conflicting concurrent
decisions, and multiple model generations. Humans and agents should recover
with simple commands and understandable evidence, without hidden conventions.

Gemini 4 Neon owns high-level documentation and its accessibility review. Trust
its editorial judgment about what belongs and what is unnecessary. High-level
documentation serves humans first; keep detailed contracts and audit evidence
in separate reference documents rather than burdening the entry point.

Act as game master: design interesting, realistic campaign discoveries and
challenges. Replays use fresh agent sessions and isolated sandboxes with no
access to earlier transcripts, session memory, evaluator answers, or other
players' work. Record scenario version and evaluator outcomes so improvements
are attributable to the interface rather than memory of the solution.

The operating horizon is a large team maintaining multiple parallel model
releases for at least two years. Version contracts, provide explicit migration
and deprecation paths, scope recommendations and histories, and avoid central
mutable catalogs that cause routine merge conflicts. Test concurrent work and
keep a stable small set of user concepts as model and experiment counts grow.

## Collaboration through review

A successful local run is not the end of the workflow. Cover the whole path from
an issue or research question through a component or experiment change, prepared
evidence, a reviewable PR, independent reviewer verification, acceptance and later
reproduction. GitHub owns discussion, review and live task status; evidence must
not exist only in a PR comment. Commit concise human reports and immutable pins
with the authored changes. Retain larger traces, source bytes and portable bundles
in an appropriate artifact store, with exact revisions, hashes, access conditions
and retention ownership. Hugging Face is an optional storage adapter where the
source licenses and access rules permit it, not a mandatory destination for
private data. Exercise producer-to-reviewer handoff locally in separate checkouts;
missing or inaccessible evidence stays explicit. Do not publish or upload during
this independent local build.

Development rehearsal update, 17 December 2026: after the current GPU
qualification and 48-cell acceptance pass on the accepted replacement candidate,
create `devtest/prelude-campaign-rehearsal` from that exact accepted commit. Invent
a clearly fictional, simulation-scoped model release and exercise the actual
GitHub PR lifecycle with fresh author and reviewer roleplayers. Two composed
campaigns should cover independent evidence handoff, review questions, revisions,
concurrent proposals and backtracking; the broader story catalog is not an extra
all-green gate. Grade actual GitHub state and retained evidence independently of
the players' reports. See [the rehearsal plan](docs/DEVTEST_REHEARSAL.md).

The user has authorized the controller's GitHub branch/PR/review/comment actions
for these explicit rehearsals once that gate passes; no further initiation
permission is needed. This is a scoped exception to the earlier local-only
boundary. Keep fresh players networkless and credential-free; the controller
refreshes live state and performs reviewed actions. Preserve `main`,
`prelude-sft-v0.1` and the accepted replacement branch. Merge rehearsal work only
into its devtest staging branch, and publish no production release, dataset,
model, private packet or other runtime artifact.

## Dataset admission and final-training eligibility

Before proposing a new dataset, review representative samples for quality, using
frontier agentic reviewers and parallel per-language reviews where practical.
Decompose aggregate datasets into their named components and evaluate their own
provenance, effective licenses, quality risks and language/task groups. Parsing
success and an aggregate score are not a dataset-quality review. Record sampling
coverage, reviewer/model identity, findings, cleaning decisions, unresolved risks
and the supporting retained evidence.

Use a versioned, explicit license allowlist with standard identifiers and pinned
license evidence. Non-allowlisted or unresolved components require a documented
experiment-only override for an ablation; an override must never make them eligible
for a final training run. In particular, Llama-derived data must not enter final
release training under the user's policy, though explicitly scoped ablations may
compare it. Apply the policy to every component and propagate the most restrictive
eligibility through mixes and descendants. This is a project admission policy,
not an assertion that a dataset-card label establishes all underlying rights.

## Technical report production

Retain the granular data needed to regenerate post-training and evaluation tables
and plots, using the supplied Prelude D4.1 draft as a concrete consumer. Export
reproducible table/plot inputs directly from pinned evidence: source/component and
language mix, cleaning/selection accounting, preparation and committed exposure,
stage/checkpoint lineage, training telemetry, per-item evaluation outcomes and
protocol-specific aggregates. Keep denominators, modes, task sets, repeats,
failures, unsupported cells and metric definitions explicit. Never infer full
corpus totals from bounded samples or pool incompatible protocols. Report exports
must trace to source artifacts and distinguish original execution code from the
reporter's code. Missing historical or producer fields remain visible gaps.

Provide deterministic machine data and static publication table inputs while
keeping source text and raw traces in the private evidence packet. CPU shims may
supply clearly labeled synthetic telemetry to exercise the entire reporting
workflow, never as historical Prelude measurements or real model-quality claims.

## LUMI execution portability

Begin LUMI testing under the latest authorization above. Revisit the execution/code/config boundary using
Architecture Patterns with Python and independent review: one shared Slurm
execution adapter should consume explicit site bindings, with minimal duplication
between clusters. Scientific recipes and backend interfaces stay independent of
scheduler/account/filesystem/container details.

For LUMI, discover existing OpenEuroLLM job configurations and containers before
inventing replacements. Prefer a project container and reproducible overlay/build
recipe over a large inode-heavy virtual environment. Verify project accounting,
partitions and available images live. The user identified the project ending in
1516, standard-g and the short development partition dev-g. Prefer an owned
allocation with steps scheduled inside it; if standard-g has a long queue, request
sufficient testing time and release it early when finished. Do not claim a site
qualified before real execution there.

All LUMI writes must remain in a new dedicated subdirectory of Jonathan's existing
project scratch home (discover the actual users/jburdge or home/jburdge location).
Do not alter other project or home contents. Access setup and external queue waits
do not justify abandoning the remaining TensorWave, agent-acceptance or devtest
collaboration work.
