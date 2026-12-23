# North star

**23 December scope correction:** most of our code belongs in this Hub, including
the checkpoint merger, experiment tooling, environment validation and reporting.
Use established native training, serving and evaluation commands. Keep necessary
backend fixes small and discuss them before implementation. The agreed
[validation scope](docs/VALIDATION_SCOPE.md) keeps qualification before training
while separating deeper investigations and later performance work. Preserve the
accumulated code and evidence; this decision does not imply that migration or
qualification is complete. External PRs, issues, comments, pushes and other writes
require Jonathan's explicit confirmation; existing Hub branch pushes remain authorized.

**22 December delivery focus:** enable another researcher to repeat the Prelude
SFT v3 and RL workflow on LUMI or TensorWave, with TRL as the current SFT path
and the Prelude Megatron fork as an explicit alternative. Finish this path before
expanding optional evaluation or tooling. Judge delivery by three outcomes:
reliable, predictable and reproducible execution; an approachable researcher
workflow; and rapid independent experiments with comparable results.

The acceptance exercise is to choose a pinned recipe and site, validate the
affected framework/model/environment combination, train, recover an interrupted
run, audit its export, continue into RL, and compare retained results. Historical
recipes, corrected repeats and short engineering checks must remain distinct.
Reuse valid evidence within its tested scope and rerun the affected checks when
inputs, runtime or parallelism change. Keep the normal launch and recovery path
short; detailed receipts support that path without becoming the user's workflow.

**22 December TensorWave priority:** while LUMI is unavailable, complete the
end-to-end Prelude path on TensorWave. Establish a baseline from Poro's retained
Prime-RL code, configuration and async execution before tuning Prelude's RL
environments. Pin the historical evidence and distinguish Poro's demonstrated
workload from the still-unqualified transfer to Prelude and TensorWave. Keep
hardware adaptations explicit and compare one material change at a time.

**RL context target: at least 32,768 tokens.** Shorter cases are smoke tests and
do not qualify the training pipeline. Preserve explicit historical per-arm
completion overrides; judge capacity must separately accommodate its tokenizer,
grading prompt and output. Do not silently reduce context to make a run fit.

**Current access: LUMI is closed/unavailable.** Do not attempt alternate login
hosts or launch work there. Continue TensorWave and local work; collect unknown
historical LUMI outcomes before retrying once legitimate access returns. The
20 December authorization below records the earlier allocation history.

**Live execution status, 20 December 2026: Jonathan explicitly resumed LUMI.**
The root agent coordinates site access and owns bounded allocations;
local implementation and review agents continue their assigned local work.
Jonathan requested a four-node, 48-hour `standard-g` development allocation on
20 December, with training, inference and optional judge steps scheduled inside
it. Keep role placement in execution bindings; finish and release the temporary
`dev-g` allocation during the transition. Refresh scheduler state before use.
Refresh live access, scheduler state, assets and runtime before new execution.
Cancelled LUMI allocations `24608588` (direct weight-gradient results recovered
and audited on 20 December) and `24590510` (incomplete trial) remain historical evidence;
process exit alone is not qualification. Archived execution permissions in
[`NORTH_STAR_HISTORY_20261220.md`](NORTH_STAR_HISTORY_20261220.md) and
[`docs/PROGRESS_REVIEW_HISTORY_20261220.md`](docs/PROGRESS_REVIEW_HISTORY_20261220.md)
do not override current instructions.

## Mission, horizon, and architecture

Build a corrected, usable post-training hub with Prelude as the first campaign,
following the revised 17 December 2026 design proposal plus an independent
execution-environment layer across clusters. Learn from real
`OpenEuroLLM/post-training-hub` incidents instead of copying its accumulated
structure, working toward an end-to-end MVP where rollout phases are guidance
rather than delivery gates. Design for a large team maintaining parallel model
releases for at least two years: version contracts with explicit migration and
deprecation paths, scope recommendations and histories, avoid central mutable
catalogs that cause routine merge conflicts, test concurrent work, and preserve
a small stable set of user concepts as model counts grow
([`docs/OPERATIONS.md`](docs/OPERATIONS.md), [`docs/SPEC.md`](docs/SPEC.md)).

The Hub owns our T4.6 experiment tooling: configuration, orchestration,
canonicalization, checkpoint merging, qualification and reporting. Reuse native
data, training, serving, conversion and evaluation implementations through their
existing interfaces. Keep model, optimizer and kernel changes with their native
owners when a demonstrated fix is necessary; project tooling need not be added
to those repositories. Keep local patches explicit and pinned, and record
confirmed limitations with reproducible evidence in
[`docs/UPSTREAM_GAPS.md`](docs/UPSTREAM_GAPS.md). Use small pure functions,
explicit ports, and replaceable filesystem, subprocess, training, and
evaluation adapters (*Architecture Patterns with Python*) with no central
service, workflow framework, hidden shell defaults, or deep inheritance. Keep
scientific recipes separate from cluster bindings and receipts separate from
policy, using one shared Slurm adapter across clusters. Support simultaneous
users, immutable artifacts and locks, atomic publication, unique attempts, and
explicit checkpoint ancestry with no global consumed-data pool. Shims must
cross the same boundary and emit the same evidence as real adapters with
`simulation: true` permanently visible; never turn unknown into success or
simulated lineage into real evidence.

Keep the recipe, native deployment profile and site binding distinct without
adding another training language. A trainer is one distributed job; serving
replicas and GPU counts have native meanings. Offer a few explicit layouts for
single-node validation, separated roles and later scale, with hardware-specific
parallelism visible and qualified. A smaller validation recipe is a deliberate
experiment; placement never silently changes science to fit memory. Show users
one concise resolved plan, and leave unsupported layouts visibly unsupported.

## Active training, RL, and framework direction

**20 December priority: make BF16 RL work correctly.** Jonathan explicitly
rejected FP32 as the practical pipeline. Keep FP32 only as a numerical reference;
its passing probes do not satisfy deployment acceptance. Prioritize diagnosis
and native fixes for BF16 trainer/sampler disagreement, including custom kernels
when justified. Preserve the original thresholds and failed evidence, then
qualify fixed scores, changed-checkpoint reloads and rollouts before training
and performance claims. Do not spend the current allocation on the planned
FP32 postrun evaluation; preserve its completed work and use GPU time for BF16.

Deliver working end-to-end SFT and RL pipelines—real-data preparation, native
SFT, periodic/final inference export, evaluation/scoring, Prime-RL
rollout/reward/update/export, trainer/sampler parity, and reevaluation—on
TensorWave and LUMI. Preserve
the two-node/64K qualification, measure real Prelude 9B/64K fit and performance
using the proposed ZeRO-3 profile alongside native distributed alternatives to
FSDP on the same bounded workload (treating context or strategy changes as
explicit experiments), and verify recovered historical LUMI Prime-RL baselines
as evidence for their own versions only. Reuse existing OpenEuroLLM configs and container recipes first during local
preparation. During resumed LUMI work, verify the site's project
containers (project ending in `1516`, `standard-g`
and `dev-g`), prefer project containers with reproducible overlays over
inode-heavy virtual environments, use centrally owned bounded allocations
released when their planned use ends, write only inside a dedicated subdirectory of Jonathan's
project scratch home, and never claim qualification before actual site
execution.

**TRL remains the current SFT implementation** and getting it working reliably
has priority. Implement and benchmark Megatron as an alternative; adopting
Megatron for SFT is a separate team decision, not an approved replacement.
Identify each implementation explicitly, including `megatron-prelude` and future
model-specific forks. Pin the repository, revision, vendor patches, container and
converter rather than treating all Megatron implementations as interchangeable.
Inspect the LumiOpen Poro 3 branch for assistant-masking fixes, and verify
exact token IDs, shifted labels, assistant/EOS/tool supervision, padding,
packing boundaries, and loss normalization before interpreting speed—recording
unresolved scientific differences explicitly rather than silently altering
supervision. Separate like-for-like benchmarks from tuned runs with full
context, batch, token, device, memory, and timing scope; a TRL capacity test or
cross-container numerical probe never substitutes for a TRL–Megatron comparison.

Qualify packed-document attention isolation separately from assistant loss masks.
Use native multi-document perturbation tests: changing document A must preserve
document B's forward scores and B-only gradients, with exact position resets,
shifted-label/EOS boundaries and zero cross-document supervision. Include physical
padding and CP/PP variants, inspect boundary metadata at every pipeline stage
and tensor-parallel rank, and require a negative control that detects deliberately removed isolation.
Single-span controls cannot qualify packing. Keep generalized packing unsupported
until the actual model/backend and layout pass. Record metadata omissions and
numerical failures as distinct outcomes. The Hub owns qualification drivers and
records their scope; native routines supply model execution and necessary hooks.

For Prelude and Ditty, prefer the model's actual pretraining codebase, container
and shared kernels as the post-training reuse baseline. Refresh and pin the
observed model-specific repositories, commits, image bytes and kernel builds;
names or newer staging images do not establish that baseline. Discuss necessary
native fixes before implementation; publishing them requires Jonathan's confirmation.
Keep necessary deviations minimal, with
an explicit rationale and their own validation. This direction preserves the
current TRL SFT decision and does not qualify an untested runtime combination.

**Prefer pipeline parallelism 1 for Prelude training.** Jonathan explicitly
prefers avoiding pipeline parallelism where practical and benchmarking before
selecting the final layout. PP4 is a bounded middle-stage correctness regression,
not the selected training configuration or a useful throughput baseline with one
microbatch. Prioritize PP1 candidates with explicit tensor/context parallelism,
optimizer sharding and recomputation as supported. Qualify the actual candidate
before comparing throughput, memory and capacity at matched model, context,
effective batch and supervision settings. Keep unsupported layouts visible;
use measured capacity and performance to justify any later PP choice. This
preference applies to the current TRL path and the Megatron alternative without
changing the team decision about framework adoption.

**Validate the pretraining-to-SFT handoff and training conventions across actual
frameworks** ([`docs/SPEC.md`](docs/SPEC.md) §0). Identify the source
checkpoint, converter, and configuration; verify converted weights,
architecture, RoPE, normalization, and numerical settings; and compare
identical token IDs, positions, and attention boundaries through source and
destination forwards before any update. Separately verify tokenizer, chat
rendering, assistant/EOS/tool supervision, stop/padding behavior (including
against actual RL sequences), and training loss. Equal JSON or rendered text
does not prove equal computation, and configuring Megatron from an HF export
does not reconstruct a historical pretraining runtime. Record invariants,
tolerances, historical-source gaps, and proposed fixes separately; changing a
released checkpoint's semantics is an explicit experiment, never a silent
metadata repair, and a failed numerical smoke gate does not prove the cause of
historical RL outcomes.

Audit checkpoint exports against the resolved saved source configuration, with
regression tests for RMSNorm epsilon, architecture, RoPE and vocabulary changes.
HF templates and loader defaults cannot stand in for missing source metadata.
Keep configuration preservation separate from tensor and numerical validation;
an auditor reports discrepancies and never silently repairs the export.

Remove tiny prototype file, row, and output caps from actual training paths
while keeping bounded test fixtures and explicit sampling choices. Stream data
and evidence with explicit scientific settings and site-owned budgets,
maintaining the real-scale Prelude Stage 1 SFT candidate
(`models/prelude/next/sft/prelude-v01-scale/`) with missing assets, scientific
changes, and unqualified runtime choices kept visible. Preserve the backported
Prelude v0.1 / SFT v3 and RLVR ancestry—Run 1, Run 2, and every Run 3 variant
including abandoned or faulty branches—under
[`models/prelude/v0.1/`](models/prelude/v0.1/README.md), keeping historical
gaps distinct from new experiments and prioritizing the final Prime-RL
configuration and key ancestry over maintaining every intermediate exploratory
config. Explore Baseten Nibbling RL starting from released Prelude v0.1 against
retained Prelude RL comparators on shared held-out evaluations, preferring
Prime-RL where supported and keeping unsupported trainer, teacher, environment,
and hardware features explicit.

## User experience, data, and technical reporting

Use GitHub issues for open research questions, follow-up work and live status.
Do not keep a parallel Markdown backlog. Git retains scientific configurations,
settled decisions and reproducible evidence linked to the relevant issue or PR.

Keep the everyday SFT loop simple: **edit a run → run it → inspect or resume
its attempt** (`./hub sft run`, `status`, `resume`, `finish`), keeping
`check/prepare/collect` as advanced interfaces and cluster setup/allocations
separate ([`docs/SPEC.md`](docs/SPEC.md) §0). Default new runs live in
`models/<line>/<release>/sft/<run>/` (with native Prime-RL configs remaining
independently usable); optional Markdown campaign notes link runs, explicit
checkpoints, evidence, and decisions without overrides, auto-latest selection,
or altering standalone resume inputs, while leaving historical paths and
`campaign` commands usable. Name new internal experiments with UTC dates plus
descriptive tags (`2026-12-18-nibble-rl`), keep public release versions (`v0.1`)
independent, and retain historical aliases (`SFT v3`, `RL Run 3`) alongside
immutable checkpoint ancestry. The human front door centers on
[`models/prelude/next/`](models/prelude/next/README.md) with CPU fixtures
separate. The primary agent plans and integrates, Sol implements, and only actual
Opus 5.5 high reviews current correctness, documentation and accessibility.
Preserve historical Gemini 4 Neon documentation and accessibility reviews with
their attribution, and record current review findings and dispositions in
[`docs/REVIEWS.md`](docs/REVIEWS.md).

Keep data processing backend-neutral—never make `OpenEuroLLM/post-training`
transforms or Megatron tokenization the required data path—preserving messages,
tools, reasoning, stable identities, and observations upstream of framework
adapters ([`docs/SPEC.md`](docs/SPEC.md) §3). Reuse WP3 tools
(`training-data-packer` and annotations) through pinned adapters with real
upstream CPU stages and independent validation, shimming only GPU or model
inference at its boundary ([`docs/SPEC.md`](docs/SPEC.md) §14 W01). Surface
document-vs-chat misalignments to Jonathan as explicit decision points rather
than silently flattening conversations or dropping checks. Inventory every
considered Prelude dataset and exercise bounded real samples (never download
full corpora), distinguishing synthetic fixtures and disclosing unavailable
sources. Before proposing a dataset, run frontier agentic quality reviews by
named component and language, enforce the versioned license allowlist, keep
experiment-only overrides ineligible for final training, exclude Llama-derived
data from final release training (scoped ablations permitted), and propagate
the most restrictive eligibility through mixes and checkpoint descendants
([`docs/SPEC.md`](docs/SPEC.md) §10). Retain granular pinned evidence to
regenerate Prelude D4.1 tables and plots deterministically with explicit
denominators, protocols, and gaps while keeping raw text and traces private
([`docs/SPEC.md`](docs/SPEC.md) §11, §13).

## Qualification, evaluation, acceptance, and collaboration

Canonical evaluation belongs to `oellm-eval` and Taskboard #464, with runnable
adapters across matrix slots, fixed shared development subsets separate from
held-out evidence, separately named/versioned original versus proposed
policies (implementation is not consortium adoption), and retained raw per-item
outputs, failures, and budgets ([`docs/SPEC.md`](docs/SPEC.md) §6). Track
released-checkpoint QA—config/RoPE, Transformers 4/5, tokenizer/GGUF,
LICENSE/model-card hygiene, and configurable behavior/identity probes—as open
requirements until passing validators and receipts exist
([`docs/SPEC.md`](docs/SPEC.md) §0). Scope environment qualification manifests
to framework, explicit internal architecture, runtime/container/overlays/drivers,
cluster, and effective settings—separating tested checkpoints from reviewed
architecture reuse and operational settings from material numerical keys—so CI
warns on declared coverage without blocking exploratory authoring while
launch-time checks detect actual runtime drift
([`docs/SPEC.md`](docs/SPEC.md) §4 P08). Keep RL trainer/sampler parity in
reusable environment verification across actual paths (fixed continuations,
varied rollout cohort, post-update check, scoped tolerances, per-token
evidence), where CPU fixtures test contracts only and GPU runs qualify GPU
parity ([`docs/SPEC.md`](docs/SPEC.md) §5 T08).

Turn confirmed numerical failures into reusable native regression probes.
While debugging, check the owning upstream's issues, commits and release notes
for related fixes. Compare candidates with the exact loaded source and build;
retain their links and distinguish a matching symptom from a reproduced fix.
Prefer a controlled test of an applicable upstream correction before building
a local replacement.
For environment upgrades, run cheap operator checks first—including exact
causal-attention and gradient identities—then the relevant full-model, reload
and rollout checks. Bind results to actually loaded providers, compiler/build
identity where available, hardware, framework and effective numerical settings.
A new container, dependency, driver or kernel build does not inherit an old
numerical pass merely because its configuration has the same name. Keep this
routine for users; the Hub summarizes coverage and evidence while native tools
own the calculations.
Use the same checks as a preflight before serious RL at scale, with a concise
result showing passed checks, missing coverage and required reruns. Reuse prior
qualification only within its explicit model/runtime/deployment scope; an
operator pass alone cannot qualify a larger or different training layout.

Record the effective host/runtime stack on participating workers: OS/kernel,
GPU driver, loaded GPU and communication libraries, Slingshot/CXI transport,
topology and observable firmware. Separate diagnostic inventory from versioned
qualification policy; unavailable facts stay unknown. Validate January 2027
LUMI containers on the current host before repeating qualification after the
host upgrade. Investigate RCCL tuner as an explicit off/on performance experiment
with the loaded plugin and collective workload identified; keep the baseline
unchanged until evidence supports a choice.

Code tests alone are not completion. Maintain 100% first-party Python statement
and branch coverage with contract traceability in
[`docs/TEST_MATRIX.md`](docs/TEST_MATRIX.md), plus an acceptance matrix of
fresh, isolated, memoryless Terra and Luna trials (including failures,
backtracking, and recovery) graded independently of self-reports. Exercise the
full PR and independent-verification handoff locally
([`docs/COLLABORATION.md`](docs/COLLABORATION.md),
[`docs/SPEC.md`](docs/SPEC.md) §9): GitHub owns discussion and live status, Git
retains concise reports and pins, and full packets stay private/local (Hugging
Face is an optional adapter where permitted). Push incremental tested slices to
`codex/prelude-reference-hub` (development checkpoints do not imply final
acceptance), preserve `main` and `prelude-sft-v0.1`, and publish no models,
datasets, or private artifacts. Only after the current GPU qualification and 48-cell
acceptance pass on the accepted replacement candidate, run the scoped
fictional-release PR lifecycle on `devtest/prelude-campaign-rehearsal`
([`docs/DEVTEST_REHEARSAL.md`](docs/DEVTEST_REHEARSAL.md); controller runs
GitHub actions while players remain networkless and credential-free, merging
only into devtest).
