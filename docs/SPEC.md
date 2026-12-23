# Post-training hub specification, version 2

This document makes the revised 17 December 2026 design concrete, subject to the
[23 December scope decision](VALIDATION_SCOPE.md). The Hub owns project-specific
experiment tooling, including orchestration, canonicalization, checkpoint merging,
validation, comparisons and reporting. It reuses native training, serving,
conversion and evaluation through established commands and configuration formats.
Native changes are reserved for demonstrated bugs or necessary observation hooks.
The implementation includes CPU fixtures and qualified
single-device GPU diagnostics; these do not by themselves qualify real releases.
Simulated artifacts carry `simulation: true` through all descendants.

The detailed interfaces below describe retained implementations and evidence.
They do not require moving new project tooling into native repositories or making
every diagnostic a launch gate. Existing code and evidence remain preserved while
the active workflow is simplified. External publication requires explicit user
confirmation as recorded in `AGENTS.md`.

## 0. Independent runs, campaign context and domain ownership

The default new SFT entry point is
`models/<line>/<release>/sft/<run>/run.yaml`. The Prelude example is
`models/prelude/next/sft/baseline/`. Its version 1 `sft_run` descriptor requires
`schema_version`, `kind`, `name`, `model`, `owner` and `native_config`. The model
reference uses the existing model/tokenizer/template pin document; the owner
identifies the native repository and immutable revision. Both file references
must resolve inside this run directory. Native science stays in native YAML.

Versions 1 and 2 also accept optional `implementation: post-training-trl`
(the unchanged default) or `implementation: megatron-prelude`. This additive
selector changes no required fields or existing receipt format; it requires no
new schema version. Each name selects a specific native adapter and immutable
owner, never all forks of a framework. The reviewed Megatron adapter is available
through public preparation and execution for explicit exploration, with
`preparation_supported: true`, `runtime_qualified: false` and
`release_eligible: false`. Actual adapter GPU runtime qualification remains open.
The adapter uses existing binding schema 2 and the shared site
container boundary, verifies every native row against common canonical evidence,
and requires native process/terminal/export evidence. It cannot fall back to TRL or claim
execution support from the retained diagnostic controls. See
[SFT implementation identities and capability limits](SFT_IMPLEMENTATIONS.md).

Schema 2 additionally requires a confined authored `source` reference. Its
`conversation_source` schema 1 declares an adapter, explicit column mappings and
optional distinct retained-metadata `identity_fields`. Native input mappings
cannot omit fields. Source namespaces preserve original locator keys.
Preparation streams `source-policy.json`, `source-records.jsonl` (raw/canonical
identities, metadata, languages and half-open example ranges), and
`source-provenance.json` (content pins, row count, `admission: not_assessed`).
Collection validates and retains all three. The native preparation-reference
schema 2 stays unchanged. Source choices join authored snapshots and resume
identity; site bindings supply paths. Parsing success grants no dataset admission
and never repairs ambiguous tool associations. See [source authoring](SOURCE_INTERFACE.md).

New internal runs use a UTC date and descriptive tags in their name, such as
`2026-12-18-nibble-rl`. Public release versions independently identify released
artifacts. Preserve historical aliases; dates order browsing but do not establish
checkpoint ancestry. New executions of unchanged science remain attempts of the
same run; changing science creates a separately named run.

The everyday command is `./hub sft run RUN --bindings PROFILE --data JSONL
--allocation JOB_ID`. A run directory or its `run.yaml` is accepted. The service
creates an independent attempt below the bound output root and sequences native
preparation, exact launch, terminal observation and collection. An existing owned
Slurm allocation is required; this command does not acquire resources. The native
TRL trainer owns its container/distributed launch; the Megatron adapter
uses the shared Site container boundary while its native worker owns Torchrun.
Containerized preparation and collection use separate steps. Training receives
exactly one container wrapper. Model/site bindings remain the existing version 2 schema.

N07: every attempt retains frozen worker source, authored science (snapshotted
during native preparation), resolved asset/site bindings, submission facts, live
log paths, process receipt, original scheduler-step identity and collection.
Keep authored files fixed until preparation completes. Unknown or missing process
evidence must not become completion. Content pins and cross-record checks detect
changed retained evidence; they are not third-party execution attestation.

For multi-node Megatron training, the same Slurm adapter starts one native
container worker per selected node. Native preparation validates explicit
TP/PP/CP and batch settings against the bound device world and records derived
DP and accumulation. Participants use the actual step's rank-zero hostname and
bound port, with rendezvous bounded by site wall time. Collection joins every
native participant to the shared worker-step and terminal evidence; missing,
failed, cancelled or changed followers cannot establish success. Preparation and
collection remain one-node operations. Existing frozen one-node attempts retain
their original workers and evidence contract. Layout changes require separate
numerical and GPU qualification; vocabulary padding and native resume remain
unsupported.

N08: `sft status ATTEMPT` is a read-only saved-result query, checking metadata
identity without rereading dataset payloads. Its result declares
`verification: metadata`; execution boundaries perform full payload checks.
`sft finish ATTEMPT --allocation JOB_ID`
retries observation of the original step and collection using a current allocation;
it never submits training. A hard-killed controller without a persisted wait
receipt needs manual inspection and remains unsupported for automatic recovery.
`sft resume ATTEMPT --allocation JOB_ID` requires a collected unfinished parent,
creates a fresh attempt, and uses the parent's frozen science, source, assets and
site. Changing science or data requires a new run. Ctrl-C cancels only the owned
step, then observes and collects; it does not cancel the containing allocation.
Concurrent controllers cannot own one attempt.

For an operational collection recovery, `sft finish ATTEMPT --allocation JOB_ID
--collection-site PROFILE` accepts the existing native `{container, slurm}` site
schema for the new collection worker only. The original attempt, site, bindings,
handoff, native interpreter and frozen worker source remain authoritative. The
container image must have identical bytes; all container fields except `image`
and `env_file` must match, including the exact bind list. The worker sources a
retained snapshot of the explicitly selected environment. Each fresh worker
directory retains both environments, profile bytes, original/selected/effective
site identities, explicit configuration differences, content pins and its actual
submission and execution receipts. Only `account`, `partition`, `qos`, `mem`,
`wall_time` and `cpus_per_task` may differ within Slurm settings. Collection always
uses one node and one device; the receipt separately records the resolved worker
Site identity and resources and checks them against the actual submission.
Both retained environments use mode 0600. The receipt binds its exact worker
request and collection output. Completed result/status includes `collection_site`
with the receipt path/pin, effective profile identity and pinned worker records;
saved status verifies this metadata without rereading runtime inputs.
Original native site checks still apply;
profile, environment, image, snapshot and original evidence drift before or after
the worker prevents completion. Review the complete environment change: recording
it does not establish numerical equivalence or qualify a new runtime. Failed
worker and collection directories remain intact. Without this option, finish is
unchanged; an already collected attempt returns its saved status without reading
an unused override or submitting work.

The checkout `./hub` requires only Python 3.11+ stdlib for these commands when
private bindings/site documents use JSON. Native workers parse scientific YAML
inside the configured container. The installed full CLI retains YAML support.
The controller provisionally routes from exactly one native owner binding
key. The configured worker resolves YAML authoring, validates exact implementation
ownership and requires the selected implementation to match that route before any
authored snapshot or native preparation. Missing or ambiguous owner binding keys
fail before attempt creation; the worker checks checkout availability, and
mismatched authoring remains a failed worker attempt.
Run/resume/finish exit 0 only for completed training, 1 for a collected unfinished
outcome, and 2 for operational errors. Status exits 0 for a successful query even
when training failed. With `--json`, stdout holds one result and stderr progress.

`hub sft check RUN` checks references and pins without runtime state. `hub sft
prepare RUN --bindings FILE --output NEW_DIRECTORY` calls the same preparation
service as the existing campaign command; the owning producer validates native
settings. `hub sft collect HANDOFF --output NEW_DIRECTORY` uses the existing
collector and accepts its optional `--execution-receipt FILE`. These commands
do not require a campaign, evaluation proposal, ablation plan or release plan.
Preparation retains the qualification boundaries below; small test fixtures do
not impose input-size or row-count quotas on the native training path.
The existing version 2 handoff wire format remains readable by both collectors.

N11: optional `sft communication run HANDOFF --output CHECK --allocation JOB_ID`
accepts an existing schema-2 `megatron-prelude` handoff and a fresh, disjoint check
directory. It authenticates the original preparation, source, interpreter, parent,
site, image and environment; the handoff and training slot remain unchanged. The
separately pinned native communication source owns prepare/launch/collect, layout
support, synthetic payload verification and library/monitor observations. The
shared Site/Slurm adapter owns container and step execution for both single-node
and multinode layouts. Native unsupported reasons and report statuses remain
visible; collector process exit zero alone is not a pass.

`sft communication status CHECK` reads small retained metadata without locks,
site access or large input hashing. `finish CHECK --allocation JOB_ID` verifies
frozen inputs and the original step, retries accounting on the original allocation
and collects in a fresh directory on the supplied owned allocation. It never
launches ranks; a new rank launch requires a fresh CHECK. Earlier reports remain
retained. Missing process evidence after controller death requires manual
inspection. Unknown lineage stays null, distinct from execution simulation.
Requested monitor settings are not observed selection or activation. A passed
communication result makes no model, runtime, numerical parity, performance or
release qualification claim. See [the optional guide](SFT_COMMUNICATION.md).

N09: native preparation streams UTF-8 JSONL without a fixed file-size or row
ceiling. Canonicalization preserves whole-stream row positions and checks source
ID uniqueness with a disk-backed index. Schema-2 preparation references retain
per-example JSONL bytes, byte count/hash, example count and the existing aggregate
receipt; their array digests match the materialized reader. The native consumer
compares exact sequence/mask multiplicities in a disk-backed multiset and checks
every collator output before updates. Packed boundaries remain explicit. Legacy
inline references remain readable. A record longer than the scientific context
setting requires an explicit data-policy decision; it is never silently truncated
to make the reference match. Memory scales with the current conversation/example,
tokenizer and fixed database cache rather than the complete dataset.

N10: training collection schema 2 removes arbitrary output-count/byte cutoffs and
retains complete control files, including failed or malformed evidence. Trainer
history is streamed into a count/final-entry summary; `trainer_state_file` pins
the full raw state relative to its originating collection. No raw history is lost
when it leaves the inline checkpoint summary. Evaluation accepts schemas 1 and 2
and streams sample/CSV records. Retained copies are independently checked before
publication, including valid empty logs. Dataset-sized metadata maps and a single
very large record still have memory costs; these are not unbounded-memory claims.
Prepare/train/collect use the explicit site wall-time budget; the hub adds no
five-/ten-minute or 24-hour ceiling. Scheduler policy remains authoritative.

N06: standalone preparation pins the descriptor, model document and native config,
plus the same actual input, producer, patch and site identities as campaign-based
preparation. It retains strict authored-byte matching on resume. External
campaign notes cannot change these pins or block an otherwise valid continuation.
Changing a pinned input requires a new run; copying a directory and preparing it
fresh does not silently resume the original run. Cross-entrypoint resume is not
supported: preserve the original handoff and its authored entry point.

A run is an independently usable scientific configuration and chosen inputs; an
attempt is one execution of that run. Prime-RL's native component preparer owns
its standalone trainer/orchestrator configs and bindings. Evaluation may consume
any explicitly selected, identified checkpoint. Campaign notes may link these
runs, selected checkpoints, evidence and decisions after the choices are known.
There is no new executable composition schema or campaign-level override layer.
Native components and artifact contracts remain the integration boundary, as in
the small services/adapters approach of *Architecture Patterns with Python*.

Keep three concerns separate: the portable native recipe owns science and exact
inputs; a small deployment profile selects native roles and an explicit numerical
layout; site bindings provide hardware placement, runtime, paths and resource
budgets. Reuse native fields and flat presets, without a generic Hub training or
deployment language. One trainer job may span many ranks; a serving replica may
span several GPUs, and neither implies native DP or API counts. Native validators
own those relationships. Single-node validation uses explicitly bounded science;
a minimal deployment with a trainer, policy service and required judge needs
native lifecycle support, as do larger layouts. Accelerator memory and host RAM
constrain placement, not the recipe: never silently change context, batch, dtype,
offload, judge or parallelism to fit. Retain and qualify material effective-layout
and runtime changes; config checks alone prove neither memory fit nor numerics.
The combined schema-1 prepared-run route does not support separate-host roles,
multi-node completion or a managed judge. P06 separately describes Hub support
for an executable native schema-2 component layout; that layout remains
runtime-unqualified.

Prime-RL's optional combined preparer uses native `RLConfig` with a separate
native site preset and complete-string path bindings. It does not introduce a
hub training schema or scheduler controller. Site fields cannot replace authored
values; native setup that rewrites an explicit setting fails before preparation.
The fresh bundle retains authored, submitted and effective configurations with
`handoff.json` written last. Preparation is configuration-only: it opens no model
or data assets and launches no processes. Prepared files stay unchanged; native
launch writes runtime outputs under the bundle's `run/` directory.
Failed or superseded bundles remain alongside a newly prepared attempt. Review
names the selected bundle explicitly rather than choosing the newest directory.
See the [native combined interface](../integrations/prime-rl/COMBINED_PREPARATION.md).

Cross-stage links must name an explicit input artifact, including its format and
content identity. A run label, local path or global step does not identify model
bytes. Prime-RL training-state checkpoints and its HF inference-weight exports
are different artifacts; evaluators consume an identified supported inference
export. Combining evaluation routes for one candidate must preserve and match
that checkpoint identity across every component, even when their benchmark
slots are disjoint. Declared HTTP serving identity remains distinct from local
byte verification or evidence that those weights were actually served.

The existing `models/<line>/<release>/campaign.yaml` entry point remains supported.
The maintained Prelude proposal is `models/prelude/next/`. It names model, data, native training,
evaluation, experiment and release files explicitly. Scientific choices live
there; local paths and cluster settings are separate bindings. Native training
settings stay in the owning engine's format rather than a second hub training
language. The SFT canonicalizer, checkpoint merger and qualification tooling
belong in the Hub; no separate domain repository is required for them.

`hub campaign check CAMPAIGN` resolves the authored files without running or
downloading anything. It reports domain owners, immutable references and open
bindings. A syntactically valid proposal is not an approved dataset, launch,
canonical comparison or release. `hub campaign prepare CAMPAIGN --bindings FILE
--output NEW_DIRECTORY` prepares a bounded local-data configuration handoff to
the pinned `OpenEuroLLM/post-training` checkout. Preparation is explicit and
never submits a job. It verifies supported local inputs and retains their
identities, leaving runtime verification and the existing execution-site layer
separate. Native input path hashes alone do not authenticate upstream model
provenance or satisfy dataset admission.

The current native handoff uses version 2 training plans and bindings. A plan
points to a standalone producer-native YAML file; bindings supply local assets
and the site's container/Slurm settings. The adapter exports the pinned clean
producer source, applies its explicitly retained integration patch, and invokes
the producer's `prepare_run.py` check and preparation. The native producer owns
configuration validation, code freezing, container invocation and distributed
launch. The execution adapter owns allocation and one outer `srun` step. There
must be exactly one container/distributed launcher in the resulting command.
Existing version 1 handoffs remain readable.

Native handoff contracts:

- N01: retain upstream revision, patch bytes, exported source, local input
  identities, native preparation result and every launch/configuration file.
  Reject authored settings that would be silently replaced by adapter fields.
- N02: one run lock protects preparation, the entire worker lifetime and
  collection. Independent attempts retain distinct launch files and execution
  directories. Two continuations must not write the same run concurrently.
  Shared-filesystem lock behavior requires a site qualification.
- N03: scientific settings stay in native YAML; machine paths and scheduler,
  container and device settings stay in site bindings. The supported native
  adapter accepts explicit node and GPU counts; this is a capability boundary,
  not evidence that every distributed strategy or site is qualified.
- N04: the producer verifies the prepared token/label reference through its
  actual training dataset and collator before updates, including supported
  packing. A tokenizer-only agreement does not establish trainer supervision.
- N05: fresh and resumed attempts are explicit. Collection retains failure and
  process evidence; increasing checkpoint counters alone does not prove native
  optimizer, scheduler or sampler restoration.

See [native integration](NATIVE_INTEGRATION.md) for the executable interface and
[upstream gaps](UPSTREAM_GAPS.md) for temporary producer changes and ownership.

`hub campaign collect HANDOFF --output NEW_DIRECTORY` collects native outputs
after the worker exits. It verifies the immutable handoff and run ownership,
holds the launcher's run lock, retains bounded controls, inventories weights
without loading/copying them, and publishes a new atomic report. Completion
requires consistent native settings, final-step checkpoint files, metrics and
bound process-exit evidence. Missing evidence remains partial or unknown;
checkpoint counters do not establish row consumption or full-state resume.

`hub campaign collect-eval TRAINING_COLLECTION --checkpoint RELATIVE_PATH
--attempt DIRECTORY --request FILE --output NEW_DIRECTORY` retains a bounded
native `oellm-eval` report. The separately authored request pins expected leaf
tasks and the selected checkpoint. Scheduled jobs, raw results, sample IDs/counts
and derived metrics must agree; exit zero alone never establishes completion.
The importer preserves failed/incomplete attempts and keeps runtime, actual
checkpoint use, dataset population identity and canonical-policy qualification
unknown or false. It does not manufacture an existing Hub `eval_bundle`.

`kind: historical_campaign` records an archived campaign with pinned local files,
an immutable source repository revision, ordered stage ancestry, observed counts
and merge weights. `campaign check` verifies those structural/file bindings;
it does not validate every native setting or authenticate original execution.
`campaign prepare` rejects this kind rather than silently converting an old
distributed run to the supported bounded profile. Prelude v0.1's native configs
retain the executed scientific fields; local paths and execution settings are
separate, unbound requirements. Historical report inputs remain historical.

`hub merge-checkpoints --component PATH WEIGHT ... --output NEW_DIRECTORY`
merges two or more compatible local BF16 inference exports on Linux CPU.
Explicit positive weights sum to one; ordered FP32 accumulation produces BF16
output. Full config equality, matching tokenizer/template/generation sidecars,
finite tensors, unchanged inputs and atomic no-clobber publication are required.
The manifest retains input and output inventories. Compatibility does not establish
campaign ancestry, model quality or release eligibility. See the
[merger guide](CHECKPOINT_MERGING.md) and
[CPU review](reviews/hub-checkpoint-merge-20261223.json).

The judge experiment in this model home is an authored proposal, not a reference
`experiment` artifact accepted by `hub freeze`. The existing fixture/GPU evidence
flow below remains available while the real domain bridges are qualified.
Never remove simulation markers or reuse diagnostic decisions as production
recommendations to bridge this gap.

Canonical evaluation belongs to `OpenEuroLLM/oellm-eval` and the consortium policy
tracked in Taskboard #464. The current policy discussion is not an adopted frozen
suite. A campaign must pin its selected protocol and capture submitted, resolved
and runtime-effective settings before making selection claims. The local greedy
GPU screen tests execution and receipt contracts only.

Released-checkpoint QA must verify weight/config and RoPE consistency, declared
Transformers 4/5 compatibility, tokenizer and GGUF conversion, LICENSE/model-card
hygiene, and configurable mode, language, tool and identity probes. Each requires
retained evidence and a policy-defined pass/warn disposition. The model home's
`release/requirements.yaml` records these requirements; it is not an implemented
release validator or an approval receipt.

### Pretraining-to-SFT framework validation

TRL remains the current SFT implementation. Megatron is an alternative under
implementation and comparison; framework adoption requires a separate team
decision. Validation of the handoff applies to both paths.

Framework identity includes the logical implementation (for example
`post-training-trl` or `megatron-prelude`), owning repository and revision,
effective vendor/patch content, container and converter. Future forks receive
distinct identities. Choosing a framework must not silently change supervision,
precision, context or batch settings; unsupported combinations remain explicit.

For Prelude and Ditty, prefer reuse of each model's observed pretraining
implementation and runtime. Record the model-specific repository/fork, immutable
source and patch revisions, container byte identity and shared-kernel provider
and build pins from actual pretraining evidence. A latest tag or newer staging
image is not a substitute. Reuse available native fixes. Discuss new native changes
before implementation and obtain Jonathan's confirmation before publishing them.
Any necessary deviation records the baseline, exact delta, rationale and
validation for the intended post-training workload. Missing identity or
validation remains unknown. This preference neither changes the TRL SFT decision
above nor grants qualification or authorizes a wholesale runtime migration.

A handoff comparison identifies the source checkpoint and its recorded training
configuration, converter revision and options, destination checkpoint and runtime,
and the exact probe cohort. Verify weight conversion and numerical configuration
separately: byte-exact weights cannot compensate for changed normalization,
RoPE, vocabulary or architectural semantics. An intentional change produces an
explicit experiment, not a passing unchanged-handoff claim.

Checkpoint-handoff requirement (operational integration and qualification remain open):
the export auditor must read the actual saved source configuration and its
resolved loader result. It compares supported architecture fields with the
exported HF config, including normalization type/epsilon and Q/K normalization,
dimensions and head geometry, RoPE, activations, vocabulary and tied embeddings.
Source omissions remain unverified even when a loader default agrees with an HF
template. Conflicting saved and resolved values fail preservation. Record source
metadata, loader/converter identity, field mappings and unsupported semantics;
do not rewrite a config to make an audit pass. Configuration, tensor and forward
audits have separate outcomes. Regression coverage includes epsilon drift and
missing source facts, not only matching exports.

Compare the same token IDs, positions, sequence/attention boundaries and selected
output positions before any optimizer update. Retain per-token forward outputs,
precision/kernel/parallel-layout settings, original tolerances and the scope of
observed results. Check target SFT rendering, shifted labels, assistant/EOS/tool
masks, padding, packing and loss reduction separately. Packed-document isolation
requires native multi-document perturbation: changing A preserves B's forward
scores and gradients from B-only loss within declared tolerances, after checking
identical repeated baselines. Verify positions consumed by model RoPE,
shifted labels, supervised EOS and padding. The shifted label predicting each
document's first token is unsupervised. Require a negative control that detects
a removed attention boundary while holding positions fixed. Test distinct real
and physical padded lengths, all pipeline stages/tensor-parallel ranks and each
adopted CP layout. Assistant loss masks and single-span controls do not establish
attention isolation.
The Hub drives these checks through native routines and records their tested scope.
Add native observation hooks only when the required evidence is otherwise unavailable.
Gradient/update checks extend training qualification without substituting for the
source/destination forward comparison. Missing historical source/runtime evidence remains unknown;
reconstructing Megatron from the destination HF configuration does not prove
historical-pretraining equivalence. Numerical failure is not by itself evidence
of a downstream quality regression or historical RL failure.

## 1. Authoring and layout

`hub init DIRECTORY` creates a working campaign copied from the packaged Prelude
example. `hub demo --workspace DIRECTORY` runs the entire two-arm reference
workflow. Normal commands accept `--json` with stable `{ok, result}` or
`{ok: false, error: {code, message, location, hint}}`. Human failures name the
field and next correction. Configs use YAML with unknown keys rejected,
explicit schema versions, and no implicit environment interpolation or inheritance
except the treatment's explicitly allowed overrides of the baseline.

New independent work uses `models/<line>/<release>/{sft,rl,eval,campaigns}` when
needed. Optional campaign notes are Markdown; no empty stage directories are
required. Historical files remain at their retained paths. Existing model homes
with `{model.yaml,experiments,configs,reports,release}` remain supported.
Shared recipes and `clusters/<site>.yaml` are separate. Runtime state defaults
to `.hub/`, ignored by Git, and may be supplied outside the checkout. No user
edits generated digests, manifests, receipts or locks.

Commands cover `inspect`, `validate`, `build`, `plan`, `diff`, `freeze`, `run`,
`status`, `retry`, `remaining`, `compare`, `replay`, `recommend`, `verify`,
`sample`, `register`, `note`, `recommendation`, and `doctor`. Small composable commands and a guided demo share the
same application service. Unsupported operations fail explicitly.

## 2. Identity and storage (C01–C06)

C01: canonical JSON (UTF-8, sorted keys, compact separators, no NaN) SHA256
identifies content; kind/schema/provenance are part of identity. Paths locate
but never identify. Request keys and result digests are separate.
C02: `ArtifactStore.put(kind, payload, files=None) -> artifact_id`; `get(id)`
returns a verified manifest `{schema_version, kind, payload, files}`. Files
are a mapping from safe relative names to bytes. Only listed files are read;
all sizes/digests verify before use. `read_file(id, name)` verifies bytes.
Within one synchronous comparison, report or decision/query operation, repeated file checks may reuse a
successful digest only after reopening the path without following links and
rechecking device, inode, size, nanosecond modification time and change time.
Files changed within two seconds of hashing are always rehashed, avoiding reuse
within a coarse filesystem timestamp granule. Adapter execution has no cache.
Manifest, membership and semantic checks still run. Verification results are
deactivated and discarded on operation exit, including failure and copied
contexts; another process or thread and the next operation hash anew.
Streaming publication always reads source bytes and rehashes its staged copy.
C03: stage in a unique temporary directory, fsync, then atomic publication.
Existing valid content survives interrupted/colliding writes. No mutable
files in accepted artifacts. Missing, extra, corrupt or escaping paths fail.
C04: UUID attempt IDs isolate concurrent users/processes. Attempts write
append-only terminal evidence; failed attempts remain inspectable. Run state
is derived from immutable receipts, not a shared last-run file.
C05: recommendation history uses compare-and-swap under a short process lock.
Readers see a complete old or new pointer. Aliases are scoped by model/release
and task; historical locks never follow future pointer changes.
C06: artifact references recursively verify dependencies. Source bytes remain
in local retained storage; external durable storage is an adapter contract,
not falsely claimed from a local directory. Restricted data never enters Git.

## 3. Data and supervision (D01–D10)

D01: `snapshot(files, provenance)` captures only named bounded files and hashes.
Every real sample records upstream dataset, immutable revision, config/split,
sampling procedure/limit, source locator and license/access information.
D02: `canonicalize(rows, adapter, ...)` supports explicit versioned adapters
for OpenAI messages, ShareGPT conversations, Alpaca instruction/input/output,
prompt/response, and Prelude formats discovered in the inventory. JSON,
JSONL, CSV/TSV, Parquet and Arrow are read as bounded samples. Dataset-specific
mapping specs account for ALL top-level and nested fields. Omission requires
a reason; metadata retention is named. Unknown late fields and invalid types
report file, record, field and adapter. Diagnostic quarantine cannot finalize.
D03: records have stable source record IDs, ordered messages, metadata, tool
definitions, parallel tool calls, results, explicit reasoning and final content,
plus declared/requested/detected language as separate concepts. Tool-call
assistant content may be null. Associations are validated, never guessed.
D04: versioned preparation policy declares reasoning handling, all-assistant
versus final-assistant supervision, prefix expansion and truncation. The
Prelude corrected policy preserves every intended assistant turn and tool
payload. Reject empty answer/tool targets and truncated-away supervision.
D05: use an actual CPU tokenizer/chat template/collator path with no model
weights. Independently assert precise label masks, not merely nonempty output.
Qualification of real Prelude tokenizer/trainer hooks is recorded separately.
D06: sidecars bind build ID, recipe ID, record/turn key and input-view hash;
enforce cardinality, no duplicates, no extras, exact required coverage and
explicit statuses. Reordering cannot change joins. Failed judgments cannot pass.
D07: exact dedup families, fixture benchmark overlap/decontamination, language
observations and shim judges remain observations; selection policy is separate.
Near-dedup/LID/judge approximations are labeled as such. Missing required scans
block clean status; retained verdicts can be reselected without rejudging.
D08: both judge arms use the SAME pre-judge canonical population. Plan reports
admitted/rejected/disagreed rows, language/task shares, token budgets, unique
capacity and all disclosed unmatched quantities. Explicit budget unit matters.
`selected_rows` measures admitted capacity; `scheduled_rows` measures row
occurrences delivered by the reference sampler. Input and supervised token
budgets use the actual scheduled examples, including repeats, with full-build
capacity reported separately. Matching capacity never implies matched exposure.
D09: source/build/variant/draw IDs differ. A duplicate family never substitutes
for row identity; occurrence ordering and optimizer commitment are distinct.
D10: inventory every Prelude dataset, including rejected candidates. Sampling
has per-source row and byte limits and never falls back to a full download.
Record blocked/gated/deleted/unsupported sources rather than inventing samples.

## 4. Plans and execution environments (P01–P08)

P01: author a short hypothesis, baseline, treatment and allowed_diffs. Resolve
base model, data build, training recipe, suite, tokenizer/template, code and
dependency digests BEFORE launch. Validate all fields and references.
P02: only declared hypothesis changes pass; environment changes are explicit
site bindings and never silently alter scientific config. Flat resolution.
An identical treatment and stale allowed differences fail validation, including
different reference spellings that resolve to the same artifact. The suite must
bind the frozen model's tokenizer and template exactly.
P03: job specification is argv, cwd, explicit environment, resource request,
input artifact references, output contract and timeout. No shell interpolation
of untrusted values. Site YAML binds work/storage roots, scheduler, resources,
modules/container and environment. Site validation rejects ignored settings.
P04: separate `ExecutionBackend` from `TrainingAdapter`/`EvaluationAdapter`.
Local CPU subprocess and Slurm script rendering are supported. Slurm shim
emulates submission/status/cancel/failure using CPU processes; actual submission
requires an explicit real backend and is never invoked in reference tests.
P05: compile/inspect a job before execution. Receipts preserve submitted and
effective configuration, command, environment digest, code pins, exit status,
job IDs, logs, start/end times and simulation. No secret values in receipts.
P06: shim adapters are real worker subprocesses emitting output files and
runtime receipts. Faults include interruption, nonzero exit, missing outputs,
malformed receipts, ignored overrides and timeout. Success requires verified
evidence, not exit zero alone. Retry creates a new attempt.
P07: portability qualification runs the same lock with two site templates and
confirms scientific identity survives site changes. Extension documentation
shows a second trainer and evaluation implementation via the ports.

Environment validation separately records container bytes, worker source, package
versions, hardware, effective determinism settings and numerical outputs. The
first reusable comparison accepts only explicit synthetic GPU probe receipts:
identical code/inputs/settings, exact output population, independently verified
float64-LE output digests, and per-probe declared absolute/relative tolerances.
Missing identities or changed scientific inputs block comparison; numerical
drift beyond tolerance fails it. Container/package/device differences remain in
the report even on a pass. Its policy and full inputs have immutable identities.
This qualifies only the named probes. Exact token/mask parity, model loading and
full training/evaluation portability need their own retained evidence.

P08: reusable qualification matches a framework, explicit model-architecture
definition, cluster/hardware, complete runtime composition and relevant effective
settings. Keep the exact tested checkpoint and workload in evidence; an
architecture-level reuse claim needs explicit scope. A versioned native adapter
projects real authored configuration rather than trusting a duplicate summary.
Retain unknown runtime/configuration keys conservatively. Exclude only documented
operational or check-specific scientific settings; loader paths, kernel controls,
precision, parallelism and supervision semantics are material. A base container
hash alone does not cover overlays, host libraries or drivers.

Capture host OS/kernel and driver facts before container entry on every
participating node. Observe the actual worker process stack after GPU
initialization and relevant work: mapped GPU/communication libraries,
Slingshot/CXI and selected transport, topology and firmware where observable.
Installed packages and environment variables describe availability or intent;
they do not prove a particular library, plugin or transport was used. Keep raw
inventory distinct from the versioned applicability policy. Unknown observations
cannot match known qualification facts. A new container on the old host and the
same container after a host upgrade require distinct evidence. RCCL tuner trials
record off/on state, actual plugin identity/API/configuration, representative
collectives and numerical checks before comparing performance.

CI checks proposed configurations against concise, retained evidence manifests,
reporting matched, failed, changed, missing or unknown coverage for each required
capability. Include the matching scope or specific differences in the warning.
Untested authoring remains possible; a warning is not a launch authorization or
release approval. CPU fixtures cannot grant real-runtime coverage. Keep known
failures until explicitly resolved and retain previous records. CI can compare
declared inputs only: checking observed runtime drift before using a qualification
remains a separate launch-time requirement. No secret values enter public
manifests or CI diagnostics. Raw evidence stays in identified artifacts; Git
retains its identities, scope, results and review context.

The intended authoring loop is configuration change → CI coverage warning →
targeted native smoke run → generated evidence manifest in the same PR. Authors
should not copy runtime inventories by hand. Native worker observations must be
captured after container/environment setup and framework defaults are resolved,
with every participating rank accounted for. An environment-script content hash
and an observed-runtime fingerprint are distinct facts. The latter must cover
actual packages, host bindings and effective settings before existing evidence
can be reused; an unavailable fact stays unknown. Keep producer/consumer roles
distinct when training, checkpoint readback, evaluation or RL sampling use
different runtimes, kernels or distributed layouts. A short SDPA checkpoint
probe cannot substitute for full-context FlashAttention training evidence.

Environment classification is a versioned site/adapter policy. Record material
non-secret settings and identify documented operational exclusions. Credentials
stay outside public snapshots and content hashes. Unclassified variables require
classification before claiming runtime coverage, without printing their values.
Prefer a controlled worker environment over inheriting arbitrary login-shell
state. `hub qualification import` now retains scoped observations from a stopped
native SFT collection or the supported public LUMI ledger. These live in a separate
observation channel and remain registry-ineligible; strict reviewed assertions
still supply matching evidence. Unknown targets show related scope without
turning it into a match. The ordinary SFT check/run frontdoors show and retain
declared coverage advice, with current host/runtime/workload and effective
configuration explicitly unverified. Automatic production of eligible
qualification assertions and live observed-runtime comparison remain open.

The local `qualification/environment/review_native.py COLLECTION` command reviews
retained native SFT observations without accessing a site. It verifies the consumed
collection controls, handoff and process bindings before attributing traces to the exact scheduler
job, step and restart. Expected ranks come from the retained launch configuration;
native trace UUIDs identify individual ranks, not one shared attempt. Earlier and
unattributed traces remain counted, never silently selected as current evidence.
Missing ranks, stages or execution bindings remain explicit gaps.
This review does not replay checkpoint tensors or the complete native source
inventory. An absent restart counter remains unattributed; it is not assumed zero.

Fresh guarded launches export the restart value used in their worker claim
(the guard's existing missing/empty default is zero), failing before any claim or
native child if export fails. The native launcher captures scheduler identity and
one-task-per-node topology before site setup, derives the distributed layout from
that snapshot, and restores it inside the container after login setup. A site
setup command cannot leave changed shell options or word splitting behind: the
launcher restores its shell settings after each module/site action while retaining
that action's failure status. A direct native launch preserves an absent restart
as absent; an explicitly empty or
noncanonical value fails. This is consistency across launch boundaries, not
scheduler authentication: terminal evidence must independently agree. Existing
attempts and their frozen resume source are not rewritten by this correction.

`observations_complete` means coverage of the native attachment and first-training-
microstep observations only. Neither stage proves an optimizer update. The report
retains content references and controlled gap codes without copying raw native
values, private paths or hostnames. Simulation remains visible. Runtime
qualification, registry eligibility and release eligibility stay false, even
with complete observation coverage. Library statistics, configured kernels and
package labels do not establish actual loaded bytes or executed operators.
Malformed or changed retained evidence fails; missing supported observations
produce an incomplete diagnostic. The command exits 0 for a reviewed diagnostic
and 2 for invalid evidence or an I/O error. Optional report output is a new file
outside the immutable collection; existing files cannot be overwritten.

## 5. Training, lineage and RL (T01–T09)

T01: training receives frozen lock and prepared examples; checkpoints bind
input IDs, sampler/order, mask receipt, committed steps and parent checkpoint(s).
T02: row-granularity commitment includes source IDs and occurrence IDs. Coarse
checkpoint counters yield `remaining: unknown`; exclusion policies requiring
rows are blocked. Delivered-but-uncommitted batches are never consumed.
T03: remaining data is a deterministic ancestry query scoped to one checkpoint.
Branches are independent, shared ancestors count once, merges union histories,
cycles/missing parents fail. Independent experiments never consume globally.
T04: `steps` is the cumulative optimizer target. A same-lock resume schedules only
`steps - committed_steps`; a complete parent cannot silently over-train. Retry
starts again from the prior request's exact start, whereas resume continues a
retained partial checkpoint. Compatible resumes preserve their original starting
state and cumulative exposure for controlled comparisons. Full-state resume
requires optimizer/scheduler/sampler, seed, adapter and preparation compatibility.
Weights-only continuation is a fork with ancestry, never represented as resume.
T05: RL preflight runs positive, negative, empty, malformed, truncated and
missing-resource cases through the adapter; errors never produce positive reward.
T06: rollout archive captures counts, rejection reasons, rewards, lengths,
language/task diagnostics and explicit trace inclusion. Verify independently
before cleanup; cleanup is never implicit.
T07: simulation receipts cannot establish convergence, benchmark quality,
GPU compatibility or bit-identical GPU reproduction. Reproducibility levels:
bytes verified, selected-data replay, preparation rebuild, full-state resume,
statistically comparable rerun; only evidenced levels are claimed.

Prelude RL training targets at least 32,768 tokens. Shorter integration fixtures
remain available, with their smaller scope explicit. Context qualification must
record actual nonpadding trainer inputs and forward/backward execution, together
with sampler prompt, generated, returned and consumed lengths; a configured cap
alone is insufficient. Record supervised-token counts and loss-span lengths too:
a long prompt with a short supervised answer establishes input capacity, but
does not establish capacity for the intended long-response RL workload. Before
claiming that workload ready, exercise its long supervised spans through the
actual loss and backward path at the intended precision and parallelism.
The final returned token may not have been consumed by
the autoregressive sampler, so report that boundary accurately. Preserve explicit
historical per-arm completion overrides. Size the judge separately for its
tokenizer, grading prompt and answer budget. Capacity checks do not establish
numerical agreement, learning quality or recovery.

T08: environment smoke/verification includes RL trainer/sampler agreement for
each trainer/inference runtime pairing. Re-qualify material backend, container,
precision, kernel, hardware or distributed-layout changes before RL training.
Every confirmed numerical defect should yield a useful, maintainable regression.
Use focused operator probes (such as causal first-query attention identity or
singleton Q/K/V gradients) when a relevant runtime change or failed comparison
needs diagnosis. They are not a universal prerequisite for every run. Run the
applicable full-model and reload/rollout checks for the intended deployment.
Keep synthetic inputs, shim execution, actual GPU execution and numerical
acceptance distinct. Provider receipts identify the files actually imported,
not just package labels; retain build/source/compiler identity where available.
Never widen a tolerance to accept an environment upgrade. CI may report stale
or missing GPU coverage, but CPU contracts and declared version matches cannot
renew numerical qualification. The Hub owns the qualification drivers and scoped
results, reusing native routines and making required revalidation visible to users.
The same suite supports a one-time preflight before a serious RL campaign:
reuse compatible evidence explicitly, run cheap live checks, and require
model-level scoring, reload and rollout coverage for the intended deployment.
Do not treat single-node validation as qualification of a new scaled layout.
The check compares the same checkpoint and token sequences through both actual
runtime paths. Exact contracts cover model and
weight version, tokenizer/template, input/output token IDs, positions, masks and
probability convention (including temperature and any sampling transforms).
Retain sampling-time log-probabilities and trainer scores; an offline sampler
rescore alone does not qualify cached autoregressive decoding. Use fixed
continuations and a small varied rollout cohort, plus a checkpoint update probe
that verifies the sampler's new weight version and clears or isolates stale
caches. Numerical thresholds are explicit and scoped to that runtime/protocol;
retain per-token errors, tails and importance-ratio diagnostics. Sampled estimates
must not be called exact distribution KL. Intentional old-policy rollouts during
RL are separately versioned and measured against their declared lag policy.
CPU faults and shims qualify the checker, not numerical GPU agreement.

An optional native fixed-forward intervention diagnostic uses a separate plan and
result from the three-phase parity qualification. It retains native, alternative
and consumed outputs separately and compares repeated trainer, native sampler,
shadow, intervention and rollback forwards on identified inputs. Interpretation
requires unchanged loaded weights, request/cache joins, stable controls and an
observed match to the ordinary trainer and sampler paths. Missing execution
context requires a fresh ordinary capture; historical records stay unchanged.
Repeat comparisons use validated consumed logical KV values while retaining raw
physical placement and unused cache bytes for audit. Numerical limits remain
unchanged. Simulated callbacks cross the same evidence boundary with simulation
visible and native callback qualification false. The
[native driver pin](../integrations/prime-rl/MATCHED_ATTENTION_DRIVER_PIN.json)
identifies its focused CPU checks. The [corrected TensorWave diagnostic](../qualification/prime_rl/tensorwave/MATCHED_ATTENTION_RESULT_20261218.md)
has separate actual GPU evidence; full-model parity remains failed.

T09: request-level policy consistency is an explicit native inference protocol,
separate from numerical parity and the permitted lag between sampling and training.
The asynchronous default remains available. An opt-in `request_drain` candidate
must satisfy the following before it can qualify that narrower guarantee:

- Close admission before a reload can begin. Concurrent admitted requests hold
  leases across the start observation, native generation, confirmed terminal
  output and completion observation. Drain them while the engine keeps scheduling
  queued and preempted requests; pausing vLLM with `keep` or `wait` alone is not a
  whole-request barrier.
- A server-owned transaction binds its ID to the target content, requested step
  and expected generation. Identical retries observe the same transaction;
  conflicting payloads or concurrent writers cannot apply another load. An HTTP
  timeout must not cancel an in-progress physical update or imply completion.
- After draining, verify the supported engine fence, completed physical load and
  acknowledged cache invalidation before reopening admission. A partial load,
  failed reset, or submitted request whose terminal state is unknown closes the
  service. Enqueuing an abort is not terminal proof. Recovery requires a fresh
  engine initialized from a known complete checkpoint, not an API-only restart.
- Validate the initial support boundary in native configuration: one API frontend
  and inference replica, filesystem full-weight transfer, dense nonstreaming
  generation, no LoRA, speculation, KV transfer, elastic serving or alternate
  bypass routes. Derive the client protocol from the same authored choice; site
  templates supply resources and paths, not another consistency policy.
- Retain protocol, physical generation, transaction and cache receipts with the
  experiment. Reject mixed protocol evidence under one observation identity.
  A protocol change creates an explicit experiment because it changes scheduling,
  possible trajectories and performance. It does not qualify the asynchronous
  baseline, multi-turn trajectory consistency, optimizer completion or release.

Poisoning admission must also produce an engine-bound failure record, including
the operation and phase when known. This applies before physical mutation and
when no requests have been admitted; absence of worker load events cannot erase
a known schema or fence failure. Interval and terminal verification must reject
the retained failure. If writing that record fails, admission stays closed and
the observation failure remains explicit; it must not become successful closure.

Independent CPU schedules must cover concurrent readers, queued/preempted work,
writer preference, delayed output, cancellation, admin disconnect/retry, partial
loads, cache-reset failure, drain timeouts and bypass rejection. Track simulated
token and KV provenance independently of the gate; faulty barrier variants must
fail those checks. Actual runtime qualification remains separate. This is a
candidate contract, not a claim that the current GPU pipeline satisfies it.

The [native candidate](../integrations/prime-rl/REQUEST_CONSISTENCY.md) requires
strict journals at runtime while keeping configuration preparation independent
of runtime variables. Its final audit checks a retained closed interval: every
observed start completes, and initial state, physical loads and actual cache
acknowledgments form one identified engine chain. Known orphan or failed loads
cannot be excluded because training consumed no samples from them. The report
retains the mode and chain identities. This audit is separate from the live
crossing guard and does not establish unknown journal tails or run completion.

A complete request-drain RL lifecycle additionally stops new training rollouts
after shipping the final authored batch, retains the admitted tail, and waits for
the dispatcher to acknowledge that every produced result has been emitted. An
empty in-flight map alone is insufficient. Stop new weight updates and join any
already submitted reload before closing the policy endpoint's admission. The
server owns this terminal operation through client disconnects; it drains leases,
fences the engine and durably records closure against the current engine,
generation and prior reload receipt. It performs no final reload or fresh weight
readback. The orchestrator retains the matching acknowledgement before normal
sampler cleanup. Timeout, poison, missing acknowledgement or uncertain terminal
state must fail the attempt, including teardown failures. Native entrypoints own
this sequence; researchers do not assemble closure calls. The existing explicit
drain budget bounds the admitted tail and close; normal cleanup retains its
separate existing bounded timeout. Sampler-only interval checks keep their
narrower scope; terminal closure still does not prove optimizer completion or
numerical parity. Actual end-to-end qualification remains separate from CPU tests.

## 6. Evaluation and decisions (E01–E08)

E01: retain submitted, resolved, and runtime-effective layers; import never
infers missing effective fields. Bind checkpoint, tokenizer/template, adapter,
code, mode, context/input/output budgets, truncation, sampling/seeds, stops,
scored channel, item IDs, languages, fewshot, retries, repetitions, replicas,
extractor/scorer/judge/rubric/view/metric/denominator and suite role.
E02: expected attempt IDs must match all retained attempts, including failures
and rejections. Store rendered inputs, raw output, separate reasoning/final/tools,
finish reason, counts, verdict, score and error. Validate hashes and coverage.
E03: unknown overrides, clamping and effective protocol drift block qualification.
Replicas never multiply sample count. prompt+output must fit context.
E04: compare only eligible protocol/population/checkpoint evidence; preserve
paired examples, task metrics, truncation and usable answers separately.
Simulation comparisons prominently say they measure plumbing, not quality.
Promotion comparisons require distinct baseline/treatment checkpoints from one
frozen experiment, exact declared scientific differences, complete commitment
of planned optimizer steps, and the same original parent/continuation/granularity. A resumed partial arm
may compare with a fresh complete arm when both finish the same total target
and retain compatible original starting-state evidence. Other
model generations need an explicitly authored controlled experiment. Repairs
retain these bindings. Comparing one checkpoint with itself is not an ablation.
E05: numeric rescoring reuses valid outputs/verdicts; extraction changes rerun
judging if view changes; judge changes rejudge; generation defects regenerate.
All repairs create new linked artifacts, never mutate previous evidence.
E06: screen, selection, holdout differ; EU fluency/translation/drift/NLP and
think/no_think remain explicit. No score averaging across incompatible metrics.
E07: recommendation decisions record promote/retain/defer/supersede, rationale,
evidence and expected previous pointer. Simulated evidence may promote only a
simulation-scoped recommendation. Real promotion requires real qualification.
E08: audit existing oellm-eval and stores before integration; use local artifact
store as CPU reference, not a new authoritative consortium service. Missing
upstream receipt hooks are reported with precise integration gaps.

Taskboard #464 selection belongs in `oellm-eval`, alongside native generation and
grading. Original tournament rules and proposed incumbent, practical-margin and
budget policies remain separately named calibration profiles. Unresolved policy
choices block scoring under that profile; a smaller declared development profile
may run independently. It does not stand in for the complete matrix.

The selection contract pairs exact question populations and, when present, their
content identities. It requires explicit metric units, scales and directions,
complete declared slots, process evidence, infrastructure-loss checks and retained
zero-score trace reviews. Policy-defined quality floors apply independently of
ranking, including reference-only benchmarks and language/mode groups. A failed
or missing check must not disappear through population intersection or averaging.
Unknown output-token counts block efficiency claims rather than becoming zero.
Replicas contribute to each question's score, not the uncertainty sample count.
Correlated translated questions require an explicit statistical assumption and
qualification before release use. A successful calibration comparison always
keeps release approval separate.

Native adapters retain raw outputs, per-item grades, failures and fixed subset
manifests. Development, sanity and held-out populations remain distinct; bounded
diagnostics never become release evidence by renaming them. Specialized matrix
routes need their own native adapter/grader qualification. Their support status
must be visible rather than inferred from the generic scorer's capabilities.

## 7. Acceptance and test traceability

Fresh checkout: install from lock, run demo offline on tiny synthetic fixtures,
inspect two arms, verify exact tool/multi-turn masks, execute local and Slurm
shims, compare, replay, query remainder, branch/merge and RL preflight. A second
user runs concurrently in the same repo without clobbering evidence. Inject
the Prelude regressions and evidence/storage failures and get actionable errors.
Run bounded real-sample qualification separately with reproducible sample
manifests and an explicit coverage matrix. Offline CI does not need credentials.

Every contract above has tests in `docs/TEST_MATRIX.md`. All first-party Python
has 100% statement and branch coverage, without exclusions used to conceal
untested production paths. Property/fault/concurrency tests cover joins,
late-shard drift, unsafe paths, crashes, races and ancestry. Shell wrappers use
dry-run/integration tests. External reviews record exact revision, findings,
fixes and remaining limitations in `docs/REVIEWS.md`.

## 8. Clarified boundaries after review

Source identity: local files default to immutable-file scope. Cross-delivery row
identity requires an explicit `dataset@revision/config/split` namespace or a
verified pinned sample envelope, with stable IDs or an explicit content-key
policy. Rows from ambiguous old file-scoped ancestry cannot be declared unused
by giving a new delivery a namespace. Remainder reports expose commitments
outside the requested population; family exclusion needs retained family views.

Promotion: `Hub.recommend` rederives every comparison from retained evaluation
evidence and checks its `model_home` against
`simulation/<line>/<release>/<sft|rl|eval|data>`. CLI freeze derives the experiment
home from its authored model directory. Store-level compare-and-swap is the
publication mechanism, not a replacement for service-level eligibility checks.

Composition: trainer and evaluator implementations are injected into the service.
Their immutable descriptors are frozen, compared and rechecked before launch.
The service independently validates returned evidence. Registration creates
versioned model/recipe/suite artifacts from short authored YAML. A model, selected
preparation and evaluation suite must agree on tokenizer and template identity.

Agent acceptance: sandboxed tools have no host credentials, network, prior session
memory or evaluator implementation. Privileged evaluation rejects links, FIFOs
and devices before reading player evidence. It checks artifact preservation,
request/checkpoint/evaluation chains, recomputed comparisons, exact setup controls,
release scopes and decision history. Transcript heuristics flag direct store
writes separately. Composed campaigns require repairing both arms after accepted
evidence is found defective, then recording an explicit history-linked decision.
Scenario, application and evaluator digests accompany outcomes.

Before accepting a player's completion, the runner validates only the documented
JSON report form and ID syntax. A format error is returned as recorded submission
feedback within the existing turn budget. This check does not resolve evidence,
inspect scenario answers or assess scientific choices; independent grading still
rejects invented well-formed IDs and incorrect work.

Two-year operation and contract evolution follow [OPERATIONS.md](OPERATIONS.md).
Local filesystem qualification and finite agent trials do not prove arbitrary
distributed scale, universal agent success or real scientific quality.

## 9. Review handoff and developer loop

`hub init DIR --in-place` explicitly adds a starter to an existing checkout while
refusing conflicting authored files and symlinked targets. It preserves existing
Git ignore rules and adds runtime-state exclusions. Ordinary init still requires
an empty directory.

Commit implementation/configuration before freezing. Scientific code/dependency
identities stay pinned when the later report-only commit changes the PR head.
`hub review prepare COMPARISON --output DIR` verifies and packages its complete
source/lock/checkpoint/evaluation closure plus relevant terminal run receipts,
including incomplete ancestors. The full packet is private by default; only its
sanitized `review.json` and authored narrative belong in the Git review.
`hub review verify PACKET --report COMMITTED.json` validates bytes, closed
dependencies, training/runtime bindings, accepted repairs and recomputed results.
`hub review import PACKET --workspace DIR` verifies before adding immutable
artifacts; it never installs another user's recommendation pointers.

Review verification establishes retained bytes and internal consistency with the
producer's asserted runtime facts. Reports and verification results declare
`verification_scope: retained_bytes_and_claims_consistency` and
`producer_authenticated: false`. The reference has no authenticated producer or
trusted execution attestation: a fabricated root generation or score with matching
hashes and self-consistent run receipts cannot be distinguished from asserted
producer evidence. Replaying repairs checks transformations of those root claims;
it does not authenticate the original execution. Independent reproduction and
producer trust remain separate review responsibilities.

Optional location descriptors require ownership/access/retention declarations.
Hugging Face locations require an exact repository, full commit and safe subdir;
internal locations bind a stable URI to the packet's content digest. These are
locators, never remote verification. No command uploads, publishes or merges.
A component-only PR uses focused test/impact evidence without manufacturing a
training comparison. The full author/reviewer flow is in COLLABORATION.md and
its mechanical boundary is in COLLABORATION_CONTRACT.md.

## 10. Dataset quality and licensing admission

`hub register dataset-review FILE` retains a generated review against exact
source and canonical artifact IDs. The assessor requires complete component
accounting, representative group/language coverage, pinned samples and findings,
versioned frontier-model policy and explicit effective license evidence. Unknown
or rejected quality cannot pass; simulated review findings cannot establish
final-training eligibility. A human signoff is required for that data-policy
classification, not for running the synthetic development fixtures.

`hub select CANONICAL --review ID` binds the assessment to a selection. Unreviewed
selections are diagnostic CPU inputs only. `purpose: ablation` is the default;
`purpose: final_training` requires both selected inputs to be final candidates.
An experiment override may admit non-allowlisted or unresolved license evidence
for a scoped ablation but never final training. Llama lineage or license markers
remain excluded even under a custom allowlist. Mixes inherit the most restrictive
component outcome. Plan, run and comparison rederive eligibility from the retained
review rather than trusting copied lock flags. This is an attested project-policy
check, not automated authentication, legal verification or model-release approval.

Eligibility also follows every checkpoint ancestor. A weights-only fork does not
remove prior data exposure; an ablation on clean current inputs still has an
experiment-only ancestry if any retained ancestor is ineligible. Final training
rejects that ancestry before creating a run request. Comparisons and portable
review verification independently rederive the same result and check model-family
compatibility. Shared ancestors count once. The compact report records effective
eligibility plus the policy IDs and content digests that support it. The built-in
policy ID cannot be reused with altered contents; explicit custom policies remain
visible review decisions, never silent overrides of the default.

## 11. Technical report data

`hub report COMPARISON... --output DIR` exports deterministic JSON, CSV and escaped
static LaTeX table inputs. It validates retained execution chains, deduplicates
repeated evaluation IDs and separates incompatible protocol panels. Every table
has explicit units, denominators, availability and simulation; source-text and raw
trace bytes stay in private evidence. Optional `--packet` binds its verified packet.
The manifest records original execution pins separately from the reporter pins.
`hub report --verify DIR` checks exported bytes, not unavailable remote evidence.
REPORT_REQUIREMENTS.md maps the supplied active Prelude draft sections to these
fields and to unimplemented producer capabilities. Missing values are never zero.

Training receipt v1 optionally carries telemetry with version, simulation,
optimizer identity, loss definition, loss/LR units and one observation per committed
optimizer step. Observations bind cumulative optimizer position and this attempt's
cumulative input/supervised tokens. Missing, duplicate, nonfinite or uncommitted
observations fail validation. New explicit-recipe locks emit
`synthetic-reference-curve@2` with the configured learning rate; retained version 1
curves keep their original formula. Neither uses a model forward pass. Allocation,
merge, metric and upstream-data capture contracts are executable CPU fixtures;
actual accelerator use, scientific model quality and historical measurements
remain unavailable. See EVIDENCE_CONTRACTS.md for producer schemas and estimators.

## 12. Iteration contracts introduced with version 2

The artifact envelope remains content-addressed version 1. Payload versions
change independently: new locks, selections, preparation receipts, evaluation
bundles, comparisons and review/report packets carry version 2 where their
contract changed. Retained version 1 evidence is read under its original rules;
it is not relabelled or supplemented with invented observations. The synthetic
compatibility corpus from 7fc6822 exercises verification, reporting, remainder
queries and decision history. Future contract changes require another explicit
version and compatibility tests.

New schema-2 locks independently rederive experiment fields, population controls,
exact scan scope and recipe parameters at launch, comparison and review. A
self-consistent imported lock cannot bypass the checks previously applied by
`plan`. Its dependency closure includes both arms' inputs, so verifying or running
one lock from a separate store has all the retained controls it needs. Historical
schema-1 evidence keeps its original validation semantics.

A1/A2: one flat data recipe records source, namespace, mapping, cleaning, judge,
threshold, preparation and optional review/suite pins. The source-stage recipe
is retained separately from downstream choices, so changing a threshold never
changes the pre-judge canonical population. Materialization must rebuild to the
same selection identity in another checkout. Retained private source bytes can
reproduce the authored recipe after original files disappear. A weighted mix
pins its member selections and positive integer per-example multiplicities;
its deterministic schedule interleaves members and preserves nested weights.
Unique capacity, weighted prepared schedule and committed exposure are separate
quantities. Sources must have disjoint source-row identities. A mixed admission
rederives every member review and preserves the most restrictive eligibility.

D08 is conditional: `same_canonical` is the default for selection-recipe studies.
It permits a judge and its intentionally chosen score threshold to change while
fixing preparation, weights and scan scope. Plans expose these changed controls;
this is not a claim that two differently calibrated judges share a meaningful
numeric threshold. A threshold-only study remains supported.
`same_source` permits canonicalizer/mapping or cleaner changes while pinning source bytes, judge,
selection/preparation policies and contamination scope. `declared_sources`
permits intentional source membership/weight changes. Plans expose source pins,
row membership changes, per-source planned exposure and unmatched quantities.
Neither mode weakens runtime comparison, budget, admission or model-family checks.
Judge comparisons over already-selected mixes are not supported: compare the
source selections first, then compose the selected results. Selecting a member
changes the mix's canonical population, so it cannot masquerade as the same
pre-judge population.
Controls traverse nested mix leaves. Shared sources in `declared_sources` retain
the same canonical population, cleaner, judge, selection, preparation and scope;
the plan derives exact added, removed and reweighted source pins. `same_source`
also fixes weights. A metadata-only authoring/review change cannot be a treatment.
If any leaf has an explicit scan scope, every leaf must match its arm's suite;
final training always requires that scope. An outer mix cannot expand a leaf's
decontamination coverage.

A3: optional per-arm `framework` artifacts bind authored flat adapter configs.
Framework A/B requires both arms to declare their binding and include framework
in allowed_diffs. Runtime descriptors must match their frozen binding. Two CPU
bridges translate the same explicit learning rate, microbatch, accumulation,
sequence length and packing fields into different native shapes. Submitted,
resolved, native and effective values must agree. The shim writes native JSON
and independently reads its bytes. Version 2 retains native bytes/hash and generic
field bindings; the core does not enumerate framework styles. A clamping shim
fails `CONFIG_EFFECTIVE_MISMATCH` with the failed attempt retained. The frozen
configuration is rederived from its immutable recipe at launch and review.
Identical adapter descriptors cannot be a framework treatment. Translation receipts
qualify the contract; they do not establish real packing, batching or convergence.
Prepared examples exceeding the frozen sequence limit are rejected.

A4/Q1: comparisons identify each arm's actual lock, checkpoint, selected data and
evaluation. Decisions may choose a build, arm lock or checkpoint; non-data
experiments use an arm-specific target. Local recommendation pointers are
proposals. A team exports one scoped record at
`models/<line>/<release>/release/decisions/<stage>.json`. The export independently
revalidates evidence, retains the compact history and uses compare-and-swap
against the prior Git decision identity. Two execution roots sharing a checkout
use the same publication lock and path. Independent cluster clones resolve
competing scoped records through Git review/merge. The reviewed merged record
owns the team outcome; no disconnected local pointer is a global promotion.
Readers show the Git record first and the local proposal separately. Exporting an
independent history requires explicit `--reconcile` as well as `--expected`; the
union preserves both histories, superseded head and reconciliation edge. A Git-only
checkout can read the decision without the private execution store. Generating its
report still requires importing the evidence. Retained decisions cannot choose a
shared data build as the winning arm of a recipe/framework comparison.

A5/A6: independent model/checkpoint evaluation creates its own frozen evaluation
specification, unique attempt and terminal evidence. Such observations are never
accepted as a controlled ablation. Weighted CPU merge crosses a subprocess
boundary and retains ordered parent states, normalized coefficients, method,
model binding, state identity and execution receipt. The result has model state
for evaluation/fork, but no optimizer state for exact resume. Old ancestry-only
merges remain readable and cannot provide model state. Release reports snapshot
decision roots, traverse stages/ancestors, retain independent observations, and
emit paired deltas only for existing validated controlled comparisons.
Partial merge parents require `--allow-partial`. Observations record subject
completeness and support immutable numerical/judge/extraction repairs. Reports
retain the exact evaluation cohort and current scoped decision as
`evaluation_snapshot` and `scope_snapshot`; `report --snapshot` reproduces these
immutable roots without rediscovering later evaluations or following changed Git
records. Original packet bindings must be supplied and reverified.

A7/A8: locks retain exact code/dependency digests and tool-checkout Git provenance.
The scientific digest deliberately includes the controller, CLI, data,
preparation, storage, execution, adapter, evaluation and reporting modules. Only
acquisition/catalog and private agent-lab orchestration are excluded because they
do not execute an already-frozen lock. This conservative boundary can require an
old worktree even for a help-only change. Clean pins name a restorable commit in
the rejection hint; dirty pins explicitly require their retained working copy.
An evidence-only commit does not alter scientific bytes. Full-state continuation
never silently adopts different code.

A9/A10/A11: fresh CPU model registration accepts only the pinned pretrained
reference fixture. Trained or merged weights continue through a checkpoint fork,
preserving all admission ancestry. Discovery is chronological, scoped and bounded;
failed/incomplete/unresolved counts remain visible outside the displayed page.
Named judges pin model, prompt, rubric and response contract. Raw observations
are cached by exact input view and inference identity under a per-request lock.
Threshold changes and parser repair reuse retained observations with zero new
producer calls. An authored contamination suite is an exact scan scope; plans
reject a mismatched suite. Default fixture scans retain their limited scope.

Report capture capabilities remain optional versioned producer evidence. They
must bind to exact input/output views and fail on stale or incomplete facts.
CPU producers may emit explicitly synthetic sufficient statistics to exercise
reducers and exports; those values cannot fill historical measurements or imply
real model quality. Report requirements R01–R24 and their tests remain the
acceptance map for table consumers.

## 13. Additional report capture contracts

The core report producer emits schema 3 with explicit readers for retained report
schemas 1 and 2. New columns never silently change a historical table contract.
Optional scan evidence v1 rederives normalized whole-conversation exact matches
against retained benchmark prompts, including source pins when available. It
qualifies that matcher only, not unperformed n-gram or semantic scans. Review
verification and reporting both rederive these facts from canonical/suite inputs.

Telemetry v2 retains the raw supervised-token numerator and denominator for each
committed step, a timezone-aware ordered observation clock, and an explicit
unsmoothed recipe. Historical v1 curves remain readable without invented raw
measurements. Synthetic clocks and losses remain visibly simulated.

Evaluation protocol v2 binds bounded source pins, item content and ordered
few-shot examples. Source digests rederive from retained rows, and duplicate or
conflicting provenance is rejected. The optional report reference preset is a
synthetic source producer; attested external pins do not authenticate upstream
content. Original protocol v1 semantics remain supported.

Optional context evidence v1 retains exact reference CPU tokenizer IDs, generation
bytes and explicit fixed-text or bounded fixed-token/needle requests. Data-generator
seeds are separate from stochastic decoding seeds. Unsupported declared budgets
retain failed attempts with no delivered/generated model work. These captures
qualify CPU tokenization and declared reference limits, never actual model context
capability. Repairs preserve generation facts and may only rebind the protocol
digest for approved score/judge/extraction changes.

## 14. Opt-in GPU execution and WP3 packaging addendum, 17 December 2026

The CPU-only execution descriptions above define the retained reference baseline.
The following contracts extend it through explicit adapters; they do not change
historical receipts or qualify an unexecuted runtime. The ordinary offline suite
continues to use CPU producers. Actual qualification is separate, bounded and
version-pinned; its current status is recorded in [PROGRESS.md](PROGRESS.md).

G01: `SlurmAllocationBackend` attaches worker steps to an explicit existing owned,
running allocation. It never reserves nodes or cancels the parent
allocation. Each submission checks scheduler ownership, state and resource facts;
ambiguous repeated fields fail before launch. Workers retain matching allocation
and numeric step identities plus CPU/GPU assignments. Timeout cancellation targets
only that owned step or its own `srun` process. Queue/account/QoS, paths, resource
requests, modules, container options/binds and environment remain site bindings,
outside scientific locks. Parent allocation capacity and observed step allocation
are separate evidence; unknown utilization, billing and step-memory facts remain
unknown. Real scheduler execution may coexist with simulated scientific ancestry.
Optional Slurm site `node_names` binds a nonempty list of distinct literal hosts,
with cardinality equal to the effective job node count after resource overrides.
Each submission verifies that this set belongs to the freshly observed held
allocation and passes it through `srun --nodelist`. Workers reject other hosts
before executing the command; retained worker and terminal evidence must match
the requested set. This selects physical nodes without promising rank order.
Omitting the binding (or setting it to null) preserves existing site identities
and scheduler-selected placement; local and shim sites refuse an explicit list.

G02: GPU configuration and qualification require exact worker torch, Transformers
and Accelerate package pins. Workers compare installed versions with the declared
pins; the controller's packages cannot stand in for them. Model revision, file
hashes, dtype and declared worker pins identify the numerical runtime; local model
paths only locate files. The separate locked CPU controller uses Transformers
5.2.0/tokenizers 0.22.2 without torch. `qualification/gpu/configure.py` reads retained
local inputs, leaves original tokenizer metadata untouched, and emits the bound
effective template shared by preparation and evaluation. It performs no downloads,
installation or scheduler work. Real adapter commands retain literal `python3`
for the site's environment to resolve; CPU simulation keeps its prior interpreter
binding. Explicit executable and wrapper paths are anchored to the adapter config
without dereferencing symlinks, preserving virtual-environment invocation semantics;
data locators continue to resolve normally. `doctor` with real training/evaluation
adapters probes only the default CPU reference and states that the configured real
adapters were not exercised.

G03: `transformers-single-gpu@1` supports one device, one row per optimizer step,
microbatch and gradient accumulation of one, and no packing. It checks token IDs,
actual embedding capacity, declared context and exact prepared labels before
accepting work. Native safetensors weights, optimizer/scheduler/RNG state and
Trainer progress are retained and hashed. Partial execution keeps an operational
`stop_after_steps` bound in its request; retry preserves it. Same-lock resume
restores native state toward the original cumulative target; a compatible fork
loads weights into a new run with explicit ancestry. Native restoration is not a
bit-identical GPU claim. Unsupported CPU/root/merge parents fail specifically;
real weight merging is not implemented. `ArtifactStore.put_paths` streams large
native files through verified staging and atomic publication, retaining the same
content-identity and simulation rules as byte-based storage.

G04: `transformers-greedy-screen@1` performs genuine generation under its narrow
version-1, no-thinking, single-sample screen profile. It isolates model generation
defaults, retains generated token IDs, tokenizer/template bytes, rendered inputs,
outputs, stopping facts and exact-match scores, and independently reconciles that
capture during review/comparison. Independent GPU evaluation requires a retained
native GPU checkpoint and the explicit execution binding; direct root-model and
CPU-merge evaluation are unsupported. Bundles declare `qualification_scope:
workflow`; actual computation never implies benchmark or model-quality evidence.
Outer artifacts retain synthetic source/judge ancestry permanently. Comparisons,
reports and review packets preserve that distinction. Real-bundle replay is not
implemented. The qualification controller explicitly skips portable packets over
64 MiB because that exporter still buffers files; retained local closure checks do
not masquerade as an independently copied packet.

W01: the optional `wp3-packer@1` adapter invokes the actual pinned
`training-data-packer` revision `5d239b9afa6b4553c2b841e15db0c28513bbf38f`
through `lint`, `release` and `merge` in its separately provisioned CPU runtime.
Hub policy and validated identity-bound annotations determine an explicit
blocklist; upstream applies it and writes/consolidates shards. Each canonical
conversation remains intact in an envelope. The JSON observation-text field only
supports upstream document accounting and is never a training representation.
The adapter independently verifies every surviving field, identity, order, shard
and metric. Stable `wp3_package` artifacts remain separate from unique retained
`wp3_attempt` receipts, including failed invocations. Source/annotation simulation
persists even when `execution_simulation` is false. This boundary is independent
of tokenization, trainers and execution sites. Conversation PII rewriting, random
sampling, upsampling and external selection plugins remain unsupported; the hub
does not use upstream positional annotation joins or infer dataset admission from
the packer's metadata license.

| Contract | Focused offline traceability | Separate actual qualification |
|---|---|---|
| G01: owned allocation, observed resources and step-only cancellation | `tests/test_execution_gpu_slurm.py`, `tests/test_execution_evidence.py` | [GPU qualification](../qualification/gpu/README.md); fake scheduler tests do not qualify a cluster. |
| G02: runtime/setup, preparation and CLI discovery | `qualification/gpu/tests/test_configure.py`, `tests/test_gpu_cli_discovery.py`, `tests/test_gpu_composition.py`, `tests/test_preparation_adapters.py` | Locked controller with exact retained Prelude tokenizer/template; actual worker package pins remain separate. |
| G03: native state, commitment, resume/fork and streaming storage | `tests/test_gpu_training.py`, `tests/test_gpu_training_native_controls.py`, `tests/test_gpu_service.py`, `tests/test_store_paths.py` | GPU controller partial/resume/treatment/fork stages and native-state verification. |
| G04: genuine generation contracts and retained evidence | `tests/test_gpu_training_evaluation.py`, `tests/test_gpu_adapters.py`, `tests/test_gpu_observation.py`, `tests/test_gpu_review.py`, `qualification/gpu/tests/test_qualify.py` | Actual generation, controlled comparison, local closure/report verification and size-bounded portable handoff. |
| W01: upstream selection/shards, strict joins and retained attempts | `tests/test_wp3.py`, `tests/test_preparation_adapters.py` | [WP3 qualification](../qualification/wp3/README.md) and its retained pinned report. |

Passing fake-backed contracts does not qualify upstream software or a GPU site.
Final tiny-model and Prelude GPU trials must run the reviewed candidate and retain
their own outcomes. LUMI, distributed execution, scientific model quality and
producer authentication remain outside the attained scope.

## Prime-RL diagnostic postrun handoff

P01: the prepared native RL diagnostic may hand off to artifact inspection only
with a successful native shutdown report, exact execution/configuration/decision
bindings, native request-drain terminal closure and acknowledgement, and matching
scheduler terminal evidence for real execution. Unknown exit, ownership or final
collection blocks the handoff. The selected final DCP checkpoint and HF export
must belong to the executed run and its authored update horizon.

P02: the hub's narrow postrun service uses the existing execution port to run the
native Prime-RL checkpoint auditor, a selected native sampler-readback job, and
native `oellm-eval` retention. Audit or readback failure blocks evaluation.
Configuration, saved counters, complete artifact
inventories and tensor-record identity bind the stages. Evaluation must retain
the same model identity, native request and all requested benchmarks/items.
Scoring, protocol construction and model loading remain evaluator responsibilities.
Simulation and diagnostic restrictions propagate; `runtime_model_verified` is
retained without promotion. See [the integration API](../integrations/prime-rl/POSTRUN.md)
and `tests/test_prime_rl_postrun.py` for CPU process and failure coverage. These
checks do not establish actual site training or evaluation qualification.

P03: authored FP32 trainer compute requires the sampler-readback stage; omission
cannot silently skip it. The native producer owns a fresh TP1 engine and an
explicit reload of the audited final HF export. The hub independently joins the
generation-1 `post_update_fp32` report, complete tensor identities, physical load
state, process journals, cache reset and terminal acknowledgement. Source files,
step and inference configuration must match the selected job. Retained journal
times and real Slurm hosts bind the evidence to that completed execution.
Successful cleanup is required before evaluation; changed supporting evidence
blocks the final result. This sampler evidence does not promote the evaluator's
`runtime_model_verified` field or diagnostic/release eligibility.

P04: `hub prime-rl postrun ATTEMPT --bindings PROFILE --evaluation-options OPTIONS
--output NEW_DIRECTORY [--allocation JOB_ID] [--inference TOML]` is the lightweight
public interface over P01–P03 and P06. It accepts either a completed prepared
bundle (`PREP`) with its retained execution receipt and Slurm terminal evidence
where required, plus native `run-completion.json` in `completed` status under P06,
or the explicit retained
historical reference layout `ROOT/attempts/NAME` with matching
`ROOT/execution/NAME`. It does not discover the latest run, and it rejects
incomplete/failed bundles or bare checkpoint folders without successful
completion. Existing training/completion evidence determines the actual
configured final update count (never a fixed step), final DCP checkpoint, HF
export, configuration, pinned parent-to-child-to-evaluation identity and
simulation scope. For prepared FP32 bundles, readback uses
`PREP/final-readback.toml` created and validated by `run_prepared` preflight
immediately before training and `--inference` is rejected; for retained
historical diagnostic attempts, FP32 defaults to retained
`configs/final-readback.toml` and `--inference` remains accepted. BF16
completions currently omit readback without dtype or precision edits. No
simulation override or training/resume action exists in this command.

Operational bindings are operator-supplied, reuse `Site`, and provide pinned
runtime files, complete source inventories, and per-stage `argv_prefix`,
`resources` and `timeout_seconds` (with `native_timeout_seconds` for `training`,
`readback` and `evaluation`, allowing `training` to coexist with postrun stages
in one profile). Prefixes support `{stage_directory}` and training-only
`{task_directory}`. The latter belongs inside the runtime adapter's inner prefix;
the common stage and native prepared directory remain unchanged. Shell text and
native scientific selectors are rejected. Native evaluation choices stay a
separate JSON argv list, with `--source`, `--candidate`, `--round-id`,
`--subset-items` and `--seed` exactly once. Model/output/timeout arguments are
derived. Relative source paths resolve from the evaluation-options file.
Scientific settings and scoring remain native; existing retention evaluates
BF16/8192 and retains `runtime_model_verified: false`.

Reserve the new output atomically, outside retained input/source/artifact trees.
Retain input pins, generated jobs and per-stage receipts even after a stage fails.
Prepared-run planning validates controls and declared artifact inventories without
reading checkpoint/export payloads. The service freshly checks those payloads
after outer output reservation and before reserving its native postrun directory
or starting any worker. Errors after outer reservation and before the result save
completes retain `failure.json` and the original exception; a failed save may leave
result bytes, whose presence alone does not establish acceptance. `failure.json`
takes precedence over any `result.json`; consumers must check both.
Ordinary failure-record write errors preserve the original exception or wrapped cause.
Progress errors after acceptance do not mark the accepted result failed.
Planning grants no artifact acceptance; all post-worker checks remain required.
Conflicting pins, incomplete source-link coverage or changes across a stage fail
closed. Check live Slurm allocation time before each stage; cluster runs require
an existing owned `--allocation JOB_ID` and never allocate or release nodes.
A retry uses the same successful `PREP` (or diagnostic attempt), preserves the
failed output, chooses a fresh `--output` and reruns audit, readback and
evaluation without retraining or evaluation-only resume. Only complete handoff
writes the authoritative `NEW_DIRECTORY/result.json`, binding the native
`postrun/result.json` and runtime proofs; stderr progress cannot alter evidence or
JSON stdout. Ordinary prepared results leave qualification unassessed with
release and descendant reuse false; historical diagnostic attempts preserve
`UNQUALIFIED_DIAGNOSTIC` with release and reuse false. Focused traceability:
`tests/test_prime_rl_postrun_entrypoint.py`, `tests/test_prime_rl_prepared.py`,
`tests/test_prime_rl_postrun_export_plan.py`, `tests/test_prime_rl_completion_plan.py`,
`tests/test_native_cli.py` and the P01–P03 service tests. CPU passage alone does
not qualify this interface on a real runtime.

P05: real public postrun stages require the stateless runtime adapter's inner
interpreter and native-source proof. Host paths cannot stand in for the declared
container interpreter; check its bytes in that namespace. Bind executed script
or module origins and package parents to complete source inventories, preserving
native script sibling imports. An explicit worker-launcher declaration binds only
the top-level container executable in that worker namespace. Keep it separate
from shared/controller file pins, verify its bytes before and after native
execution, and validate both retained proofs against the authored stage binding.
Missing, conflicting or changed launcher evidence blocks completion. Freeze the
generated input manifest and retain
all successful stage proof files through later stages and final publication.
Preserve raw execution and scheduler terminal evidence before rejecting a failed
runtime process or invalid runtime proof. Failure reports distinguish the outer
adapter from the launched container/runtime process; its exit alone does not
prove that the native owner started. The authoritative assembly result binds
the native result and these proofs by content; missing or changed proof blocks it.

After a waited Slurm process, native Prime-RL stages allow a bounded read-only
accounting observation window (60 seconds, polling at 2-second intervals).
Each control command uses at most the remaining observation time. Empty exact
accounting, recognized absent end time and a verified still-draining step may
be observed again; malformed facts and identity, resource or provenance failures
are never retried. Preserve each attempt's argv, status and raw streams, the
original process receipt and the final pending/failed/terminal observation record.
Deadline-exhausting command timeouts are observation expiry; earlier command
errors remain permanent. Expiry never starts or cancels worker work, never
supplies terminal success, and retains the runtime failure with the observation
error. Later retained-receipt re-observation is diagnostic only and cannot clear
a Hub failure or re-admit that attempt. Traceability:
`tests/test_execution_terminal_retry.py`, `tests/test_prime_rl_runtime_tasks.py`.

Fresh home/cache/tmp paths remain fresh after applying container binds. Retain
explicit offline dependency-cache choices, and support short container tmp/RPC
aliases without limiting host path length. Container execution requires an
explicit fresh home bind; verify actual inner HOME/cache/tmp and disabled user
site-packages, not only the requested environment. Use the shipped adapter from
absolute host Python and a top-level container launcher. Container destinations
and fresh home/cache/tmp override values must be canonical, and
ancestor/descendant binds must preserve the fresh path
mapping. Reject inherited container options except explicit supported host
image-cache/temp locations and forwarding fields the adapter overwrites.
These source checks do not attest actual site mount defaults or container
symlinks. Prime imports must come from
the selected native source and evaluator imports from one unambiguous retained
owner. Prime's config wheel may contribute namespace paths from the selected
repository when both pinned package declarations identify it. Retain the selected
base namespace path and exact native leaf; reject unrelated pinned roots, redirected
companions and replacement package initializers. Reject different pinned owners
before their package initializers run. Preserve native exception tracebacks and
script/module import semantics.
Runtime wrappers cannot replace
scheduler/device bindings; compare the same variable across the boundary without
conflating ROCr's physical mask with HIP's logical mask. Runtime-input/source
verification is not device UUID, loaded-model or numerical verification. CPU
fixtures may omit runtime proofs and must preserve that absence explicitly.
Traceability: `tests/test_prime_rl_postrun_runtime.py`,
`tests/test_prime_rl_postrun_namespaces.py` and P04 tests; real container and GPU
qualification remain separate.

P06: ordinary native Prime-RL preparation and Hub run execution split ownership
cleanly across a non-relocatable prepared bundle (`PREP`). In the native Prime-RL
environment, `uv run python -m prime_rl.utils.prepare_rl --config recipe.toml
--site site.toml --bindings paths.json --pin-parent --output PREP` creates and
pins a fresh executable parent/config bundle addressed by one absolute path
across native and Hub checkouts. Default `prepare_rl` without `--pin-parent`
remains offline configuration-only. `--pin-parent` selects one exact local parent
directory for trainer, inference and orchestrator and automatically inventories
parent bytes without hand-authored hashes; native `paths.json` supplies asset
substitutions only and is distinct from Hub's operator runtime profile.
`prepare_rl` does not generate `final-readback.toml`. Supported ordinary scope is
explicitly bounded to one fresh managed single-node full-model trainer with
finite authored `max_steps`, filesystem `request_drain`, full DCP checkpoint and
safetensors HF export; multi-node RL, resume, LoRA and NCCL broadcast are
unsupported by this schema-1 route.

The separately pinned schema-2 [NCCL candidate](../integrations/prime-rl/ORDINARY_BF16.md)
adds native-authored `plan.nccl` and completion `transfer_receipts` inventories.
Hub retains those inventories and joined-sample `trainer_transfer_receipts` /
`trainer_transfer_steps`, including startup step zero, without putting transfer
descriptor or stream identities in filesystem checkpoint-content fields. Native
plan decoding and journal verification own transport semantics and trained-sample
attribution. CPU metadata/protocol checks do not qualify GPU ordering, numerical
parity, optimizer resume or historical Run 3 replay; the existing filesystem
qualification retains its original scope. In retained provenance, simulation
`null` means unknown lineage, `false` means explicitly attested non-simulated
lineage and `true` means simulated lineage. Parent inventories retain provenance
bytes; execution simulation and GPU qualification remain separate facts.

An executable native schema-2 component preparation extends the same Hub command
to its explicit layout, with one Slurm task per node and contiguous trainer ranks
fixed by the native plan. Separated layouts place trainer tasks before the
policy/orchestrator task and optional judge; a native `single_node` layout places
all components under one colocated supervisor with disjoint device slices.
The native producer owns standalone trainer, orchestrator, inference and deployment
configs, their submitted/effective snapshots, pinned parent and lifecycle.
Hub requires an existing observed Slurm allocation and the pinned
runtime adapter. Resolved node/GPU resources must match the plan before claiming
`PREP`; site defaults remain separate from authored stage resources.
`site.environment.PRIME_RL_TRAINER_RDZV_PORT` must explicitly select an ASCII
decimal port in 1024–65535. The adapter preserves its authored string, forwards
it through clean containers and rejects replacement across the runtime boundary.

Schema-2 worker proofs live at
`PREP/execution/training/tasks/<task>/runtime/{launch,runtime,exit}.json`, with one
`runtime-verification.json` per task and fresh task-local home/cache/tmp paths.
This includes `tasks/0` for a single-node component run; schema 1 retains its
stage-root runtime path. New preparations bind component mode to a digest of the
pinned native plan before claiming execution. Dropping that digest cannot
downgrade a single-node schema-2 run to schema 1. Frozen older multinode records
remain readable. Single-node raw scheduler receipts are projected into task
identity without modifying their retained bytes, with observed allocation restart
and exact worker/device evidence required.
Acceptance and postrun require exactly the declared task/proof population and
join integer task/rank/restart identities, actual hosts, assigned device IDs and
terminal step evidence. Native bootstrap/preflight ports must match each worker's
runtime proof; rendezvous uses the observed task-zero scheduler node spelling.
Real component commands must match the native module, submitted config and exact
torchrun topology, rendezvous identity and restart policy. Synthetic CPU reader
fixtures may retain custom component commands only with `simulation: true`;
modelled scheduler facts do not become site or GPU evidence. Completion remains
unassessed, with release and descendant reuse prohibited.

`hub prime-rl run PREP --bindings PROFILE [--allocation JOB_ID]` consumes the
operator-supplied profile's `training` stage (`argv_prefix`, `resources`,
`timeout_seconds` and `native_timeout_seconds`) under P05 runtime-adapter
provenance checks for real runs. `native_timeout_seconds` budgets native launch
and supervision, while `timeout_seconds` provides total stage headroom including
evidence drain/cleanup and streamed checkpoint collection. Cluster runs require
an existing owned Slurm allocation and neither allocate nor release nodes; local
CPU fixtures omit `--allocation` and remain simulated with no simulation override
for real runs. Before claiming a Slurm preparation, `run` checks that the live
allocation has more time remaining than `training.timeout_seconds`; refusal
leaves `PREP` unchanged and reusable. The same check runs again immediately
before execution. Expiry after the claim retains a failed attempt without
launching training. `run` atomically claims `PREP/execution`, making every claimed
bundle single-use. Hub owns execution receipts, raw logs and Slurm terminal
records under `PREP/execution`; native `run_prepared` owns preflight, RL launch,
process shutdown, pinned parent and source checks, observed per-rank
`optimizer.step` completion events and final-save completion. For FP32 trainer
configurations, `run_prepared` preflight creates and validates
`PREP/final-readback.toml` immediately before launching training, failing early
on unsupported readback settings. Native source inventory covers `src/`,
`packages/`, `pyproject.toml`, `uv.lock` and optional Git identity; installed
dependencies, container layers and actual runtime source origins are retained
and checked separately, and source inventory alone is not loaded-model or
numerical proof.

Native `PREP/run-completion.json` starts as an incomplete reservation and therefore
exists before a terminal outcome; its existence alone does not confirm completion
or current liveness. Older producers label this provisional record `failed` with
both `failure` and `lifecycle` null. Hub refuses these and other incomplete records
without recommending a retry; inspect the owning process, lifecycle and exact
scheduler step before deciding recovery. Explicit native failure causes remain
visible in the refusal. Fresh-preparation guidance requires confirming that the
owning process and exact scheduler step have stopped and resolving the failure.
On a successful native run its status is `completed`, and Hub writes
`PREP/execution/result.json` only after all Hub checks pass. These attest run
acceptance separately from native completion: ordinary postrun rejects a retained
Hub failure or missing acceptance and verifies its bound completion, input
manifest, execution receipt and runtime proofs throughout the downstream stages.
These records attest run
and lifecycle completion only, not audited optimizer tensor counters, export
correspondence, model quality or release eligibility (tensor/export audit and
evaluation remain P04 `postrun` responsibilities). Observed update events
confirm `optimizer.step` completion on every configured rank but do not
substitute for postrun checkpoint audit. Preserve `training_observation_status`,
including `inconclusive_no_observed_trainer_reload` when no sampled batch used an
observed trainer reload; operational completion does not turn that into a reload
success. Failures after claiming `PREP/execution`
retain `PREP/execution/failure.json` alongside raw logs, receipts and any native
`run-completion.json` reservation/failure record, and `postrun` refuses bundles
without successful completion. Retrying training preserves the failed `PREP`,
fixes inputs and prepares a brand-new `PREP`; attempted bundles cannot be reused.
`run` streams progress to stderr and supports `--json` without altering evidence.
`hub prime-rl status PREP [--json]` is an offline retained-metadata query requiring
no bindings, native dependencies or scheduler access. It separates Hub acceptance
from native completion and provisional snapshots, verifies the accepted result's
small completion/input/receipt pins, and leaves current liveness unknown. It reads
no model/data payloads and does not requalify runtime or numerical claims. Exact
unambiguous retained scheduler handles yield a copyable read-only accounting query;
missing, malformed or conflicting evidence cannot authorize recovery. Status never
claims, modifies, resumes, cancels or relaunches an attempt. Native RL restore remains
unsupported for preparations without recovery capture; a fresh preparation requires
confirmed shutdown and resolved failures. The explicit native recovery boundary is
defined below.
Traceability: `tests/test_prime_rl_prepared.py`, `tests/prepared_rl_fixture.py`,
`tests/test_prime_rl_run_acceptance.py`, `tests/test_prime_rl_run_preflight.py`,
`tests/test_prime_rl_prepared_trial.py`, `tests/test_prime_rl_completion_status.py`, `tests/test_prime_rl_status.py`
and `tests/test_native_cli.py`. The
schema-2 extension is covered by `tests/test_prime_rl_component_completion.py`,
`tests/test_prime_rl_component_run.py` and `tests/test_prime_rl_runtime_tasks.py`.
The maintained `qualification/prime_rl/postrun_trial.py` also retains fresh agent
selection and recovery evidence. This route also has [bounded FP32/2048 TensorWave training-to-postrun evidence](reviews/connected-sft-rl-postrun-20261220.json).
Qualification remains unassessed; BF16/64K RL and LUMI RL remain unqualified.

The native managed-service schema-2 extension adds explicit policy replicas and
an optional frozen judge. Hub consumes native per-replica submitted/effective
configs, optional judge configs and `judge-parent.json`, without orchestrating
services. It joins the exact task/device/command population, the judge parent,
each pinned `services-ready.json` engine/frontend ownership and endpoint, closed
engine population, shared BF16 trainer receipts and completed cleanup. The native
producer owns request draining and journal verification. Original singleton
schema-2 records retain their existing contract. No service is inferred from a
GPU count or silently removed to fit an allocation. Traceability:
`tests/test_prime_rl_component_services.py` and the existing component readers.


## Native evaluator resident-weight observations

P07: native postrun evaluation options may include the pair
`--runtime-verification hf-resident-v1` alongside the five required options.
Reject duplicate, unknown or malformed options before execution. Bind the
executed policy to both retained requests and the native candidate; requested
verification cannot silently fall back to an unobserved result. Plain results
cannot claim runtime verification. Legacy absence remains unverified.

For observed results, join native attempt/job/model/nonces, process/spec/report
pins and scoped summaries, then retain the complete evaluation file inventory.
Require commands, selected samples and logs, including valid empty logs. Check
all referenced observations, journals and native outputs against their producer
pins and recheck the inventory before publishing. Extra files outside native
output sets are pinned and preserved without being interpreted. Inspect relocated files while
preserving historical paths as identifiers. Native owners retain tensor and
scoring verification; Hub never reconstructs those algorithms. Simulation and
release/descendant restrictions remain in force. Contract tests live in
`tests/test_prime_rl_evaluation_runtime.py` and the entrypoint suite; the native
CPU qualification exercises the public command with real model scoring.

EV20: optional `hf-resident-v1` verification belongs to `oellm-eval`, using its
ordinary native CLI and the actual HF model that scores each request. Compare
all registered checkpoint-backed tensors with safetensors values after the
explicit dtype cast, including proven tied aliases and integral buffers. Retain
before/after observations and detect source-path, registration, storage and
mutation changes through the scoring interval. Derived buffers remain separately
observed; they are not checkpoint-backed weight claims.

Bind each observation to the exact attempt, job, model artifact and selected
source IDs. Reconcile every native request, response and repeat with the complete
saved output set. A successful process without complete matching evidence cannot
establish verification. Reject unsorted source selections before execution.
Simulation always prevents promotion of `runtime_model_verified`. Unobserved
routes remain usable with that field false; numerical/config/tokenizer parity,
remote attestation and environment qualification remain separate.

Domain tests: native `tests/test_posttrain_resident.py`,
`tests/test_posttrain_hf_runtime.py`, `tests/test_posttrain_runtime.py`, and the
route/retention suites. `qualification/native_resident.py` retains an actual
CPU comparison with the ordinary evaluator. The explicit CPU CI job installs
the supported HF runtime; lightweight installs may omit those optional tests.

EV21: native `oellm.posttrain_lcb prepare REQUEST --output NEW_DIRECTORY`
freezes a retained LiveCodeBench development cohort without importing benchmark
code or decoding opaque strings. The request pins dataset revision, official
config (`release_v6` cumulative or `v6` increment), source-file membership and
exact ordered compound question keys. Optional date bounds use the pinned native
inclusive naive-midnight semantics; an explicitly selected out-of-window key
fails rather than being silently dropped. Preparation preserves original lines,
derives four `(platform, question_id, sample_index)` completion tuples per question,
and verifies inputs, retained copies and producer source before publishing its
manifest. Existing outputs are refused; failed new directories retain their
evidence. Preparation grants no dataset admission, population completeness,
Taskboard-window approval, generation, decoding, executor or grading qualification.
Native tests: `tests/test_posttrain_lcb.py`; integration and reviewed scope:
[LiveCodeBench preparation](../integrations/oellm-eval/LCB.md).

EV22: the optional native `oellm.posttrain_lcb` pipeline accepts any explicit
nonempty prepared question cohort with four completions each. The frozen plan
defines the total population; incomplete or duplicate evidence cannot shrink its
denominator. `generate` preserves the official
system/user prompt through the model's template and retains completion identities,
tokens and finish reasons. Decode, extraction, official wrapper grading and
reduction execute only through an explicitly admitted isolated runtime. Grade
reservations are exclusive and permanent: resume reuses first records and launches
only untouched completions. Interrupted sampler work stays unsealed until explicit
writer-stop attestation finalizes retained bytes as partial. Immutable reports
include all planned slots and preserve official raw outcomes, with separate
integrity and typed infrastructure attribution. No decision, selection or release
score is adopted. [The native integration](../integrations/oellm-eval/LCB.md)
records source pins, reconstruction and scoped CPU validation; actual runtime
admission and real four-question execution remain unqualified.

EV23: the optional owner-native local Docker/systemd LCB runner binds its image
archive and extracted source manifest, daemon facts, observer and site budgets.
An independent service and per-attempt guard own exact container cleanup; cleanup
is serialized and retains the first scientific receipt. A protected supervisor
gates baseline observation, retains complete worker frames, and holds the scope
for frozen final kernel counters. Positive cleanup observes container and cgroup
absence. Typed resource/residual facts remain separate from raw official results;
recovery never promotes a failed attempt. Authored ordinary-image qualification
is distinct from real-profile admission and other-host qualification. Native
`tests/test_posttrain_lcb_docker.py` and the namespace-package boundary regression
cover this implementation; [scoped evidence](reviews/lcb-native-docker-20261222.json)
retains live authored controls and the explicit unqualified failure modes.


### P06 native recovery boundary (22 December)

`hub prime-rl resume PREP --step N --output NEW_PREP --bindings PROFILE
--allocation JOB` delegates native seal and preparation in a Site-bounded recovery
runtime stage, then calls the unchanged run entrypoint. It requires an explicit
step, fresh output, recovery-enabled stopped-task records and the original pinned
parent. Optional `--placement` selects pinned native placeholder bytes for new
hosts/ports; native frozen-science validation remains authoritative. No auto-latest,
weight-only fallback, historical optimizer reconstruction or controller Torch/DCP.

The Hub binds native `plan.recovery`, pinned `recovery.json`, configured recovery,
completion metadata and absolute attempt update offsets. Rank/judge state evidence
remains opaque. Final checkpoint audits use the original absolute horizon; the
run result counts only updates performed in the resumed attempt. Preparation
failures retain their own adjacent operation records and offline status access.
CPU source/contract checks remain distinct from GPU and full composed-run acceptance.

Single-node recovery freezes `restore.topology`, including the trainer/policy/judge
device map, and uses the same native seal/prepare/restore boundary. Hub validates
the colocated lifecycle, exact role names/ports/device slices, trainer process
count and recovery topology. Separated producer payloads retain their existing
shape. Traceability: `tests/test_prime_rl_single_node_components.py` and
`tests/test_prime_rl_runtime_tasks.py`; [scoped review](reviews/prime-rl-single-node-recovery-20261222.json).
