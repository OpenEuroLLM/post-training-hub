# Optional producer evidence

These CPU contracts exercise complete capture and reporting paths. They retain
producer claims and validate their internal consistency. They do not authenticate
an external producer or measure real model quality, GPU training or hardware cost.
Old scalar evaluation bundles remain readable; missing facts are never backfilled.

## Metric facts and reduction

Evaluation bundle v2 requires `metric_evidence` v1. Each observation binds its
attempt, item, task, language, sample, retry, output hash and scored-view hash.
Pairwise candidates must equal the evaluated checkpoint. Duplicate attempt IDs
and duplicate item/sample/retry keys fail validation.

Every recipe declares `retry_schedule: prescheduled` and
`retry_policy: first_attempt_only`. All attempts remain in exported failure and
status counts. Each estimator uses retry zero once per item/sample. A later retry
cannot silently become a new sample or improve a failed first attempt. Serving
replicas never change the sample population. Code pass@k uses independent samples
within an item; items with fewer than k samples leave that estimate undefined.

Classification preserves a confusion matrix, including an explicit unknown
prediction. Macro-F1 omits a class only when it has neither expected nor predicted
members. Safety denominators include every expected member of the relevant class.
An unknown judgment does not invent an answer/refusal label: the exact false
refusal/compliance rate is unavailable, accompanied by lower/upper bounds and an
unknown rate. Accuracy still counts unknown outcomes in its expected denominator.

Likelihood vectors retain each option's likelihood, length, declared option order,
normalization, target, tokenizer and BOS policy. Ties select the first declared
option. Optional prior likelihood is retained for inspection but the current
recipe explicitly applies no prior correction. Sum normalization uses conditional
log-likelihood scores. Mean normalization produces a score-normalized distribution;
its log loss, Brier and calibration-gap units say so and do not claim calibrated
model probabilities. If any required first-attempt vector is missing, these loss
and calibration estimates are unavailable over the whole cohort. The exporter
retains the missing-vector rate; dropping difficult items cannot improve a delta.

Corpus BLEU uses retained clipped n-gram counts and lengths, Unicode whitespace
tokenization, effective order and no smoothing. It is a declared reference variant,
not an unqualified substitute for an upstream SacreBLEU signature. Pairwise fits
use connected panels, a symmetric edge prior and a mean-zero Bradley–Terry MM fit;
they are not Elo updates. Report-wide fits pool only matching scientific protocol,
panel, judge, rubric and recipe identities across evaluations. When one subject
occurs in multiple evaluations within that panel, the fit is `duplicate_subject`
with no ratings. Select an explicit report evaluation snapshot with one evaluation
per subject; reruns and repairs never silently add weight. Individual evaluations
remain available. Invalid observations belong to their own panel; disconnected
and nonconverged fits remain explicit.

Primary-metric uncertainty uses a deterministic seeded item-cluster percentile
bootstrap. All samples/retries for an item stay together. Fewer than two items
have no interval. An undefined metric has `undefined_metric`, not an invented
zero or interval. Nonprimary metric rows have no bootstrap seed/confidence claim.
Paired differences require exact item/sample/retry keys and strata. Comparisons
with bound baseline/treatment candidates report **treatment minus baseline** for
both deltas and intervals, regardless of command argument order. The exported
left/right IDs and values retain that argument order. Legacy comparisons lacking
arm bindings explicitly report `right_minus_left`; their arm identities are never
guessed. Missing captures, absent tasks and unmatched cohorts produce availability
rows with matching arm or left/right names, never inferred deltas.

The optional authored suite `examples/suites/reference-safety-code.yaml` runs
refusal/answer classification and synthetic code-harness facts through registration,
evaluation, repair and reporting. Register it with `hub register suite FILE`, then
use its returned reference with `hub evaluate MODEL_OR_CHECKPOINT --suite SUITE`.
Its harness outcomes are fixtures, not real generated-code testing.

## Multiturn tool execution

`examples/suites/reference-tools.yaml` selects `sandbox: reference-tools-v1`.
This optional profile requires Linux bubblewrap and `/usr/bin/python3`. It never
falls back to host execution when isolation is unavailable.

The raw generated fixture program is JSON with a `turns` list of one to sixteen
`{op, args}` calls and a maximum encoded size of 64 KiB. Operations are `add`
(integer delta and expected counter value), `read`, `resource` (fixture or missing
resource), and `sleep` (a deliberate timeout). The only state is a scratch counter
between zero and one hundred. Arbitrary generated Python, shell, paths and network
operations are never executed.

Each invocation crosses an actual subprocess boundary. Bubblewrap unshares network
and other namespaces, mounts system Python and the worker read-only, clears the
environment, and exposes only per-call scratch as writable host storage. Retained
isolation observations contain loopback only and the fixed LANG/PWD environment.
The parent enforces a 250 ms deadline and kills the process group on timeout.

Tool capture v1 binds raw generation plus tool-channel content, conversation and
ordered turns. Each turn records active profile constraints, parse/schema/AST
validity, call hash, status, process evidence, pre/post state and hashes, and whether
a side effect occurred. Invalid programs, state conflicts, constraint violations,
timeouts, missing resources and sandbox startup failures stay distinct. No failed
tool attempt can receive a positive scalar score. Truncated evaluation attempts
remain in the expected population and receive zero under the evaluation protocol.

Numeric/extraction/judge replay never invokes tools again. It preserves process and
state evidence and rebinds only the protocol digest after confirming unchanged raw
and tool-channel generation. Changing tool calls requires a new evaluation.
`tool_turns.csv` exports hashes and outcomes, not private arguments or raw traces.

## Raw training curves

Optional training telemetry v2 retains one unsmoothed observation per committed
optimizer step. Each point includes cumulative optimizer position, attempt-local
input/supervised-token counters, loss, learning rate, `loss_numerator`,
`loss_denominator` and a timezone-aware ISO-8601 `observed_at`. The denominator
must equal that step's supervised label count; input tokens, cumulative tokens
and delivered-but-uncommitted examples cannot substitute for it. Loss must equal
numerator divided by denominator within a relative floating-point tolerance of
`1e-12`. Zero loss is valid; zero denominators and nonfinite values are not.

The payload declares `smoothing: {method: none}` and an `observation_clock`.
Timestamps must increase strictly within each attempt, compared as instants across
timezones. `wall_clock` denotes observed times. `synthetic_optimizer_step` requires
simulation and uses a deterministic fixture clock, not measured training time.
The reference worker uses 2000-01-01 UTC plus cumulative optimizer-step seconds,
so its interrupted/resumed curve preserves step order. Its loss remains a
synthetic formula without a model forward pass.

`training_curve.csv` exports all raw fields and their clock/smoothing definitions.
Join retained lineage when constructing a cumulative token axis across attempts;
the attempt counters restart on resume. Raw numerator/denominator pairs support
reproducible token-weighted aggregation. Apply any display smoothing separately
and retain its recipe with the report. Telemetry v1 keeps its original validation
semantics; exports leave unavailable raw-loss/time/smoothing fields null rather
than inferring them from older scalar curves. Receipts without telemetry remain
valid historical evidence with no invented curve.

## Bounded decontamination scans

New decontamination annotations retain optional `scan_evidence` v1 alongside the
original sidecar. It binds the canonical artifact, sidecar digest, exact benchmark
suite dependency, every scanned record and its input-view hash, and every matching
benchmark item and prompt digest. Verification independently recomputes coverage
and match pairs from the retained canonical records and suite prompts.

The implemented matcher is `normalized-exact-scan@1`: join ordered message content
with newlines, Unicode-casefold, collapse whitespace and compare the whole result
with each whole normalized benchmark prompt. Its equality threshold is explicitly
1.0; it does not tokenize or claim n-gram, fuzzy, semantic, reasoning-channel or
tool-argument detection. Multiple benchmark items with identical prompts remain
distinct match pairs; a scanned source record is counted once. The benchmark
capture is bounded to 10,000 items and 16 MiB of UTF-8 prompt text.

Protocol v2 suites supply their validated repository/revision/configuration/split,
bounded content digest and item-to-source bindings. Protocol v1 suites remain
readable with upstream provenance explicitly unavailable. The no-suite built-in
fixture has a declared synthetic local source; it never supplies invented upstream
facts. Historical annotations without this capability produce a missing-capture
availability row rather than acquiring new observations.

`decontamination_scans.csv`, `decontamination_benchmarks.csv`,
`decontamination_rows.csv` and `decontamination_matches.csv` export counts, matcher
semantics, source pins and generated identifiers. Benchmark text and user labels
remain in the private evidence; unrestricted text is not copied to public tables.
The complete suite/canonical closure survives review-packet transfer, and the same
tables reproduce in a separate workspace without the author's files. These facts
establish a bounded exact scan, not full-corpus cleanliness or an authenticated
upstream source.

## Requested, allocated and consumed resources

Terminal local execution receipt v2 includes allocation capture v1. Requested
capacity, observed allocation and consumed usage are separate lists with explicit
units and optional hardware model. Capacity supports logical CPUs, accelerator
devices, compute dies and MiB. Usage supports process wall seconds, CPU seconds,
device hours, die hours, billing-unit hours and MiB. Units are never implicitly
converted or summed across incompatible hardware.

The actual local observer knows requested resources and process wall duration.
It does not know reserved hardware, CPU time, accelerator model, billing, submission
or scheduler-allocation times. Those fields stay unknown. Optional
`synthetic_allocation(...)` lets an adapter supply visibly simulated scheduler
facts and distinct device/die accounting for integration tests. It cannot turn a
local request into measured GPU allocation.

All captures bind job, site, status and observed process start/end instants. Known
submitted/allocated/start/end times must be ordered. Retry origin and attempt
ordinal stay explicit or unknown. Duplicate unit rows, bool/NaN quantities and
conflicting claims for the same job/site fail validation. Reports count each job
once, retain retry links, and export `allocation_timeline.csv` and
`allocation_units.csv` without presenting synthetic units as measured cost.

## Exact report snapshots

Technical report v2 records immutable `selections` and the exact
`evaluation_snapshot` in both report and manifest. `scope_snapshot` records each
requested scope's chosen immutable decision; all reconciled Git history decisions
remain roots, including independent superseded chains. A newly exported release root
may discover new observations, making a new cohort explicit. Regeneration uses the
previous immutable snapshot and ignores subsequently added observations and local
recommendation changes. `hub report --snapshot PREVIOUS_EXPORT --output NEW_DIR`
verifies the prior export first. Repeat private `--packet` paths when the snapshot
binds them, so those packets can be independently revalidated.

Observational evaluations may inspect partial training checkpoints for progress
plots. Observation spec/wrapper v2 records independently derived `subject_complete`.
They remain excluded from controlled comparisons. Older wrappers have unknown
completeness in report rows. New model observations use the same registered
`reference-cpu-weights@1` fixture identity as training registration.

The export README groups repeated availability reasons by measure and affected
subject count. `availability.csv` keeps the complete per-artifact ledger. JSON,
CSV and TeX regeneration verifies retained bytes and claims, not original producer
authentication or scientific validity.

## Evaluation population provenance (R14)

Protocol version 2 adds `population_provenance` version 1; protocol version 1
remains readable under its original rules. The small optional reference preset
`reference-report-v2` emits synthetic provenance, while authored complete v2
protocols can retain external source claims. Every source records its repository,
immutable revision (full commit or SHA-256), configuration, split, bounded content
digest and simulation flag. Source pins are claims, not authenticated downloads.

Every evaluated item binds a source row plus exact prompt/reference hashes. Its
ordered few-shot list retains source/row IDs and demonstration text, with exactly
the declared number of examples. Repeated shots and use of the target row as its
own demonstration are rejected. Shared demonstrations across different questions
remain valid. Source digests are rederived from all retained rows; unused sources,
missing items, conflicting row content and mutable revisions fail validation.

All provenance participates in the frozen protocol identity. Changing a source
revision or demonstration order invalidates a controlled protocol comparison.
The CPU producer renders demonstrations in the retained order. Report v3 exports
`evaluation_sources`, `evaluation_population` and `evaluation_fewshot`, hashing
free-form labels and keeping all prompt/reference text in the private evidence.
Historical report v1/v2 bytes still verify through their original column sets.
New exports from historical evidence mark uncaptured fields unavailable.

## Context, generator and stopping diagnostics (R21)

The optional `context_evidence` v1 block binds every retained evaluation attempt,
its rendered input, raw generation, checkpoint, lock and exact protocol. The
`reference-report-v2` CPU producer emits it automatically. Older or external
bundles may omit it; their context diagnostics remain unavailable. A capture
cannot omit failed attempts, repeat an attempt or refer to another population.

The producer uses `preparation.build_tokenizer` to retain actual byte-BPE input
and generation token IDs. Its complete tokenizer fingerprint, configured maximum
length, BOS/EOS IDs and insertion policy are separate from the requested model's
tokenizer identity. The position limit is explicitly a declared reference budget.
Neither is evidence of an upstream tokenizer qualification or a real model's
context capability. All captured results retain simulation labels.

Fixed-text requests record nominal input and generated lengths in Unicode
codepoints; actual token counts may differ. The bounded `token_fixture` producer
also generates seeded fixed-token and needle cases before evaluation. Its lengths
use reference-token units, and needle records retain private text plus an exact
token position. Reproduction verifies those controls against the retained bytes.
The data-generation seed is independent of per-sample decoding seeds, so repeated
decoding preserves the same generated input. The fixed-text preset uses the
protocol's base seed for its generator receipt. Explicit generator requests require
protocol v2; they cannot be silently ignored by a legacy producer.
Plain ASCII needle text excludes special-token markers, avoiding ambiguous token
placement. The CPU generator is capped at 64 Ki tokens per input/output.

Unsupported requests retain a failed attempt with no score or verdict. Their full
input tokenization remains available as a preflight observation, while delivered
input and generated-output counts are zero. Reports mark the model measurement
unavailable; zero work is not a zero-quality measurement. `eos_first` is derived
from the first retained generation token and is null when no token was generated.
The reference inserts no BOS or EOS token; a literal generated EOS marker remains
visible under the explicit `as-generated` policy.

Extraction, judgment and numeric repairs preserve this entire capture except its
protocol digest. Review checks those immutable facts against the parent as well
as rederiving token IDs from retained bytes. Report v3 `context_diagnostics` rows
contain typed lengths, limits, seeds, variants, placement positions and digests.
Prompt/output/needle text and token arrays stay in the private packet. Frozen
evaluation snapshots and portable reviewer imports use the same capture, without
regenerating outputs or querying a model.
