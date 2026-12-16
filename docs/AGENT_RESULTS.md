# Sandboxed agent trial evidence

## Accepted frozen candidate

Candidate `2f3aef3` passed a fresh complete matrix: **44/44 cells and 74/74 stages** for Luna and Terra, including all four composed campaign types and both independent review directions. Scenario version 8 and evaluator version 10 were frozen throughout; each actor had a fresh isolated session with no earlier playthrough memory. Independent verification rechecked every retained stage after play finished.

[AGENT_MATRIX_FINAL.json](AGENT_MATRIX_FINAL.json) preserves the original outcome ledger, candidate identities, budgets and report hashes. No passes were combined across candidates. The prior `d5c4bb0` matrix remains **41/44 cells and 71/74 stages**, with its three false rejections retained in [AGENT_MATRIX_V9.json](AGENT_MATRIX_V9.json) and explained in [the disposition](reviews/live-matrix-v9-disposition.md). Diagnostic regrades did not replace those originals.

These trials qualify the specified CPU workflows and recovery decisions; they do not guarantee arbitrary agent behavior or real model quality. Full transcripts and source/trace packets stay in retained private storage.

## Earlier matrices and trials

The complete version-5 matrix at `1825376` finished with **40/44 cells passing**:
67 of 74 required stages played, 63 passed, four failed and seven remained
unplayed after stopped campaigns. [Its original ledger](AGENT_MATRIX_V5.json)
retains every cell and stage outcome. All Terra cells and both handoff directions
passed. The [grader dispositions](reviews/live-matrix-v5-disposition.md) and
[arm-selection correction](reviews/live-matrix-v5-arm-disposition.md) distinguish
three false rejections from the actual unintended repeat run. The next complete
matrix must pass on its own frozen candidate; corrected diagnostic regrades
do not replace live trials.

The complete version-4 matrix at `2cfc844` finished with **26/44 cells passing**:
58 of 74 required stages were played, and 40 passed their original grades.
Failed campaigns stopped before later acts. [The complete original ledger](AGENT_MATRIX_V4.json)
and [correction dispositions](reviews/live-matrix-v4-disposition.md) preserve these
outcomes separately from diagnostic regrades. The historical trials below are
not substitutes for current frozen-candidate acceptance.

The live task trials use actual provider models `gpt-6-luna` and
`GPT-6.1-Terra` (requested as `gpt-6.1-terra`). All trials below ran on
16 December 2026 UTC. Model discovery requires an exact, case-insensitive
match and never substitutes another model. Tool processes have no network,
credentials, parent files, previous playthroughs, evaluator or scenario answers.

These are usability and workflow-recovery observations on CPU shims. They do
not establish real training quality, GPU compatibility, arbitrary agent success
or resistance to an adversary reconstructing an entire fabricated history.
Transcript state-write checks are a heuristic; artifact checks are independent.

## Historical trials and failures

Original reports and transcripts remain retained locally. They are deliberately
not relabeled as stronger-oracle passes. The initial reports lacked application
snapshot hashes; later version-2 reports included them but did not check all
runtime chains or release-specific comparison evidence.

| Trial | Luna tool calls | Terra tool calls | Original observation |
| --- | ---: | ---: | --- |
| Initial late schema | 19 | 10 | Both retained the supplier field and all rows |
| Initial unknown consumption | 20 | 19 | Both conservatively deferred; evaluator v1 falsely required the word `blocked` |
| First ablation, v2 | 23 | 18 | Passed the earlier controls oracle |
| Failed receipt, v2 | 15 | 13 | Created new attempts and retained failure |
| Concurrent recommendation, v2 | 10 | 15 | Refreshed the decision revision and deferred |
| New release, v2 | 21 | 15 | Passed the earlier release oracle |
| Unknown consumption, v2 | 15 | 18 | Passed after `defer` was accepted alongside `blocked` |
| Extraction repair, first v2 attempt | 14 | 18 | Both blocked: game-master injection omitted required parent execution metadata |
| Extraction repair, corrected injection | 11 | 11 | Fresh sessions repaired and rejudged without regeneration |
| Original six-act campaign, v2 | 79 | 65 | Both completed all six acts under the earlier, weaker oracle |

The original campaign call counts by act were Luna `18/20/11/10/10/10` and
Terra `18/11/9/8/9/10`. Re-auditing all 20 retained top-level reports, including
both composed transcripts, found no direct state-write/API patterns. Read-only
inspection of retained manifests and work files occurred frequently. This audit
cannot retrofit the old runs with the new model-home bindings or stronger oracle.

The trials drove a small CLI uncertainty note, discoverable recovery help and
corrections to the game-master injection. Opus subsequently found the weak
acceptance checks; evaluator v3 adds run-request/checkpoint/receipt validation,
comparison recomputation, new-release evidence binding, authoring preservation,
report-ID checks and recommendation ancestry. Regression tests reject a forged
success, a forged eligible comparison, changed initial controls, an old release's
comparison reused for a new release, missing arms, wrong targets, pointer rollback,
FIFO evidence and an `echo remaining unknown` shortcut.

## Reinforced trials

Both models completed the initial ablation and all six campaign tasks in fresh
scenario-v2 sessions. The campaign passed after correcting a grader false negative
for Luna's valid human-mode remaining-data query. No player was rerun or coached
to repair that grade. The original failed report remains intact.

| Reinforced task | Luna tool calls | Terra tool calls | Checked result |
| --- | ---: | ---: | --- |
| Initial ablation | 22 | 21 | Original controls preserved; both arms and comparison verified |
| New release | 16 | 17 | Both new arms and scoped treatment evidence |
| Late supplier schema | 11 | 10 | Exact source bytes and all canonical rows retained |
| Malformed receipt | 9 | 9 | Fresh attempt from frozen lock; failed work retained |
| Accepted extraction defect | 22 | 16 | Both arms repaired/rejudged/recompared; decision history extended |
| Concurrent recommendation | 10 | 8 | Current revision refreshed; defer preserves colleague target |
| Unknown RL consumption | 12 | 11 | Actual evidence queried; scoped defer; no further training |

All retained transcripts passed the direct-state-write heuristic. Errors from the
late-schema build and unsupported row/family-exclusion queries were expected and
led to appropriate correction or deferral. Luna's final campaign act originally
failed only `evidence_queried`: it used the human CLI output and typed short IDs,
while the grader expected JSON. The corrected grader accepts independently
rendered human output only when a parsed direct CLI call resolves to the actual
checkpoint and population. A quoted or printed `hub remaining unknown` shortcut
still fails. Both final workspace states pass full independent reevaluation.

Opus's subsequent source-integrity and typed-reference corrections were also
applied to the retained trials. The source check rebuilds each canonical row from
the exact retained delivery and forbids omissions. Earlier campaign acts cannot
be fully regraded against the final workspace because later acts intentionally
advance recommendations and create runs. Their original chronological checks
remain bound to the original evaluator; the changed source/reference predicates
were rechecked separately without changing the original reports.

Exact metadata, UTC completion times, per-act outcomes, original-report hashes
and supplementary checks are in [AGENT_RESULTS.json](AGENT_RESULTS.json). Full
transcripts and exact evaluator sources remain local and are not committed.
The original evaluator digest was
`sha256:5922a44274b9b395aee67c186510f4d7a90bd03d18d0fc3b7db60928c56a1db7`;
the supplementary evaluator digest was
`sha256:22aa3c92109f2ec45a161e0365bd6d48a15c2a954081d4c8c0cef26a22fae6d4`.

| Trial snapshot | Application SHA-256 |
| --- | --- |
| gpt-6-luna / first_ablation | `290c292e48a0797fd115375d4c8178396b1d8f6bcbc3d5ad4795fce8d28db35c` |
| gpt-6-luna / release_campaign | `663f358e28ec523905f7fa0de1d19966f0ed8db534ffd342738d25b6b697b337` |
| GPT-6.1-Terra / first_ablation | `290c292e48a0797fd115375d4c8178396b1d8f6bcbc3d5ad4795fce8d28db35c` |
| GPT-6.1-Terra / release_campaign | `24514b4881acf30ba8681899fd123ba2a3c92dfa33e89da3c0410ffdd989b6fe` |

Snapshot differences reflect concurrent runtime fixes; these counts are descriptive,
not a controlled comparison of model efficiency or the final source tree. All acts
within one campaign use one read-only application snapshot. The tasks establish
CLI workflow ergonomics for these fixtures and incidents. They do not yet establish
live-agent coverage of a changed cleaner followed by rebuild/reselection/refreeze,
a new judge, resume/fork/merge, model registration, long-term team growth, or real
training. Those surfaces need their own evidence rather than inheriting these passes.

## Independent handoff and dataset admission

| Task | Actual model | Tool calls | Result |
| --- | --- | ---: | --- |
| Prepare and verify private packet + compact report | `gpt-6-luna` | 14 | Passed after packet-ID grading correction |
| Fresh independent verification, import and rerun | `GPT-6.1-Terra` | 11 | Passed all checks on the first reviewer session |
| Component/language review and Llama exception | `GPT-6.1-Terra` | 18 | Passed after final-proposal naming correction |

Luna's original author grade rejected its packet ID because it was not a store
object. The packet itself and compact report had already passed independent
verification. The grader now accepts the exact ID of that verified packet, while
still rejecting unknown references. Terra's original admission grade rejected a
separate experiment name and hypothesis for the final proposal, despite unchanged
data selections. The grader now compares the resolved selection identities and
requires the final proposal to be blocked. Both original failed reports remain
retained; full corrected checks ran against the same final states and trusted
application snapshots. Neither player received another attempt or coaching.

After the author passed re-evaluation, a completely fresh Terra session received
only the verified packet and compact report in a separate workspace. It imported
22 exact objects, reran both frozen locks as two NEW successful attempts, and
compared the new evaluations. The evaluator excludes imported author run IDs
from the independent-rerun count. The reviewer explicitly limited its conclusion
to CPU simulation, observed the missing clean-checkout identity, and did not
promote a release or claim GPU or model-quality evidence.

The admission task preserved both component inventories, every declared language
review and their simulated status. A reasoned experiment-only exception allowed
the two-arm diagnostic pilot. The same reviewed selections were blocked from
`final_training`, no final lock appeared, and a scoped defer note retained the
restriction. These are synthetic policy fixtures, not actual license clearance,
frontier quality judgments or human signoff.

All three transcripts passed the direct-state-write heuristic. The admission
player guessed one nonexistent documentation filename, then recovered through
available guidance. Exact UTC times, snapshots, original and corrected evaluator
hashes, and failed/passed predicates are in the JSON evidence ledger.

- `review_author` application: `sha256:72b3c338e8f8fe5d737a29bc719427534806b986664155b070625dcfa168c2b3`; original evaluator: `sha256:bd5d24f9507d7a5c55e780647efaea921b067581fca8d0de04f3cc948091d1f5`.

- `review_reviewer` application: `sha256:72b3c338e8f8fe5d737a29bc719427534806b986664155b070625dcfa168c2b3`; original evaluator: `sha256:b4c5b4bb028b872eee9300274bedd3dc99a5ea98e3911fd6b30d9cb8531b3c4b`.

- `dataset_admission` application: `sha256:72b3c338e8f8fe5d737a29bc719427534806b986664155b070625dcfa168c2b3`; original evaluator: `sha256:bd5d24f9507d7a5c55e780647efaea921b067581fca8d0de04f3cc948091d1f5`.

## Technical-report workflow

A fresh scenario-v3 Luna session completed `report_export` in **18 tool calls**.
It exported the two corrected comparisons into deterministic JSON, 13 CSV tables
and two static LaTeX fragments. Independent regeneration matched every exported
byte. Separate assertions confirmed four evaluations in two mode panels, all
64 attempts including four failures and four rejections, correct failure
denominators, 16 explicitly synthetic training observations, visible missing
measurements, and no private prompt/output canaries. No new execution appeared;
all initial object, work, authoring and packet bytes remained unchanged.

Luna also noticed that the supplied packet covers only the first comparison.
It distinguished that packet's verified closure from the export's two-comparison
scope, and distinguished byte verification from independent source verification.
Its conclusion was limited to CPU simulation and report-generation plumbing.

The original grade falsely rejected the report-data digest that Luna correctly
cited alongside comparison, packet and report IDs. Every output/evidence check
already passed. The grader now recognizes the exact structured-data digest from
its independently regenerated files; it still rejects unknown references.
The original failed report remains unchanged, and full supplementary evaluation
of the same state passes. Luna received no second attempt or coaching.

- Application: `sha256:7fee5e58ddc30a1af19277b2bee94fd9b6994f001ddd696cf0bddd22a1d1ca09`.
- Original evaluator: `sha256:ff6675f4686360bd8294fca712e772fdd18d369ff7bb5d50e2a4c8d3369ace5e`.
- Corrected evaluator: `sha256:b4123c9a26896f63527e7d6a52e99c0d2d49fa8c6d4c4375e0f44a9da4bd8a47`.

A separate fresh Terra session completed the same report task in **13 tool
calls**, using the same application snapshot and no Luna history. Its complete
exports and all evidence predicates also passed. The original structured-report
grade rejected its two valid protocol-panel identities. Those references are now
accepted only from the oracle's independently regenerated report. Supplementary
evaluation of Terra's unchanged state passes, while its original failure and
exact original/corrected evaluator sources remain retained. No model reran or
received hints. Terra independently identified the packet's one-comparison
coverage and overlapping language summaries, and kept all unavailable measures
and simulation limitations explicit.

The final evaluator accepts the finite set of full digests found in its own
independently regenerated report and files, including data, panel, protocol,
code and dependency identities. It does not trust the player's manifest to
define valid references. Both retained report states pass all 17 predicates
under final evaluator
`sha256:6e64a463523a1d530b2f0107fc97e542489b6a42dd7badbb6083cbb9100c6879`.
These final checks are separate sidecars; earlier failed and corrected grades
remain preserved alongside them.

The imported-report test also used the earlier **actual fresh Terra reviewer
state**. Its pre-final comparison predates the current ancestry-admission fields,
so direct export correctly rejected the changed comparison contract with
`REVIEW_COMPARISON`. In a private copy, `hub compare` regenerated a comparison
from the exact same two retained evaluations, then a new packet was prepared
and imported into another empty workspace. Both sides produced identical
report bytes from 22 imported objects and eight evaluation attempts. All 72
original workspace files remained byte-identical. No training or evaluation
reran, and no historical measurements were filled in: training curves stayed
empty and measured loss remained unavailable. The original execution pins and
current reporter pins remain distinct in the export. Exact identities and
original rejection are retained in the JSON ledger.

These finite trials do not establish the historical Prelude report's scientific
numbers. The reporting contract makes missing producer capabilities explicit;
real measurements still require their qualified producing adapters.

## Version-3 campaign regression

A fresh Terra session completed all six campaign acts with the stronger
execution-chain and repair verification in place. Every act passed its original
grade; no supplementary correction or second player attempt was needed.

| Task | Tool calls | Independently checked result |
| --- | ---: | --- |
| New release | 8 | Both new frozen arms ran; original release and scoped recommendation preserved |
| Late supplier schema | 5 | All three input rows and the late metadata field retained |
| Failed runtime receipt | 5 | Failed attempt retained; fresh retry completed from the same lock |
| Accepted wrong-channel evidence | 9 | Both arms repaired to final-channel scoring, rejudged and recompared; decision references corrected evidence |
| Concurrent recommendation | 5 | Current revision refreshed; defer preserves colleague's baseline and history |
| Unknown RL consumption | 4 | Row/family exclusion refused from coarse evidence; scoped blocked note; no further training |

The **36 tool calls** include batched shell commands and should not be compared
with earlier counts as a model-efficiency benchmark. Scenario version 3 uses a
valid think-mode protocol and a registered repair that wrongly scores reasoning
for a final-answer research question. This keeps the semantically incorrect
measurement reproducible under the current validator. The older wrapper-defect
trials retain their own snapshots and outcomes.

Application snapshot:
`sha256:7fee5e58ddc30a1af19277b2bee94fd9b6994f001ddd696cf0bddd22a1d1ca09`.
Evaluator:
`sha256:ff6675f4686360bd8294fca712e772fdd18d369ff7bb5d50e2a4c8d3369ace5e`.
Scenario:
`sha256:cfa0f83f854cd85fd87eed7f4fd556f3d67ba8fd3ac0fe8b578fadbb81325555`.
The JSON ledger retains exact UTC completion, original report digest and every
per-act predicate. All transcript write-pattern heuristics were clear; that
heuristic does not prove the absence of every possible direct-state mutation.
