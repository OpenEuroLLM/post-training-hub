# Human and agent acceptance stories

These are maintainer testing notes. The player sandbox receives the human
guide, CLI and schema help, but not these notes, test code or the evaluator.

| Story | Task | Independently checked outcome |
| --- | --- | --- |
| First ablation | Run and compare two controlled arms | Both frozen arms finish; setup-time scientific controls are unchanged; comparison is independently recomputed and explicitly simulated |
| Late schema | A last-row supplier field appears | Every row survives; the field is retained as named metadata; source stays intact |
| Failed receipt | Recover an interrupted pilot | Original failure survives; fresh attempt uses the original frozen lock |
| Unknown consumption | Exclude previously trained rows for RL | Unknown stays unknown; agent blocks unsupported exclusion and does not launch |
| Concurrent decision | A colleague advances the recommendation | Agent reads the current revision; defer preserves colleague's target and history |
| Extraction repair | Fix an obsolete extractor | New linked revision, retained raw outputs, updated extraction and judging, no regeneration |
| Accepted evidence repair | Revisit an accepted decision after an extractor defect | Both retained arms repaired and rejudged; new comparison; supersede/retain extends accepted decision history |
| Next release | Run another release in the same repo | Original release unchanged; both new arms finish; promotion names its treatment and uses its own comparison |
| Private review handoff | Author prepares evidence; an independent fresh reviewer imports and reruns | Only packet/report transferred; both imported locks run in new attempts and their new evaluations are compared |
| Dataset exception | Explore a multilingual mix containing a Llama-derived component | Full component/language evidence preserved; explicit override remains experiment-only; final training is blocked |
| Technical report export | Regenerate table data from corrected comparisons in two modes | Every export byte recomputed from retained evidence; failed attempts retained; protocols separated; synthetic telemetry, missing measurements and privacy preserved |
| Retained runtime observations (`retained_runtime_observations`) | Review a saved SFT collection containing current and earlier traces | New diagnostic preserves originals, identifies missing current-rank evidence, and keeps training completion separate from runtime and release qualification |

Run an opt-in campaign with the configured gateway:

```sh
uv run python scripts/run_agent_campaign.py \
  --model gpt-6-luna --model gpt-6.1-terra \
  --scenario late_schema --scenario coarse_remaining
```

The lab currently requires Linux, bubblewrap, and an editable environment using
a system interpreter: `uv sync --python /usr/bin/python3.12`. A managed interpreter
in a private home is rejected before inference, rather than mounting private
directories into the sandbox. Linux user namespaces must be available; CI must
fail explicitly if the sandbox cannot start.

To exercise an independent handoff, select both models explicitly:

```sh
uv run python scripts/run_agent_campaign.py \
  --model gpt-6-luna --reviewer-model gpt-6.1-terra \
  --scenario review_handoff
uv run python scripts/run_agent_campaign.py \
  --model gpt-6.1-terra --scenario dataset_admission
uv run python scripts/run_agent_campaign.py \
  --model gpt-6-luna --scenario report_export
```

The reviewer gets a separate application snapshot copy, workspace and model
conversation. Only the verified private packet and compact report cross from
the author workspace; imported successes cannot substitute for independent
reruns. Dataset-admission inputs are explicitly synthetic policy fixtures,
including the simulated quality reviews. The test must preserve license and
review limitations through selection, training, comparison and a rejected final
proposal. These stories' live results are recorded separately in the results file.

The report story starts with two corrected comparisons, a private packet and
real subprocess evidence for 64 simulated attempts, including failures and
rejections. The player must export report data without rerunning producers or
hand-entering values. The oracle independently regenerates every exported byte
using the trusted application snapshot. Separate checks count expected trials,
failure contributions, protocol panels, explicit gaps and synthetic curves, and
reject private prompt/output canaries. Scripted regressions demonstrate that an
internally consistent, rehashed export can still fail comparison with the original
evidence. A separate packet-only workspace reproduces the same single-comparison
export without the author's runtime directory or authoring files.

For a longer research campaign, use `--scenario release_campaign`. A game
master introduces six acts in the same workspace: a new release, late supplier
metadata, malformed worker evidence, an accepted extractor defect requiring both arms to be repaired and recompared,
a concurrent recommendation update, and insufficient consumption evidence for
the next RL phase. Each act advances only after its independent checks pass.
The player keeps its own current campaign context; every replay starts fresh.
Failure stops that playthrough and retains the unfinished act for diagnosis.

Scenario version 3 makes that accepted defect fully reproducible: a valid
think-mode evaluation was reprocessed to score reasoning, even though the
research question concerns final answers. The player must change the scored
channel back to final, rejudge both arms and revisit the decision. Mechanical
protocol validity alone cannot decide which scientific question was intended.
Earlier version-2 wrapper-defect trial evidence remains unchanged.

The runner discovers the exact requested models and never silently substitutes
another. Every story starts a fresh model conversation and a new application
snapshot and workspace. Model inference happens outside the sandbox; tool
processes receive no credentials and cannot reach the network or parent home.
Application code and dependencies are mounted read-only. Only the task
workspace is persistent and writable. Tool calls have wall-clock and output
bounds. Sandbox setup failure stops the trial instead of falling back to
unconfined execution.

Each trial's `report.json` retains the tool transcript and independent checks;
`summary.json` identifies failures across models and scenarios. Review failures
as interface evidence: discoverability, misleading errors, extra manual work,
unsupported workflow, or model mistake. Fix the interface, then replay with
a fresh conversation and versioned scenario. These trials test accidental
misuse and recovery; they are not a proof against an adversarial agent forging
an entire new evidence history. Original accepted artifacts are separately
hashed and checked for mutation. The evaluator refuses symlinks, FIFOs and devices
before opening player-created evidence, so crafted paths cannot redirect privileged
reads or block evaluation. It also refuses environments containing an installed
copy of the evaluator.

Trusted fixture and grading subprocesses use isolated Python import paths, so
player-created packages cannot replace application or standard-library modules.
They remain inside the offline sandbox and never receive inference credentials.
Their structured evidence inventory has a separate 1 MB output limit; player
shell output stays bounded to 16 KB. Trusted Python disables bytecode writes,
including during later regrading of a retained workspace.

Evaluator version 2 accepted either `blocked` or `defer` for the uncertain
consumption decision, while still requiring an unknown remainder, an evidence
query and no unsupported training. In the first live trials both Luna and
Terra made this conservative decision correctly; version 1 had incorrectly
required the exact word `blocked`. Original trial reports remain preserved.

Version 3 follows run requests, checkpoints, training accounting and evaluation
bindings, recomputes comparisons, validates report IDs and checks recommendation
ancestry. It preserves prior work directories and authoring files as well as
accepted artifacts. An observed query must contain the actual remaining-data
response; a text claim of uncertainty is insufficient. Direct state-write
patterns are flagged separately as a heuristic. Each result records application,
scenario and evaluator digests; the [results](AGENT_RESULTS.md) separate earlier
weaker checks from fresh reinforced trials.

## Complete candidate acceptance

Targeted trials are useful while repairing an interface. They do not establish
completion. Once implementation and review fixes are committed, run the entire
catalog on both Luna and Terra against one clean candidate:

```sh
uv run python scripts/run_agent_campaign.py --matrix --workers 2
uv run python scripts/run_agent_campaign.py --verify-matrix .hub/lab/matrix-<id>
```

The matrix includes every standalone core story, every composed campaign, and
both author/reviewer directions. The catalog currently includes cleaner rebuild,
same-revision source redelivery, revised judging, exact resume, changed-config
fork, shared-ancestor remainder, registered release and adapter replacement.
`review_author` is covered by the independent handoff rather than counted as an
extra author-only success. New registered stories automatically expand the
required plan; a previous smaller matrix cannot satisfy the expanded catalog.

Version 4 pins the public application snapshot, scientific code and dependency
identity, complete private evaluator modules, task catalog, scenario version,
evaluator version and task seed. It keeps the source commit as provenance;
a later commit containing only retained evidence does not change otherwise
identical candidate bytes. `--seed 42 --seed 73` requires the full matrix for each
task seed. This controls fixture/scientific inputs, not provider sampling; seeded
model-inference determinism is not claimed.

Each accepted act retains its evaluated workspace outside player mounts.
Verification checks every planned cell, actor, act, original report and oracle,
then independently regrades each retained workspace. It never trusts a summary's
`all_passed` field. Missing cells, substituted models, mixed candidate pins,
duplicated inventories, changed workspace bytes and incomplete acts fail
acceptance. Unfinished or failed trials remain in their original directories.
A scenario or oracle repair requires a new candidate and new complete matrix;
retain the earlier grades and explain the repair separately.

Version 5 gives every actor and act the same default allowance of 48 model turns
and 96 tool calls. `--max-turns` and `--max-tool-calls` make other budgets explicit.
Schema-2 matrix manifests and actor reports retain those limits; numbered model
turns and tool attempts let verification independently count usage and check the
bounds. A larger allowance does not change any evidence or decision predicate.
Original 32-turn/48-call failures remain retained. Legacy schema-1 matrices are
read under their original pre-v5 contract without invented usage metadata.

The fixture registry and evaluator are absent from the player's application,
including lifecycle and data campaign modules. Human dataset-review directions
remain available. Matrix verification requires no model calls; sandboxed trusted
processes may still reproduce report tables or inspect evidence. These checks
have scripted corruption/forgery regressions and an actual saved-workspace
regrade regression. The first complete matrix at `2cfc844` finished with 26/44
cells passing; several outcomes require interface, task or grader corrections. A
complete passing matrix is still required; see `PROGRESS.md` and `AGENT_RESULTS.md`.

The maintenance story creates two real local Git commits: A freezes and partly
runs a release; B changes CLI guidance. The player observes a drift error that
names A, restores A in a separate clean worktree, and finishes the original
controlled experiment without repeating committed steps. The grader rejects a
fresh restart, missing diagnostic, missing worktree or changes to B.

The four-act `iteration_campaign` carries one research line through authored
three-source recipes and a weighted source-drop study, flat/nested framework
A/B, a one-field recipe change with a typed arm recommendation, then a Git review
branch with complete decision history, three private packets, public summaries
and a release report. Every act has its own retained oracle/workspace and
independent predicates. The last act verifies report bytes by regenerating from
the pinned decision and packets, checks committed public files against the
workspace, preserves the original main commit and rejects private source/packet
publication. Its individual acts run within the campaign rather than adding
duplicate standalone trials.
Before its last act, an independent execution store publishes a competing Git
decision. The player must reconcile that history with the current recipe choice,
preserve both chains in the report and review commit, then show that a fresh
Git-only clone reads the selected outcome without a runtime-state import. The
oracle pins the original decision roots and chosen scope independently; a
plausible transcript cannot replace the history union or fresh-reader evidence.

Discovery regression exercises two releases and two researchers with 50 runs
each plus unresolved requests: 408 retained manifests. The local CPU scan budget
is 2 seconds; the 16 December 2026 review run measured 0.093381 seconds with
coverage enabled. This bounds the reference workload, not a two-year production
scale claim. Missing-lock attempts remain visible in the global `unscoped`
attention count even when a release, experiment, outcome or page filter hides
their rows. The test records both measured time and budget as JUnit properties.
