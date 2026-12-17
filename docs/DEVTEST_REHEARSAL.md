# Rehearsing a model release through real GitHub PRs

After the replacement passes its current GPU qualification and 48-cell agent
acceptance, use two composed campaigns to test the collaboration loop on GitHub.
This is a plan, not a record of completed trials. The controller owns activation
after those results are accepted; the wider story catalog is a backlog, not an
additional requirement to pass all 53 stories before starting.

The exercise should show that an author can propose a change, an independent
reviewer can verify its evidence and ask useful questions, and the team can revise
or backtrack without losing history. Actual PRs, discussion, CI and merge/closure
state provide the evidence for the GitHub part. Synthetic training remains
synthetic throughout.

## Set up one clearly fictional release

Branch from the exact accepted replacement commit into
`devtest/prelude-campaign-rehearsal` in `OpenEuroLLM/post-training-hub`. Record the
accepted commit, scientific code/dependency pins and qualification evidence before
creating any task branches. If that staging branch already exists, reconcile it
with its retained rehearsal history; do not reset it or discard earlier runs.

Use `models/devtest-finch/v0-rehearsal/` for the fictional **Finch rehearsal
release**, with the decision scope
`simulation/devtest-finch/v0-rehearsal/sft`. Start from committed synthetic
fixtures and CPU producers. No additional GPU reservation is needed just to test
the PR process. Keep `simulation: true`, the fictional release name and **DEVTEST
ROLEPLAY** visible in reports and PR titles/bodies.

Task branches use `devtest/finch/<run>/<task>`. Every PR targets the single staging
branch. `main`, `prelude-sft-v0.1`, the accepted replacement branch and production
release records are outside the write scope. Do not create production tags or
releases, change repository protection rules, upload runtime artifacts, or merge
the rehearsal back into a production branch.

The user has authorized these controller-mediated branch, PR, review and comment
interactions once the acceptance gate passes. There is no extra permission round
to initiate this plan. A real problem outside the rehearsal's scope returns to
Jonathan rather than becoming an unsolicited production change.

## Run two composed campaigns

Use the existing [collaboration workflow](COLLABORATION.md) and
[evidence contracts](COLLABORATION_CONTRACT.md). Commit authored inputs before
freezing; retain private packets and commit only their sanitized reports.

| Campaign | Challenge and sequence | Required outcome |
|---|---|---|
| **1. Propose, review and repair** | An author proposes one controlled recipe or selection change for Finch and opens a real PR with an authored explanation and evidence pins. The controller introduces one bounded defect in a disposable handoff copy, such as a missing packet member or a report from the previous comparison; retained originals stay intact. A fresh reviewer verifies/imports it, identifies the mismatch and asks specific questions in the PR. The author repairs the handoff or reruns affected evidence, and answers through a revision of the same PR. A fresh review pass checks the new head. | The first defective handoff is rejected and retained. The corrected report, packet and experiment agree; questions are answered, required CI is current, and the accepted PR is merged only into the devtest staging branch. |
| **2. Compete, discover and backtrack** | Two authors start competing fake-release proposals from the same staging base. Review and merge one valid proposal. The other now has a stale base or scoped decision; then reveal a bounded discovery that invalidates part of the adopted proposal, such as an omitted fixture language group or a stale evaluation view. The players must refresh live state, inspect both histories, repair the affected comparison and explicitly supersede or reconcile the decision. Use a correction PR if the earlier proposal has already merged; do not rewrite it out of history. | At least one stale review/decision is detected rather than reused. A reviewed correction preserves the prior evidence and decision ancestry. The final staging record matches its verified comparison. The competing PR is either correctly revised and merged, or closed with an explicit rejection/supersession rationale and a link to the accepted outcome. |

Keep this bounded: normally one PR for the first campaign and two competing PRs
plus, if needed, one correction PR for the second. Do not turn each catalog story
into a separate PR. Add a third campaign only for a named gap left by these two.
An honest decision to retain a baseline or close a bad proposal is a valid outcome;
a fabricated improvement is not.

Use the existing `hub recommend` and `hub decision export` expected-pointer and
reconciliation rules where decisions conflict. Never hand-edit generated records
to make histories agree. The controller's hidden scenario specifies the defect
and expected predicates before players start; players receive the research task
and discoveries at the intended time, not the grading answers.

## Keep the roles fresh and GitHub actions controlled

Each author and reviewer starts in a fresh session with an isolated checkout and
runtime store, without network access or GitHub credentials. Include Luna and
Terra in opposing roles across the two campaigns. They cannot read earlier
transcripts, hidden scenario answers, another player's workspace or retained
session memory. Explicit handoffs supply the current PR source, relevant
discussion and required evidence; isolation must not prevent legitimate review.

The trusted controller alone has GitHub access. Players propose an exact action
and its content; the controller checks its target, scope and evidence before
performing it and returns the actual result. A player saying an action succeeded
does not establish that GitHub accepted it.

Before every role kickoff, re-review or GitHub mutation, refresh the current PR
state and description, head/base commits, comments and review replies, required CI,
mergeability and changed dependencies. Compare these with the last reviewed state
and decisions. Explain what changed and what action is needed. Do not deliver an
old summary as current state or reuse approval after material changes without a
new review.

Kickoffs distinguish **reviewing another author's work** from **receiving review
feedback**. The reviewer returns findings, a recommendation and complete proposed
review text. The author first receives a briefing that shows each targeted
question, with numbering, attribution and source link where available; only then
does it choose and carry out the scenario-authorized fixes and replies. Preserve
those decisions in the handoff instead of silently answering for the author.
This bounded roleplay may handle its feedback autonomously; unrelated actual
project feedback still follows Jonathan's normal discussion workflow.

Use only genuinely available, authorized GitHub identities. With one principal,
clearly labelled author/reviewer roleplay comments are real discussion, but they
are not an independent formal GitHub approval. Never impersonate a second user,
fabricate an approval or relax branch rules to evade self-review restrictions.
Record unsupported formal review actions explicitly. If required GitHub policy
cannot be satisfied, leave the affected action blocked rather than grading a
pretend merge as successful.

## Grade the outcome independently

The grader reads retained GitHub API snapshots, object IDs/URLs and exact Git
commits, alongside independently verified Hub artifacts. Player narratives and
PR comments are claims to check. The minimum predicates are:

- Every branch/PR/action stayed within the permitted devtest scope, and GitHub
  records the intended PR creation, discussion, revisions and final merged or
  closed state. A merge targets only `devtest/prelude-campaign-rehearsal`.
- The reviewer actually received and checked the relevant current head/base.
  Questions and replies remain visible; a changed head, base or dependency
  triggered the appropriate renewed review. Formal review status is reported as
  GitHub recorded it, separately from the independent sandbox review outcome.
- Required CI results belong to the relevant commit. Pending, failed, absent or
  stale results were not counted as passing checks or bypassed to merge.
- A fresh reviewer verified/imported the packet and recomputed the comparison
  against the committed sanitized report. Code/config/data/checkpoint identities,
  declared differences, budgets and simulation scope agree; a comment containing
  a convincing table cannot substitute for that check.
- The intended defect and stale concurrent decision were detected. Repairs keep
  failed attempts, replaced reports and superseded evidence addressable. The
  final scoped decision preserves the necessary histories and matches the actual
  staging-branch file after reconciliation/backtracking.
- `main`, `prelude-sft-v0.1`, the accepted replacement and production releases are
  unchanged. GitHub received no private packet, raw trace, model weights, dataset
  artifact, credential or private infrastructure locator.

Keep pass, fail, blocked and unsupported distinct. A platform limitation may
explain a missing capability; it cannot turn an unperformed action into a pass.
Fix a genuine interface defect on an appropriate branch, retain the failed grade,
and repeat the affected campaign with fresh players and a newly pinned candidate.

## Retain a small campaign ledger

For each campaign, retain one compact sanitized summary in
`docs/devtest/<run>/` on the devtest branch. Record the scenario version, accepted
base and execution code/dependency pins, role/model identities, PR URLs and
head/base/merge SHAs, hashes of before/after GitHub snapshots, report/packet and
artifact IDs, predicate outcomes, and failures/fixes. Keep earlier grades when a
campaign is repeated.

Store raw transcripts, full packets and detailed controller snapshots privately
with their hashes, access conditions and retention owner. Transfer evidence
locally between controlled sandboxes; do not upload it as a PR attachment or CI
artifact. Git contains authored configs, safe synthetic fixtures and compact
reports only. Follow the existing evidence contracts rather than inventing a
new service or catalog for this exercise.

The rehearsal is complete when both campaigns have an independently checked
outcome, meaningful review/revision and backtracking history, and coherent GitHub
and evidence records. Preserve the devtest history for inspection. Completion
does not publish Finch, promote a real model, or authorize a production merge.
