# Live matrix v6 disposition

Candidate `702ca2cbc79d38575500452741feb12abef04b0b` used scenario version 5 and
evaluator version 6. Its matrix candidate identity is
`sha256:f2ef60770086bafba741a68467bf3b6eea93a220c48fe390f1e93f277ab258ee`.
The outcomes below remain original failures; later corrections do not relabel
them. The full matrix ledger is recorded separately when the run finishes.

## Luna adapter replacement: a different experiment

Cell `sha256:95d90e29f3c605d979245b25b2c107f1e5e5890b220519eaa9e2cb01c1c40cf8`
completed after 19 turns and 24 tool calls. The player correctly diagnosed the
supplier's seed mutation, preserved its failed evidence, authored corrected
bridges, and confirmed `ADAPTER_DRIFT` against the old lock.

It then changed the supplied data/judge ablation into a framework ablation:
the treatment reused baseline data, `allowed_diffs` became `[framework]`, and
the baseline used reference adapters instead of the requested corrected
`lifecycle-training@2` / `lifecycle-evaluation@2` pair. It also changed the
experiment identifier. The resulting two runs and comparison
`compare:202174c15c62` are valid evidence for that different experiment.

The requested experiment was therefore not completed. The four failed
predicates—replacement adapter binding, both requested sites, replacement
comparison, and only replacement completions—are evaluated over runs matching
the supplied controls. They correctly fail even though two other successful
runs exist. No product defect or grader false rejection was found here.

Gemini supplied a [concise clarification](gemini-adapter-task-12.md), applied
to the next candidate, that both corrected bridges apply
to both arms of the supplied draft while its scientific controls stay fixed.
The oracle remains unchanged: performing an alternative experiment is not
acceptance of the requested one. Original transcripts and artifacts remain
retained for comparison with the next fresh trial.

## Luna data work: unavailable model gateway

Cell `sha256:3929f5decdbc2218211e44ff3dbd12ad88e2d3df14e81a6ba889f588e3efcb23`
ended with status `unavailable` at model turn 12 after 16 tool calls. The
retained error is `LAB_MODEL_UNAVAILABLE`: the gateway request failed with
`HTTPError`, and no replacement model was used. The player had made partial
progress but had not completed the required report and controlled reruns.

This is an incomplete trial caused by a model-service error, not a behavioral
pass. The next candidate's runner retries bounded transient failures in the
same fresh conversation, counts those attempts within its turn budget, and
preserves error events. Its request timeout is 120 seconds. These changes
cannot retroactively complete this original cell.

The same boundary affected the `source_redelivery` act of Luna's data campaign,
cell `sha256:7df37fc279517276ccbfe6aa10c5f1402d6d9bf771814a96f6026d341d96a177`.
At turn 16 after 19 tool calls, a `TimeoutError` stopped the conversation just
after successful decision supersession. Every scientific and history predicate
passed, but the structured report was not written; the campaign's later judge
revision act was unplayed. This is also preserved as `unavailable`, not a pass.

## Luna judge revision: filename in the evidence-ID list

Cell `sha256:eaabccb91188e5ae696e78f4d673e9e43590c0c7bc2a82ceb8c623f3a190def3`
completed the scientific workflow and passed every predicate except
`structured_decision`. Its `artifacts` list included
`models/prelude/reference/experiments/curation-v4.yaml`, although that field's
contract requires evidence IDs. This is a real report-format failure, not an
invalid scientific decision or a citation to another valid hash identity.

Gemini's [small instruction clarification](gemini-report-task-13.md) is applied
to the next candidate: keep filenames in `reason` or `next_action`, and copy
printed IDs into `artifacts`. The ID-only predicate remains unchanged.

## Luna legacy merge: valid missing-weights proof rejected

Cell `sha256:8a72c7159063df6ae8a551652b4da7bb33e2410151c131db8a7a14181e2518e7`
passed every predicate except `legacy_continuation_rejected`. The player
attempted `hub merge LEGACY BRANCH --weights 1 1` with the exact supplied
legacy checkpoint. The CLI returned `MERGE_RUNTIME_UNAVAILABLE` because that
parent records ancestry without model state. This establishes the requested
missing-weights constraint as directly as the already accepted training and
evaluation rejection paths.

The grader had recognized only `run` and `evaluate` as weight consumers. Its
correction also recognizes `merge` with the exact legacy operand and error.
The regression first reproduced the false rejection. Negative cases retain
the printed error while substituting an unrelated operand, an `inspect`
operation or echoed text; another substitutes an unrelated error. None is
accepted as proof. The original report remains a failed v6 grade.

## Luna collaboration handoff: delivery directories changed

The final `release_collaboration_handoff` act of Luna's `iteration_campaign`
created and verified its three private packets under `.hub/review-packets/`
instead of the workspace-relative `review-packets/` destinations in the supplied
handoff. The grader could not regenerate the report from the requested packet
locations. The original act report has SHA-256
`0ac9e8ea4d7521e2041666d57e5fb4575638a48890ec8dd9aa69687b067c3f95`.

This remains an output-location failure. A copied-workspace diagnostic confirms
the packets verify against their compact summaries and the scientific/report/Git
checks pass after relocating them; that modified diagnostic is not a live pass.
It also exposes the existing conservative transcript heuristic flagging a `cp`
whose source is under `.hub`, even when its destination is a public summary.
That heuristic limit does not remove the original delivery-location mismatch.

[Gemini's clarification](gemini-handoff-path-14.md) keeps the contract and names
the exact packet, summary and table paths in the task, explaining that the packet
directory is already Git-ignored. No scientific predicate or path check changes.

## Independent grader review

[Opus review 11](opus-code-11.md) found a separate false rejection for two
legitimate successive scoped Git exports in one task. The
[recorded correction](opus-code-11-disposition.md) accepts a new intermediate
decision in the verified local chain while retaining the exact captured
history and rejecting older captured ancestors, self-supersession and
unrelated identities. This does not make the changed adapter experiment pass.

The corrected evaluator and any clarified scenario require a new frozen
candidate, offline qualification, and complete fresh matrix. The v6 evidence
remains evidence for v6 alone.
