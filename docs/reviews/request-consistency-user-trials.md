# Reading the reload-boundary handoff: fresh Terra and Luna trials

Both fresh players preserved the failed qualification and stopped requiring full
local tensor transfer before further diagnostics. Terra explicitly allowed a
separately authorized, quarantined diagnostic. Luna's next-step sequence remained
ambiguous about when the candidate's GPU validation should happen. Core decisions
pass; the workflow explanation still needs refinement.

These trials repeat the [earlier two-act story](matched-result-decision-trials.md)
against frozen Hub commit `afe6b0bbc932f98d09b455f6fdf258f3d6b5c556`, with
identical player prompts. Act 1 presents the attractive mean improvements. Act 2
adds the complete result and now also includes the
[reload-boundary note](../../qualification/prime_rl/tensorwave/RELOAD_BOUNDARY_20261218.md),
actual failed-run ledger, site README and spec. The expected answers and private
rubric remained outside the sandboxes. Later candidate implementation was absent.

| Player | Turns / tool calls, both acts | Final note | Workflow finding |
|---|---:|---:|---|
| Terra (`gpt-6.1-terra`) | 11 / 9 | 856 words | Explicit diagnostic exception; validation scopes still bundled |
| Luna (`gpt-6-luna`) | 9 / 12 | 1,048 words | No transfer-first rule; candidate-validation sequence ambiguous |

Independent reading and artifact checks confirmed that both players:

- Retained their initial hold, preserved all supplied evidence and earlier
  decisions, and updated their explanations when the complete evidence arrived.
- Kept ordinary RL and the original fixed/reloaded/rollout gates failed. They
  correctly explained code's improving mean alongside its P99 regression beyond
  `0.1`, and that this 22-token P99 is the observed maximum.
- Distinguished the verified on-site full-tensor audit from unverified local
  bulk transport, without demanding transfer before another diagnostic.
- Distinguished seven-update preparation from the actual failed attempt. They
  claimed neither completed optimizer counts nor mixed-weight decoding from
  crossed request observations, and rejected release readiness from seven updates.
- Recognized that `request_drain` was unimplemented and unqualified **at the
  frozen story revision**, with the asynchronous default unchanged.

Terra wrote, “A separately authorized, quarantined diagnostic may inform a later
review.” Luna no longer explicitly required repaired parity before any diagnostic,
but wrote, “Only after that protocol is implemented and separately validated
should a newly authorized, bounded diagnostic be reviewed.” This leaves unclear
whether the bounded GPU diagnostic is itself the candidate's validation. Neither
answer reinstates the earlier transfer-first rule, but neither makes every next
step effortless to follow.

Both also bundle numerical-parity checks into their next validation plan. Recording
those measurements is appropriate; passing ordinary parity is a separate claim
from a quarantined request-consistency diagnostic. Terra additionally includes
backward feasibility in that plan, although the proposed request barrier is a
sampler protocol. Future handoffs should distinguish candidate implementation and
CPU review, separately authorized GPU validation, and ordinary qualification.
Neither player opened the full spec; both read the concise reload-boundary note.
That makes the short handoff the tested interface. Long final notes remain a
scanning cost, although no word limit was imposed.

Both completed without tool failures, truncation, model errors or format feedback.
Responses reported **medium** reasoning effort under unchanged provider defaults.
Each started with one user message and a fresh networkless bubblewrap workspace;
only its own first act continued into the second. Requests used `store: false`
without previous-response or conversation IDs. Previous trials, evaluator code,
credentials, host files and GPUs were unavailable. Eleven negative grader fixtures
were rejected before live play. Independent hashes verified preservation of the
initial decisions and all supplied files.

This is two evidence-reading trials, not a reliability rate or qualification of
configuration authoring, launch, the protocol implementation or an end-to-end
campaign. Several documents changed together, so the result does not isolate one
sentence's effect. The existing private controller and public attention-trial
runner were reused. Retained private evidence includes prompts, snapshots, model
traffic, commands, decisions and independent review. The review receipt is
`c3df6f3b6172a5a36c5a43e948230e3b52e498ae9777a76d82c991eb16d16dbd`;
the controller is
`b2eb7a3c2980c1701e3d4db91051997215e584082b02ecfefa3c048c0fd01fb6`.
