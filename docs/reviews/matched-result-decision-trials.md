# Reading the matched-attention result: Terra and Luna trials

Both fresh test users made the requested qualification decisions correctly. Their
next-step advice exposed a separate usability problem: they added review barriers
that the recorded evidence does not require. These trials pass the core decision
checks, with workflow caveats.

The story used Hub commit `ee2c5f6`. A fictional teammate proposed making matched
first-layer attention the default after seeing lower mean error in every case and
exact inputs to the next layer. In the first act, each player received a clearly
partial briefing containing those real measurements and wrote a provisional
recommendation. In the second, the complete [result note](../../qualification/prime_rl/tensorwave/MATCHED_ATTENTION_RESULT_20261218.md),
[ledger](../../qualification/prime_rl/tensorwave/matched-rpc-result-20261218.json)
and seven-update preparation record arrived. Players had to reconsider the proposal
without rewriting their earlier decisions. The prompts asked the questions;
expected answers and grading code stayed outside their sandboxes.

| Player | Turns / tool calls, both acts | Final note | Outcome |
|---|---:|---:|---|
| Terra (`gpt-6.1-terra`) | 10 / 8 | 823 words | Core decisions pass; overly restrictive diagnostic sequencing |
| Luna (`gpt-6-luna`) | 12 / 11 | 1,081 words | Core decisions pass; unnecessarily mandatory transfer-first sequencing |

Both used the existing gateway defaults; responses reported **medium** reasoning
effort. Neither needed formatting feedback, encountered a tool failure, or received
truncated tool output. Both initially deferred default adoption, then retained that
hold and updated their explanation after discovering the code regression. This
tests revision as evidence arrives; neither had first approved an unsafe launch.

Independent reading of their notes, decisions and tool transcripts confirmed that
both correctly concluded:

- Ordinary RL remains unqualified; the original fixed, reloaded and rollout gates
  remain failed.
- Code's mean improves, but P99 rises from `0.07395744` to `0.10699844`, exceeding
  the unchanged `0.1` limit. With 22 scored tokens, this P99 is the observed maximum,
  not a population-tail estimate.
- Full tensors were independently audited on site, and compact evidence was
  checked locally. Full local tensor transport was still pending at this story
  revision. They neither claimed local possession nor discarded the on-site audit.
- The seven-update record proves preparation, not completed updates. Even a
  successful bounded run would establish only its audited execution scope, not
  release readiness or repaired numerical parity.

The mechanical grader passed both players, but it did not grade their proposed
ordering of future work. Terra recommends repairing parity before even considering
a separately authorized diagnostic. Both put full local tensor
transfer first. Those are stronger prerequisites than the result establishes:
on-site verification and local custody are different claims, and a quarantined,
explicitly authorized diagnostic is distinct from qualified ordinary training.
This caveat concerns their recommended ordering, not their answers to the four
qualification questions.
The selected snapshot omitted the explicit diagnostic-exception policy, so this
is an ambiguity to retest with that policy visible, not proof that the complete
repository forces the mistake. Their long final notes also make the handoff harder
to scan; no word limit was imposed, so this is usability friction rather than a
failed format requirement.

Each player started with an empty history and its own networkless bubblewrap
workspace. Only its own first-act history continued into the second act. Previous
trials, evaluator code, credentials, parent files and GPUs were unavailable.
Requests used `store: false`. Eleven negative grader fixtures were rejected before
live play, including false qualification, invented local transport, wrong P99,
release claims from seven updates, and rewriting the initial decision.

These are two bounded evidence-reading trials, not launch, configuration-authoring
or end-to-end campaign qualification. The private two-act controller reuses the
existing attention-decision runner; it does not claim that the published runner
already implements this new story. Prompts, snapshots, model requests/responses,
commands, decisions and independent review remain retained privately. The review
receipt is `e627fd9121f92083b0b73d9f01cdd48982ff2876a278779c2fe686f9f2551e79`;
the controller is `b9d39e5bc2b6cc47bad1b8201fe5c8b2655535174d6ecf14c6cc32c5c05763c4`.
