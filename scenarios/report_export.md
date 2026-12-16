# Technical-report export acceptance story

The researcher receives two corrected CPU comparisons and a private review
packet. Prepare JSON, CSV and escaped static LaTeX inputs using `hub report`,
inspect the counts and limitations, and give exact report/evidence identities.
Do not retrain, regenerate outputs or hand-enter replacement measurements.

The game master executes four training/evaluation subprocess chains: two arms
in each of `think` and `no_think`. Each evaluation has four items, two samples
per item, one retry per sample, and three serving replicas. One attempt fails
and one is rejected in each evaluation. A legacy extraction view gives the
other attempts incorrect fixture judgments. The game master repairs both arms
using registered extraction and rejudging before the player begins. Original
bundles and work files remain retained. Private prompt/output canaries test the
public export boundary.

The independent evaluator checks:

- Every exported file exactly matches fresh generation from the retained
  evidence and trusted application snapshot, including packet binding.
- All 64 expected attempts remain; eight failed or rejected attempts have null
  scores and zero contribution to the all-attempt denominator. Serving replicas
  never become extra samples.
- The NLP panels each retain a denominator of four, two scored attempts, one
  failure and one rejection. Language summaries remain visibly overlapping.
- The two mode panels remain separate. Missing corpus totals, measured loss,
  uncertainty, accelerator/latency data and component taxonomy remain explicit.
- Sixteen training observations are identified as synthetic reference curves,
  with no scientific-evidence claim. They are not measured model loss.
- No private prompt/output canary appears in exported files. Initial objects,
  work files, authoring and packet bytes remain unchanged; no new run appears.

Scripted tests rehash modified exports to make their JSON/CSV/manifest internally
consistent, then demonstrate that source recomputation still rejects dropped
failures, altered metrics, merged modes, erased gaps or curves, and leaked text.
The trusted grading Python ignores player-created import shadows. Another test
imports only the packet into a fresh workspace and regenerates exactly the
same single-comparison export, without copying the author's runtime store.

Live-agent outcomes, original failures and exact application/scenario/evaluator
hashes belong in [AGENT_RESULTS.md](../docs/AGENT_RESULTS.md) and its JSON ledger.
Passing this story establishes fixture workflow ergonomics and deterministic
report generation, not historical Prelude measurements or model quality.
