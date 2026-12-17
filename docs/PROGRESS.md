# Progress and Decisions

Read [`NORTH_STAR.md`](../NORTH_STAR.md) at each milestone and before declaring completion.

## Current status

The CPU reference has passed acceptance on frozen candidate `2f3aef3`.

**WP3 integration follow-up (17 December):** The accepted reference still runs
most data processing in hub-local code. Upstream pipeline reuse is not complete.
The next integration must reuse compatible WP3 tools, beginning with
`training-data-packer`, while keeping canonical conversations and data processing
independent of the training backend. This clarification is recorded in
[NORTH_STAR.md](../NORTH_STAR.md); the acceptance results below describe the
existing CPU reference, not a qualified WP3 adapter.

The user has now authorized one TensorWave Slurm node for real GPU integration.
That work is in progress, with environment bindings kept separate so LUMI can
follow as a second site. The CPU acceptance below remains the retained baseline;
real GPU and WP3 integration need their own receipts and qualification.

- **Offline qualification:** All **2,220 tests passed**, covering **100% of 9,300 package statements and 3,484 branches**. The actual Prelude CPU consumer has six passing cases; the fresh author/reviewer journey passed all 32 commands. The scientific implementation is unchanged from those separate checks.
- **Fresh live acceptance:** **44/44 Luna/Terra cells and 74/74 stages passed**, including every composed campaign and both review directions. Independent verification rechecked retained workspaces, receipts, reports, versions and budgets. The [final matrix](AGENT_MATRIX_FINAL.json) contains original grades from this one frozen candidate; earlier failed grades remain in their historical ledgers.
- **Dataset coverage:** Bounded qualification covers **34/48** top-level entries, **48/48** Propella components and **258 retained rows**. Eleven historical local artifacts and three restricted sources remain unavailable. Parsing success does not grant dataset-quality or final-training approval.

Exact pins and evidence hashes are in [QUALIFICATION.json](QUALIFICATION.json). Opus 5.5 high reviewed correctness and the final grader corrections; Gemini 4 Neon high authored and reviewed the human guides. Their original findings and dispositions remain in [REVIEWS.md](REVIEWS.md).

## Delivery

The replacement is on `codex/prelude-reference-hub` in `OpenEuroLLM/post-training-hub`. Commit `ebf5596` exactly matches the accepted source export's tracked tree. Its fresh 32-command author/reviewer journey passed, and independent verification from the migrated checkout passed all 44 retained agent cells. [DELIVERY.json](DELIVERY.json) records the tree mapping, checks and evidence hashes; the follow-up commit changes evidence ledgers only. `main` and `prelude-sft-v0.1` are preserved.

## Stable capabilities and settled decisions

- **Implemented CPU reference loop:** Strict bounded source parsing, canonical cleaning, structural `dedup@2`, flat authored data recipes and weighted mixes, attested dataset-admission policy (license allowlist + Llama final-training restriction), actual CPU tokenization and label masks, immutable scientific locks, independent site bindings, injectable training/evaluation bridges, subprocess local/Slurm shims, cumulative resume, compatible weights-only forks, weighted-merge ancestry, evidence repair, controlled comparisons, Git-scoped decision histories, private review packets, and deterministic technical-report exports (schema v3 with v1/v2 compatibility and optional capture contracts).
- **Architecture:** Small Python ports and filesystem adapters—no central service, workflow framework, or hidden shell defaults.
- **Scope and lineage:** Experiment paths under `models/<line>/<release>/experiments/` own release output scope and may reuse another release's pinned base model. Full-state resume requires its original lock and code; changed-config work uses a compatible weights-only fork.
- **Collaboration and evidence:** GitHub owns discussion; Git owns authored configs, compact review reports, and team decisions; full source/trace packets stay private and local. Unknown evidence stays unknown, and `simulation: true` propagates permanently to all descendants.

## Explicit boundaries

- **CPU reference only:** Passing CPU checks does not qualify real GPUs, cluster/Slurm deployments, shared-storage durability, or training convergence.
- **No producer authentication:** Internal receipt and lineage checks cannot authenticate a fabricated root history.
- **No uploads or full corpora:** No command uploads datasets, models, or artifacts, and full corpora are never downloaded. Bounded sample parsing never approves a dataset for final training; inaccessible local and restricted sources remain explicit.

## Preserved audit ledgers

Historical baselines, earlier matrix runs, and review records live in their dedicated ledgers:

- **Pre-grader-correction CPU baseline (`d5c4bb0`):** [`qualifications/d5c4bb0.json`](qualifications/d5c4bb0.json)
- **Historical baseline (`7fc6822`):** [`qualifications/7fc6822.json`](qualifications/7fc6822.json)
- **Live trials and acceptance plan:** [`AGENT_RESULTS.md`](AGENT_RESULTS.md), [`AGENT_RESULTS.json`](AGENT_RESULTS.json), [`ACCEPTANCE_PLAN.md`](ACCEPTANCE_PLAN.md), and [`reviews/live-matrix-v9-disposition.md`](reviews/live-matrix-v9-disposition.md)
- **Independent reviews:** [`REVIEWS.md`](REVIEWS.md)
- **Sample coverage and consumer check:** [`SAMPLE_COVERAGE.md`](SAMPLE_COVERAGE.md) and [`PRELUDE_CONSUMER.md`](PRELUDE_CONSUMER.md)
