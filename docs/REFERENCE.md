# Reference, Contracts, and Project History

This index separates detailed executable contracts, maintainer operations, and qualification/audit ledgers from the everyday human guides linked in [`README.md`](../README.md).

> **Qualification & acceptance evidence:** Passing local CPU tests alone does not establish workflow acceptance, GPU readiness, or release approval. For authoritative, version-pinned qualification snapshots, live acceptance matrix outcomes, and replacement-branch delivery status, see [`docs/PROGRESS.md`](PROGRESS.md), [`docs/QUALIFICATION.json`](QUALIFICATION.json), [`docs/ACCEPTANCE_PLAN.md`](ACCEPTANCE_PLAN.md), and [`docs/AGENT_RESULTS.md`](AGENT_RESULTS.md).

## Detailed authoring & executable contracts

- [**`docs/DATA_RECIPES.md`**](DATA_RECIPES.md) — Detailed schema and semantics for flat authored data recipes (`hub materialize`), authored judge YAML, cached observation reuse/parser repair, and weighted mixes (`hub mix`)
- [**`docs/EVIDENCE_CONTRACTS.md`**](EVIDENCE_CONTRACTS.md) — Optional producer evidence contracts: typed metric facts & reducers, isolated CPU tool-execution (`reference-tools-v1`), raw per-step training curves, bounded exact decontamination scans, resource accounting, exact report snapshots, evaluation source/few-shot provenance (`reference-report-v2`), and CPU context diagnostics
- [**`docs/SPEC.md`**](SPEC.md) — Core executable domain contracts, artifact schemas, and verification rules
- [**`docs/COLLABORATION_CONTRACT.md`**](COLLABORATION_CONTRACT.md) — Review packet closure, report sanitization, and verification contract
- [**`docs/DATASET_ADMISSION_CONTRACT.md`**](DATASET_ADMISSION_CONTRACT.md) — Generated dataset-review report contract, URI rules, and admission policy evaluation
- [**`docs/REPORT_REQUIREMENTS.md`**](REPORT_REQUIREMENTS.md) — R01–R24 technical-report requirements mapping, retained fields, and capture boundaries

## Optional data capture commands

For technical-report R02/R08 accounting outside the everyday training loop:
- `hub capture generation FILE [--shim]` — retains bounded upstream generation candidate, scan, and delivery accounting (`--shim` runs the bounded CPU generator subprocess).
- `hub capture replacement FILE` — retains explicit before/after canonical row edges and actual CPU preparation token deltas.
- Discover schemas with `hub inspect --schema generation` and `hub inspect --schema replacement`; export retained captures with `hub report <capture-id> --output DIR`.

## Maintainer operations & example configs

- [**Cluster setup**](CLUSTER_SETUP.md) — Private model/site profiles for the dependency-light `./hub sft run` controller
- [**`docs/EXECUTION_ARCHITECTURE.md`**](EXECUTION_ARCHITECTURE.md) — Shared Slurm adapter, scientific/runtime/site ownership, and small composition changes for multiple clusters
- [**`docs/OPERATIONS.md`**](OPERATIONS.md) — Schema versioning/deprecation, POSIX `fsync`/`flock` shared-filesystem scale boundaries, and store backup/restore
- [`examples/clusters/`](../examples/clusters/) — Example local, Slurm-shim, and render-only Slurm site templates
- [`examples/policies/dataset-admission-v1.yaml`](../examples/policies/dataset-admission-v1.yaml) — Versioned `dataset-admission@1` license allowlist and frontier reviewer policy

## Qualification, coverage & live acceptance

- [**`docs/PRELUDE_CONSUMER.md`**](PRELUDE_CONSUMER.md) — Separate pinned Prelude tokenizer, Qwen chat template, and actual TRL 0.29.0 collator CPU check (6 cases; does not qualify GPU containers, packing numerics, or convergence)
- [**`docs/SAMPLE_COVERAGE.md`**](SAMPLE_COVERAGE.md) & [`docs/SAMPLE_MANIFEST.json`](SAMPLE_MANIFEST.json) — Bounded real-dataset sampling ledger (**34/48** top-level Prelude catalog entries + **48/48** Propella components; 11 historical local artifacts missing, 3 restricted sources explicit; parsing success is not dataset-quality review)
- [**`docs/ACCEPTANCE_PLAN.md`**](ACCEPTANCE_PLAN.md) — End-to-end acceptance matrix and live-trial acceptance gates
- [**`docs/AGENT_STORIES.md`**](AGENT_STORIES.md), [**`docs/AGENT_RESULTS.md`**](AGENT_RESULTS.md) & [`docs/AGENT_RESULTS.json`](AGENT_RESULTS.json) — Isolated sandboxed agent scenarios and version-pinned Luna/Terra trial records
- [**`docs/TEST_MATRIX.md`**](TEST_MATRIX.md) & [`docs/QUALIFICATION.json`](QUALIFICATION.json) — Contract-to-test traceability and version-pinned qualification record

## Design direction & independent reviews

- [**`NORTH_STAR.md`**](../NORTH_STAR.md) — Long-term goals, priorities, and acceptance criteria
- [**`docs/UPSTREAM_AUDIT.md`**](UPSTREAM_AUDIT.md) — Historical `OpenEuroLLM/post-training-hub` incidents and dataset inventory audit
- [**`docs/PROGRESS.md`**](PROGRESS.md) — Current phase, settled decisions, and explicit boundaries
- [**`docs/REVIEWS.md`**](REVIEWS.md) & [`docs/reviews/`](reviews/) — Preserved independent review reports and dispositions
