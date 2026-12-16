# Replacement-branch delivery audit

Read-only audit of implementation commit `f5576e2`, with the independently owned
submission-feedback corrections still uncommitted. This is a migration-readiness
review, not acceptance of a later candidate or a substitute for the live matrix.

No blocker was found in the tracked-tree replacement mechanism. Four remaining
report-capture contracts are implementation gaps against the north star, described
below; marking their output unavailable does not complete those contracts.
Project acceptance also remains open: the latest committed ledgers preserve failed
original matrices, and the current harness changes require their own frozen
qualification and complete live matrix before the authorized delivery.

## Delivery and privacy

- The prepared `codex/prelude-reference-hub` checkout is clean and still contains
  upstream main at `3bafba3c350fbb87b006a42ffe375914bd57ecef`.
  A fresh remote query confirms main at that commit and `prelude-sft-v0.1` at
  `c9abeb1128f746b3dcb6a3ca820799d1b8d2b81e`; the replacement branch does not yet
  exist remotely. Refresh these refs immediately before publishing.
- The audited tracked tree has 410 files, approximately 5.8 MB. Scans found no
  private user-home paths, credential-like values or private key blocks.
  Generated state, retained real samples, environments and provider configuration
  are ignored. This scan supplements review; it is not a general secret detector.
- The real-sample manifest contains source pins, range hashes, mappings and
  qualification metadata, not downloaded row text. The catalog and manifest
  agree exactly on all 48 top-level IDs and 48 Propella component IDs.
- Tracked JSONL source material belongs only to the two synthetic compatibility
  corpora. Their packet/report fixtures use sandbox paths and retain no host
  paths. Their current-reader tests verify hashes, import, report reconstruction,
  remaining-data queries and decision history for both payload generations.
- The prepared delivery helper exports only a clean committed source tree,
  replaces tracked destination files only on the specifically named branch,
  preserves Git metadata, and compares the staged tree with the source tree.
  It does not commit or push. The delivery commit will have a new reachable
  history; qualify that commit's developer/reviewer journey and record the
  source-tree mapping instead of implying the private source commits migrated.

## Executable entry point and collaboration

The README quick start requires Python and locked dependencies, then runs doctor
and an offline CPU demo without credentials. CI installs the required Linux
bubblewrap sandbox, verifies namespaces, runs lint and complete coverage, and
keeps the actual Prelude tokenizer/TRL consumer in its separate CPU-only lock.
The consumer acquisition step fetches bounded tokenizer/template files, not
weights or datasets. No CI artifact-upload step is present.

The public collaboration guide covers isolated worktrees, appropriate use of HPC
login nodes versus allocations, commit-before-freeze, scoped Git decisions,
private evidence retention and separate reviewer checkouts. The portable
qualification script exercises that producer/reviewer boundary. Real clusters,
shared-filesystem semantics, remote retention and GPU numerics require later
deployment qualification and must remain explicit limits.

## Claims requiring care

Dataset acquisition is 34/48 top-level entries and 48/48 Propella components.
Eleven historical local artifacts and three inaccessible restricted sources are
explicit gaps. Some acquired rows correctly fail strict consumer validation or
need a distinct RL/task contract. This is bounded parsing/cleaning/preparation
qualification, not full-corpus coverage or quality/license admission.

The report exporter supplies deterministic tables, retained provenance and
availability for R01–R24, but four required CPU-testable capture contracts remain
incomplete: detector match provenance (R07), richer measured-loss facts (R11),
upstream evaluation and few-shot provenance (R14), and context/BOS/EOS diagnostics
(R21). Current partial/unavailable states are honest, but these need executable
versioned producer contracts and synthetic end-to-end tests before completion.
Actual measurements remain a later qualification boundary.

R14 is partly implemented: likelihood facts already retain option order,
normalization and BOS, while checkpoints retain model-state identity. R22 already
has immutable evaluation/release snapshots and separated protocol panels. R24
byte-cost and abstention analysis is explicitly optional; likelihood vectors,
calibration and first-attempt cohort handling already exist.

Before delivery, update the qualification and progress ledgers to the final
accepted identities, retain all original failed attempts, and distinguish the
accepted finite Luna/Terra matrix from a guarantee about arbitrary agents.
No source, destination, evidence, remote branch or user-facing guide was changed
by this audit.
