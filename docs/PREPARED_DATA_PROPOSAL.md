# Reusing prepared SFT data

**Proposed producer extension; not implemented.** This closes PT-09's full-corpus
startup gap while keeping the hub a thin adapter. The morning's bounded 9B and
64K tests can use the existing path. A full-corpus launch needs measured
preprocessing and verification costs first.

## Reuse what already exists

[`post-training@dc94ffc`](https://github.com/OpenEuroLLM/post-training/tree/dc94ffcd228bf504d74449dfb1d77ea52f2870c2)
already documents a two-job workflow: `submit.py --tokenize-only` warms Hugging
Face caches on one GPU, then training with the same config reuses them. That
command constructs the model/trainer, and cache misses recompute. The hub's
current `prepare_run.py` integration does not expose this phase; per-attempt
export paths also affect cache fingerprints.

The missing capability is **model-free CPU preparation with a verified artifact
that training loads without recomputing**. Native filtering/mixing, TRL's
tokenization/packing, and HF Datasets' Arrow storage remain the implementations.

The [published Phase 1 probe](qualifications/prelude-phase1-schema-20261217.json)
also confirms a source boundary to carry through this interface: explicit Dolci
normalization and field mapping pass 31 of 32 actual rows through Prelude CPU
preparation. Retain original metadata and admission alongside the export; the
native entry's fixed OpenAI parser cannot consume those source rows directly.
The ambiguous tool-result rejection stays visible until reviewed.

## Two small producer services

Following the ports and service-layer approach in *Architecture Patterns with
Python*, keep the boundary explicit without adding a workflow framework:

| Boundary | Responsibility |
|---|---|
| Native `prepare_sft_data(config, output)` | Bind the tokenizer/template, reuse native processing and pinned TRL preparation, verify exact supervision, and publish packed Arrow data with its manifest. No model weights or scheduler needed. |
| Native `load_prepared_sft_data(config, path, expected_id)` | Verify and memory-map an existing artifact. Reject missing/incompatible data before loading weights. Never filter, tokenize, shuffle or repack on this path. |
| Hub adapter | Bind the artifact and its provenance to an authored run through the existing run interface. Preserve data admission and evidence; avoid regenerating the conversational export. |
| Execution site | Supply CPU/GPU resources, container, storage and paths. A cluster change does not redefine the scientific data recipe. |

The native config should make raw data and prepared data mutually exclusive.
A thin producer CLI can expose CPU preparation; a future `hub sft prepare-data`
wrapper would delegate to it. Keep those proposed commands out of the current
quickstart until implemented and qualified.

TRL 0.29's processed-data support needs care: `skip_prepare_dataset` avoids
repacking, but its `assistant_only_loss=True` guard still rejects token-only
input. The native bridge must require and validate supplied assistant masks and
test actual collator labels. Merely disabling the flag would allow accidental
full-sequence loss. A temporary adapter to private TRL preparation methods must
be version-pinned and differentially tested; an upstream public helper is
preferable.

## Identity, ordering and collaboration

The reusable data key binds conversational content, tokenizer/template bytes,
special tokens, transforms, filters, mixing, seeds, context, packing policy,
effective defaults, and implementation versions. **Map batch sizes and worker
partitions belong in that identity:** TRL's batched best-fit packing can produce
different layouts when these change. The resulting artifact also pins every
file, its ordered packed rows, masks and sequence boundaries.

Exclude temporary paths, attempt IDs, weight locations and cluster topology from
the semantic key. Retain original source locations, source/variant IDs and the
full reference in a linked provenance receipt. Matching payload bytes never
transfer another dataset's admission or license approval.

Publish through a private staging directory and an atomic completed manifest,
under a per-output lock. Readers consume immutable artifacts; concurrent users
must not repair or overwrite them. Resume retains the artifact and ordering with
the existing science and world-size requirements. Changing context, data or
packing creates a new artifact. Reuse does not certify RNG or sampler recovery.

## Exact verification still matters

The current native verifier scans the complete dataset and builds an exact
sequence/mask multiset **on every rank**. A warm cache does not remove that cost.
The first implementation can retain those checks while eliminating repeated
tokenization and packing; it must not promise fast full-corpus startup.

A later, separately qualified optimization could perform full exact parity once
during CPU artifact creation, verify artifact bytes once per shared publication
or node-local copy under an immutable read contract, then require every rank to
agree on artifact identity, runtime/collator compatibility, schema and masks.
Different runtimes need actual parity evidence. Aggregate token counts cannot
replace sequence order, supervision positions or duplicate multiplicity.

Acceptance needs raw-versus-prepared equality, including Unicode, tools,
reasoning and packing boundaries; cold-cache execution with preprocessing made
to fail if called; corruption and stale-policy rejection; concurrent readers and
interrupted publication; unchanged resume identity; and relocation that retains
original provenance. These are CPU integration tests. Distributed failure
propagation and filesystem behavior still need site qualification.
