# Native Nine-Arm Prelude RL (32K, Bounded)

This directory points researchers to the corrected native Prime-RL nine-arm Prelude RL recipe at 32K. Native Prime-RL owns the TOMLs, commands, and detailed guides; this Hub entry records the scope, qualification limits, and provenance without duplicating that workflow.

**Status: CPU-checked only; not GPU- or full-pipeline-qualified.** The native preparation, cohort-screening, run, recovery, and scoring frontdoor has **277 CPU checks** at its original reviewed delivery and **68 fresh checks** (with source/dependency metadata) at publication baseline `56089f1e`. The scorer follow-up has **39 focused CPU checks** and a **64-case retained-evidence admission check**. That is not GPU or full-pipeline qualification. Prior actual GPU receipts remain pinned to original native `1b645e75` and verifier `e9189ad7` with their own limits; neither this recipe nor any rewritten ref inherits a broader pass.

## Recipe scope

- **Bounded Run 3d derivative:** Eight optimizer updates across Run 3d's nine reward arms at 32,768 policy context.
- **Single-node 8-GPU layout:** 4 trainer GPUs, 2 independent policy replicas, and 2 judge GPUs serving a frozen judge at 49,152 context.
- **Fresh parent (no historical replay):** Starts from an explicit policy parent—this is not historical Run 2 step 300 optimizer replay.
- **Separate from Poro-source 32K:** The [Poro-source asynchronous 32K diagnostic](../2026-12-23-poro-source-async-32k/README.md) remains a separate, unmodified option.

## Native guide and provenance

- **[Native bounded 32K guide](https://github.com/LumiOpen/prime-rl/blob/1d5e5d30e3dfc945c638d3ee5a27c7071d3590a8/configs/prelude/run3-services/bounded-32k/README.md):** Authoritative TOMLs, prerequisites, site bindings, and step-by-step commands for preparation, stationary cohort yield screening, bounded NCCL training, checkpoint recovery, and scoring.
- **[PROVENANCE.json](PROVENANCE.json):** Pinned source, ref/PR identities, source-file hashes, validation scopes, and history equivalence. Native publication is owned externally and verified separately.

**History-rewrite note:** Publication history metadata was rewritten—107 original commit trees are unchanged, the publication verifier gitlink points to an equal-tree rewrite, and publication baseline `56089f1e` clarifies the scorer interpreter command. Runtime source is unchanged by those history adjustments; the subsequent scorer correction is recorded separately in provenance. Source equivalence is not new execution evidence.
