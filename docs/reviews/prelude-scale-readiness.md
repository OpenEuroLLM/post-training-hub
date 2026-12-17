# Prelude scale preparation review, 17 December 2026

The local candidate supports preparing the real Prelude recipe for LUMI testing.
It does not establish that 9B training at 64K fits, that ZeRO-3 works on LUMI, or
that the full corpus and historical base model are ready. LUMI remains stopped
for the night. The [morning runbook](../MORNING_LUMI.md) owns the next checks.

## Independent architecture and capacity review

Opus 5.5 reviewed the proposed scientific recipes, memory estimates, preparation
path, recovery, and launch sequence. Its recommendations were checked against
the actual native schema and applied as follows:

| Finding | Disposition |
|---|---|
| TensorWave capacity and elapsed time cannot be transferred to MI250 GCDs. | Keep one-node runs as probes; propose eight nodes for the full batch-64 schedule. All LUMI performance estimates remain estimates pending measurement. Historical 36 hours denotes the allocation request, not measured completion time. |
| Accumulation 8 makes a short capacity probe unnecessarily expensive. | Use batch 8 on eight GCDs for the six-step capacity probe; batch 16 for sixteen GCDs. Require observed 64K packed batches on every rank. |
| Long training requires segmented recovery and more frequent state saves. | Propose 50-step full checkpoints and separate 1,000-step inference exports. Derive final cadence and allocation length from measured save/restore time, quota, and throughput. Keep world size fixed across resume. |
| A 5,572-step budget need not equal one epoch of a changed corpus. | Label it a historical-budget derivative. Derive any future exact-epoch recipe from finalized native packing counts; do not invent them from source row totals. |
| CPU preprocessing and native packing must be reusable before a long GPU run. | Track PT-09 in the [upstream gap ledger](../UPSTREAM_GAPS.md). Streaming removes arbitrary ceilings but does not supply a qualified packed-cache reuse contract. Benchmark a shard and resolve reuse before scheduling the full run. |
| Liger/FA2 flags do not prove the actual kernels or ZeRO-3 compatibility. | Require real kernel, memory, and loss checks at startup and 64K capacity gates. Context reduction or kernel substitution is a separate reviewed variant. |
| Resume verification can increase memory use and does not certify RNG/sampler restoration. | Retain as a measured runtime gate and explicit limitation. Native fingerprint success alone is insufficient for exact trajectory claims. |
| Historical base equivalence, FinePDFs prose, thinking conditioning, and over-context prefixes remain scientific decisions. | Preserve each open decision in the candidate README; do not silently substitute data, change its loss semantics, or claim an exact replay. |

The review also suggested aggregate token-ID counts to reduce full-scale
verification cost. That would lose sequence ordering and supervision alignment.
The implementation retains exact token/mask sequence comparison and duplicate
multiplicity in a disk-backed index. Its full-corpus time and disk cost still
need measurement.

## Source integrity and retained evidence

A separate implementation review found that exporting Git `HEAD` after long
preparation could use another user's new checkout state. Export now uses the
recorded immutable revision. The integration patch is snapshotted before data
preparation, applied from the retained bytes, and checked before publication.
Regression tests exercise moving `HEAD` and replacing or mutating the patch.

The streamed preparation reference introduces a JSONL sidecar. Collection must
retain and verify that sidecar with the reference, so reviewing a collected
result does not require the original handoff. Legacy inline references remain
supported. Focused tests and the frozen qualification record establish the
implementation result separately from this review requirement.

## Human documentation

Gemini 4 Neon rewrote the root README, the next-Prelude guide, the scale-candidate
guide, and the morning runbook. Its editorial direction was accepted: keep the
everyday run/recovery loop short and put capacity arithmetic and operational
checks in the runbook. Only factual scope and historical-walltime corrections
were made. This editorial pass used the provider's default effort; a selectable
high setting was unavailable and is not claimed.

## Remaining qualification boundaries

The full CPU suite, real native CPU preparation, and fresh Luna/Terra workflow
trials have separate retained results. Neither CPU tests nor actors using
synthetic producer boundaries establish actual GPU training correctness. The
previous tiny-model two-node run and the later interrupted public-controller
trials remain attached to their own source versions.

A subsequent Opus 5.5 high request supplied an exact `c48da51` source snapshot,
including the applied native patch and N09/N10 contracts, but returned no response
within its 240-second bound. The request, source pins and timeout are retained;
no retry was started. This attempt supplied no findings or approval. The
successful Opus review above covered the scale plan; completed source-integrity
and collector reviews were separate implementation-agent reviews.
