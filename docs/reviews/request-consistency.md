# Native request-consistency review

The opt-in `request_drain` candidate passes independent CPU and evidence review.
The asynchronous default is unchanged. This is preparation for a separately
authorized GPU diagnostic; it does not qualify ordinary RL or repair the failed
trainer/sampler numerical checks. The [guide](../../integrations/prime-rl/REQUEST_CONSISTENCY.md)
keeps the everyday configuration and recovery path short.

## Findings resolved during implementation

| Finding | Correction and evidence |
|---|---|
| A previously completed reload could be returned after the gate became unhealthy. | Check current health before looking up an old transaction; keep its historical receipt available through status. |
| A lost-response client could accept a completed receipt from an unhealthy server. | Reconcile the same engine and transaction using read-only status, reject unhealthy state, and retain the last operation identity. |
| Restarting only the API could reuse workers whose request history was uncertain. | Bind workers to one API lifetime; recovery requires a fresh engine initialized from a known complete checkpoint. |
| Websocket routes could bypass the HTTP admission restriction. | Reject websocket scopes and allow only the supported generation, reload and read-only endpoints. |
| A returned worker call did not explicitly establish device completion. | Synchronize the device before publishing the completed generation; a synchronization failure leaves the worker incomplete. |
| A content digest did not establish that a checkpoint contained all expected tensors. | Check tensor names and shapes against the complete immutable startup checkpoint before loading. |
| An index could omit a present shard or map tensors to the wrong files. | Require its complete tensor-to-shard map to match the actual safetensors contents. |
| An unstable, unshipped request could be skipped by the ordinary observer. | Strict mode requires every retained start to complete and rejects generation crossings even when no sample was consumed. Async prefix behavior stays unchanged. |
| Reload/cache receipts were not checked as a complete chain. | Require strict journals at runtime; join initial engine/checkpoint, worker loads, actual cache acknowledgments and requests. Reject known orphan, failed or incomplete mutations, including unused generations. Retain mode and receipt identities in the summary. |
| A lost response could exhaust the status-check budget before reconciliation began. | Give read-only reconciliation its own finite wall-time budget; tolerate registration delay and transient transport failure without another mutation POST. |

The independent schedules track simulated token and KV producers separately from
the gate. Negative controls reject premature lease release, ambiguous cancellation,
omitted cache reset, ignored reset failure, resume after a failed load, incorrect
physical acknowledgments, changed source bytes and incomplete checkpoints.

## Validation and limits

The frozen focused suite passes **126 repository tests and 67 independent tests**.
The hanging-status control verifies the wall deadline and exactly one mutation
POST. The actual combined preparer also derives the client mode correctly and
rejects a conflicting client mode or a policy supplied through a site template.
An earlier broader configuration sweep has 59 passing cases and 40 missing-environment-plugin
failures. The same 40 case names and messages reproduce against the unchanged
`9cbb5ee` configuration package; the broader suite is not reported as passing.

Independent reconstruction from the retained upstream patch chain reproduces
native `d09e3f0` exactly. Rerunning the 193 focused/independent checks plus 27
existing combined-preparation checks from that source gives **220 passing tests**.
Lint and formatting checks pass. The final formatting commit preserves all
production Python ASTs; one test file differs only in import-name ordering.
These reruns are verification of the same cases, not additional case counts.

CPU integration exercises exact native serving method bodies with minimal fake
upstream types and engines. Checkpoint checks use real small safetensors files.
Frozen vLLM method signatures were checked against previously retained source;
the actual vLLM/FastAPI runtime and GPU caches were not executed in this review.
Device synchronization and source receipts do not prove full physical tensor
equality. Per-rank full-checkpoint hashing also has an unmeasured runtime cost.

The final independent receipt is
`cc8bc7993ab5ef7712d27f046bfc87b481e167ad7e566f6d9b518db493bef5f6`.
Exact source and artifact identities belong in the
[candidate pin](../../integrations/prime-rl/REQUEST_CONSISTENCY_PIN.json).
Opus 5.5 high identified the evidence and reconciliation gaps corrected above.
The final independent review verifies those corrections against frozen source;
it does not claim a second Opus approval of the corrected implementation.
Its suggestion to return an earlier completed transaction after poisoning is
not adopted: read-only status already exposes history with current health, while
the mutation endpoint remains closed. The requested mutation evidence and
baseline configuration-failure comparison are already retained above.

The first oversized Opus packet exhausted its response budget without a written
verdict. That incomplete attempt is retained separately; the focused second
packet completed with a written review.

Strict verification applies to a retained closed interval after admitted requests
finish. It must not replace the live crossing guard during active sampling.
Missing unknown journal tails, physical GPU/cache behavior and full-run completion
remain outside this evidence claim.
LUMI remains paused; this local review made no site calls.
