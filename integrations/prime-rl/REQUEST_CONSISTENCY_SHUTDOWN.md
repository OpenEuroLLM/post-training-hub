# Request-Consistency Shutdown Fix (`request_drain`)

## Purpose & Status

Native commit `d931075` (directly following frozen `83f469e`) adds automatic end-of-run shutdown for opt-in `request_drain` runs. Immediately after the final authored shipment, the orchestrator stops scheduling, finishes admitted rollouts, joins any already-submitted reload, and permanently closes policy admission. Native clients create all close identities and close calls automatically—never manage close IDs or call close manually. Normal `async` workflows are unchanged.

**Status:** This ordinary seven-update candidate still **requires GPU validation and a reviewed execution binding**. CPU validation passed (209 focused tests, Opus 5.5 high accept, with overlapping independent rechecks of 110 cases and 6 final-delta cases); machine-readable provenance lives in [REQUEST_CONSISTENCY_SHUTDOWN_PIN.json](REQUEST_CONSISTENCY_SHUTDOWN_PIN.json). Numerical parity remains **failed** and untouched, no GPU success is claimed, and prefix sampler audits do not prove shutdown. Earlier `83f469e` evidence stays paired strictly with `83f469e`—never append to or trim retained records.

## Operator Settings & Limits

- **Timeouts:** Authored `inference.request_drain_timeout_s` (default `300s`) bounds the admitted tail, reload-watcher join, and closure. Successful acknowledged closure then receives the existing separate `300s` component cleanup bound; cleanup timeout exits non-zero. Size supervisor and job allocations for both windows plus checkpointing and collection.
- **Strict run requirements:** Positive `max_steps` and required observation variables still apply ([REQUEST_CONSISTENCY.md](REQUEST_CONSISTENCY.md)). Separate optimizer, checkpoint, export, and paired-eval steps remain required.
- **Failures & retries:** Preserve failed attempts whole and use a fresh engine and run to retry. On failed terminal paths, forced cleanup can cancel a submitted client reload, whereas normal successful closure joins it.

## Patch Note

Apply [request-consistency-shutdown.patch](request-consistency-shutdown.patch) **only** onto an exact `83f469e` checkout. From a fresh native checkout, apply the existing prepared-runtime through app-hook sequence ([REQUEST_CONSISTENCY_APP_FIX.md](REQUEST_CONSISTENCY_APP_FIX.md)) first, then append:

```bash
git apply "$PATCH_DIR/request-consistency-shutdown.patch"
```

## Failure recording

The subsequent `1d52466` fix records the first poisoned-engine failure, including
schema rejection before any physical load. Both interval and terminal verifiers
reject that record. If recording itself fails, status reports
`poison_record_error`; a missing record never proves health. Native closure and
acknowledgement remain separately required.

Apply [request-consistency-poison.patch](request-consistency-poison.patch) only
after the shutdown patch, on the exact `d931075` tree. No settings change is needed.
It passes 271 focused CPU tests, Opus and independent review. Actual TensorWave
malformed-load and client-disconnect controls now verify durable failure records
and strict rejection. Complete RL shutdown and training remain unqualified.
See the [review](../../docs/reviews/request-consistency-poison.md) and
[source pin](REQUEST_CONSISTENCY_POISON_PIN.json).
