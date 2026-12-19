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
