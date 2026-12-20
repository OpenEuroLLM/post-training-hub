# Request-Consistent Weight Reloads (`request_drain`)

This opt-in native mode is designed to keep each completed generation request on a single physical weight generation. The asynchronous default is unchanged.

> **Status & Guardrails:** Native candidate `d09e3f0` passes independent CPU review and clean-source reconstruction tests; the reproduced Opus findings are corrected. The later `83f469e` [sampler diagnostic](../../qualification/prime_rl/tensorwave/request-drain-v4-transition-20261219.json) passes on actual GPUs with synthetic checkpoints; a [failed-load journal gap](../../qualification/prime_rl/tensorwave/request-drain-v4-failed-load-20261219.json) still needs correction. Full RL remains unqualified, numerical trainer/sampler parity still fails original limits, and LUMI testing resumed on 20 December. **This guide authorizes no launch.** A separately authorized, bounded fresh-engine GPU diagnostic can directly supply protocol validation without requiring prior GPU qualification, repaired parity, or a local tensor-transfer prerequisite. See the [candidate pin](REQUEST_CONSISTENCY_PIN.json), [review](../../docs/reviews/request-consistency.md), and [reload-boundary handoff](../../qualification/prime_rl/tensorwave/RELOAD_BOUNDARY_20261218.md) for provenance and status.

## Configuration

For the current runtime, also apply the [app-construction fix](REQUEST_CONSISTENCY_APP_FIX.md)
at `83f469e` after this candidate. The actual device preflight caught a late
middleware-registration failure before model loading. The fix uses vLLM's
supported construction hook. Its [fresh runtime check](../../qualification/prime_rl/tensorwave/request-drain-app-runtime-20261219.json)
passes device, app and route checks, but fails the no-reload cold/warm output
comparison. The later fixed-input A/B/A controls pass within measured cache
regimes; the original failure and ordinary numerical limits remain unchanged.

For complete RL runs, the subsequent [shutdown fix](REQUEST_CONSISTENCY_SHUTDOWN.md)
at `d931075` makes native entrypoints finish admitted work and retain terminal
closure before normal cleanup. It passes CPU review; actual GPU lifecycle
validation remains pending.

Enable the mode in your native TOML and run it through the usual [combined prepare_rl workflow](COMBINED_PREPARATION.md):

```toml
[inference]
weight_update_consistency = "request_drain"
request_drain_timeout_s = 300
```

The RL entrypoint derives the matching orchestrator client mode and defaults unspecified broadcast to filesystem; conflicting authored settings are rejected. For separately launched components, explicitly set the same mode on `model.client.weight_update_consistency`.

Cancelling a submitted generation before confirmed completion can poison the engine; allow long valid generations when choosing request and drain timeouts.

## Support Boundary

Use one static inference replica and API frontend at DP1/PP1 (TP is allowed), local filesystem full-weight checkpoints, nonstreaming native token generation, and dense unquantized supported text models (Qwen2, Qwen3, Llama, Mistral, Gemma, or Gemma2).

LoRA, speculation, KV transfer/offload, elasticity, chat completion/evaluation, and prefill routes are unsupported—run evaluation against a separate frozen endpoint. Keep the initial checkpoint immutable for the engine's lifetime and each broadcast directory immutable throughout its load.

## Qualification Evidence

At runtime, `request_drain` requires strict observation journals. Configuration authoring and preparation remain independent of the runtime environment. Set these variables on all participating roles:

- `PRIME_RL_OBSERVATION_DIR`
- `PRIME_RL_OBSERVATION_ID` (fresh UUID per attempt)
- `PRIME_RL_OBSERVATION_REQUIRED=1`

Audit a retained, closed interval after admitted requests finish; active sampling prefixes can have legitimate in-flight requests and use the separate live crossing guard.

Retain resolved settings, checkpoint identities, the initial engine binding, each reload/cache-completion receipt, and each request’s generation evidence. Successful protocol calls alone cannot qualify behavior, and source/device receipts do not prove full tensor equality.

## Failures and Recovery

HTTP loss does not cancel a server-owned reload. The client handles interrupted reloads through read-only reconciliation at `GET /consistent/status?reload_id=...`; never blindly resubmit a load or downgrade to legacy pause/resume. If unresolved, retain the failed attempt and inspect status.

A pre-mutation drain timeout returns `not_started`; do not call it completed. After an ambiguous submitted request, partial load, or failed cache reset, the engine is poisoned and requires a **full fresh engine** from a known complete checkpoint with a new identity; restarting only the API frontend is insufficient.

## Scope

This is an explicit experiment that changes scheduling and possible trajectories. Success validates stated per-request consistency only—not multi-turn consistency, numerical parity, optimizer completion, ordinary RL, or release readiness.
