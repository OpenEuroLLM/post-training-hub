# Request-Consistency App-Hook Fix (`request_drain`)

## Issue & Current Status

In an actual TensorWave GPU-role preflight on frozen native `d09e3f0` ([retained preflight evidence](../../qualification/prime_rl/tensorwave/request-drain-preflight-20261219.json)), `custom_build_app` called `add_middleware` after installed vLLM had finalized the Starlette stack. App construction failed before launching the sampler/model child; no GPU model execution or sampler, cache, or reload qualification occurred.

Additive native commit `83f469e` (directly after `d09e3f0`) registers `RequestConsistencyRoutes` through vLLM's supported `args.middleware` hook **before** upstream app bootstrap. In `request_drain` mode it clones `args` and the middleware list to preserve caller inputs; `async` passes original `args` unchanged. It keeps the original app, middleware stack, router, and lifespan, with no scientific, numerical, observer, transaction, or dtype changes. Never bypass this failure by removing the strict route guard or using chat routes in `request_drain` mode (see [request-drain usage and support limits](REQUEST_CONSISTENCY.md)).

## Patch Sequence

Full hashes and provenance live in [REQUEST_CONSISTENCY_APP_FIX_PIN.json](REQUEST_CONSISTENCY_APP_FIX_PIN.json) and [REQUEST_CONSISTENCY_PIN.json](REQUEST_CONSISTENCY_PIN.json).

- **Tree already matching `d09e3f0`:** apply **only** [request-consistency-app-hook.patch](request-consistency-app-hook.patch). Do not reapply earlier patches or apply directly to upstream.
- **Fresh clean `LumiOpen/prime-rl` checkout** at prepared-runtime base `bd555379e81a793870e87e2dfaff4bba43da90fc` (see [PREPARED_RUNTIME.md](PREPARED_RUNTIME.md)): apply in order from `integrations/prime-rl`:

```bash
# In the clean native checkout; set this to the Hub's integration directory.
PATCH_DIR=/path/to/post-training-hub/integrations/prime-rl
git apply \
  "$PATCH_DIR/prepared-runtime.patch" \
  "$PATCH_DIR/matched-attention-core.patch" \
  "$PATCH_DIR/matched-attention-driver.patch" \
  "$PATCH_DIR/matched-rpc-fix.patch" \
  "$PATCH_DIR/request-consistency.patch" \
  "$PATCH_DIR/request-consistency-app-hook.patch"
```

## Validation Completed (CPU / Source Only)

- **Tests:** 129 focused CPU tests pass (including the author's 3 new app-regression cases), plus 3 separate independent app cases. Local FastAPI/Starlette source hashes match frozen runtime framework modules, using a controlled upstream app-builder substitute rather than real vLLM/GPU bootstrap. Coverage verifies eager/lazy stack handling, preserved caller inputs/middleware/lifespan, HTTP/WebSocket deny and allow routing, and reproduces the old late-`add_middleware` exception.
- **Review:** Opus 5.5 issued a conditional accept with no code blockers; this is a source/CPU verdict, not serving-ready acceptance.

## Frozen-Runtime Result

The [corrected TensorWave attempt](../../qualification/prime_rl/tensorwave/request-drain-app-runtime-20261219.json) passes actual app construction, device binding and route checks. The actual model-free role app contains the guard exactly once, with only the known Starlette error middleware outside it; network probes separately check the sampler server. All 11 HTTP denial cases pass through both ASGI and the network; WebSocket denial, status and token-generation endpoints also behave as expected. Independent review verifies the retained framework sources and two complete GPU responses.

The overall diagnostic still **failed** its cold/warm exact-output comparison: the unchanged checkpoint's two 768-token responses diverged after 171 matching tokens. No reload occurred, so this is not evidence of a reload fault. The later [fixed-input A/B/A diagnostic](../../qualification/prime_rl/tensorwave/request-drain-v4-transition-20261219.json) passes its scoped reload/cache checks; the original failure remains retained. A separate [malformed-load control](../../qualification/prime_rl/tensorwave/request-drain-v4-failed-load-20261219.json) exposes a missing native failure event. Ordinary numerical parity and the complete RL lifecycle remain unqualified.

## Runtime Checklist

Retain the failed `d09e3f0` preflight and old packets. Items 1–4 below now have scoped evidence for the frozen corrected runtime; the failed-load journal gap remains open. A different runtime needs its own checks.

1. Inspect and hash installed `model_hosting_container_standards` (SageMaker bootstrap), record live `app.middleware_stack`, verify `RequestConsistencyRoutes` appears exactly once, and confirm any outer layer is normal `ServerErrorMiddleware` or inspected bootstrap that cannot answer a request before the guard (unverified surface, not an observed bypass bug).
2. Confirm live deny probes return HTTP `409` (or WebSocket close `1008`): `/v1/chat/completions`, `/invocations`, `/ping`, `/pause`, `/update_weights`, an unknown path, `GET /inference/v1/generate`, and WebSocket `/inference/v1/generate`.
3. On the running native sampler, confirm allowed probes work: `GET /consistent/status` and `POST /inference/v1/generate`.
4. Complete the separately authorized bounded sampler diagnostic (no prior numerical-parity repair is required).
