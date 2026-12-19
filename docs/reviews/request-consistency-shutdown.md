# Request-drain shutdown review

Native `d931075`, following `83f469e`, passes the scoped CPU review. It adds an
automatic terminal boundary for opt-in request-drain runs. GPU execution and
complete RL qualification remain pending; ordinary numerical parity still fails.
The [operator guide](../../integrations/prime-rl/REQUEST_CONSISTENCY_SHUTDOWN.md)
and [source pin](../../integrations/prime-rl/REQUEST_CONSISTENCY_SHUTDOWN_PIN.json)
identify the implementation and retained evidence.

## Findings and corrections

| Finding | Correction |
|---|---|
| An empty in-flight map could precede emission of queued rollout results. | The dispatcher acknowledges producer completion after emission; the orchestrator also drains the output queue. |
| Final-batch cleanup cancelled admitted requests. | Stop new scheduling after the final shipment and retain completed tail results. Tail cancellation or task failure fails the attempt. |
| The watcher could begin an update after shutdown while returning from an awaited observer. | Recheck the stop flag immediately before mutation submission; join submitted reloads on the successful terminal path. |
| A strict watcher cancellation could be swallowed before draining began. | Propagate strict cancellation before and during drain; retain asynchronous behavior. |
| A successful server close could lack its required orchestrator acknowledgement. | Require observation settings during early setup, a durable acknowledgement before success, and a distinct orchestrator origin in verification. |
| Teardown could report success on timeout or hide the original failure. | Strict forced cleanup exits nonzero and logs the cause before cleanup. Successful closure receives the existing separate bounded cleanup window. |
| A failed durable write could reuse the journal's sequence state. | Close the failed writer so subsequent writes fail rather than extending a corrupt chain. |
| Standalone strict configuration could request unsupported chat evaluation. | Reject it explicitly; evaluate against a separate frozen endpoint. |

The core closes admission through a server-owned operation, drains admitted
leases, fences the engine, and records closure against the acknowledged engine
generation and prior reload receipt. It neither reloads final weights nor claims
a fresh physical weight readback. Researchers use the native entrypoint; they do
not manage terminal identifiers or submit close calls.

## Validation and scope

The final native suite passes **209 focused CPU tests**. Independent review
reran 110 lifecycle/observation cases and six final logging cases; these overlap
the native suite and are not additional unique tests. Tests import the actual
gate, dispatcher, watcher and client modules and exercise FastAPI boundaries.
Some server-route and orchestrator tests execute exact extracted native method
bodies. The complete orchestrator module was not imported in that local review
because a runtime dependency was unavailable. This does not qualify the full
entrypoint or a GPU run.

Opus 5.5 high accepted the corrected implementation and then the final logging
delta. Its earlier response reached its output limit; that incomplete review and
its findings remain retained. Independent review verifies the final source hashes.
Root applied the additive patch to a private Git index at `83f469e` and reproduced
tree `74753d6a8b9b282fa6f058bdd6bac6149c901e23` exactly. Gemini 4 Neon high authored
the operator guide; publication clarifies overlapping test counts and distinguishes
missing execution bindings from user authorization.

Frozen `83f469e` evidence retains its original verifier. The newer full-RL verifier
requires terminal closure and acknowledgement; a sampler-only chain audit keeps
its narrower interval scope. Never append to or trim historical journals to make
a newer verifier accept them. Terminal closure still does not prove optimizer,
checkpoint, export, evaluation or process completion.

## Remaining limits

The final-shipment scheduling change is an explicit experiment. Off-policy
cancellation during its tail fails conservatively. A failed deadline may cancel
the client while the server-owned reload remains shielded. The existing 300-second
cleanup bound follows acknowledged closure; execution plans must reserve it in
addition to the configured terminal budget and other work.

Pre-final watcher health monitoring, rejecting unused asynchronous timeout fields,
and a clearer HTTP status for generation after permanent closure remain follow-up
work. Terminal filesystem synchronization can block its process, so native task
timeouts do not replace external process/scheduler supervision. Queued JSON logs
also do not constitute durable journal evidence. Exact remaining limits are
retained in the source pin.

LUMI remained paused. This implementation and review made no site calls.
