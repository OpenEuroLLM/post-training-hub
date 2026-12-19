# Request-drain failure evidence review

Native `1d52466` records why an engine became poisoned, including a failure before
any physical load. The [actual malformed-load control](../../qualification/prime_rl/tensorwave/request-drain-v4-failed-load-20261219.json)
found the gap: admission closed correctly, but only initial-state events remained
in the journal. The interval verifier accepted that prefix. The existing full-run
verifier correctly rejected its missing terminal closure.

The fix adds an observer callback to the native gate and binds it through the real
server initializer. The first poison records the engine, last acknowledged
generation, preceding receipt, operation, phase and request identity. This does
not claim that a physical mutation occurred. Admission closes before the callback;
recording failure cannot report success. Both interval and terminal verifiers
reject retained poison, including when given a previously computed interval.

**271 focused CPU tests pass**, independently rerun with the same result. They
cover gate schedules, native app and serving wiring, observation, shutdown, and
component/combined preparation. Opus 5.5 high initially requested stronger wiring
tests; actual initializer and serving-method tests now detect a missing callback
or request-ID link. Its final review and the independent source review accept the
change for CPU scope. These are overlapping test runs, not 542 distinct cases.
The broader optional-plugin configuration catalogue still has 40 failures; the
same failures reproduce on clean `d931075` and are not reported as passing.

Root independently applied the additive patch to `d931075` in a separate Git
index and reproduced tree `02a5e074ecb303fedb958cdb911837d2d65cf08d`.
It also verified changed-file, archive and review hashes. The
[pin document](../../integrations/prime-rl/REQUEST_CONSISTENCY_POISON_PIN.json)
retains those identities. Neon added a short explanation to the existing native
advanced guide and agent instructions; no new user configuration is required.

An unwritten failure record cannot be recovered from an otherwise valid prefix.
Runtime recording errors remain failed, and complete execution still requires
durable closure and its acknowledgement. Synchronous journal flushing can stall
on slow storage; process supervision remains necessary. Fresh runtime CPU and GPU
checks now include [fresh CPU validation](../../qualification/prime_rl/tensorwave/request-drain-poison-v3-cpu-20261219.json)
and the [actual malformed-load GPU control](../../qualification/prime_rl/tensorwave/request-drain-poison-v3-failed-load-20261219.json).
The [actual client-disconnect control](../../qualification/prime_rl/tensorwave/request-drain-poison-v3-disconnect-20261219.json)
also passes independent review. Both native verifiers reject each recorded poison;
no physical mutation or full-run closure is claimed. The original sampler results, failed reload,
and `d931075` CPU results keep their own identities. Numerical parity still fails;
no optimizer, export, evaluation or release qualification is claimed here.
