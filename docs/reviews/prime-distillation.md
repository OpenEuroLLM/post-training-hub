# Prime-RL distillation extension review — 18 December 2026

Opus 5.5 at high reasoning reviewed the native teacher parser, reference-KL
settings, actual trainer dispatch, CPU math/gradient tests and documentation.
It found no blocking correctness bug and independently derived the capped
policy-gradient estimator and default-path equivalence. The exact prompt and
response hashes are retained in the qualification ledger; private gateway
metadata is not published.

| Review finding | Disposition |
|---|---|
| An optional loss-dispatch argument could silently ignore a caller's settings. | Made `ref_kl_config` a required keyword in native `compute_loss`; audited all call sites and updated native GPU tests. The real trainer passes `config.ref_kl`; the CPU test exercises nondefault component dispatch and its global denominator. GPU test execution remains pending. |
| Strict Python integer validation might reject NumPy token IDs. | Inspected OPD/OPSD callers, transport and renderer contracts: both use `list[int]`, with the renderer returning integer lists. Kept the strict JSON input contract rather than adding unneeded coercion. External callers must supply JSON-compatible integers. |
| Cap, mask, penalty and component weights lacked a combined test. | Added independent per-token loss/gradient expectations with all controls enabled, a masked token retaining only its penalty, an excluded token and a token above the cap. Also checked exact loss/gradient equality for an inactive large cap. |
| An uncapped variant needs drift observability; caps below 1 need an explicit meaning. | Native mismatch metrics and optional token exports already retain raw ratios and aligned trainer/sampler probabilities. Documented their use and the generic export mask's different semantics. Documented that a cap below 1 intentionally downweights on-policy tokens. The review assumed lag 16; these pilot configs actually use lag 1. No-cap/no-mask remains an explicit adaptation choice, not an asserted article setting. |
| Strict teacher failures might silently drop work or become zero scores. | Inspected `Algorithm.finalize_rollout` → `TrainSink.add` → `Orchestrator.main_loop`: errors propagate to forced orchestrator cleanup. A focused CPU check confirms finalization raises without installing reference targets; real-client/local-HTTP tests exercise malformed responses. The entire live process cleanup remains a runtime qualification item. |

The extension preserves the original native-default `distill/` control and adds
`distill-beta02/` separately. No science is silently rewritten. Teacher training,
actual serving schemas/numerics, tokenizer and weight agreement, distributed
cleanup and GPU execution remain unqualified by these CPU checks.
