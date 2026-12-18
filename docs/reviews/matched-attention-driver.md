# Fixed-forward driver review

This is a review of an optional native diagnostic candidate. The separately
deployed runtime and its failed numerical gates remain unchanged. Exact source,
test and review hashes are in the [driver pin](../../integrations/prime-rl/MATCHED_ATTENTION_DRIVER_PIN.json).

Opus 5.5 high reviewed the implementation and its corrections. An independent
agent inspected the native source, reproduced cache-related counterexamples and
ran focused CPU checks. Gemini 4 Neon high authored the advanced usage guide;
its recommendation to keep this out of the everyday README was adopted.

| Finding | Correction and evidence |
|---|---|
| Blocking signals in the main thread does not prevent Python shutdown handlers from running after delivery to another thread. A spawned child could escape ownership registration. | Defer Python handlers through registration and cleanup, restore handlers and masks before replay, and register the owned group before closing its log. Tests send real process-directed signals with an unmasked background thread, exercise nested guards and preserve default/ignored dispositions. |
| Physical cache block IDs and unused tail bytes can change between equivalent requests. Comparing them as numerical controls rejects valid repeats. | Preserve raw cache artifacts, validate addressing and compare consumed logical K/V. Independent CPU counterexamples retain the original failures and verify the correction; altered consumed values and invalid mappings still fail. |
| The initial driver disabled an enabled chunked-prefill feature and looked for ordinary sampler observations outside their generation directory. | Preserve the original setting, verify actual full-prefill request boundaries, and use the retained directory layout. Preparation against the real historical capture succeeds locally. |
| Caller-authored source hashes and sampling settings did not establish correspondence to the original experiment. | Derive native helper hashes from the original recorded producer commit; bind the retained sampling journal, seed, prepared request and native configurations. The source commit is an identity claim, not execution attestation; the original capture's independent source/runtime audit remains part of its evidence. |
| Preassembled fixtures did not exercise intervention artifacts through the real collector. Its admission check also rejected honest simulated callbacks. | Tests now assemble actual CPU wrapper/core artifacts for native, shadow and matched arms, check cross-arm tensor inventories and reject changed reference/call/dispatch records. Simulated callbacks remain explicitly unqualified for native execution. |
| A second controller could fail on an existing log and then overwrite the first controller's process report. | Claim each diagnostic execution once, before starting workers or writing process reports. Repeated or concurrent use of the same attempt fails without changing the owner's evidence. |

The cache comparison is an explicit amendment to the initial plan: raw physical
evidence remains intact, while controls compare validated consumed values.
Neither numerical tolerances nor the accepted output-selection core changed.

The first three Opus responses exhausted their output budgets and are retained
as incomplete reviews. A smaller final packet produced a complete response.
Its remaining installed-source questions about KV update order and FA2 dispatch
were checked against the retained source hashes. CPU checks cannot establish
new GPU compatibility, FSDP behavior or actual native callback execution.

A fresh ordinary-path capture must provide execution context and decoder input
boundaries before the intervention can be interpreted. Old captures are not
backfilled. Complete fixed/reloaded/rollout parity, optimizer/export behavior and
the TRL–Megatron performance comparison remain separate unfinished work. LUMI
was not accessed during this local review.
