# Make a short RL smoke exercise policy updates

More training steps alone do not guarantee that the sampler uses new weights.
A wide queue can supply three entire batches from the original policy.

The native CPU probe uses real dispatch, grouping, backpressure and weight-watcher
notification with fake environment and weight loading. With one environment,
filesystem broadcast, batch 32, group 8 and maximum inflight 8, the third batch
cannot complete until the policy advances. The retained run ships 16 old-policy
and 16 updated-policy samples in that batch. A wide-queue control ships all three
batches from the original policy.

Apply [dispatch-smoke.patch](dispatch-smoke.patch) after the
[tokenizer repair](TOKENIZER_PRESERVATION.md), then run:

```bash
uv run python scripts/rl_readiness/dispatch_probe.py --output /private/new.json
```

Six CPU checks cover different shipping delays and verify that the narrow queue
has exhausted all work it can finish without an update. The
[source pin](DISPATCH_SMOKE_PIN.json) and [result](../../qualification/prime_rl/lumi/dispatch-schedule-20261218.json)
retain the exact scope. A real RL run must still prove physical weight reload,
updated-policy training samples, reward variation, parameter changes and a valid
export. This probe does not pass those GPU checks.
