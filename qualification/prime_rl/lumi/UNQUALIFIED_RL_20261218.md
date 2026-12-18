# Real bounded RL on LUMI

A two-update RL diagnostic on LUMI completed with real IFEval rewards,
nonzero gradients, verified weight updates, and an exported Hugging Face
checkpoint. **The run remains unqualified:** the strict trainer/sampler numerical
preflight failed, and this short asynchronous run never reloaded updated weights
into the sampler. The exported artifact is quarantined and cannot be used as a
training parent for descendant runs or as a release candidate. Its inherited
simulation classification remains unknown despite actual GPU execution.

## Run setup and results

Starting from the healthy Prelude SFT continuation, the run trained on four
reviewed English Dolci IFEval examples across eight GCDs (four trainer GCDs and
four serving a TP4 sampler) at 2K context with FP32 heads and zero-advantage
filtering enabled. Exact controls, hashes, and abort rules are recorded in the
[run ledger](unqualified-rl-20261218.json).

| Check | Result |
| --- | --- |
| Optimizer updates | 2 updates completed (all 399 optimizer counters reached 1, then 2) |
| Rewards and gradients | 64 training sequences; all 14,536 supervised tokens had nonzero advantages; finite gradient norms (1.2598 and 0.4202) |
| Weight updates | 56,677,007 values changed across 293 of 399 tensors; all final values finite |
| Memory | 56.2 GiB peak reserved memory reported by trainer rank 0 |
| Checkpoint export | Completed cleanly (4 safetensors files hashed) |
| Live sampler reload | **Not observed** — sampler stayed at policy version 0 |

Every training sequence traced cleanly back to its rollout tokens, mask, sampler
scores, and policy version.

## Why live reload was not proven

Both rollout batches finished generating before the first updated weights were
broadcast, so the orchestrator exited before reloading the sampler. Because
already-buffered rollouts keep draining even after new dispatch pauses—a third
batch was already ready before the first broadcast completed—a three-update
follow-up was not launched. The next test needs an explicit concurrency profile
and a CPU check proving that later batches wait for updated weights.

The [native scheduling probe](../../../integrations/prime-rl/DISPATCH_SMOKE.md)
now supplies that CPU check for one environment: batch 32, group 8, maximum
inflight 8 and three batches. Six cases pass, including slow shipping and a
wide-queue negative control. Physical GPU reload remains untested by that probe;
the original diagnostic above remains quarantined.

## Numerical parity and scope limits

Because the second update trained on policy-version-0 samples against already
updated trainer weights, its mismatch figures include off-policy drift and are
not a matched-weight parity check. The [numerical parity failures](PARITY_9B_20261218.md)
and limits remain unresolved.

The [separate quarantined evaluation](UNQUALIFIED_RL_EVAL_20261218.md) completed
64 likelihood items and four generation probes, with retained native outputs. Neither check establishes a quality improvement,
a reusable RL environment, or 64K training readiness.
