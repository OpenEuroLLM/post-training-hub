# FP32 reference candidate review

The [native candidate pin](../../integrations/prime-rl/FP32_REFERENCE_PIN.json)
retains the source tree, patch, component reviews and combined test receipt.
All **408 combined CPU checks pass** with native lint and formatting checks.
Those counts overlap the earlier component runs; they are not GPU evidence.

Opus 5.5 high reviewed the design and implementation in several bounded rounds.
The resulting corrections preserve ordinary BF16 buffer handling, restrict the
initial FP32 path to filesystem transfer, require matching sampler settings, and
reject packed positions whose eager and FA2 document boundaries would differ.
The actual trainer and sampler are inspected for precision, supported operations
and runtime settings. Tests include tiny Qwen3 values and gradients, actual CPU
FSDP policy construction and mutation, and exact native export/reload.

The final trainer dtype/FSDP checks, worker linear-dispatch inspection and
arithmetic wiring were added after the last Opus response. Root reviewed those
source changes and ran the assembled suite. This does not claim that Opus accepted
the final assembled tree. A review suggestion to reject all BF16 input checkpoints
was not adopted: exactly upcasting the identified released parent is valid for
this comparison. The separate post-update export and sampler readback must retain
FP32 updates.

Independent audit review accepted both the exact FP32 tensor comparison and its
metadata check. It rejects BF16 roundtrips, sub-BF16 mutations, mixed dtypes,
conflicting metadata and incomplete optimizer coverage. Existing BF16 audit
behavior stays separate. Explicit sampler dtype remains necessary because vLLM's
`auto` policy can choose reduced precision despite FP32 metadata.

The arithmetic screen received independent mathematical and frozen-source review.
Its first, unreviewed `2^-20` draft rejected a valid CPU SDPA ordering difference
of about `2.05e-6`; that failed draft is retained. The separately named v2 screen
uses an absolute bound of 32 FP32 epsilons and requires emulated TF32 controls
to differ by at least 64 times that bound. The input construction supports exact
GEMM/QK accumulation, leaving the reviewed rounding allowance for attention
scaling and normalization. The PV control was corrected to follow native
unnormalized exponential → PV → division order. Independent high-precision
references, CPU SDPA cases, rounding controls and native API checks pass.
This is a bounded synthetic screen, not a universal proof of compiler arithmetic.

Gemini 4 Neon high wrote the short native README; its text is retained. GPU
arithmetic, full-model fixed/reloaded comparisons, actual post-update readback,
ordinary RL completion and evaluation remain pending. The existing BF16 failures
and scientific acceptance limits are unchanged.
