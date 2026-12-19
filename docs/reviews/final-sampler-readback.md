# Final sampler handoff review

Independent review accepted the native final-reload command and Hub postrun
stage for their CPU/source contract. The
[native pin](../../integrations/prime-rl/FINAL_SAMPLER_READBACK_PIN.json) retains
the source, patch, test and review identities. GPU qualification remains pending.

The native command passed 144 focused CPU checks. The Hub passed 100 focused
checks with full postrun-module statement and branch coverage. An independent
16-case workflow used an actual tiny HF Qwen3 export with 25 parameters across
12 shards, substituting the GPU engine and supervisor explicitly. It exercised
native reports and journals through the Hub consumer; six injected native
failures could not produce a successful report, and eight invalid evidence
joins were rejected.

Review found a path-containment bug: a lexical `../` path could escape the
retained evidence directory. Canonical path containment now rejects it,
including when the external file has the claimed hash. The original finding
and corrected regression remain retained.

The assembled native suite passes 536 CPU checks, including the later decode
linear-operation screen and RPC metadata normalization. Those counts overlap
the focused reviews. The arithmetic extension has its own review scope and
requires actual GPU execution. Neon rewrote the native guide; only factual
clarifications about the selected export, cleanup and config table names were
applied to its wording.

The final sampler check does not promote the evaluator's
`runtime_model_verified: false`, or establish numerical parity, release
eligibility or permission to reuse a diagnostic checkpoint.
