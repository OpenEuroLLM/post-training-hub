# Exact sampler readback review

Independent review accepted native `6d3c9f2` for complete resident-weight
comparison under the existing request-drain fence. The
[pin](../../integrations/prime-rl/EXACT_SAMPLER_READBACK_PIN.json) retains source,
patch and evidence hashes. No blockers remain for the declared CPU contract.

Validation includes 104 repository tests, 41 independent cases using a real
sharded HF Qwen3 export, and 11 checks of the actual Python worker boundary with
explicit CPU substitutes for GPU runtime dependencies. The assembled FP32,
checkpoint-audit, lifecycle, request-consistency and readback suite passes all
512 tests; these counts overlap. Native lint, formatting and exact patch-tree
reconstruction also pass.

The checks reject one-ULP corruption of each expected tensor, changes outside
the old sampled positions, BF16 roundtrips, missing or duplicated weights,
incorrect shard indexes, changed source files and nonzero or negative-zero
padding. Worker checks reject changed generations, ownership, parameter
identities and physical loads, preserving failed reports.

Review corrections bind parent-upcast scope to generation zero, link initial
readback into its journal, distinguish canonical report digests from file hashes,
and handle real filesystem broadcasts without inventing HF metadata. Unsupported
tied, biased or partitioned layouts fail explicitly. Nonpersistent derived
buffers are outside this checkpoint-weight comparison.

The retained released Prelude parent satisfies the supported architecture.
Actual GPU behavior, numerical parity, final reload orchestration and ordinary
RL completion remain separate pending gates. No site was accessed for this review.
