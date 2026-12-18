# Matching normalization alone does not resolve Prelude parity

The HF-compatible sampler RMSNorm experiment completed all three phases on LUMI
but **still failed the original numerical limits**. Keep it as an experiment;
it is not a qualified RL configuration or a pretraining correction.

All four sampler workers confirmed 145 patched norms each. The weights, epsilon
`1e-6`, trainer, FP32 heads, attention backends, topology and fixed probes remained
unchanged. Native processes and checkpoint reload completed successfully, and all
114 fixed scores changed after reload. The separate hidden join covers all 356
targets and every TP worker.

| Phase | Tokens | Mean absolute Δ log p | Maximum | Remaining failures |
|---|---:|---:|---:|---|
| Released checkpoint | 114 | 0.015805 | 0.199478 | Per-case mean and tail limits; pooled tail limit |
| SFT checkpoint after reload | 114 | 0.014798 | 0.130823 | Finnish mean and tail limits |
| New rollouts | 128 | 0.012466 | 0.110270 | English tail limit |

The [ledger](parity-9b-hf-norm-20261218.json) retains every per-case result and
failure. Some comparisons improve, but fixed Finnish errors worsen. New rollout
text can change with sampler arithmetic, so rollout aggregates are not a paired
fixed-token estimate of the change's effect.

The eight-case standalone GPU probe still establishes that the opt-in norm
operation matches HF. It does not establish that the other model operations
match. Full-model capture now confirms that all 356 trainer and 1,424 sampler
norm rows match the intended HF arithmetic exactly. Rescoring through one common
FP32 output head reproduces each native score within `0.000062`, while leaving
essentially the same cross-engine discrepancy. The remaining differences are
already present before final normalization. The local audit checked all selected
vectors and 15 native journals; it did not repeat the earlier baseline's audit
against every original tensor file.

The next investigation is whether vLLM's Transformers model backend can
reuse more of the trainer's model computation, including activation and rotary
operations. Support and numerical behavior must be checked before another trial.
No acceptance limits were relaxed and no qualified RL run follows this failure.
