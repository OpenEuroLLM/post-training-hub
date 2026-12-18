# Preserving HF operations still leaves a full-model parity gap

The Prelude 9B TP4 trial completed capture and checkpoint reload, but **failed
the original numerical limits** on both fixed-token phases. Its sampled rollout
phase passed. This backend remains an experiment; it does not qualify RL training.

| Phase | Targets | Mean absolute Δ log p | Maximum | Result |
|---|---:|---:|---:|---|
| Released checkpoint | 114 | 0.015737 | 0.175483 | Failed |
| SFT checkpoint after reload | 114 | 0.017600 | 0.144003 | Failed |
| New rollouts | 128 | 0.011538 | 0.079445 | Passed |

The [ledger](parity-9b-hf-transformers-tp4-20261218.json) retains every per-case
metric, original limit, failure and evidence identity. English/math tails fail in
the first phase; Finnish mean error and several case tails fail after reload.
All 114 fixed sampler scores changed after loading the second checkpoint, with
fresh load receipts. Capture success is separate from numerical qualification.

This opt-in backend preserves HF normalization, activation, rotary and independent
Q/K/V operations while retaining vLLM parallel linear layers and paged attention.
Both output heads use FP32. All processes set `USE_HUB_KERNELS=NO` before imports.
The trainer's complete fixed and reloaded score arrays exactly match the earlier
norm-only trial: four cases and 4,437 positions per phase, with identical tokens,
positions and masks. This establishes stability for those observations, not every
unobserved trainer operation.

Actual final-normalization rows match HF cast-before-gamma arithmetic for all
356 trainer and 1,424 sampler instances. A common FP32 output head reproduces the
native scores within `0.000067`, while essentially the same trainer/sampler gap
remains. Differences are already present at the final normalization's inputs.
An independent byte reader verified all 3,560 selected vectors against 556 original
captured tensor files, including token/position mapping; it also checked all 1,151
join-input hashes. A separate audit verified 15 native journal chains and the
scorer's complete target coverage.

The next control uses the preserved-HF sampler on one GPU. That removes tensor-
parallel reductions and changes the GEMM shapes; vLLM attention and ROCm kernel
dispatch still differ from the trainer. No acceptance limits have changed. These
present-day experiments do not establish the cause of historical RL performance.
