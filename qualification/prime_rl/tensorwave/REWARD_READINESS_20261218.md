# TensorWave data and reward readiness

*Date: 2026-12-18*

Native IFEval data loading and reward bindings now pass a live CPU replay inside the frozen TensorWave Prime-RL runtime. Using four unchanged English training-split rows from `allenai/Dolci-Think-RL-7B` (`hamishivi/IF_multi_constraints_upto5_filtered`), Arrow save/load, environment setup, pinned English/Finnish NLTK data, and official fastText language identification all ran cleanly and matched local results despite different package versions.

**What was tested.** Seven instruction bindings instantiated across the four rows, and three handwritten completions exercised only the first row's JSON reward (native 0.25 answer-scope language weight, no system prompt, reasoning disabled). Scores for valid English JSON (~0.995), Finnish JSON (0.75), and invalid JSON (0) matched local execution identically.

**Practical boundaries.** This confirms runtime plumbing only—it is not launch approval and implies no scientific equivalence:

- **Unit probes only:** No policy generation, training, or held-out evaluation ran (train and eval loaders reused the same four training rows), and the bound instructions were not comprehensively evaluated.
- **GPU gate still failed:** The existing GPU numerical qualification remains failed (see [`README.md`](README.md)).
- **Licensing unchanged:** Technical readiness does not admit the corpus. This component's license remains unknown under an existing diagnostic-only, experiment-only override and stays release-ineligible.

Exact runtime pins, package versions, and recovery notes following an initial transfer timeout are recorded in the sanitized ledger at [`reward-readiness-20261218.json`](reward-readiness-20261218.json); full artifacts remain private.
