# Hidden-row diagnostic consumer

The native Prime RL diagnostic can now join a complete parity capture to its
hidden rows and score those rows through one identified FP32 head per phase.
**This is CPU validation of the diagnostic. The failed Prelude GPU parity gate
remains failed; real hidden captures and shared-head GPU scoring are separate
evidence.**

The default cohort contains all 114 fixed, 114 reloaded and 128 rollout targets.
Each target at absolute position `t` requires row `t-1`, with exact input token
IDs, positions, masks, checkpoint identity and native request receipts. Every
sampler TP worker is required. Identical repeated forwards remain visible;
conflicting repeats stop the join. No worst-error subset is selected.

The scorer reads the checkpoint's verified safetensors shards on the machine
holding the weights. It retains every target/rank/repeat result and normalizes
over the full vocabulary in FP32. Qwen3 config, epsilon, norm classes and raw
logprob conventions are checked before interpretation. Unsupported tied,
biased, scaled or softcapped heads fail explicitly.

Norm comparisons keep the original input and residual separate. Explicit
rounding/gamma variants preserve the observed output dtype; the returned residual
never substitutes for the original operands. Gamma parameter dtype was not
independently captured, so checkpoint-gamma and operand-rounded-gamma variants
are reported as counterfactuals. One completed native request/export score is
repeated beside its associated hidden instances; no per-forward native score is
invented.

Validation: **53 CPU tests pass**, including the complete 356-target,
1,780-instance fixture through both indexed and single-shard HF checkpoints.
Faults cover stale receipts, repeated forward attribution, missing ranks,
changed weights/config, sampler warping, incomplete context clearing and mixed
normalization dtypes. Used checkpoint files are freshly hashed after scoring;
a same-size, same-timestamp weight replacement is rejected. Both command-line stages also completed a separate authored
fixture roundtrip. Fixtures remain `simulation: true`.

Two focused Opus 5.5 high reviews covered the join and scoring mathematics.
Their corrections added collision and stale-load checks, identified config and
epsilon checks, mixed output/gamma dtype cases, and explicit request-level
logprob scope. Independent root-agent review added fresh post-scoring hashes and
an explicit FSDP Qwen3 norm class. A broad initial review exhausted its output budget without a
verdict and is not counted as approval. Review dispositions and source/evidence
hashes are retained in the [pin](../../integrations/prime-rl/HIDDEN_DIAGNOSTICS_PIN.json).

The actual Torch 2.11 observer identified the generated FSDP norm class in
`_fsdp_init`; the consumer explicitly accepts that class as well as the earlier
`_fully_shard` location. Unknown classes print their identity and remain errors.

Execution and the short runbook live in the native patch:
[hidden-diagnostics.patch](../../integrations/prime-rl/hidden-diagnostics.patch).
The Hub keeps these pins and evidence; it does not reimplement the math.
