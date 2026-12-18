# Matched diagnostic RPC correction

The first matched-attention attempt stopped while vLLM was serializing worker
metadata: PyTorch's `TorchVersion` is a string subclass that its strict codec
rejects. The [additive correction](matched-rpc-fix.patch) converts returned
metadata to plain supported values, preserving the worker's internal state.
It changes no model computation or numerical limits.

Apply it after the [matched-attention driver](MATCHED_ATTENTION_DRIVER.md):
`c878cce` plus this patch produces `9cbb5ee`. Existing driver usage and the
`prepare`, `run`, and `collect` commands are unchanged. Exact source identities,
patch hash and the **195 passing CPU tests** are in the
[RPC pin](MATCHED_RPC_FIX_PIN.json).

Keep the original capture's source revision, runtime and plan identity when
using a corrected diagnostic driver. The completed c878 capture can be reused
only with verified unchanged model and observer code, the same runtime and the
driver's exact context checks. A newer driver commit does not replace the
original producer identity. Retain any failed attempt and start a fresh engine
and output directory after an RPC rejection.

The correction has independent and Opus review. The actual frozen-vLLM codec
[check passed](../../qualification/prime_rl/tensorwave/matched-rpc-cpu-20261218.json),
including PyTorch’s real `TorchVersion` value. Fresh worker execution and the
[full-model diagnostic](../../qualification/prime_rl/tensorwave/MATCHED_ATTENTION_RESULT_20261218.md)
also passed independent evidence review. The original fixed/reloaded/rollout
numerical limits remain failed, and this corrected diagnostic does not qualify
ordinary RL. The [review](../../docs/reviews/matched-rpc-fix.md) retains the
original findings and their disposition.
