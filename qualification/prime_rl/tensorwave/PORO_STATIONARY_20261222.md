# Poro-source stationary diagnostic on TensorWave

The completed stationary Poro-source diagnostic fails the existing numerical-agreement limits and remains unqualified.

The run used unmodified Prime-RL source `499fb3ddf18a64432724b13cfafdc3db3f83d589` and released `openeurollm/prelude-sft-v0.1@facb28df6367b7b60da08343903be29f6905f744`. It used stock vLLM inference and the native HF/FA2 trainer, preserving FP32 optimizer/reduction settings. Sampling and training ran sequentially; the trainer completed one forward/backward/optimizer step at learning rate zero. The runtime recorded PyTorch `2.11.0+rocm7.2`, vLLM `0.26.0+rocm722`, Transformers `5.14.1` and FlashAttention `2.8.3.post1`.

Independent recomputation from the HTTP responses and native token exports confirmed exact token/mask alignment and these results:

| Case | Scored tokens | Mean absolute delta | p99 absolute delta | Maximum absolute delta | K3 |
|---|---:|---:|---:|---:|---:|
| English fixed continuation | 7 | 0.0547273 | 0.187500 | 0.187500 | 0.00306903 |
| Finnish fixed continuation | 7 | 0.0714917 | 0.172154 | 0.172154 | 0.00454530 |
| English sampled rollout | 12,116 | 0.0149304 | 0.126199 | 0.309274 | 0.000580900 |
| Finnish sampled rollout | 6,973 | 0.00757819 | 0.114696 | 0.323238 | 0.000306380 |

Here delta is trainer log probability minus the HTTP sampler log probability. p99 uses nearest rank; K3 is `mean(expm1(delta) - delta)`. Fixed-continuation K3 is pointwise; sampled-rollout K3 is an empirical diagnostic, not exact KL. The sampler recorded `processed_logprobs`; “HTTP score” means the unrounded returned value, not a claim that `raw_logprobs` mode was enabled. Native exported inference scores matched those HTTP values exactly at all 19,103 scored positions, so transport rounding contributes zero observed difference.

The unchanged descriptive limits are mean ≤0.02, p99 ≤0.1, maximum ≤0.2 and K3 ≤0.002. Both sampled rollouts pass mean/K3 and fail p99/maximum. Both fixed continuations pass maximum and fail mean/p99/K3.

Context and completion caps were 32,768; actual generation allowance subtracted prompt length. Both sampled rollouts stopped normally. The longest observed context was 12,204 tokens, so this does not establish full-32K capacity. Two actual rollouts are below the four-rollout qualification minimum; the two fixed continuations do not substitute for additional sampled rollouts. No numerical-parity, learning-quality or asynchronous-training conclusion follows.

The successful attempt and its owned-process cleanup are retained, along with an earlier pre-launch failure caused by `uv` missing from the child PATH. The retry corrected PATH and used fresh output/cache directories without changing the scientific inputs. All 72 retained evidence files passed independent archive/manifest verification. No raw dataset text or token sequences are included in this report.

[Machine-readable result](poro-stationary-20261222.json). Evidence archive: 1,812,230 bytes, SHA256 `0da88fbfb94ba6c58536b0b8f966ff608f0ba247e64d1da8c84092b280df67bc`. Independent local audit SHA256 `d5a82073189f7f952c3072013ba64ba457e47326a8b48f4094228b8a98981118`. This terminal result has not received a separate external-model review.

The source pin identifies the retained Poro branch. The exact historical production job, container bytes and checkpoint mapping are not established, so this is a Poro-source baseline rather than an exact production replay.
