# Poro-source asynchronous Prelude retry on TensorWave

The fresh Poro-source async retry completed four native optimizer updates and wrote its step-4 optimizer checkpoint and stable HF export. Its first-batch numerical comparison still exceeds the existing p99 and maximum limits, so the run remains diagnostic and unqualified.

The run used unmodified Prime-RL `499fb3ddf18a64432724b13cfafdc3db3f83d589` and released `openeurollm/prelude-sft-v0.1@facb28df6367b7b60da08343903be29f6905f744`, with four trainer GPUs, two policy replicas, batch 32/group 8 and 32,768-token context/completion caps. It retained stock asynchronous NCCL updates, the native HF/FA2 trainer and FP32 optimizer/reduction settings. This is a Prelude transfer of retained Poro source/settings, not a reconstruction of an authenticated historical production job.

Independent review verified all 159 archived files, exact retained source/configuration pins, native update logs, two completed nonstartup reloads, successful scheduler termination and owned cleanup. Trainer and orchestrator exited zero. One policy wrapper exited 143 after an exact retained SIGTERM receipt for its owned parent PID/start identity; the collector requires this match and rejects arbitrary nonzero service exits. All 33 retained process identities were absent, no remaining process matched the experiment scope, and its ports were closed. These observations concern the owned experiment, not whole-node or GPU idleness.

The step-4 DCP metadata references were checked against retained tensor-file ranges; the stock single-run checkpoint writer does not emit a STABLE marker. The HF export has four safetensors shards, an index and its stable marker. Sixteen step-2/step-4 checkpoint and export tensor files, totaling 254,636,439,078 bytes, were freshly hashed onsite. The independent local review joined those identities to the retained evidence; it did not download or rehash the tensor payloads. Structural and identity checks do not establish export correctness or successful resume.

The retry's first batch was independently joined across all 32 original/effective traces, native TrainingBatch samples, MicroBatch slots and trainer token exports, covering 249,438 loss tokens:

| Metric | Retry first batch | Existing descriptive limit |
| --- | ---: | ---: |
| Mean absolute logprob delta | 0.00941771 | 0.02 |
| p99 absolute delta | 0.119034 | 0.1 |
| Maximum absolute delta | 0.495427 | 0.2 |
| Empirical sampled-action K3 | 0.000371945 | 0.002 |

Delta is trainer minus retained sampler log probability; p99 uses nearest rank and K3 is `mean(expm1(delta) - delta)` with float64 accumulation. Transport contributed zero observed difference. The sampler retained `processed_logprobs`, so this does not establish the raw-logprob comparator's sampling admission. Every first-batch dispatch was stamped version zero, exports preceded the first optimizer update, and the first batch was sent before the first nonstartup reload. This is a selected native first batch, not an unbiased sample of all requests or full-distribution KL. Later batches were not numerically recomputed in this audit.

The original async attempt remains failed despite its separate successful artifact check. The first collection attempt for this retry also remains recorded as failed before packet creation: it incorrectly required policy services to exit zero. The corrected collector attributes intentional service SIGTERM without changing trainer/orchestrator exit requirements. Source, command and failure evidence are preserved separately. First-batch metrics previously reported for the original attempt remain attached to that attempt.

Configured 32,768 tokens does not demonstrate consumption at the full 32K boundary. This result does not establish numerical parity, checkpoint-resume equivalence, learning quality, full-mixture support or release eligibility. Three preparation extras—the generated launch summary, diagnostic tasks and tokenizer-template JSON—remain onsite and were not included in this packet; actual role configurations and the effective preparation were verified.

Evidence archive: 122,067,089 bytes, SHA256 `1a04c53443050fac29a567ee9d043ad041340bc70d3f277e19773cd574da9e50`. Manifest SHA256 `c9a04097d3cad8c990ce54c762631e8030558fd81aed66407f6356c0c4bf6911`. Raw prompts, token sequences and private operator paths are excluded from this report. This terminal retry review used local source/evidence checks and did not receive a separate external-model review.
