# TensorWave native Prelude checks — 18 December 2026

Prelude's 9.09B base model completed both sparse- and dense-supervision 64K
training checks on one TensorWave node with eight MI325X devices. A fresh 2K
run also passed interruption, checkpoint restoration and continuation through
the public SFT interface. These are bounded tests on synthetic data; they do
not qualify a full dataset, long-duration training or model quality.

## Dense-supervision capacity

The second fixture contains 16 full-length conversations. Every rank observed
two `[1, 65536]` batches with 65,517 supervised tokens after the causal shift.
All eight ranks completed both updates, and the public collection verified
native source and worker completion. The final checkpoint is step 2.

| Observation | Result |
| --- | --- |
| Updates / global microbatch | 2 / 8 sequences |
| Observed input tokens | 1,048,576 |
| Supervised tokens per sequence | 65,517 |
| Largest recorded PyTorch allocated peak | 52,342,535,680 bytes (48.75 GiB) |
| Largest recorded PyTorch reserved peak | 56,459,526,144 bytes (52.58 GiB) |
| Training time, including final checkpoint save | 92.10 seconds |
| Second update time, excluding checkpoint save | approximately 23.2 seconds |

This trial used hub `222abb8bc896872afe2850537a0d082434d07325` with the same
native/runtime settings described below. Its source fixture SHA-256 is
`49360826caefeb521166ca92b2ffcb8bcee3c37d5c5fa48c19245c3240c2bd2c`;
its completed collection is
`sha256:f6184d001254bb917f56e22e3455a992df9497affa3a95006c03d99559c61a14`.
Two updates establish bounded capacity, not steady-state performance or memory
stability over a long run.

## Recorded sparse-supervision capacity result

The public `hub sft run` path prepared the inputs, launched native training and
collected a completed result. Native source and terminal worker checks passed.
All eight rank traces record six `[1, 65536]` batches, maximum position 65,535,
and one position reset per sequence. This demonstrates actual long sequences
rather than merely a configured context ceiling.

| Observation | Result |
| --- | --- |
| Updates / global microbatch | 6 / 8 sequences |
| Observed input tokens | 3,145,728 |
| Supervised tokens per sequence | 15 |
| Largest recorded PyTorch allocated peak | 52,342,535,680 bytes (48.75 GiB) |
| Largest recorded PyTorch reserved peak | 60,756,590,592 bytes (56.58 GiB) |
| Training time, including two checkpoint saves | 222.8 seconds |
| Later update time, excluding checkpoint saves | approximately 23 seconds |

The elapsed timings are host measurements without extra synchronization. PyTorch
peaks exclude allocations outside its allocator. The trace records the selected
FlashAttention and Liger configuration but does not prove which attention kernel
executed. No MFU is reported: the native callback did not recognize this GPU.

The recipe used BF16, TRL, resident DeepSpeed ZeRO-3, microbatch one per device,
non-reentrant gradient checkpointing with `early_stop: true`, and Liger. The
separate periodic inference-export callback was disabled; Trainer checkpoints
were saved at steps 3 and 6. That distinction matters for a full run.

## Reproduction identities

- Hub capacity candidate: `752d51a017d8045d8928a35aed2bb64f76e6d87d`.
- Native training owner: `OpenEuroLLM/post-training@dc94ffcd228bf504d74449dfb1d77ea52f2870c2`, with the explicitly recorded hub integration patch.
- Base model: `openeurollm/prelude-base@d179f87eaad5cb96ac74d94fb9ef1ce40de5cee6`.
- Tokenizer: `openeurollm/tokenizer-256k@94bae05cf351c4feb435d6a73c2aa8edfd88ae04`.
- Container SHA-256: `bbc375dc4f4e0872a7b5559cb46c17c2272e5f05061c5dde00351a0a7a3cb6a1`.
- Capacity collection: `sha256:f6dc26e825b00f6c7383d22ece5a80f6e447731cffd325fdfd56617f7ac11b9b`.

The observed training runtime used torch `2.10.0a0+git449b176`, HIP `7.2.26015`,
Transformers `5.2.0`, TRL `0.29.0`, Accelerate `1.12.0`, DeepSpeed `0.18.6`,
FlashAttention `2.8.3`, and Liger `0.7.0`. Private control archives retain the
actual inputs, preparation reference, native source inventory, configuration,
per-rank traces, process receipts and finalized logs. Tensor checkpoints remain
in their dedicated cluster workspace.

The sparse capacity candidate predates the corrected ZeRO-3 optimizer
fingerprint producer. Its empty optimizer records cannot qualify recovery.
A new interrupted/resumed run must use the corrected producer and preserve the
older attempt as evidence of the discovered defect.

## Recovery follow-up

A fresh 2K diagnostic uses hub `f8b69a62bb5d4c04ddbb3e37f4e77ff845e5fdf7` and
integration patch SHA-256
`dfa8418ada3905c4aef619e5d69bd5fb36a2a3726964bf94b25dd54f774841ba`.
Its new checkpoint records resident ZeRO-3 BF16 partitions, FP32 masters and Adam
state, with subgroup/layout metadata. The resumed process reported matching
weight/optimizer fingerprints on all eight ranks at step 8, then saved step 16.
The controller passed its final lineage, unchanged-parent checkpoint, source
identity and public `run/status/finish/resume` checks. The completed collection is
`sha256:ff8215d9877db605ebe36cf760ecf68afb5ff8f34dd493feea4b81acd42b524b`.
These are native aggregate comparisons within tolerances, not tensor-byte or
scheduler/RNG/sampler restoration guarantees.

## Checkpoint loading and native evaluation

Both completed checkpoints passed the reviewed public workers from hub
`222abb8bc896872afe2850537a0d082434d07325`:

| Checkpoint | BF16 short forward and exact save/reload | Native evaluation |
| --- | --- | --- |
| Resumed 2K run, step 16 | Passed; also verified step-8 restoration fingerprints on all 8 ranks | Passed, 2/2 items scored |
| Dense 64K run, step 2 | Passed; makes no restoration claim | Passed, 2/2 items scored |

The postflight used a 64-token prefix, SDPA and one visible GPU. It validates
checkpoint load/save compatibility; the training traces above supply the separate
64K capacity evidence. Both evaluations used native `oellm-eval` at
`be2a9fe73ce5eafe0d866be47ffe55c4bd768b1f` and `lm_eval` 0.4.12 in BF16. Each retained the per-item scores
`[1, 0]`, checked their aggregate, and preserved the model, source and receipt
identities. These two synthetic items exercise the scoring path and do not
measure model quality or establish cross-environment numerical parity.

Independent review checked the recorded counts, timings, configuration,
per-rank trace hashes, collection identities, postflight and evaluation pins.
The final private control archive has SHA-256
`8c2799076e1ba109c07fb626a4f43fa99803a890c2bbd88af55771bc455ca8dd`.
The owned allocation was released after every diagnostic worker completed with
exit code 0; cancellation and an empty queue were verified at 07:50 UTC. Saved tensor checkpoints remain in the dedicated
workspace; the control archive omits those bulk tensors.
