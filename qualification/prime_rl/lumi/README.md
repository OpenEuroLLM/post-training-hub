# Prime-RL on LUMI

Bounded native BF16 Prime-RL runs have completed on LUMI (MI250X) across single-node, two-host, and three-node layouts. These diagnostic outputs remain ineligible for release or descendant training. Model quality, 64K RL, and broader performance qualification remain open.

## Accepted results

- **Single-node ordinary BF16 (4 trainer ranks, 7 updates):** Completion ([completion ledger](../../../docs/reviews/ordinary-bf16-completion-20261221.json)), tensor/export audit with a bounded 4-task 64-item evaluation ([postrun ledger](../../../docs/reviews/ordinary-bf16-postrun-20261221.json)), and final-checkpoint fixed/reload/rollout parity ([parity ledger](bf16-final-checkpoint-parity-20261221.json)) passed independent review.
- **Two-host component layout (1 trainer host, 1 policy host, 7 updates):** Completion ([completion ledger](../../../docs/reviews/bf16-component-completion-20261221.json)), tensor/export audit, and four small development evaluations ([postrun ledger](../../../docs/reviews/bf16-component-postrun-20261221.json)) passed; final-checkpoint parity remains open.
- **Three-node layout (8 trainer ranks across 2 trainer hosts, 1 policy host, 7 updates):** Training completion and reload/sample receipts ([completion ledger](../../../docs/reviews/bf16-three-node-completion-20261221.json)), tensor/optimizer audit, exact BF16 export correspondence, and four 16-item development evaluations ([postrun ledger](../../../docs/reviews/bf16-three-node-postrun-20261221.json)) passed independent review. All 399 model tensors match the export after the declared BF16 cast; the evaluator’s before/after resident weights also match.

## Scope of these results

The two-host and three-node postrun records do not establish final-checkpoint fixed/reload/rollout parity. Resident-weight verification proves weight correspondence; numerical equivalence, config/tokenizer semantics and physical device identity remain unverified by these postruns. The small development screens do not establish model quality, full evaluation coverage, 64K RL or scaling performance. LUMI MI250X evidence does not transfer to TensorWave MI325X.

## Runtime and operating notes

The [frozen runtime](runtime-frozen-20261218.json) and [reward runtime](reward-runtime-20261218.json) receipts describe earlier import and resource checks; each run's ledger records its own runtime and provider pins. When launching, use the pinned container image rather than a mutable `latest` tag, preserve allocation device visibility, bind resolved `/pfs` paths, and keep MIOpen and comgr caches on node-local storage.

## Where to go next

- **CLI and postrun verification:** [Running native Prime-RL](../../../docs/PRIME_RL_POSTRUN.md)
- **Parity checks:** [Native parity runner](../parity/NATIVE_CAPTURE.md)
- **Completed evidence:** [`docs/PROGRESS.md`](../../../docs/PROGRESS.md)
- **Research and live status:** [GitHub issues](https://github.com/OpenEuroLLM/post-training-hub/issues)
