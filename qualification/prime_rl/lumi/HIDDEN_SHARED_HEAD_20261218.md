# Where the Prelude RL score difference occurs

The full 9B capture and common-head analysis completed on LUMI. **The current
disagreement is already present in the hidden states; the output projection is
not its main source.** This localizes the investigation without passing the
failed trainer/sampler qualification.

All 356 selected targets were joined to their original tokens, positions and
forward receipts: 114 fixed continuations, 114 after checkpoint reload, and 128
new rollout tokens. The analysis retains one trainer row and all four sampler
TP ranks per target: 1,780 instances and 6,408 operand vectors. No targets were
selected by error size. The [ledger](hidden-shared-head-20261218.json) pins the
capture, analysis, checkpoint files, runtime and independent audit.

Projecting each captured output through the same identified FP32 head reproduces
its native log probability with maximum absolute error below `0.000088`.
Trainer–sampler differences remain essentially unchanged:

| Phase | Native mean absolute Δ log p | Common-head mean, sampler rank 0 | Native maximum | Common-head maximum |
|---|---:|---:|---:|---:|
| Released checkpoint | 0.015384 | 0.015381 | 0.210852 | 0.210862 |
| SFT checkpoint after reload | 0.016728 | 0.016726 | 0.184740 | 0.184721 |
| New rollouts | 0.012464 | 0.012464 | 0.105397 | 0.105381 |

The ledger retains all ranks separately. Their captured operands are identical;
the common-head batched GEMM can nevertheless produce tiny row-dependent score
differences. The table does not average ranks or replace the original acceptance
calculation.

Every trainer normalization row exactly matches HF's BF16 cast before gamma
multiplication. Of 1,424 sampler rows, 1,416 exactly match BF16-rounded residual
addition followed by FP32 gamma multiplication. Each remaining row differs in
one BF16 element from that reference. Those near matches are not exact matches.
The returned sampler residual equals the BF16-rounded sum in every captured row.

Differences also exist before the final normalization. These captures therefore
do not establish that changing only the final norm will solve the disagreement,
or distinguish earlier normalization from attention and other computation.
The next controlled experiment is an explicit HF-compatible Qwen3 sampler norm
variant, keeping the released weights, epsilon `1e-6`, trainer and acceptance
limits unchanged. It is not a correction to the historical pretraining lineage.

Independent audits verify all 15 native journal chains and all 1,151 capture
input-file hashes. A separate safetensors byte reader reopens the 556 original
tensor files and matches every one of the 6,408 selected operand rows, including
their original token IDs and positions. Complete raw captures are retained
locally and on LUMI. The common-head result does not prove byte identity of every
live head shard during reload.
