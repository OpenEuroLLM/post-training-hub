# LUMI control results, 18 December

TRL remains the current SFT implementation. These checks evaluate native
Megatron as an alternative using the released Prelude checkpoint and its declared
RMSNorm epsilon1e-6. They do not reconstruct historical pretraining computation.

| Check | Observed result |
| --- | --- |
| Token/mask cases | Twelve cases pass across released and continuation templates; their multiturn policies remain distinct |
| Actual data loading | Native builder32samples and TRL16-row trainer/dataloader pass exact token/label checks |
| HF→Megatron→HF | All399 tensor bytes match; physical vocabulary262145 and145 norm epsilons retained |
| Forward cases | Six execute; max target-logp difference0.281; no numerical parity qualification |
| Native checkpoint save/reload | All399 tensors and scientific config match after separate CPU verification |
| TRL on eight GCDs | Four updates and final HF export complete; first two global supervised denominators122 and124 verified on all ranks |
| Native on eight GCDs | Checkpoint reshards toTP1/PP4/DP2, data loads and forward runs; first backward fails before an optimizer update |

## Short TRL measurement

Both measured updates used512 input tokens per example, microbatch1, global
batch8 and the same frozen rows. The maximum across eight ranks was1.61974s
and1.62052s. Each step's maximum allocated-memory peak was31.715GB (29.54GiB).
The first two instrumented updates are excluded. Timing excludes checkpoint
loading, batch retrieval and final export; native TRL entropy/token-accuracy
work remains included. The configuration uses ZeRO3, BF16, SDPA, no Liger and
no communication overlap. Two measured updates are not a steady-state benchmark.

[The retained summary](lumi-trl-training-control-20261218.json) records all32
rank-step observations, gradient norms, runtime dtype attributes and raw trace
hashes. Actual input IDs, labels and global token denominators were checked
against the frozen rows. Final export completed, but that updated export has
not received an independent model reload/evaluation here.

## Native blocker

The failed operation is MLP down-projection weight-gradient computation, not
the vocabulary head. TE2.4.0+51e3bf61 on the pinned ROCm6.4.4 image reports no
hipBLASLt algorithm forBF16 inputs shaped512×12288 and512×4096, NT layout,
FP32 output4096×12288,32MiB workspace and no prior accumulation. Both last
pipeline ranks fail identically. [The failure receipt](lumi-native-training-failure-20261218.json)
retains exact shapes, strides and options. No gradient-fusion, dtype or vocabulary
workaround has been applied. This runtime needs a compatible kernel path before
a native training timing or quality comparison is possible.

## Preserved attempts

Native checkpoint attempt1 failed on an overlong multiprocessing socket path;
short node-local TMPDIR fixed it. Attempt2 saved successfully but exposed an
unconditional ModelOpt import during ordinary BF16 reload. The explicit optional
import patch fixed that path. Attempt3 loaded and exported successfully, then
timed out in CPU verification. A separate CPU-only continuation completed all
byte/config checks and file hashes. Its success does not replace the timeout.

The first native training attempt failed on a missing evaluation interval despite
zero evaluation iterations. Explicit interval4 fixed that configuration issue.
The second attempt exposed the GEMM failure; a third observation-only run retained
the exact GEMM signature with every scientific setting unchanged.
