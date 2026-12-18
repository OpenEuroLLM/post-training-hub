# Independent review outcomes

Opus 5.5 high reviewed correctness in four substantive rounds. Gemini 4 Neon
high reviewed presentation and usability. [Receipts](review-receipts.json)
identify each response and its hash; full gateway responses remain in private
evidence. An earlier Opus request produced no visible answer and is not counted
as approval. The outcome is a conditional experiment plan, not GPU parity or
training qualification.

## Changes made

| Finding | Disposition |
|---|---|
| F1: released tokenizer identity was inferred | Fetched the pinned released tokenizer independently; exact bytes match. Receipt is in provenance. |
| F2: projected evidence and ambiguous source hashes | Publish unchanged CPU results, uniquely name source hashes, and verify the exact base-plus-patch bytes. |
| F3: circular supervision oracle | Added authored decoded supervised spans for six cases under both rules. Continuation multiturn expectation follows its declared template policy. The corresponding encoded token spans now match exactly too; token IDs and masks are retained. |
| F4: explicit packing branch untested | Executed the actual dataset single-span branch on all 32 frozen rows. This does not qualify multi-conversation or context-parallel packing. |
| F5: preparation/runtime versions differ | Pinned Transformers 5.3 in the image overlay; actual native imports, provider, argument and tokenizer construction passed. |
| F6: empty/truncated examples and scope | Retained observed silent truncation/empty objectives and worker exception behavior; require explicit preparation accounting. |
| P1/B4: fixed order and sample identity | Frozen order and global token counts retained. Repeated token rows require dataset-index tracing during distributed execution. |
| P2: physical vocabulary | TP1, divisor1 and no padding in native config/tokenizer; GPU diagnostic asserts both physical embedding/head shapes. |
| P3: epsilon and HF identity | Pinned original model; provider and actual norm-module checks in the GPU diagnostic. Historical pretraining epsilon remains a separate question. |
| P4/B1: global loss denominator | Native CPU loss probe demonstrates unequal-token weighting. First-update pre-clip gradient norm and fixed tensor gradients are required; Adam loss alone is insufficient. |
| P5/B5: optimizer/reduction agreement | Explicit proposed Adam settings and FP32 native gradients. DeepSpeed reduction/accumulation and actual optimizer groups still require runtime binding. |
| P6: optimizer memory | Proposed native distributed optimizer; memory fit remains unmeasured. |
| P7: padding and timing scope | Both controls use fixed 512-token rows. No throughput claim from CPU or forward-only probes. |
| B5: TRL preparation was collator-only | Actual CPU SFTTrainer now consumes all16 pretokenized conversational rows, forbids rendering, and verifies actual dataloader labels and sequential sample indices. |
| B6: template choice unclear | First control explicitly tests the released template. Continuation supervision is a separate named fixture. |
| C4: verifier missed config drift | Serialized verifier checks scientific config fields as well as tensors. CPU fault tests reject changed norm epsilon, values, dtype and missing keys, including scalar tensors. |

## GPU prelaunch review

The probe now uses explicit torchrun/model-parallel initialization, checks the
source checkpoint's BF16 storage before model work, hashes the actual shards,
and compares exported tensor bytes against the immutable files. It saves and
reads back each HF-format converted tensor. The same six cases receive HF and
native forward passes with a shared log-probability estimator. HF and native
memory peaks, runtime norm modules, attention settings and failure artifacts are
retained. Numerical tolerances have not been declared qualified.

Opus's suggested Gemma epsilon/tied-embedding failures do not apply: the pinned
model is Qwen3, whose HF norms expose `variance_epsilon`, and its input/output
weights are untied. The source provider already initialized distributed state
implicitly; explicit initialization makes that contract visible. Actual TE
backend selection must be read from the retained NVTE debug log, rather than
inferred from the provider's `auto` setting.

An exact roundtrip cannot prove correct QKV/gate ordering: a symmetric mapping
bug can roundtrip exactly. Forward results must gate further comparison. The
probe's HF-tensor disk readback is distinct from native Megatron checkpoint
save/reload, which subsequently passed through the independently verified recovery below.

## Remaining training gates

- Full native JSONL builder passed 32 samples from 16 frozen rows, including
  repeating indices and even/odd DP2 sampler order. Actual distributed input
  traces remain.
- Capture actual distributed model inputs, labels, positions, boundaries and
  dataset indices. Keep explicit single-span boundaries intact through the
  native packed-batch path; do not infer correctness from dataset output alone.
- Bind and inspect actual TRL/DeepSpeed reduction dtype and optimizer groups.
- Compare the global supervised denominator and pre-update gradient evidence.
- Qualify native serialized checkpoint reload and establish numerical tolerance
  before comparing eight-GCD updates, memory or timings.

Neon's recommendation was to keep the README short, put commands in RUNTIME,
and move scientific caveats and hashes into their own evidence. That structure
has been adopted; the human entrypoint does not repeat this review ledger.

## Engineering timing review

Opus's additional review found no optimizer hyperparameter mismatch, but required
actual loss denominators, fail-fast norm hooks, sampler ordinals, explicit boundary
observations, hash binding and timer fixes. The prepared scripts now retain native
loss sums/counts, account for chained optimizers, reject missing norm observations,
verify sampler ordinals, remove native level-1 timer barriers, and reset memory
peaks for measured steps. Target-mask alignment was already qualified and is
asserted again at launch, including the ignored final shift slot.

The control is explicitly an engineering measurement with unresolved numerical
differences. It uses four updates, two instrumented and two measured, no
communication overlap, PP4 with four microbatches versus ZeRO3 DP8, native TRL
entropy/accuracy overhead, and different attention kernels. Native timing includes
batch acquisition; the TRL callback starts after it. DeepSpeed's FP32 communication
setting does not establish FP32 accumulation under ZeRO3; observe the actual
optimizer and dtype rather than claiming equivalence from configuration.

The original training-review request returned no visible answer; the substantive
follow-up is retained and counted. The subsequent TRL control completed four updates and export; the native
control failed in its first TE weight-gradient GEMM. Exact observations and the
separate failed attempts are in [RESULTS.md](RESULTS.md).

## Native checkpoint recovery

Attempt1 failed because the site TMPDIR made Python multiprocessing socket paths
too long. Attempt2 used a short node-local TMPDIR and saved the native distributed
checkpoint successfully. Its reload failed because Bridge eagerly imports
`nvidia-modelopt` while checking an ordinary BF16 checkpoint for optional state.
The explicit [optional-import patch](bridge-optional-modelopt.patch) moves that
import into actual ModelOpt restoration. A GPU-hidden check confirms that the
no-state query works and restoring ModelOpt still requires the dependency. The
original Bridge tree remains unchanged; the corrected source is a separate copy.

After the optional-import fix, attempt3 loaded the native checkpoint and exported
the full model successfully. Its CPU verification phase reached the step timeout.
An independent CPU-only continuation then passed all399 byte comparisons, found
no scientific config differences, and hashed every native checkpoint file. The
original timeout remains recorded; the continuation is its own successful check.

The first eight-GCD training attempt initialized TP1/PP4/DP2 successfully, then
failed because native sample-count calculation divides by `eval_interval=None`
even with `eval_iters=0`. The next attempt explicitly sets interval4 with zero
evaluation iterations. This is a launcher/configuration correction.

The observation-only native repeat identified the failure precisely: MLP
down-projection weight gradients with BF16 operands, FP32 output, NT layout
and a32MiB workspace. The earlier odd-vocabulary-head hypothesis was rejected.
TRL's actual runtime reports FP32 communication and accumulation dtype attributes;
these observations supersede assumptions from configuration/source review alone
without establishing full native/TRL gradient equivalence.

Gemini4Neon high rewrote the final README and RESULTS after the actual GPU
outcomes. Its structure and editorial choices were adopted, with two factual
clarifications: historical records declare epsilon, and the timed-out attempt
reloaded/exported an already saved checkpoint.

## Isolated weight-gradient diagnostic review

Opus 5.5 high checked the [prepared reproducer](te_wgrad_reproducer.py) before
GPU execution. It found the GEMM ABI, transpose, leading dimensions, scalar
pointers, stream binding and FP32-reference mathematics correct. Its requested
receipt fixes were applied: distinguish no-algorithm reproduction from numerical
failure and other errors; retain loaded binary/library identities, rocBLAS
component version, relevant environment and tensor alignment; avoid requiring TE
package metadata for the direct rocBLAS call; preserve the original GEMM error
when cleanup also fails; reject wrong shape/precision and non-finite comparisons;
retain serialization failures instead of leaving a misleading started receipt.

Its proposed requirement that the rocBLAS version start with `6.4` was not adopted:
ROCm release versions and rocBLAS component versions are different identifiers.
The probe records the actual version and library hashes within the pinned runtime.
Nineteen CPU fault/argument cases pass, including cleanup failure and overflow.
They do not qualify a real GPU ABI, binary provenance or the numerical kernel.
The source analysis and proposed native dispatch variant are in [WGRAD.md](WGRAD.md).

## Opt-in native TE candidate

Opus 5.5 high found the native candidate’s GEMM mapping, ABI and default dispatch
correct. The scoped follow-up required unique library binding because the initial
isolated test loaded a system rocBLAS alongside Torch’s different bundled copy.
The candidate now uses Torch’s already-loaded rocBLAS and matching Tensile tree;
that distinct runtime still requires its own GPU matrix. A guard rejects multiple
rocBLAS copies, verifies the unique pinned HIP mapping before and after load, and
checks all files in the explicitly selected Tensile directory. Directory symlinks
that would escape the manifest traversal are rejected.

Other findings were addressed: atomics are explicitly disabled; status 7 retains
a completed/degraded enqueue; other statuses poison the attempt so neither the
helper nor the real TE caller can retry or fall back. Cleanup preserves the
original error on Python 3.10 as well as 3.11+. Tensor shapes, strides, dtypes,
stream/device, library pins and native statuses are retained per signature.

The final source candidate has 87 passing CPU tests and 100% statement/branch
coverage of its new helper. Its real `general_gemm` function body is tested with
recorded native calls, including exception propagation without fallback. The GPU
matrix must cover all four explicitly proposed projection shapes, 2D/3D inputs,
default/non-default streams, NaN overwrite, repeated nonzero accumulation and
resource cleanup before the model retry. No candidate GPU result is claimed yet.

An optional file-descriptor loading change was not adopted: the test uses library
and kernel files inside the pinned read-only container. The complete runtime pins
and actual mapped paths remain required. The review’s suggestion to guarantee
unchanged output after a native error is not a valid BLAS guarantee; instead, the
attempt is poisoned and aborted because an error may follow a partial write.
Initial review requests without visible conclusions were not counted as approval.
