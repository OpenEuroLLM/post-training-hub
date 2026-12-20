# Isolating the native weight-gradient failure

**20 December update:** The reviewed opt-in TE fallback now passes the actual
LUMI dispatch matrix: four projection shapes, rank-2/rank-3 activations and
default/non-default streams, with 48 overwrite/accumulation checks. Independent
review verifies the loaded helper, extension and library pins, exact dispatch
counts, closed handles, and clean Slurm exit
([evidence](lumi-native-wgrad-matrix-20261220.json)). This qualifies the isolated
synthetic operation only; full-model backward, gradient agreement and performance
remain separate gates. The original failures below remain retained.

The first native training backward fails in TE's MLP down-projection GEMM.
The [retained failure](lumi-native-training-failure-20261218.json) identifies
BF16 inputs `[512,1,12288]` and `[512,4096]`, NT layout, FP32 output
`[4096,12288]`, a 32 MiB workspace, `accumulate=false`, and
`use_split_accumulator=true`. No optimizer update occurred.

## Measured diagnostic result

On LUMI MI250X, the isolated TE baseline reproduced the same no-algorithm error
in step `24606091.17`. The direct rocBLAS variant in step `24606091.15` passed
both overwrite and accumulation checks across all 50,331,648 gradient elements.
Maximum absolute error against the CPU FP32 reference was `1.073e-6`, mean
about `3.70e-8`. These are numerical checks, not throughput measurements.

The explicit library was system rocBLAS `4.4.1.5566dabb` from ROCm 6.4.4;
Torch's bundled rocBLAS was also mapped in that process. Both library identities
are retained. The TE path used Torch's bundled hipBLASLt, and its loaded Python
GEMM source exactly matches the inspected source below. Any proposed runtime
change must preserve these distinctions and qualify its actual library bindings.

The [complete result](lumi-wgrad-diagnostic-20261218.json) also retains the first
baseline's diagnostic import failure. TE's Python package must load its extension
before the probe imports that extension for hashing; correcting only this order
enabled the successful reproduction. No installed TE or framework was patched.

## What the pinned source establishes

At [ROCm/TransformerEngine `51e3bf61`](https://github.com/ROCm/TransformerEngine/blob/51e3bf61/transformer_engine/common/gemm/rocm_gemm.cu):

- `cublas_gemm` dispatches directly to `hipblaslt_gemm`; there is no rocBLAS
  fallback in this implementation. Its CMake configuration links hipBLASLt.
- The compute descriptor is `HIPBLAS_COMPUTE_32F`; inputs retain BF16 and the
  destination retains FP32.
- `use_split_accumulator` appears only inside the FP8 branch. Even that branch's
  `HIPBLASLT_MATMUL_DESC_FAST_ACCUM` write is commented out. Changing this flag
  cannot fix the BF16 dispatch in this source.
- The observed exception is raised when no suitable algorithm is selected
  after the cache/heuristic lookup. A kernel-catalog or shape/type support issue
  is a hypothesis; the exception alone does not establish which constraint
  excluded the algorithms. Explicit algorithm-selection environment settings
  can also affect selection and must be retained.

The inspected source hashes are recorded in [wgrad-source-analysis.json](wgrad-source-analysis.json).
This is analysis of the revision identified by the installed TE version, not
an independently reproduced build of the container binary.

## Reproducer

Run [te_wgrad_reproducer.py](te_wgrad_reproducer.py) inside the pinned container,
with one GCD in the centrally owned allocation. Select one named variant per
process and a new output file for each attempt:

```sh
python te_wgrad_reproducer.py --variant te-baseline --output baseline.json
python te_wgrad_reproducer.py --variant te-split-false --output split-false.json
python te_wgrad_reproducer.py --variant rocblas-explicit \
  --rocblas-library /opt/rocm/lib/librocblas.so --output rocblas.json
```

Resolve the rocBLAS library path from the actual container; the example path is
not evidence of its presence. This direct `rocblas_gemm_ex` call does not patch
TE or the training framework. It keeps BF16 operands, FP32 output and FP32
computation. The library identity is recorded. The ROCm 6.4.4 public C headers
define the API and datatype values used by the diagnostic.

Each variant uses the exact observed shapes and strides with deterministic
synthetic BF16 inputs. It first tests overwrite semantics (`accumulate=false`),
then separately checks FP32 accumulation (`true`) using a known nonzero prior
gradient. Every one of the 50,331,648 output elements is compared with an
independent CPU FP32 matrix product using those same BF16 inputs. The declared
isolated-GEMM tolerance is `1e-5 + 1e-4 * abs(reference)`; this does not set a
model-level parity tolerance. Non-finite outputs and reduced output precision
fail. Single-call timings include initialization and are not throughput results.

The [CPU fault probe](cpu_wgrad_probe.py) checks the numerical comparator and
the Python API arguments, including error propagation and handle cleanup.
Its [receipt](cpu-wgrad-reproducer-20261218.json) does not qualify GPU execution.

## Decision after the diagnostic

The candidate execution variant is
`te-rocm-bf16-fp32-rocblas`: an explicit upstream TE dispatch implementation
retaining the existing gradient precision and accumulation semantics. That
implementation belongs in the owning framework repository, with a pinned
patch/build and source review. It must support the actual training GEMM
signatures, preserve return/bias/stream semantics, and pass this numerical probe
before a full-model training retry. A standalone kernel pass is insufficient
to recommend its performance or qualify model gradients.

Do not substitute BF16 gradient storage, disable gradient fusion, pad vocabulary,
or switch the optimizer to bypass this error. Those change the scientific or
numerical experiment and require their own decision and qualification.

## Source-owned candidate and next matrix

The [candidate descriptor](native-te-candidate.json) pins an opt-in change to
ROCm/TransformerEngine, retained as [a source patch](te-bf16-fp32-wgrad.patch).
Installed environments remain unchanged. The candidate keeps existing attention,
normalization and precision, with an explicit allowlist for weight-gradient
signatures and pinned native libraries. Its 87 CPU tests pass; GPU qualification
is still pending.

The candidate uses **Torch’s bundled rocBLAS and its matching Tensile directory**
to keep one rocBLAS copy in the process. The system-library result above does not
qualify this candidate. First run the direct API matrix, then the real native TE
entry point on those same qualified cells:

| Projection | Row-major FP32 gradient | Status before the next matrix |
| --- | --- | --- |
| MLP down (`fc2`) | 4,096 × 12,288 | Actual TE failure; system rocBLAS passed separately |
| MLP up (`fc1`) | 24,576 × 4,096 | Derived from the pinned model configuration |
| QKV (`qkv`) | 6,144 × 4,096 | Derived from the pinned model configuration |
| Attention output (`attention`) | 4,096 × 4,096 | Derived from the pinned model configuration |

All use K=512, exact BF16 inputs, FP32 computation/output, and the same CPU
reference tolerance. `--projection`, `--activation-rank`, and `--stream` select a
cell in `te_wgrad_reproducer.py`; `--variant te-native-opt-in` additionally verifies
actual dispatch counts and closed handles. Extra shapes are enabled only after
their retained direct GPU checks pass. The vocabulary head remains unchanged in
its native Apex path.

The native four-update retry additionally records effective optimizer groups,
actual applied loss masks, actual gradient scaling and reduction settings during
the first two instrumented steps, plus norm epsilons and per-rank final native
dispatch/cleanup receipts. The last two timed steps retain their timing scope.
Local gradient-shard samples are not reconstructed logical HF gradients.
