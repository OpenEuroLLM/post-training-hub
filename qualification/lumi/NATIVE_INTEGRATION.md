# Native integration on LUMI

This qualification uses one owned LUMI-G allocation and bounded inputs. Native
`post-training` prepares and runs training; native `oellm-eval` generates and
scores evaluations. The shared hub Slurm adapter starts steps, observes their
resources and retains execution evidence. No distributed-training or evaluation
engine is implemented in the hub.

The later [two-node result](two_node/RESULTS.md) completes the bounded native
interrupt/continue/checkpoint/evaluation path. The findings below retain the
earlier 17 December integration attempts. The earlier
[single-device qualification](README.md) remains a separate result. Synthetic
training retains `simulation: true` even though all GPU execution is real.

## Container identities and library compatibility

The training image successfully imports Torch 2.9.1/ROCm 7.2.4, Accelerate 1.14.0,
DeepSpeed 0.19.3 and Transformers 5.3.0. Its filename advertises TRL 1.7.0, but the
actual imported package and distribution report **0.29.0**. Qualification records
the observed versions and image digest; filenames cannot establish compatibility.

Two evaluation images initially failed importing Torch because Singularity's
`--rocm` injected a host `libdrm.so.2` requiring a newer glibc than the image. The
modern evaluation image has glibc 2.35, while that injected library needs 2.38.
Its own ROCm/userspace libraries work when the site explicitly sets:

```yaml
environment:
  LD_LIBRARY_PATH: /opt/rocm/lib:/usr/lib/x86_64-linux-gnu
```

Keep this in the image's site binding, after probing its actual library layout.
Do not set it globally for every cluster or image. The corrected modern image
imports Torch 2.10.0, Transformers 5.12.0 and vLLM 0.23.0 and completed four real
MATH500 generations. The older image's original import failure is retained.

| Role | Observed image SHA256 |
|---|---|
| Training | `9fbea2fc8e33cad8296fab8c5ef23c4cc285ce1f40f7d11310d97918ebf1db3c` |
| Evaluation | `09115fbd2ea1f43818fdd568b2127844e43c070c6b77f9dd6a89c0b40db31250` |
| Older evaluation image, original import failed | `d16688a9d68a0169d333680d007808c908ebd3db5091cb29c0aaae320e9595df` |

## Bounded cross-container checks

The [recorded comparison](cross-container-20261217.json) passes the existing
version-2 smoke policy: the training and evaluation images produced bitwise-equal
float32 and bfloat16 matrix results, both matching the independent float64
reference within its declared tolerance. Both workers performed optimizer updates
and exact checkpoint roundtrips, and the controller/worker bindings verified.
Actual package, image and device-description differences remain in the report.
These checks qualify the named probes; full training trajectories and evaluation
equivalence across environments remain unqualified.

## Failures found by the native workflow

The first interrupted eight-rank run reached its checkpoint, rejected a concurrent
writer with exit 73 and released the shared-filesystem lease after cancellation.
Collection then exposed a hub bug: a checkpoint-oriented verifier rejected valid
empty Python source files in the native producer snapshot. Commit `5f34af3`
corrects schema-2 handoff verification without relaxing checkpoint weight checks.

That diagnostic controller also failed to stop when collection failed. Its raw
execution receipt and per-rank fingerprints were retained; the attempt is not a
successful end-to-end recovery qualification. The corrected controller requires
successful collection before preparing a continuation.

The tiny model took roughly 17 ms per optimizer step after warmup. Cancellation
arrived during the next checkpoint: native completeness checks accepted its
trainer/model files, but the optional per-rank resume fingerprints had not all
been written. The native verification callback correctly refused that resume.
The fresh test uses a longer checkpoint interval to make interruption placement
observable. Upstream should consider the requested debug verification artifacts
when choosing a complete checkpoint; this is distinct from ordinary model-weight
or optimizer-file corruption.

FSDP2 preparation correctly rejects activation checkpointing with
`early_stop: true`: differing sequence lengths can make its collectives depend
on rank. A fair strategy comparison therefore sets `early_stop: false` for
**all** candidates. Initial successful ZeRO-2/3 measurements with the earlier
setting remain separate from that comparison.

## Developer-loop improvement: live logs

Actual native startup includes imports, weight loading and kernel compilation.
The current execution API drains stdout/stderr and returns them at completion;
it does not expose them while a step is running. A user can see a Slurm step but
cannot distinguish useful compilation from a stalled worker.

A small optional execution contract is sufficient: supply a fresh, owned attempt
log directory when submitting a job; stream stdout and stderr into separate
files while the process runs; return their final byte counts, digests and bounded
tails in the execution receipt. Keep the existing final-capture behavior for
callers that omit the option. Expose those files through status/tail commands.
Logs belong to the execution attempt, outside the scientific configuration.

The implementation must drain both pipes concurrently, refuse existing or
out-of-root destinations, retain logs after timeout/cancellation, and finalize
hashes only after the process exits. Test simultaneous large stdout/stderr,
worker failure, cancellation and concurrent attempts. A growing log is progress
evidence; it never establishes successful training or evaluation.
