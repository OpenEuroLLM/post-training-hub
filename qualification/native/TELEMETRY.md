# Native capacity observations

Set `debug.qualification_trace: true` in the native training configuration for
a capacity trial. It defaults to false. The producer writes one JSONL file per
rank and process attempt under `qualification-trace/` in the native run; normal
hub collection retains those files. New attempts use new filenames.

Each trace records runtime package versions, the configured image, scheduler and
visible-device identity, then observations at trainer construction, startup or
restore, training microsteps, Trainer checkpoint save, and save/step callbacks.
These are deliberately coarse phases: trainer construction includes data setup,
startup includes optimizer setup and restore, and a DeepSpeed update may happen
inside a microstep. Failed phases and the final exception are retained. A killed
process can leave an unfinished trace; the absence of a terminal event is not
success.

The native rank-0 GPU-memory callback is disabled only while tracing, so it does
not reset the trace's allocator peaks. Each phase records a boundary snapshot
and resets peaks when the device is initialized. Every rank records allocated
and reserved peaks plus free/total device memory; non-PyTorch allocations are
absent from allocator counters. CPU and failed observations have explicit
statuses. Telemetry never selects a device or adds a distributed barrier. Host
timings are unsynchronized, and scalar batch reductions add overhead; these
trials are not throughput benchmarks.

At the actual loss boundary, retain input shape/device/dtype, token and
non-padding counts, nonignored labels, labels after the ordinary causal shift,
position-zero counts and the largest position. For a 64K capacity claim, join a
full-length batch to its successfully completed microstep **on every rank**.
A 65,536-token tensor packed from short sequences is a different workload from
one 65,536-token sequence; inspect its position resets and maximum position.
Without an attention mask, non-padding count remains unknown.

The first model and attention-module forward hooks record the callable actually
entered, parameter dtype and observed `skip_logits`. Configured attention/Liger
settings are separate. These hooks do not identify the low-level attention
kernel; that field remains `not_observed`. Do not turn a configured FlashAttention
setting into a claim that its kernel executed.

The CPU tests exercise real tensors, a real one-step TRL SFTTrainer, explicit
GPU-query fakes, native-entry failures and default-off behavior. Run them in the
locked qualification environment with `PRELUDE_NATIVE_CHECKOUT` pointing at the
clean pinned producer, as for the other [native checks](README.md):

```bash
PYTHONPATH=src qualification/.venv/bin/python -m pytest -q \
  qualification/native/runtime_telemetry_test.py
```
