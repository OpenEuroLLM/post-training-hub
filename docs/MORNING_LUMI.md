# Next LUMI session: qualify the real Prelude recipe

Qualify the [Stage 1 scale candidate](../models/prelude/next/sft/prelude-v01-scale/README.md) through startup, 64K capacity, cross-node ZeRO-3, and recovery gates before proposing a full launch.

## Status and operating rules

- **LUMI testing resumed by instruction on 18 December.** Refresh live access, assets and scheduler state; the same end-to-end workflow is also being prepared on TensorWave.
- **Current qualification state:** The prior [two-node result](../qualification/lumi/two_node/RESULTS.md) used a tiny synthetic model (1 GCD/node) and does not qualify 9B weights, 64K sequences, ZeRO-3, or the new public controller. Public-interface trial 01 failed on a harness read race (now fixed) and trial 02 was stopped for the night; neither is a completed qualification. **No 8-node production launch is authorized.**
- **Allocation discipline:** One operator owns allocation creation and cleanup. Keep at most one owned allocation per active site, and leave other users' jobs and scratch files alone.

## 1. Before reserving GPUs

1. **Freeze the candidate.** Record the hub commit, clean native trainer commit `dc94ffcd228bf504d74449dfb1d77ea52f2870c2`, integration patch, container digest, and runtime inventory. Run `hub sft check` on all four run files.
2. **Verify local assets.** Confirm byte identities, disk quota, and access conditions for the pinned model weights, tokenizer, template, and dataset. Note that base-model equivalence and final corpus revision remain open.
3. **Prepare probe subsets on CPUs.**
   - `startup.run.yaml`: reviewed rows that fit 2K context.
   - `capacity.run.yaml` / `distributed.run.yaml`: reviewed subset that produces **observed 64K packed batches on every rank** (passing 6 steps on short batches does not qualify 64K memory). Retain actual lengths, assistant masks, EOS/padding checks, and rejected rows; mark any synthetic additions explicitly.
4. **Refresh the site after authorization.** Confirm user scratch home and create a dedicated child directory. Verify `project_462001516` membership, partitions (`dev-g` for probes, `standard-g` for longer/backfill segments), quotas, limits, container image, writable caches, and short `/hub-tmp` bind rather than assuming example placeholders.

[Public asset metadata](qualifications/prelude-public-assets-20261217.json) resolves
the proposed base revision `d179f87` and Phase 1 dataset revision `54bbe51`.
The base configuration is Qwen3, 36 layers, hidden size 4,096, with untied
262,145-token embeddings; repository files total about 18.2 GB. The dataset
repository totals about 23.3 GB in its published form. These are metadata
observations, not proof that the assets are installed on LUMI or admitted for
the new run. The dataset card's stored token counts predate the corrected
assistant-prefix policy.

### Check the streaming parser in the training image

The CPU qualification includes `ijson==3.6.0`; its installation in the existing
LUMI image still needs verification. Use the CPython 3.12 x86_64 wheel pinned in
[`qualification/uv.lock`](../qualification/uv.lock), install it offline with
`--no-deps --require-hashes` into a versioned directory, and retain its file hashes.
The wheel includes three directories: `ijson`, `ijson.libs` and
`ijson-3.6.0.dist-info`. All three are required.

For the retained `/opt/venv` image, add each directory to the private site's
`container.bind_mounts`, mapping it to the same name under
`/opt/venv/lib/python3.12/site-packages/`. This uses the existing `source:target`
syntax across preparation, training and collection. Keep the installed files
read-only and verify their hashes before and after the probe. The launchers set
`PYTHONPATH` themselves; an overlay set only inside the environment file does not
reach preparation's container startup.

Before reserving GPUs, enter the actual image with those bindings, confirm its
Python/site-packages paths, and run:

```python
import io, ijson
assert ijson.__version__ == "3.6.0" and ijson.backend == "yajl2_c"
assert list(ijson.items(io.BytesIO(b'[1,2]'), "item")) == [1, 2]
print(ijson.__file__)
```

Retain the image, wheel and installed-file pins with this import result. Local
CPU success alone does not qualify the container addition.

### Full-corpus preparation gate (separate from GPU probes)

Streaming removes fixed row/size caps (memory still scales with the largest record), not the cost of preprocessing millions of rows. Before requesting a long GPU allocation:

- Benchmark CPU tokenization, assistant-prefix expansion, exact-reference verification, native packing, and cache/disk use on a representative shard. Keep exact sequence/mask and duplicate checks.
- **Packed-corpus reuse gap:** `hub sft prepare` can run on CPUs, but `sft run` currently prepares again—there is no qualified contract for reusing a precomputed packed corpus and failing on a cache miss. Resolve and test this before a full run rather than burning GPU hours on unchecked preprocessing.
- Settle over-context assistant-prefix cleaning (the hub rejects them before native truncation), FinePDFs prose loss policy, and current quality/license admission.
- **Published-data adapter:** Raw Phase 1 rows need explicit Dolci normalization
  and field mapping, with component/license provenance retained beside the
  training export. The native entry does not yet bind that adapter. In the
  [32-row real-data probe](qualifications/prelude-phase1-schema-20261217.json),
  31 mapped rows passed actual Prelude preparation and exact native-export
  parity. One ambiguous legacy tool result remains rejected; do not silently
  drop or repair it. Qualify the adapter/export and admission boundary before
  passing the published corpus to training.

A [local CPU cost probe](qualifications/prelude-stream-scale-c48da51.json) used
the real Prelude tokenizer on 16 synthetic 65,497-token conversations. Streaming
preparation took 15.8 seconds and retained 23.9 MB of example references for
1.05 million input tokens, alongside 6.9 MB each of source and exported text.
These are development-host measurements, not LUMI or corpus estimates. Include
references and their collected copies in disk planning; measure with real shard
lengths and assistant-prefix expansion before extrapolating.

## 2. Run the qualification gates in order

Use the public commands throughout; preserve failed attempts. Commands never reserve or release allocations. Use successive allocations for 1- and 2-node gates, releasing one before acquiring the next.

| Gate | Run and site | GO evidence |
|---|---|---|
| Public interface | [Tiny two-node harness](../qualification/lumi/native_interface/README.md) | `run`/`status`/`finish`/`resume` complete with independent source, scheduler, log, and checkpoint checks. |
| Real-model startup | `startup.run.yaml`, 1 node × 8 GCDs | Pinned 9B weights load; requested kernels active on all ranks; finite loss and weight updates; collection and export loading succeed. |
| 64K capacity/recovery | `capacity.run.yaml`, 1 node × 8 GCDs | Observed 64K batches, per-GCD peak memory, step/save time, checkpoint size, interrupt at checkpoint 3, continuation to step 6. |
| Cross-node ZeRO-3 | `distributed.run.yaml`, 2 nodes × 8 GCDs | Distinct hosts, all 16 ranks/devices, transport/placement checks, checkpoint 3 → 6 continuation, loadable export. |
| Full-run proposal | `run.yaml`, proposed 8 nodes × 8 GCDs | Approved data/model/science decisions, CPU prep readiness, measured timing/storage, and same-world-size segment/recovery plan. |

Example launch (using a private copy of [`lumi-prelude-capacity.json.example`](../clusters/lumi-prelude-capacity.json.example); use a 2-node private copy for `distributed.run.yaml`):

```bash
./hub sft run models/prelude/next/sft/prelude-v01-scale/startup.run.yaml \
  --bindings /private/prelude-capacity.json \
  --data /private/reviewed-startup.jsonl \
  --allocation "$SLURM_JOB_ID"
```

Do not reuse probe checkpoints as starting weights for another run.

### Recovery and kernel checks

- **Interrupt/resume procedure:** Keep run config, data, source, site, and world size fixed. After checkpoint 3 finishes writing all ranks' state, interrupt with `Ctrl-C`, let the controller collect, then run:
  ```bash
  ./hub sft status /private/attempt
  ./hub sft resume /private/attempt --allocation "$SLURM_JOB_ID"
  ```
  If collection is delayed, run `./hub sft finish /private/attempt --allocation "$SLURM_JOB_ID"` (`finish` never restarts training). If a hard-killed controller leaves missing process evidence, inspect manually—never invent a receipt. Do not edit a completed 6-step probe into a longer run and call it resume.
- **Verify actual kernels:** Inspect the real FA2 packed/varlen path and position resets, Liger fused loss under ZeRO-3, and DeepSpeed/ROCm ops. A config flag is not proof—fail the gate on fallback or full 64K logits materialization.
- **Verify resume integrity:** Check per-rank fresh resume markers, checkpoint loading, EOS (`4`) and pad (`262144`) behavior, and save/resume peak memory (native FP64 resume summaries can spike memory and do not certify exact RNG/sampler restoration without a dedicated uninterrupted-vs-resumed trajectory check).

## 3. Estimates to replace with measurements

All capacities, throughputs, and walltimes below are estimates until measured on LUMI:

- **Persistent model/optimizer state (nominal 9B, BF16 weights/grads + FP32 Adam):** ~134 GiB total (~16.8 GiB/GCD under ZeRO-3 across 8 GCDs vs. ~31.5 GiB/GCD under ZeRO-2).
- **Device layout & logits:** A LUMI node has 8 separate 64 GiB GCDs, not one 512 GiB pool. Naive 65,536 × 262,145 logits take ~32 GiB (BF16) or ~64 GiB (FP32), making fused loss and memory-efficient attention essential.
- **Storage:** Two optimizer checkpoints plus retained exports can require several hundred GB before dataset storage.
- **Schedule & topology:** 5,572 × 64 × 65,536 ≈ 23.37B packed positions (not supervised tokens or proof of one epoch). Batch 64 with microbatch 1 caps data parallelism at 64 ranks; sequence/context parallelism is not qualified here. An 8-node full run may take multiple days (the historical TensorWave 36-hour allocation does not establish LUMI throughput).
- **Segments & cadence:** The 24-hour segments in [`lumi-prelude-scale.json.example`](../clusters/lumi-prelude-scale.json.example) and 50-step checkpoint cadence are starting proposals. Derive walltime, checkpoint cadence, and disk quota from measured step, save/restore, and collection times, leaving margin for collection before expiry. Report preprocessing, training, and recovery times separately.

## 4. Session closeout

Retain source/input pins, effective configuration, runtime inventory, per-rank memory and timing, checkpoint/export identities, raw scheduler observations, and pass/fail evidence. Release the owned allocation. Publish a concise qualification record stating exact scope; keep any failed gate visible.
