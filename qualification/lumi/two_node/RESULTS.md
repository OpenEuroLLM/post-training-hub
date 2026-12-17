# LUMI: two-node workflow passed

The bounded native workflow passed on two physical LUMI nodes, using one MI250 compute die per node. The allocation has been released.

## What works

- Standalone SFT trains a tiny random model on synthetic conversations. Training was interrupted after checkpoint 1000, collected, explicitly resumed, and completed step 2000.
- Both ranks passed the native weight/optimizer fingerprint check. Final checkpoint loading produced finite outputs and identical logits after a save/load roundtrip.
- The separate evaluation container loaded that checkpoint and completed two native inference items, preserving model identity and reconciling individual scores with the aggregate.
- Cross-node GPU communication and terminal scheduler checks passed. A separate shim test on the actual shared filesystem rejected duplicate launches and kept the lock after test-parent loss until the last worker exited.

## Starting point

Use [`models/prelude/next/sft/baseline/run.yaml`](../../../models/prelude/next/sft/baseline/run.yaml) for scientific configuration, with cluster and container bindings kept separately. The [harness guide](README.md) covers repeating these checks. Exact pins and evidence hashes are in the [qualification ledger](../../../docs/qualifications/lumi-two-node-20261217.json); [driver changes](source-differences.json) distinguish the executed versions from publication edits.

## Scope

This is a functional check with synthetic fixtures, so `simulation: true` remains in its evidence. It does not establish model quality, large-model throughput, cross-cluster equivalence or release readiness. Resume fingerprints compare tensor summaries with tolerances; scheduler progression and RNG-file integrity were checked separately, but exact in-memory RNG and sampler restoration remain unverified. The complete evaluation matrix and Prime-RL GPU workflow remain follow-up work.
