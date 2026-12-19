# Reading back a trained native checkpoint

`trained_checkpoint_readback.py` checks that two fresh Bridge loads of an
explicit native training checkpoint produce identical HF weights. It preserves
the existing parent-roundtrip probe: trained weights must change from the
identified parent, so parent equality is not its success criterion.

Run this only after the enclosing execution adapter retains a successful
`ExecutionReceipt` and terminal scheduler evidence. The producer's
`training-complete.json` is an additional input, not proof of scheduler success.
The site owner supplies the allocation and container with one visible GPU:

```bash
python qualification/megatron/trained_checkpoint_readback.py \
  --checkpoint /run/native-final \
  --training-complete /run/training-complete.json \
  --hf-model /assets/released-prelude \
  --megatron /sources/Megatron-LM \
  --bridge /sources/Megatron-Bridge \
  --steps 4 \
  --output /run/readback
```

The checkpoint marker and producer must agree on the requested positive step
count (default four). Each independent child loads that `iter_NNNNNNN` directory
with Bridge's lower-level `load_megatron_model(model_type="gpt")`. It never lets
`AutoBridge` select the latest checkpoint. Native code owns loading and strict
HF conversion; the Hub observes the result.

The result retains both invocations, logs, exit codes, producer record, source
and checkpoint inventories, tensor hashes, finite-value checks, and differences
from the parent. Prelude requires 399 tensor keys and physical vocabulary size
262145. Scientific config, tensor keys, shapes and dtypes must remain unchanged;
both trained exports must agree byte for byte and at least one tensor must differ
from the parent. A failure retains its partial artifacts and exits nonzero. Use a
new output directory for every attempt.

Full input hashing occurs before and after each export and after verification.
Budget this shared-storage I/O and export time separately from measured training
updates. The report's source revisions identify the comparison sources in
`provenance.json`; its actual source-file inventories also capture local patches.
Its explicit `simulation` flag remains true for injected test adapters or a
simulated producer.

Passing establishes repeatable serialized readback from the identified inputs.
It does not establish native-versus-HF forward equivalence, optimizer/RNG resume,
model quality, or release readiness. The native loader's checkpoint strictness
remains owned by Bridge; identical exports do not prove every native checkpoint
entry was consumed. Terminal execution qualification stays with the enclosing
execution adapter. CPU tests exercise the framework boundary without GPUs;
actual GPU readback qualification is separate.
