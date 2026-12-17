# LUMI qualification

The latest [two-node workflow passed](two_node/RESULTS.md): standalone native SFT,
interruption/continuation, checkpoint checks and native evaluation in a second
container. The [two-node harness](two_node/README.md) retains its setup and checks.

The [native integration follow-up](NATIVE_INTEGRATION.md) covers distributed
training, the evaluation-container fix, and a successful bounded cross-container
numeric comparison. The original single-device result below remains unchanged.

The [17 December result](result-20261217.json) records a real, bounded run through
the shared Slurm allocation backend. GPU work, step timeout and recovery passed.
Two independent steps reproduced the numeric probes exactly, with controller
receipts verified by the [comparison](same-environment-repeat-20261217.json).

A tiny random Qwen3 model also completed the pinned native SFT workflow: prepare,
run the exact authored command, collect, inspect native tokens and loss labels,
and reload its checkpoint. The test uses two synthetic conversations and two
optimizer steps. It qualifies this workflow, not Prelude model quality, full
training parity, distributed execution or release readiness. The owned allocation
was released early; original failed attempts remain in the retained evidence.

Use [the site template](../../clusters/lumi.yaml.example) for paths, project,
image and resources. Keep a private filled-in copy outside Git. The short
`/hub-tmp` container mapping avoids multiprocessing socket path limits while
keeping writes in the owned scratch directory. Use resolved physical paths for
native evidence collection. Each prepared campaign creates its own execution
directory, keeping generated scheduler files out of the pinned upstream checkout.

The smoke controller takes a private JSON Site document, an existing owned
one-node allocation and a fresh output directory under that site's work root:

```bash
PYTHONPATH=src python3.11 qualification/lumi/qualify.py \
  --site /path/to/private-site.json \
  --allocation "$ALLOCATION_ID" \
  --output /path/to/owned/work/new-smoke \
  --source-commit "$(git rev-parse HEAD)"
```

Use a clean pinned checkout or a byte-verified Git archive. The live qualification
retains the archive's source commit, actual worker bytes, preflight image digest,
worker image digest, outputs and Slurm step receipts. The controller does not
allocate or release nodes; its caller owns the allocation lifecycle.

`native_smoke.py` prepares the small synthetic model and handoff inside the chosen
container. `native_check.py` rebuilds the actual upstream loader/TRL preprocessing
without training, verifies every target and collator label, and checks a trained
checkpoint's parameter changes, finite forward pass and exact reload behavior.
These are diagnostic fixtures; normal campaign authoring starts under
[`models/prelude/next`](../../models/prelude/next).

The second accessible container failed to import Torch because a required ROCm
library was missing. Its image hash and failure are retained. Cross-container
and cross-cluster numerical parity remain unqualified.
