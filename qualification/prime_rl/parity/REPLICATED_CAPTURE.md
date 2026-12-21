# Replicated native multi-node parity collection

`rank_replicated_cases_v1` retains the original four cases. The sampler makes four
unique requests per phase on a third host. Trainer ranks 0–3 receive those cases
in original order; ranks 4–7 receive the same cases in the same order. These are
eight observations of four cases. The native trainer uses one real eight-rank
process group across two hosts, ordinary packing and collective normalization,
and a zero-learning-rate optimizer step. The receipt gate checks each rank's
assignment, host, process ownership and local/global loss-token counts.

Use a completed native preparation containing `plan.json`, `worker-inputs.json`,
`parity-execution/`, `execution.json`, all three `cohort-batch.json` files and all
27 original journals. Retain all raw receipts and diagnostics. The trusted
collection manifest uses the existing structured format:

```json
{
  "schema_version": 1,
  "files": {
    "capture/plan.json": {"sha256": "<bare hexadecimal SHA-256>", "bytes": 123}
  },
  "qualification": false
}
```

The illustration shows one member; the actual manifest must cover every regular
file below its directory except itself. Root collection owns archive extraction
and acceptance of the archive and manifest hashes. The collector requires that
externally accepted manifest hash; it cannot establish authenticity by hashing
an untrusted manifest for itself. It checks paths, the exact file set, byte
counts and hashes before reading native code.

```bash
uv run python -B -m qualification.prime_rl.parity.replicated /path/to/collection/capture \
  --collection-manifest /path/to/collection/manifest.json \
  --collection-manifest-sha256 <externally-accepted-bare-hash> \
  --native-source /path/to/authenticated-prime-rl-source \
  --output /path/to/derived-results
```

Run in a fresh Python process with a source copy without cached bytecode. Its
`src`, `packages`, `pyproject.toml` and `uv.lock` bytes must match the complete
native inventory sealed in `worker-inputs.json`. The collector restricts the
Prime-RL namespace to that source copy before importing the native
`parity_multinode_receipts.validate_collected` function. The native gate owns
worker, phase, process, normalization and readback joins. Native BLAS/shared-FA2
validators retain provider/control ownership. Unknown, incomplete or changed
evidence fails before numerical filtering. The final source and collection
inventory are rechecked after all readers finish.

The unchanged pure checker requires unique case IDs and records for every engine
named in a numerical input. The collector therefore writes two explicitly
labelled numerical views, each selecting four trainer records, acknowledgments
and `engine_ids`. Each view retains the actual eight-process/two-node layout and
full hardware description. Its `capture_view` also binds the full actual runtime
digest and all eight actual engine IDs. These derived inputs are not four-rank
runtime receipts. The original native runtime and receipts remain unchanged.

Each `replica-0/` and `replica-1/` directory contains a three-phase `bundle.json`
and independently checked `report.json`. Original limits remain unchanged; both
bundles must pass fixed scores, changed-checkpoint reload and rollout checks.
The top-level report retains both verdicts and per-token paired delta ranges.
It never averages replicas, pools eight cases or relaxes a failing case limit.
`native-receipts.json` retains the complete native gate result. Missing ranks,
misassigned cases and mismatched checkpoints or runtimes are invalid evidence;
one numerically bad replica produces a failed combined result.

Exit codes are 0 for both numerical bundles passing, 1 for a numerical failure,
and 2 for invalid collection or runtime evidence. Outputs must be outside the
immutable collection. The old single-node collector rejects cohort/multi-node
plans. Every combined result keeps `qualification: false` and
`release_eligible: false`; applying check results to a training-stack scope is a
separate reviewed policy decision. CPU tests validate contracts only.

The explicit `shared_fa2_diagnostic.decode_attention = "paged_split1"` route
requires page size 256, context at most 2048, BF16 cache and Q32/KV8/head128 model
geometry. Receipts bind the compiled provider, interface, KV-cache entry and
native preparation helper, with split count one, native vLLM cache writes and
no cache append. Every observed layer retains its cache shape and stride;
geometry must remain stable within and between requests. Fixed scoring retains
one dense call per layer. Rollout retains one dense prefill and exactly
`generated_tokens - 1` paged calls, with zero gathered varlen calls. Missing,
mixed or contradictory route, geometry and counter evidence fails collection.
Absent or explicit `gathered` selection retains the gathered contract. Neither
route changes numerical limits, replica scoring or raw journals.
