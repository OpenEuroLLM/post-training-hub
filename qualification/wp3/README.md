# WP3 packaging qualification

`prelude_hub.wp3.Wp3PackerAdapter` uses the actual pinned WP3 `lint`, `release`
and `merge` commands. It preserves canonical conversations in an envelope,
passes an explicit blocklist derived from validated hub policy/sidecars, and
independently verifies every surviving field, identity, order, shard and count.
It does not depend on a trainer or execution site.

The descriptor pins upstream revision, supplied runtime identity and command
file bytes. Provision the upstream environment separately with Python 3.14 and
`uv sync --locked --no-dev --no-default-groups`; do not install Megatron extras.
The first supported upstream revision is
`5d239b9afa6b4553c2b841e15db0c28513bbf38f`. Do not upgrade it silently.

Run this opt-in qualification from the hub environment:

```sh
python qualification/wp3/qualify.py \
  --packer-python /path/to/isolated-packer-environment/bin/python \
  --packer-source /path/to/pinned-clean-packer-checkout \
  --output /path/to/new-private-evidence-directory
```

The script does not install or download anything. It checks the supplied runtime,
uses six committed synthetic conversations, executes two independent attempts,
and checks that the scientific package is identical while the attempt receipts
remain distinct. It also rejects a stale annotation before launching upstream.
Generated logs and source bytes stay in the private output; only the sanitized
`qualification.json` is suitable for the committed evidence ledger.

The regular `tests/test_wp3.py` suite uses a visibly simulated producer to test
corruption, missing/stale/duplicate annotations, failures and recovery evidence.
Those contract tests alone do not qualify the actual upstream tool.

The retained [qualification report](QUALIFICATION.json) records two successful
real upstream executions on Python 3.14.6: six input rows, five exact surviving
conversations, shards `[2, 2, 1]`, identical package IDs and distinct receipts.
The final module also passes 47 offline contract cases with 100% of its 142
statements and 26 branches covered. Earlier failed qualification attempts remain
in private evidence: one invalid synthetic judge label was corrected before
execution; another found that merge needs an explicit `release.rows` entry even
when source-part inheritance lets lint/release proceed. The metadata adapter now
supplies that entry; no upstream source was changed.

| Contract | Focused evidence |
| --- | --- |
| D03, D09: preserve structure and source identity | Rich real fixtures; exact envelope checks; identity/content/JSON-type corruption tests |
| D06: strict annotation joins | Missing/stale/duplicate/status/reference failures before execution; reordered observations |
| D08: explicit selection accounting | Independently recomputed row/character/segment totals and shard sizes; no exposure claim |
| C01, C04: immutable identity and attempts | Same package on repeat; distinct immutable success/failure receipts |
| P05: execution evidence | Pinned descriptor, actual argv/exit codes, environment digest/guards, raw logs and metrics |
| Unsupported semantics | PII/sampling policy keys fail; no tokenizer, masks, training or GPU claim |

## Integration contract

```python
adapter = Wp3PackerAdapter(
    (packer_python, "-m", "training_data_packer.package"),
    runtime_identity=runtime_digest,
)
selected = adapter.package(
    store, canonical_records,
    build_id=canonical_artifact,
    sidecars=annotation_payloads,
    annotation_ids=tuple(annotation_artifacts),
    policy={"min_score": 2, "deduplicate": True, "decontaminate": True},
    attempt_root=private_attempt_root,
    shard_size=1000,
)
```

`selected["records"]` and `selected["report"]` retain the existing selection
shape. `selected["package"]` is an immutable `wp3_package` with verified shards;
`selected["receipt"]` is a separate immutable `wp3_attempt` with raw logs,
metadata, source envelopes and upstream metrics. Keep the package in scientific
dependencies and retain attempts separately, so retries do not change a build
solely because of timestamps or runtime paths. Failed invocations retain an
attempt artifact, named in the raised error's recovery hint.

The observation `text` is explicitly canonical JSON of messages and tools,
used only to satisfy the upstream document interface and reconcile its counters.
It is never a trainer input. Character/segment counts describe that JSON view;
`output.size_bytes` is the release-raw compressed size, not merged storage size.
The upstream metadata license is `unknown`; this adapter does not grant dataset
admission or establish source license rights. Existing hub admission still applies.

## Semantic decisions deliberately left explicit

- Conversation PII masking is unsupported pending a field-aware policy decision.
  Upstream modifies flat `text`, which would leave nested chat content unchanged.
- Random sampling, upsampling and externally loaded selection plugins are not
  accepted by this version. An explicit deterministic keep/drop decision uses
  upstream's blocklist filter. Any sampler-exception metric blocks acceptance.
- The adapter validates sidecars through the existing identity/view/cardinality
  contract. It does not use upstream's positional Propella join, whose reversed
  equal-length sidecar was observed to replace IDs incorrectly.
- A runtime identity is an explicit producer claim. Receipts verify retained
  bytes and consistency; they do not authenticate a producer or attest a machine.
- Source or annotation simulation propagates even when real upstream code runs.
  `execution_simulation` states separately whether the command was a test producer.
