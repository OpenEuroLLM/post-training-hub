# Scale harness review, 18 December 2026

Opus 5.5, high effort, reviewed the controller, setup helper, new postflight and CPU tests in one bounded request. It found no path that turned failed training into a passing controller result, and confirmed that the postflight made no exact RNG/sampler or 64K-capacity claim.

Findings and disposition:

| Finding | Disposition |
|---|---|
| HF loading can warn about missing keys, initialize random weights, and still roundtrip consistently. | Fixed: both loads request loading diagnostics and reject missing, unexpected, mismatched or errored keys. Loaded parameter dtype and attention are checked. |
| Requested GPU resources do not prove actual GPU execution. | Fixed: controller result records `gpu_execution_verified: false`; only the separate GPU worker probe observes a device and forward pass. |
| Clean Git checkouts may contain ignored runtimes absent from source pins. | Fixed: checkout verification uses Git membership and exact HEAD; source archives retain exact file-membership verification. Both paths have regressions. Archives rely on the source manifest's commit label; they do not independently authenticate Git history. |
| An arbitrary configured trial can mismatch the native save schedule or rotate away the parent checkpoint. | Fixed: setup checks first save, final target, checkpoint retention and native resume-check setting before writing a descriptor. |
| Missing larger-topology postflight, deadline/drain and malformed-fingerprint tests. | Added 1×8/2×8 postflight cases and deadline/drain checks; malformed rows remain pending rather than crashing polling. Cleanup retains observed CLI exit evidence. |

The review suggested requiring `simulation` in every native handoff. The existing producer intentionally omits that field for real inputs; the harness follows that existing convention and preserves `true` wherever present. Changing the producer wire contract is outside this qualification change.

Runtime assumptions remain separate: actual ZeRO checkpoint export, ROCm short-probe determinism, scheduler accounting latency and full-context memory need live qualification. CPU tests and this review do not supply it. See [scale notes](SCALE_NOTES.md).

Live TensorWave follow-up found that the CPU fake used the multi-node receipt
shape even for one node. The real single-node backend records `node_list`, with
log index 0. The harness now accepts that native shape, checks it against the
terminal host, and uses it to verify log membership. The fake now emits the real
shape; one- and two-node mismatched-host regressions pass. All 68 harness tests
pass. The original failed TensorWave attempt remains retained; this fix does not
retroactively qualify it.

The later independent review of fresh-attempt postflight found that omitting
resume verification also omitted the saved trainer-step check. It now always
checks that counter. The worker also revalidates the complete attempt, checkpoint
and its own source after GPU execution; changed source or evidence cannot receive
a success report. Four new regressions cover the mismatched step, changed
checkpoint bytes, replaced collection identity and edited worker source.
