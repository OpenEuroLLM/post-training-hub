# Auditing the SFT control

`audit_training_logs.py` checks the retained eight-rank, 512-token control on a
CPU. It reads raw per-rank logs, verifies their receipt hashes, then independently
checks supervision, sample order, update completion and timing. It does not read
the producer's summary pass flags.

For the completed TRL run:

```bash
python3 qualification/megatron/audit_training_logs.py \
  --framework trl \
  --traces /path/to/trl-training-v1 \
  --receipt qualification/megatron/lumi-trl-training-control-20261218.json
```

For a future native run, use the same command with `--framework native` and its
own trace directory and collection receipt. Also provide:

- `--checkpoint-receipt-sha256`: the previously verified conversion receipt hash.
- `--runtime-pins`: a JSON file containing the frozen `runtime_pins` object from
  the prepared TE overlay. Keep this separate from the observed training logs.

The collection receipt must retain `exit_code`, `simulation`,
`raw_rank_trace_sha256` (all eight filenames and their hashes), and, for native
runs, `container_sha256`. Record `termination_state` when collecting scheduler
evidence; a cancelled or failed step cannot pass. Preserve the source receipt and
raw logs rather than rewriting earlier attempts to match a newer observer.

The audit expects the frozen observer revisions recorded in its source. It checks
native TP1/PP4/DP2 execution using the opt-in TE candidate: four microbatches per update, exact shifted labels
and applied loss masks, positions and query boundaries, and gradient scaling of
`1/122` and `1/124` with the FP32 sum-reduction flags. It checks observed optimizer groups,
gradient dtypes, trainer-reported non-skipped updates and pinned TE/rocBLAS/HIP/Tensile bindings.
There are four updates; only the last two contribute timing and memory results.

`observed_scope_pass` means these checks passed. It does **not** establish gradient
or forward numerical parity, final checkpoint reload, 64K fit or model quality.
TRL's retained logs lack independent dataset IDs, actual positions/boundaries and
optimizer-group observations. Native clipping and scheduler controls remain
submitted arguments; optimizer counters and each bucket's collective operation
are unobserved. The container identity comes from the collection receipt. TRL and native timing scopes differ and are printed in the
report. Do not turn this short control into a throughput ranking.

`failed` retains an observed process/kernel failure. `incomplete` identifies
missing or inconsistent evidence. `fixture_pass` is reserved for synthetic test
logs and never exits successfully as real qualification. Hashes bind retained
bytes; they cannot authenticate a fabricated producer history.

## Resume after the LUMI pause

Wait for explicit resumption. Then collect and audit allocation `24608588`'s
completed preparation and direct-matrix results before doing more GPU work.
Those steps exited zero, but their detailed receipts remain uncollected and
unaudited. The native TE matrix and new native training control never launched.
Complete the matrix gate before attempting the control, then run this auditor
against the collected evidence. Existing failed native traces remain failures.

The fault suite is local and uses permanently marked synthetic future-native
logs:

```bash
python -m pytest qualification/megatron/test_training_log_audit.py \
  --cov=audit_training_logs --cov-branch --cov-fail-under=100
```

[The local audit ledger](cpu-training-audit-20261218.json) records retained-log
replays, source hashes, tests and the independent review disposition.
