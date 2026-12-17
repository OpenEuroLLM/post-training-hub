# Native evidence and environment review — 17 December 2026

Three native **Opus 5.5 high** reviews examined the new collection and environment
validation boundaries. The first reviews found concrete defects; the follow-up
found **no remaining correctness blocker within the bounded claims**, conditional
on confirming the controller interfaces against real LUMI receipts. Those
bindings subsequently passed against the retained worker, execution and journal
files. This is a scoped code review, not release approval or full training parity.

## Native collection

The initial review of `9cd1cda` was **not mergeable as-is**: a partial sharded
checkpoint without its index could count as complete. It also identified missing
receipt-origin metadata, a staged handoff copy race and loss of malformed native
control evidence. Fixes in `c647817` require complete indexed shard layouts,
compare copied bytes with the original pins, retain parse issues and record the
execution receipt's source. Nullable simulation uses receipt schema 2; schema 1
still requires a boolean. Existing run/receipt rejection under the ownership lock
prevents reusing a handoff as an implicit retry or resume.

The FIFO concern was checked against the existing nonblocking regular-file reader
and covered with a real FIFO regression. It did not require another reader.
Collection still inventories bytes without certifying checkpoint loadability,
row consumption, runtime provenance or resume safety.

Actual LUMI integration then exposed a separate compatibility issue: upstream
adds `data_dir: null` and `subset: null` inside dataset-list entries. `e5c84b9`
recursively checks corresponding list elements while preserving exact length,
order, authored values and types. The raw submitted and native configurations
remain separately retained. This fix passed 78 isolated collector tests with
100% coverage of 206 statements and 48 branches.

## Environment probes

The first review of `5fc6d5e` found that matching outputs alone could hide a shared
worker error, a mislabeled dtype or a self-comparison. It also caught producer
guards written as assertions, which disappear under `python -O`, and missing
controller links. The implemented corrections are:

- Pin probe inputs in policy version 2 and compare each output with an independent
  float64 matrix reference, as well as its peer environment.
- Verify declared float32/bfloat16 representability and output-byte hashes.
- Reject identical receipts and duplicate scheduler steps; distinguish repeat,
  placement, hardware and software-stack comparisons.
- Use explicit worker guards, read back effective settings, and retain driver,
  package, container and selected ROCm runtime facts.
- Bind optional controller journals to exact output/execution bytes, source and
  image pins, allocation and step IDs. Absent bindings remain unverified.
- Reject duplicate JSON keys, bound evidence reads, and return structured errors
  for malformed nested bindings.

The follow-up reviewed the exact retained file snapshot used during integration.
Its remaining interface questions were confirmed on actual LUMI evidence. Its
small labeling, duplicate-key and malformed-field suggestions are included in
`3858d8a`. The final comparator passed 86 isolated tests with 100% coverage of
162 statements and 48 branches, including a sanitized real LUMI numeric fixture.

Passing these tiny probes does not establish distributed training, model quality,
evaluation-policy compliance, or authenticated producer provenance. The worker's
optimizer and checkpoint roundtrip checks are within one environment. A second
container's import failure stays blocked, rather than becoming a successful
comparison against the working image.

Full model requests, responses and source manifests remain in private evidence.
The complete CPU baseline is independently recorded in
[`../qualifications/c647817.json`](../qualifications/c647817.json); later focused
changes retain their separate test attribution.
