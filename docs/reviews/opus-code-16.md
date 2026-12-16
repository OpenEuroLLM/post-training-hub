**Verdict: ready for the full frozen qualification and a fresh Luna/Terra matrix.** I found no confirmed bugs or regressions in this delta, and legacy report compatibility holds. I only read the code and didn't run anything, so the 50 passing tests and the 100% coverage on the scan module are your results, not mine. The full frozen run on this exact candidate is still what confirms them.

## Correction to my Opus15 finding (all other Opus15 findings stand as written)

In "Not blocking" item 1, I said a malformed sidecar "still fails closed" and that I hadn't checked whether a report could reach it. Both parts were wrong:
- **It failed open.** With `kind='dedup'`, the old early return skipped a forged capture that was present. Nothing was raised; the capture was just left out of the report.
- **It was reachable.** A report on an unrun lock never runs the evaluation validator, so this check was the only thing standing between the forgery and the output.

So your reproduction is right, and this was a real bypass, not a cosmetic crash. The fix resolves it.

## Review of the delta

**`append_scan_evidence`**
- Any annotation that contains `scan_evidence` now goes through `verify_scan_evidence` before `kind` is read.
- `kind` is only consulted when there's no capture.
- Each forgery fails with a `SCAN_EVIDENCE` error:
  - a `None` sidecar fails the `build_id` guard;
  - a missing `kind` fails `capture_scan`'s check that `sidecar.get("kind") == "decontam"`;
  - `kind='dedup'` fails the same check;
  - a forged coverage list fails the final comparison against the re-derived capture.
- A plain Python error can no longer come before scan validation when a capture is present.

**Order swap in `reporting.py`**
- This is what makes the missing-sidecar and missing-kind cases reach scan validation at all. `_observation_rows` reads `sidecar["rows"]` and `sidecar["kind"]` without any guard.
- For valid evidence the output doesn't change: the two functions write to separate tables, and every table is sorted at the end. Only which error comes first has changed.

**Legacy compatibility**
- **Annotations without a capture:** behaviour is unchanged. A decontam annotation still produces the `missing_capture_contract` row, and other kinds are skipped. `test_old_annotations_remain_readable…` covers both.
- **Valid annotations with a capture:** same code path as before.
- **The only newly rejected case** is a capture on a sidecar that isn't decontam. The only producer, `Hub.select`, attaches `scan_evidence` only when `kind == "decontam"`. So no annotation a producer actually created can hit the new rejection.
- **Reports:** `build_report` already emits `schema_version: 3`, which matches the doc correction. For valid evidence the table contents are unchanged, so old reports rebuild the same way.

**Tests**
- `freeze` sits outside `pytest.raises`, and the test asserts that no evaluations exist. That proves the error comes from the report path with no evaluation involved. The test also confirms no output directory is created and the original annotation is untouched.
- Your account that 3 cases failed before the fix and 1 already passed fits the code: missing sidecar raised `TypeError`, missing kind raised `KeyError`, the disguised kind was silently skipped, and the ordinary coverage forgery was already caught.

## Nonblocking notes (not regressions)

1. **Malformed legacy sidecars still crash with a plain error.** For an annotation without a capture, `payload["sidecar"]["kind"]` (and `_observation_rows`) still raise `TypeError`/`KeyError` on a malformed sidecar. There's no capture to bypass, it fails closed, and the old code did the same.
2. **Legacy sidecar rows aren't independently verified.** `observations` still copies them as stored. That was true before this delta, and the export labels them as observations.
3. **The disguised-kind test is caught by the kind check first,** before the coverage comparison runs. That's fine, because any capture on a sidecar that isn't decontam is rejected either way.
4. **I couldn't review the doc corrections.** `REVIEW_DELTA.txt` contains only the code and test changes. I could only confirm the schema 3 statement against the code, so I can't say whether there's any contract expansion in the docs.
