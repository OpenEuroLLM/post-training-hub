## Verdict: ready for full frozen offline plus fresh Luna/Terra qualification

B1 is fixed, and S1, S2 and S3 are resolved. I found no new blockers or regressions in this delta.

One condition remains. I didn't run any tests, and the 2201-test run you mentioned covers the prior candidate (`2fdf23d`), not this one. So the red/green claims below are what the code and tests say, not results I've seen. Only the full frozen run on this exact candidate can confirm them.

## B1: fixed

- **The check is real.** When the protocol is v2, `validate_bundle` now requires each attempt's input to equal `rendered_input(item, protocol)` exactly. This runs before the hash checks and also covers failed or unsupported attempts.
- **No v2 path skips it.** `validate_protocol` only allows population provenance on v2 protocols. So every row in `evaluation_population` and `evaluation_fewshot` comes from a bundle whose inputs have been checked.
- **Replay can't get around it.** `replay` validates the original bundle first and doesn't allow population changes, so a repaired bundle keeps the same binding.
- **The red tests would really have failed before the fix.** The worker reproduces my counterexample with strip, reorder and substitute. It refreshes the token, metric and hash evidence and reseals the bundle. The test then confirms the retained bundle still passes context and metric validation on its own. So the failure is specifically `eval_rendered_input`, and the check before the fix would have accepted these bundles.
- **v1 stays flexible.** The `legacy-wrapper` case shows v1 still accepts other renderings, including through replay.

## Small findings

- **S1: resolved.** A demonstration with the same text as the target is now rejected, whatever row or source it is listed under. Both red cases rebuild the source content digest, so they hit the new check rather than failing earlier. It catches exact copies only, which is what I asked for. A near-copy, or a demonstration with the target's answer but a different question, would still pass. Treat that as a disclosed limit, not a defect.
- **S2: resolved.** The R07, R11, R14 and R21 capability text now matches what is captured. The new README sentence appears only when `schema_version == 3`; otherwise an empty string is added, so v1/v2 README bytes are unchanged.
- **S3: resolved.** I checked `preparation.py`: the preparation receipt uses `digest(tokenizer.backend_tokenizer.to_str())`, the same expression the context capture now uses. The new join test compares them directly.

## Post-Opus14 fixes: correct

- **Scan sidecar guard:** `re` is imported, and the guard runs before anything reads `build_id`. The new review test forges an annotation and selection and expects `prepare_review` to fail with `SCAN_EVIDENCE` without creating an output directory.
- **`context_generators` with protocol v1:** previously silently ignored; now rejected.
- **Separate seeds:** the generator seed is now separate from the decoding seed. For default captures the recorded seed is the protocol seed, which is the same as before when there's one sample per item. Custom generators are still checked by regenerating their text and comparing it byte for byte.

## Not blocking, worth knowing

1. **The report path can still crash on a malformed sidecar.** `append_scan_evidence` reads `payload["sidecar"]["kind"]` before reaching the new guard. A malformed sidecar there would raise a plain Python error rather than an actionable one. It still fails closed, and I didn't trace whether any report caller can actually reach it.
2. **The context capture changed meaning without a version bump.** The tokenizer digest and the default seed for multi-sample runs changed, but the capture is still version `1` / `reference-context-tokenizer@1`. Any context captures produced by the Opus14 candidate or `2fdf23d` will now be rejected rather than read as old-format evidence. That's acceptable if none of them are kept or relied on; otherwise bump the version.
3. **Fixed-token and needle generators now only work with zero demonstrations under v2.** This follows from B1 and is correct, since demonstrations would shift the needle position. The resulting error message ("controls differ from retained input") doesn't say why, though.

The original failures (B1 and its strip/reorder/substitute counterexample, and S1–S3) stay on record. They are now fixed and covered by tests, pending the full run on this candidate.
