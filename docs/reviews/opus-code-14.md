**Verdict: not ready yet, for one blocking reason (B1 below).** The few-shot evidence added for R14 records which demonstrations should have been used, but nothing checks that the evaluated input actually contained them. Once that is fixed and has a red test, I see nothing else that should hold back full frozen offline plus fresh Luna/Terra matrix qualification.

This was a read-only review: I made no edits and ran no tests, network calls or players. Everything below comes from reading the current files, not from the summary you sent.

## Blocking finding

**B1. The report's few-shot rows aren't checked against what the model was actually given.**

`validate_population` checks the declared population: source pins, content digests, item hashes and shot count. `rendered_input()` defines how a v2 protocol builds the input: the shots in order, then the prompt. But `validate_bundle` only checks that `input_hash == digest(rendered_input)`. It never checks that `attempt.rendered_input == rendered_input(item, protocol)`.

`reference_capture` hashes whatever text the attempt contains, so it doesn't close the gap. `append_population` then writes `evaluation_population` and `evaluation_fewshot` rows straight from the protocol.

**Counterexample (same path as the `_report_fixture` worker):**
1. Use the `CommandEvaluationAdapter` worker with `reference_protocol({"fewshot": 2})`.
2. In the worker, set each `attempt["rendered_input"] = item["prompt"]`, dropping the shots.
3. Call `_trace_hashes`, then `reference_capture(bundle)`, then `_seal`.
4. `validate_bundle` accepts it, the comparison and review import succeed, and report v3 shows 2 ordered few-shot rows per item that were never in the model input.

Reordering or substituting shots gets through the same way. The context capture even reports a token count that matches the zero-shot text, so the report contradicts itself without failing.

**Fix:** for `schema_version == 2`, `validate_bundle` (and replay) should require the exact `rendered_input(item, protocol)`. The protocol now defines the rendering, so this is a one-line check plus a negative test. If you want to allow other renderings, the table must be labelled "declared, not runtime-verified" instead.

## Should fix (not blocking)

- **S1. A shot can contain the target's own answer.** The leak check compares only the `(source, row_id)` key. A shot with the target's exact prompt and expected text, under a different `row_id` or source, passes. For example, set the shot's `row_id` to `"dup"` with the target's text and recompute `content_digest`. The answer is then in the input while the validator's message claims target rows are excluded. Comparing `(digest(prompt), digest(expected))` against the target would close it.
- **S2. Capability text and the report README are out of date.** The `CAPABILITIES` text for R07/R11/R14/R21 is unchanged; for example, R21 still says fixture word counts don't qualify context positions or BOS/EOS behaviour. The README from `_render` doesn't mention the new tables. This doesn't break anything, but the v3 report describes itself wrongly.
- **S3. Two different "tokenizer digests" in one report.** `context_evidence` hashes the parsed tokenizer JSON, while the preparation receipt hashes the raw string. Both are called a tokenizer digest, so a reader joining the training and context tables will find they never match. Rename one or use the same definition.

## Limitations already designed in (not findings)

- **Context capture always uses the reference CPU tokenizer, whatever the protocol names.** The default `reference_protocol` names `"fixture-tokenizer-v1"`, so token counts don't come from the named tokenizer. This is disclosed: the requested and actual tokenizer digests are separate columns, and the capture is marked `simulation` and `real_model_capability: False`.
- **Fixed-token and needle generators only work with one sample per item.** Their seed must equal the attempt's sampling seed, and the hub path never sends generators. They are only exercised in unit tests, as scoped.
- **Unsupported context counts as a failure in the normal denominator.** Such attempts become `failed` with `CONTEXT_UNSUPPORTED`, count against `tolerated_errors`, and score 0 in the all-attempt mean. That matches the existing policy, nothing is fabricated as a success, and each one gets its own unavailability row.
- **Repairs can't change generation facts.** `replay` only updates `protocol_digest` on the capture, and `_generation_facts` in review compares everything else, so a changed generation needs a new evaluation. This works as intended.
- **The decontamination scan labels synthetic benchmarks "retained".** The `decontamination_benchmarks` rows don't say they are synthetic, but synthetic evidence is still rejected when a bundle is marked real.
- **Telemetry v2 doesn't check `observed_at` ordering across resumed attempts, only within one.** That fits treating the loss step and the resume as separate axes.
- **No explicit cap on population size.** It is effectively bounded by the protocol's item count and the shared 1 MiB reader.
- **The new `agent_completed` check key** only appears on runs that didn't complete, which already fail `_passed`. I didn't trace every matrix consumer of the check keys.

## Confirmed fixed or working

- **Your prior B1 (duplicate correct adapter runs):** the compared pair must now span local and slurm-shim. Because comparisons require one baseline and one treatment from the same freeze with different checkpoints, this rule is meaningful.
- **Submission form N1–N5:**
  - `_read_report` uses the shared bounded reader (1 MiB, depth 32, regular UTF-8 files only).
  - Format feedback uses up the normal turn budget.
  - Any non-`completed` status forces `passed = False`, and `report_invalid` also clears `structured_decision`, while the scientific checks are kept. The `EVALUATOR_VERSION` and `SCENARIO_VERSION` bumps are correctly included.
  - I found no grader answers exposed to players.
- **Decontamination scan:** the stored evidence is re-derived from the canonical and suite artifacts with exact inputs, and older annotations are marked `missing_capture_contract` rather than given made-up facts.
- **Telemetry v2:** the loss denominator must equal the step's supervised-token count, which is always nonzero because every prepared example supervises the end-of-turn token. The synthetic clock is only allowed in simulation, and smoothing is `none`. v1 curves still read through `.get` as nulls.
- **Report compatibility:** v3 tables are added only for new reports; v1/v2 snapshots are still accepted, and repeating a v3 snapshot reproduced the same report ID in the test.
- **`store._read_regular`:** the directory descriptor is closed if `fdopen` fails.

## Bottom line

Fix B1 by making the v2 rendered input an exact, validated function of the protocol, and add the strip/reorder counterexample as a red test. Ideally fix S1 and S2 in the same small change. Then the delta is ready for frozen offline plus fresh Luna/Terra qualification.