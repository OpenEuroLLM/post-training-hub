# Native campaign consumer check

This CPU check takes the campaign's generated handoff through the actual pinned
`OpenEuroLLM/post-training` configuration loader, tokenizer, dataset loader and
SFT row filter, then through TRL's conversational preprocessing and collator.
It checks every input token and loss label for multilingual turns and tool calls.
The version 2 cases additionally invoke the real upstream `prepare_run.py`,
retain its frozen code/configuration and attempt-specific launch files, then
construct its actual SFTTrainer with packed and unpacked fixtures. The producer
checks every native token, supervision mask and collator label before an update.

These cases cover both the existing campaign entry point and the standalone
`sft/baseline/` recipe. The standalone cases copy the shipped run files and remove
the campaign entirely, then prepare, construct the native trainer, collect with
an explicitly synthetic terminal receipt, and prepare a continuation. An unknown
native setting must be rejected by the producer without creating a run or an
active attempt. This exercises continuation preparation, not optimizer recovery.

Provide a clean checkout of `OpenEuroLLM/post-training` at
`dc94ffcd228bf504d74449dfb1d77ea52f2870c2`. Acquire the bounded tokenizer/template
files once, then run the consumer check:

```bash
scripts/qualify_prelude.sh --download
scripts/qualify_native_campaign.sh /path/to/post-training
```

The first command fetches only the explicitly pinned tokenizer/template files.
Subsequent runs use retained files and the locked `qualification` environment.
The native test does not load Prelude weights, execute a model forward pass or
train. A tiny random CPU model supplies TRL's trainer interface so its real data
preparation code runs. Missing files, a changed upstream checkout or a consumer
mismatch fail the check; none are skipped.

The JUnit result is written under `.hub/native-campaign-qualification/`. This
qualifies the data handoff for the recorded dependency versions, not a GPU
environment, native training execution or release readiness.

The pending producer additions are retained as a packaged integration patch;
the companion [upstream test patch](post-training-tests.patch) adds the focused
tests in the owning repository. Apply both patches to the pinned producer when
reviewing them upstream. The actual CPU integration tests apply the production
patch automatically to an isolated source export, leaving the checkout clean.
