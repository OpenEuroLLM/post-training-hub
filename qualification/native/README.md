# Native campaign consumer check

This CPU check takes the campaign's generated handoff through the actual pinned
`OpenEuroLLM/post-training` configuration loader, tokenizer, dataset loader and
SFT row filter, then through TRL's conversational preprocessing and collator.
It checks every input token and loss label for multilingual turns and tool calls.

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
