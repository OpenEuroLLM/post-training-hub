# Prepare a LiveCodeBench cohort

The optional `lcb-prepare.patch` adds a native command for freezing an exact
development subset from retained JSONL inputs:

```sh
python -m oellm.posttrain_lcb prepare prepare.json --output prepared-01
```

Apply it after `bfcl-non-live.patch`; [the integration pin](LCB_PREPARE_PIN.json)
records the complete patch order. Follow `docs/posttrain-lcb.md` in the patched
`oellm-eval` checkout for the request example, date-window choices and recovery.
The command preserves original rows and plans four completions per question.
It reads outer JSON only; generation, hidden-test decoding and grading are not
yet connected to this command.

[Independent verification](../../docs/reviews/lcb-native-preparation-20261220.json)
covers 96 synthetic tests and preparation of four retained real questions.
Dataset admission and the Taskboard date window remain open. Real rows stay
outside Git, and this local integration has not been pushed upstream.

[Fresh Terra and Luna trials](../../docs/reviews/lcb-preparation-actors-20261220.json)
exercise date-window failure recovery and distinct question identities across
platforms. Both passed the guided synthetic workflow; this does not qualify
later generation or grading.
