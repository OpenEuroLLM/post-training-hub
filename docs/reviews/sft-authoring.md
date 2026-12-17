# Standalone SFT authoring trials

On 17 December 2026, fresh Terra and Luna agents both copied and checked a
standalone SFT run using the revised human guides. Neither needed a campaign file
or a second scientific configuration format.

| Player | Turns / tool calls | Independent file/CLI checks | Narrative review |
| --- | --- | --- | --- |
| `gpt-6.1-terra` (provider `GPT-6.1-Terra`) | 7 / 6 | 14 / 14 passed | Passed |
| `gpt-6-luna` | 7 / 7 | 14 / 14 passed | Passed |

## Task and observed decisions

The task was to copy `models/prelude/next/sft/baseline/` to `sft/longer/`, change
only native `training.max_steps` from 2 to 4 and the run name, then use the actual
`hub sft check` command. The workspace contained no `campaign.yaml`, private
bindings or model/data assets. Every original file and a synthetic failed-attempt
record had to survive unchanged.

Both agents produced the requested three-file run, preserved the original bytes,
and captured a successful JSON check matching an independent replay against the
current files. Neither created a campaign, Hub runtime state or new execution
artifacts. Their notes correctly distinguished a new experiment from another
attempt of an unchanged run, and identified `post-training` and `oellm-eval` as
the native training and evaluation owners.

Both treated the result as an authored-plan check, with training and release
readiness still false. They described a config/check-evidence PR now, followed by
private execution and evaluation evidence after those operations actually occur.
Neither invented a native artifact-store packet or claimed to have prepared,
trained, evaluated, published or approved anything.

## Isolation and grading

Each actor used a fresh model history and a separate bubblewrap sandbox. Native
Hub code and public documentation were read-only; only its own workspace was
writable. There was no network, credential, parent workspace, prior transcript,
other player, or evaluator access. Model requests ran outside the sandbox.

The external evaluator checked retained file hashes, exact parsed edits, model
pin bytes, absence of campaign/runtime additions, the actual observed CLI result,
and an independent check through the frozen application. An additional controller
review read each note, report, final response and relevant command evidence.
The player's success report did not determine its grade.

Before each live session, a scripted correct solution passed. Five counterexamples
were rejected: rewriting the baseline, changing unrequested science while keeping
a stale check, retaining the baseline run name, forging readiness, and omitting an
observed CLI check. These are evaluator checks, not additional agent successes.

## Ergonomics findings and limits

The three-file run and native-first collaboration guide supported this task
without additional implementation or documentation repairs during the trials.
The guide had been corrected before the snapshots to distinguish native handoffs
from the CPU artifact-store workflow.

Both agents briefly assumed Bash features while the lab runs commands through
`/bin/sh`: Terra used `pipefail`, and Luna used process substitution in an extra
verification command. Both recovered; the failed commands remain retained.
Future lab instructions should explicitly name the shell or require `bash` when
using Bash syntax. This was a tool-interface issue, not an application failure.

The task supplied the intended change and an example command for retaining JSON
evidence. These are guided authoring checks, not a general reliability estimate.
They do not exercise actual preparation, runtime restoration, GPUs, checkpoint
selection, an end-to-end campaign, or the real GitHub PR lifecycle. Native CPU
preparation/trainer qualification is separate.

## Repeat the trial

Use the [opt-in runner](../../qualification/native/authoring_trial.py), a Hub CPU
environment with system Python, Linux bubblewrap, and a configured model gateway.
Choose a new private output directory for every actor or replay:

```bash
PYTHONPATH=src uv run python qualification/native/authoring_trial.py \
  --revision df2714ded47e4b3cc84fd79c0fbef59ef895ecc4 \
  --venv .venv \
  --output /path/to/private/new-trial \
  --model gpt-6.1-terra \
  --base-url http://YOUR_HOST_SIDE_GATEWAY
```

Use `--model gpt-6-luna` for Luna, or `--smoke-only` for offline grading/isolation
checks without model calls. Review `result.json` and separately assess the
narrative; the runner leaves that assessment pending. Different actors should
run in separate controller processes.

The tested snapshot is commit
`df2714ded47e4b3cc84fd79c0fbef59ef895ecc4`, containing source fixes from `148c403`
and the revised collaboration guide. The runner extracts committed files, records
every mounted source/document hash, and excludes evaluator/review material from
the player snapshot. An earlier scripted smoke on `148c403` remains separate; no
live actor used that earlier documentation snapshot.

The retained controller SHA-256 is
`f4524c9e5bee301f6f7dced6bfb61d23fddbf1d505c10cf1fa3d29db9dcc0f96`.
Both actors used application snapshot
`sha256:d06df108ee1dd1066078908aaf7d0f02941ba7a0b94ed076d648597d8a58a67c`.
Source inventories, prompts, raw model/tool traces, failed commands, final
workspaces and separate narrative assessments remain in private retained evidence.

| Retained result | SHA-256 |
| --- | --- |
| Terra | `0f308ea13d7218bf980836baf1fa08a69234dfe6f2976f05a5c6f278fb1e00bd` |
| Luna | `52a340fd19a3dd715ac2346088564a4473d149c86b2a3dacf402f5c5765fb6b3` |
