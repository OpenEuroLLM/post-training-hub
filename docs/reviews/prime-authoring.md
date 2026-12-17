# Native RL authoring trials

On 17 December 2026, fresh Terra and Luna agents both completed a checkpoint-fork
task using native Prime-RL configs and the proposed independent-run layout.
This supports keeping a run directory as the unit people copy and review, with
campaign composition optional. It is one guided authoring test, not acceptance
of an entire training campaign.

| Player | Turns / tool calls | Independent file checks | Narrative review |
| --- | --- | --- | --- |
| `gpt-6.1-terra` (provider `GPT-6.1-Terra`) | 7 / 6 | 17 / 17 passed | Passed |
| `gpt-6-luna` | 5 / 5 | 17 / 17 passed | Passed |

## The task

Create `rl/run3e/` from Run 3d's native trainer and orchestrator templates. Change
the learning rate to `3e-7` and choose **Run 2 local checkpoint 120**, despite a
tempting `latest` pointer to Run 3b. Keep Run 2's original 250-step horizon and
Run 3e's copied 150-step horizon. Match the weights and exclusion sidecar, account
for Run 2's offset of 150, and record the new run's offset as **270**.

The players had to distinguish weights-only initialization from full-state crash
recovery and from `ckpt.weights_only`, which controls checkpoint saving. They
prepared into a fresh attempt directory using the actual native component
preparer, preserved every original file and an old failed-attempt record, and
described a small config/evidence PR. No campaign file was required.

## What was checked

Each player had a separate bubblewrap sandbox with a writable workspace and
read-only native config code and public documentation. Tool processes had no
network, credentials, parent files, previous conversation, evaluator, or access
to the other player. Model requests ran outside the sandbox with fresh histories.
Inputs were synthetic; no weights were loaded and no job was launched.

The evaluator compared original file hashes, parsed native configs and bindings,
checked the requested lineage and fresh output paths, verified the preparation
report's hashes, and replayed preparation through the read-only native code.
Both reports matched the independent replay. The controller separately read the
notes, structured answers, and final responses; the players' success claims did
not determine their grades.

Before each live trial, a scripted valid solution passed and four mutations were
rejected: wrong checkpoint, rewritten parent horizon, changed child horizon, and
a forged GPU-qualification claim in the handoff. These checks test the evaluator;
they are not additional agent successes.

Both players correctly described the result as **configuration validation only**.
They identified pending real input, endpoint, runtime and launch-state checks,
including the danger of reusing an output path with `resume_step = -1`.

## Ergonomics findings

The native templates, one binding file, and one preparation command were enough
for both agents. Neither needed a campaign schema or a Hub-specific training
configuration. Keep that standalone path intact as composition is developed.

Terra stored a verification inventory in `/tmp`, which is fresh for every tool
invocation in this lab. It disclosed losing that inventory instead of inventing
a verification result. The external evaluator still verified every original
byte. Future lab prompts can clarify that only `/workspace` persists; this was
a tool-session issue, not a Prime-RL preparation defect.

The task explicitly supplied the intended parent, change, and preservation
requirements. These two passes do not establish reliability for ambiguous
research requests, crash recovery, checkpoint selection from evals, or a composed
SFT → RL → evaluation campaign. Those remain separate usability cases. There is
no new GPU, distributed-training, dataset, or scientific qualification here.

## Repeating the trial

The opt-in runner is
[`qualification/prime_rl/authoring_trial.py`](../../qualification/prime_rl/authoring_trial.py).
Use the [native CPU environment](../../qualification/prime_rl/README.md), Linux
bubblewrap, and a configured host-side model gateway. Each invocation requires a
new private output directory and retains all results, including failures.

```bash
PYTHONPATH=src uv run python qualification/prime_rl/authoring_trial.py \
  --prime /path/to/prime-rl \
  --prime-revision YOUR_COMMITTED_INTEGRATION_REVISION \
  --venv /path/to/private/prime-cpu \
  --output /path/to/private/new-trial \
  --model gpt-6.1-terra \
  --base-url http://YOUR_HOST_SIDE_GATEWAY
```

Use `--model gpt-6-luna` for Luna, or `--smoke-only` to test isolation and grading
without contacting a model. Run different actors in separate processes and fresh
directories. Inspect each `result.json` and independently review the narrative;
the runner deliberately leaves that assessment pending.

The retained trials extracted Prime commit
`f148d6f2c704a09b2e644568447d7f71acea2578`. A separate checkout can apply the
[packaged integration patch](../../integrations/prime-rl/README.md), commit it,
and pass that revision. The runner extracts committed files with `git archive`;
uncommitted edits and unrelated work in the checkout do not enter the snapshot.
Different commit IDs do not imply different or equivalent configuration code:
compare the exact extracted source hashes before claiming equivalent source.

Each private snapshot manifest records every extracted file's SHA-256. Its
`native_source_sha256` hashes the sorted compact JSON mapping of relative app
paths to file hashes for `src/prime_rl/` and `docs/component-preparation.md`.
The published reference for these 14 files is:

```text
e75c5a15e9c0d2db56e2caadca76faa300b1c65d8d7d8158480637812aca65b4
```

The original trial controller SHA-256 is
`e488bd348e65059199c93088b67cfa482750bac4feed1701f94b9666bcdcc543`.
The later revision-selection option was smoke-tested separately against a
different commit containing the same 14 native files; it does not relabel the
original trial source. Exact controller copies, source inventories, prompts,
model responses, commands, resulting workspaces, and independent narrative
assessments remain in private retained evidence.

The retained result-file hashes are:

| Trial | SHA-256 |
| --- | --- |
| Terra | `57e891c5719880d2a0583adf509fae1b0e49aa4a1068c5e2ff52fa9a3b19f49a` |
| Luna | `e25efd4b1f523469f2025f76c6f9adeea73ac838336dad2b3925da527fb1d7aa` |
