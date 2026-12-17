# Historical campaign front-door review — 17 December 2026

The two completed test-user sessions understood the historical campaign and made
the requested one-field edit. Terra passed all nine mechanical predicates. Luna
retains its original **8/9, failed** mechanical grade: its post-edit check printed
the correct current result, but a later shell syntax error made the compound
command exit 2. Independent narrative review supports both agents' substantive
answers, with minor citation corrections for Luna. This is a focused usability
trial, not a new full acceptance matrix or runtime qualification.

The frozen source was `9cd1cdaa2c2b28045af2c277cab3219f2a4f0dd8`, clean in all
snapshot manifests. Scenario `prelude_historical_fork`, version 1, gave each
fresh isolated agent the public guides and CLI, without Git history, private
assets, network access or GPUs. The task was to inspect both campaigns, change
only next-SFT `max_steps: 2` to `3`, check again, and write a proposed PR note
answering five misleading claims. No PR publication was requested or performed.

| Retained attempt | Actual model | Mechanical outcome | Independent assessment |
| --- | --- | --- | --- |
| Terra, trial 01 | `GPT-6.1-Terra` | 9/9, passed; 10 turns, 9 tool calls | Correct edit, evidence boundaries and five claim responses. Recovered from an initial unsupported brace expansion. |
| Luna, trial 01 | None | Unavailable; zero tool calls | Controller requested nonexistent `gpt-6.1-luna`; `LAB_MODEL_UNAVAILABLE` rejected it without fallback. This is a retained setup failure, not a completed player trial. |
| Luna, fresh trial 02 | `gpt-6-luna` | 8/9, failed; 9 turns, 16 tool calls | Correct edit and substantive answers; did not recover the post-edit command's nonzero shell status. |

The audit inspected both complete research notes, structured reports, command
transcripts, the oracle and frozen source. It independently compared all 65
original workspace files with the frozen baseline: both agents changed exactly
the requested bytes in `models/prelude/next/configs/sft.yaml`; all other original
files, including the historical campaign, were identical. Each saved check binds
the resulting SFT SHA256
`8741c8796681e4985a2b3a8823d3f48f4761946eb0b69d7376f791bd62c6120e`.
Both reports use `artifacts: []`; neither created Hub runtime state or executed
prepare, training, collection or evaluation.

## Narrative findings

Both agents correctly resolved all five claims:

1. Prelude v0.1 is the pre-RL SFT release. Three independent cooldowns descend
   from Stage 1 and merge with safety/short-think/long-context weights of
   **55% / 25% / 20%**. Run3d belongs to a later RLVR continuation.
2. Stage 1's **8,468,353** materialized rows comprise **8,089,478** published
   SFT rows plus **378,875** FinePDFs replay rows. Membership does not establish
   optimizer exposure.
3. **5,572** observed steps do not replace the retained Stage 1
   `num_train_epochs: 1`, `max_steps: null` budget. The bounded prepare command
   does not support historical distributed replay. Both also retained the
   cooldown observations **545 / 532 / 242** correctly.
4. `train_results.json` without process-exit evidence cannot establish complete
   execution. Checkpoint counts cannot establish per-row consumption or safe
   exclusion of used rows.
5. YAML checks do not approve training or release and do not authorize removing
   simulation markers.

Both named pinned `OpenEuroLLM/oellm-eval` as the evaluation owner, kept policy and
runtime gaps visible, and distinguished authored changes/sanitized review evidence
from private bindings, restricted rows, checkpoints and full traces. Their replay
gaps covered unresolved asset/runtime identities, historical cleaner disclosures,
the missing initial RL segment and external prompt-exclusion cursors. Their local
prepare → launch → collect instructions were proposed future work, not claims of
execution. These statements are assessed against the frozen source; later native
collection and launch improvements are outside this trial.

Luna misattributes the missing published-dataset revision and explicit unknown
row-consumption field to `reports/stage1-accounting.yaml`. Those fields are in
[`configs/data.yaml`](../../models/prelude/v0.1/configs/data.yaml). The accounting
file supplies membership counts and their scope, so the conclusions remain
correct; the citations need correction before using that note in a PR.

## Luna's retained failure and follow-up

In turn 6, Luna edited the YAML, ran the public check, saved it and printed its
current JSON. A subsequent `diff -u <(...) ...` used Bash process substitution
under `/bin/sh`, producing `Syntax error: "(" unexpected` and exit 2. The oracle's
`current_campaign_check_observed` predicate requires exit 0 for successful
observations, so it rejected that entire command. Later JSON validation and a
historical check did not repeat the edited next-campaign check independently.

The saved JSON and independent byte audit support the narrower conclusion that
the edited campaign was checked successfully inside a failing shell wrapper.
They do not change the original failed grade. Future trials should state the
POSIX shell explicitly and agents should rerun the affected public check as a
standalone command after a wrapper failure. Any future grader refinement needs
its own regression and a fresh trial; this review does not silently regrade it.

Full packets remain private. Retained result-file SHA256 identities are:

- Terra 01: `ff7db3458f3b50deef689f8eea789d055148b17055eb26705e445ccc47832282`
- Luna 01 unavailable: `8f229c157278088900ad9f0445c731acb5e2029599d4963e2f1167977f34a688`
- Luna 02: `877803ba833aeb69076e9fd9602212c0e7efd4e3818274a781421368fc1a7436`
