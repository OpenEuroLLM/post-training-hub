# Evaluation policies for the next Prelude campaign

Start with the [evaluation walkthrough](../../../../docs/TASKBOARD_EVALUATION.md).
This directory holds the hub's authored policy and case templates; execution,
grading, and scoring live in the pinned `oellm-eval` integration.

| File | Status | Purpose |
|---|---|---|
| `selection-rapid.json` | Runnable | 8-question AIME 2025 development screen against a locked incumbent. |
| `selection-translation.json` | Runnable (declared locales) | Forward WMT24++ screen in German, Finnish and French; mirrored reverse scores stay diagnostic. |
| `selection-maime.json` | Runnable (modified development cohort) | Danish/Finnish mAIME 2025/2026; source quarantine retained. |
| `selection-multiif.json` | Runnable (bounded cohort) | Five-language Multi-IF Turn-3 strict screen; T1/T2 stay diagnostic. |
| `selection-mifeval.json` | Runnable (bounded cohort) | English/French/Spanish single-turn strict screen. |
| `selection-budget-auc.json` | Runnable (multi-budget traces) | Same screen scored by mean accuracy across 4k/8k/16k/32k/64k caps; requires traces covering every cap. |
| `selection-original.json` | Blocked (`unresolved`) | Original 13-slot tournament proposal, awaiting calibration of open settings. |
| `selection-incumbent.json` | Blocked (`unresolved`) | Proposed incumbent variant with admission checks, floors, and margins, awaiting calibration. |
| `case.sampled.example.json` | Template | Per-candidate paths and generation settings (8k cap) to copy for sampled runs. |

Freeze the chosen policy before running a round. Full profiles refuse to run
while their `unresolved` lists are non-empty.

Both full profiles track the open discussion in
[Taskboard #464](https://github.com/OpenEuroLLM/Taskboard/issues/464), keeping
the original proposal and suggested amendments separate. Practical margins,
minimum item counts, and floors are calibration inputs, not agreed consortium
release rules.
