# RULER NIAH on LUMI

**The corrected run generated and scored all eight selected cases successfully.**
Each native score was `1.0`, with zero infrastructure loss. All raw responses
were retained and independently re-scored on CPU using the pinned native
graders; every score matched.

The rerun used the same four-update released-Prelude SFT continuation, selected
documents and scientific protocol as the failed attempt. Full checkpoint hashes
matched before and after execution. Native integration `f4efa25` fixes named-task
loading; no model or benchmark settings changed.

| Attempt | Native source | Result |
| --- | --- | --- |
| Original, Slurm `24599976.33` | `7894a1c` | Generated eight cases; all grades failed and responses were lost before capture. |
| Corrected, Slurm `24604493.3` | `f4efa25` | Eight scored cases, eight retained responses, exit zero; 474 seconds on one LUMI GCD. |

This is one selected case per NIAH variant from a frozen 16-document development
population, at nominal context 4,096. Candidate prompts across that population
contain 2,146–3,917 tokens, with 128 reserved for generation. It is not full RULER
coverage or a 64K capacity test. Training simulation ancestry remains unknown;
this result grants no release eligibility or cross-container numerical claim.

The [corrected ledger](20261218-v2.json) retains checkpoint/cohort/protocol
identities, observed runtime versions, source hashes, raw-output archive identity
and independent regrading evidence. Actual-container CPU preflight also checked
positive and negative answers for all 16 documents before GPU inference.

## Original failure and remaining capture gap

The eight native NIAH jobs reached GPU generation but produced **no valid scores**.
The harness CLI loaded `!function` hooks as strings when given a YAML filename;
the instantiated task then failed at `process_results`. Every job has complete
failure logs and infrastructure loss 1.0. The model was the healthy four-update
released-Prelude continuation, with unknown training simulation ancestry.

The correction uses the harness named-task loader, retaining the pinned input
directory and refusing ambiguous task/group/tag names. The original failed
attempt remains unchanged.

Generated answers were **not retained**: the harness writes sample outputs only
after grading, so this exception occurred before capture. Rescoring without GPU
regeneration is impossible for this attempt. Native pre-grading response capture
is tracked as an evaluator capability gap; no answers or scores were invented.

The [original ledger](20261218.json) records the exact scope and archive
identity; [the original summary](20261218-original-failure.json) preserves the
producer result.
