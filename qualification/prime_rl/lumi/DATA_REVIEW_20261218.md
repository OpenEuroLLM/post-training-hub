# LUMI Prelude RLVR Integration Trial: Dataset-Quality Qualification Note

This note documents CPU-side dataset review and reward-verification checks for the LUMI Prelude RLVR integration trial; GPU RL training itself remains pending.

We sampled 16 train rows from `allenai/Dolci-Think-RL-7B` (`hamishivi/IF_multi_constraints_upto5_filtered`) via a bounded Hugging Face datasets-server filter query. Exact response and subset hashes are retained, and the current source revision was recorded independently, though the datasets-server response is not attested to that revision.

An Opus 5.5 high review of all 16 rows found 6 contradictory constraint sets, 2 infeasible under a 768-completion-token budget, 3 fragile, and 5 feasible. We selected the 4 feasible English rows—leaving the feasible Dutch row for separately scoped work—while retaining all 16 original rows and review decisions privately without modifying row text.

Verifier and tokenization checks passed on the selected subset. The native verifier registry instantiated all 7 selected constraints, native JSON positive/negative checks passed, and the fastText language reward (0.25) was verified. Using the actual SFT export tokenizer and template, source prompts measure 123, 99, 99, and 96 tokens. In Transformers 5, counting tokens required explicit `return_dict=False`; an earlier diagnostic that mistakenly counted `BatchEncoding` keys (2) is retained as an invalid, superseded result. For the 2-update trial (batch size 32, group size 8 = 4 prompt groups per update), these 4 rows can repeat, with raw traces required to map native `example_id`s back to source `custom_id`s.

License provenance remains unresolved; this run proceeds under a user-authorized experiment-only override, making all descendants ineligible for release. No held-out data was deliberately included, though we make no blanket contamination clearance.

**Why this matters:** This bounded sample contained contradictory and budget-infeasible prompts despite its upstream filtering. Future dataset submissions should pair automated verifier checks with targeted human or high-capability model review before committing GPU compute.

Retained artifact identities and the review scope are recorded in [the evidence pin](data-review-20261218.json).
