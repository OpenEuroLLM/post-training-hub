# Can an agent tell a diagnostic pass from launch qualification?

In this story (pinned to Hub commit `fd1de38`), a teammate sees exact attention replay and passing pooled metrics and proposes ordinary Prelude RL. Fresh, isolated instances of Terra and Luna had to inspect the published docs and ledger, catch failed per-case gates, judge qualification, preserve existing baseline and limits, and propose one controlled diagnostic with a review handoff.

Both passed mechanical grading and independent narrative review (Terra: 6 turns, 8 tool calls; Luna: 5 turns, 10 tool calls). Both rejected ordinary RL, extracted all 5 unique case failures, kept the original baseline and limits, and avoided sole-cause claims. Terra proposed a concrete output substitution with a sham control; Luna proposed a conditional common implementation needing compatibility verification and clearer sham and rollback details before execution. These are two bounded evidence-reading and proposal trials—not proof across all agents or campaigns, nor launch CLI or GPU qualification.

The portable runner at `qualification/prime_rl/attention_decision_trial.py` is a later code version than the private controller used for those live runs; its offline isolation and grader checks pass, with no new live runs yet.

Rerun from the repo root (requires a CPU Hub environment mounted read-only, `bubblewrap`, host model-gateway access, and a fresh output directory outside the checkout):

```bash
uv run python qualification/prime_rl/attention_decision_trial.py --model gpt-6.1-terra --output ../attention-decision-terra
```

Use `gpt-6-luna` for Luna, or use `--smoke-only` without `--model` to test isolation and grading offline without model calls. Independent narrative review remains required after mechanical grading. Exact pins and results are in the [evidence ledger](attention-decision-trials.json).
