# Compare the new run with Prelude's earlier decisions

Use the same frozen held-out items, scoring revision, decoding protocol and failure denominator for every available checkpoint. Record quality and cost separately: mean score, output tokens, prompt/new tool-input tokens, tool time, completion/failure rate and uncertainty. Compare thinking and no-thinking only where the protocol defines both; do not equate Prelude's modes with Inkling's named effort levels.

| Candidate | Required parent/checkpoint identity | Status |
|---|---|---|
| Released SFT baseline | `openeurollm/prelude-sft-v0.1@facb28df6367b7b60da08343903be29f6905f744` | Public snapshot identity refreshed; actual retained bytes still required |
| Run 1 initial | Job 66833, local/global 60 | Historical evidence; initial executed config missing |
| Run 1 restart | `run1_j66852`, local90/global150 | Exact retained template; selected checkpoint bytes required |
| Run 2 | `run2_j67029`, local150/global300 | Exact retained template; original schedule horizon is 250 |
| Run 3a | Job 67141, local80/global380 | Partial config; preserve as a historical comparison if weights can be identified |
| Run 3b | Job 67403, local32/global412 | Partial config; child of 3a |
| Run 3c | `run3c_j67483`, local110/global410 | Halted branch from Run 2; do not relabel as 3d |
| Run 3d | `run3d_j67615`, local150/global450 | Selected historical RL lineage, separate from the SFT release |
| New math/IF teachers | Explicit HF exports from this experiment's two teacher runs | Not trained |
| New OPD control | Explicit HF export from `distill/`, initialized from released SFT | Not trained; native default loss settings |
| New β = 0.2 student | Explicit HF export from `distill-beta02/`, initialized from released SFT | Not trained; corrected native parser/loss pass CPU/local-HTTP tests, real teacher/runtime qualification pending |

Global step alone is ambiguous across the Run 3 branches. Resolve each candidate to its run, local step, model-content identity and original config/data/runtime evidence. Leave unavailable checkpoints as unavailable rather than reconstructing them from a neighboring run. The [historical run map](../../../v0.1/rlvr/RUN_HISTORY.md) owns the retained fork relationships.

Start with explicit held-out math and instruction-following subsets through the [native evaluation path](../../../../../docs/TASKBOARD_EVALUATION.md); freeze the subset before looking at candidates. Then include the same broader Taskboard families needed for regression coverage. Training-set reward is diagnostic, not an independent evaluation. Current code/chat/tools/RULER integration gaps remain gaps; this proposal does not claim they are running.

For review, commit the small configs, dataset-admission decisions, candidate/export identities and compact score/cost tables. Keep full generations, task material, judge traces and model artifacts in the team's approved artifact store, referenced by immutable hashes and access conditions. Link that evidence from the PR that proposes the experiment or interpretation. A missing grade counts as a failure in the headline denominator, with its cause retained separately; use the frozen evaluator's explicit score convention rather than inventing successful answers or changing aggregation after inspection.
