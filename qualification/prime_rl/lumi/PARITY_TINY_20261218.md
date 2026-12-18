# Native trainer/sampler agreement on LUMI

The first actual GPU check passed all three numerical comparisons on a synthetic
67.4M-parameter Qwen3 fixture: fixed checkpoint A, fixed checkpoint B after reload,
and sampled continuations from B. The same four-rank sampler stayed alive across
all phases; four native HF FSDP trainer ranks scored each phase at zero learning
rate. All processes exited successfully.

| Comparison | Compared tokens | Mean absolute log-probability difference | Maximum difference |
|---|---:|---:|---:|
| Fixed A | 114 | 0.00105 | 0.00314 |
| Reloaded B | 114 | 0.00181 | 0.00668 |
| Rollout B | 128 | 0.00160 | 0.00572 |

These passed the predeclared limits, including a 0.02 mean and 0.2 maximum.
All 114 fixed scores changed after loading B. Worker load acknowledgments, cache
resets, token alignment and the sampler's process continuity were checked from
retained journals. Synthetic lineage remains explicit; B is a deliberate fixture
perturbation rather than an RL optimizer update.

The GPU trial exposed two integration mistakes. The collector expected an
internal per-token environment-name column that the final native export removes.
It now consumes the actual per-sequence field, with a regression using the native
JSONL exporter. The request also used a descriptive label where the report schema
requires `smoke` or `verification`. A retained correction changes only that report
label; original captures and numerical limits remain unchanged. The runner now
rejects invalid labels before launching.

The retained runtime's dependency tree was not yet frozen. Its first source
archive also had a long-path prefix defect; a post-run check verifies the 11
relevant source files against the named commit, without claiming the entire tree
was correct. The subsequent 9B trial uses a fresh, fully verified source archive
and a frozen dependency package.

This establishes bounded GPU behavior at context 256 on the named setup. Real
Prelude 9B agreement, actual RL updates and evaluation remain separate checks.
The [evidence ledger](parity-tiny-20261218.json) records exact pins, metrics,
corrections and limits.
