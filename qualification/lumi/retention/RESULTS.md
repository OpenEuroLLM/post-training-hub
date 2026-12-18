# Real multilingual retention on LUMI

The original real Prelude base also completed **64 of 64 questions**, with zero
infrastructure loss, in 158 seconds: Belebele English 12/16, Finnish 12/16,
Global-MMLU-Lite English 10/16 and German 9/16. Its independently rebuilt
tokenizer/template passes exact vocabulary/template and bounded rendering checks.
[`base-checkpoint.json`](base-checkpoint.json) retains its separate real lineage,
the declared base/SFT EOS configuration difference and evidence identity. The
real SFT/RL paired comparison is still pending.

The recovered Prelude 9B dense-64K checkpoint completed four native likelihood
tasks: **64 of 64 real questions scored, with no missing items or process
failures**, in 235 seconds. This qualifies the stated evaluation path. The
checkpoint was trained on synthetic capacity fixtures, so its results retain
`simulation: true` and do not establish model quality or release eligibility.

| Native task | Setup | Correct / scored |
|---|---|---:|
| Belebele English | Zero-shot | 13 / 16 |
| Belebele Finnish | Zero-shot | 11 / 16 |
| Global-MMLU-Lite English | Five separate dev examples | 9 / 16 |
| Global-MMLU-Lite German | Five separate dev examples | 9 / 16 |

Each task selects 16 fixed items from a retained 32-row source window. These
prefix windows and partially represented categories are development subsets;
translated questions can be correlated. The full thirteen-slot matrix remains
incomplete. The tournament and incumbent development policies were frozen
before viewing scores; a single checkpoint supplies no paired selection result.

The run used one allocated GCD, native `oellm-eval` integration `c7f0b53`,
lm-eval 0.4.12, Transformers 5.12.0 and the site's evaluation container. It loaded
an independently inventoried HF export assembled from verified postflight
weights and collected checkpoint tokenizer files. Training/evaluation runtime
equivalence is not inferred from this successful load.

[`dense-checkpoint.json`](dense-checkpoint.json) records checkpoint, protocol,
population, source and retained evidence identities. The private evidence archive
contains native per-item likelihoods, prompts, scores, requests, process logs,
source snapshots and export provenance. Real source rows and model tensors are
not committed to the hub.

Two preparation findings are retained: source timestamp metadata initially
failed native document hashing, and a fresh base-tokenizer build initially
omitted the hub's supervision-template adaptation. The first is fixed and
regression-tested in the evaluator. The second attempt is preserved; the new
baseline uses the production preparation functions on original inputs, with
parity checks against the collected tokenizer as comparison evidence only.
