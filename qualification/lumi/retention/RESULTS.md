# Real multilingual retention on LUMI

The four-update Prelude 9.09B SFT export completed **64 of 64 real questions**,
with zero infrastructure loss. Its comparison with the independently bound base
also completed under both frozen development policies: the tournament found no
decisive winner, and the incumbent rule kept the base. Neither proposed a
promotion or release approval.

| Native task | Setup | Original base | SFT step 4 |
|---|---|---:|---:|
| Belebele English | Zero-shot | 12 / 16 | 12 / 16 |
| Belebele Finnish | Zero-shot | 12 / 16 | 13 / 16 |
| Global-MMLU-Lite English | Five separate dev examples | 10 / 16 | 10 / 16 |
| Global-MMLU-Lite German | Five separate dev examples | 9 / 16 | 10 / 16 |

All 64 native rendered prompt/choice groups match exactly between the candidates.
The normalizer checked retained likelihood finiteness, response counts and flags,
then both selection results reproduced exactly on the CPU development host.
The [tournament](comparison-original.json) and [incumbent](comparison-incumbent.json)
reports preserve the paired arithmetic and uncertainty assumptions.

Each task selects 16 fixed questions from a retained 32-row source window.
These are development subsets with correlated translations and partial category
coverage. They exercise the comparison workflow; they cannot establish the
quality of a four-update experiment or complete the thirteen-slot release matrix.
Policies were frozen before candidate outputs.

[`sft-checkpoint.json`](sft-checkpoint.json) binds the direct native inference
export to its completed public SFT collection, source code, protocol and retained
evidence. Every export file matched the collection before and after evaluation.
The run used native integration `9723c2e`, lm-eval 0.4.12 and the site's evaluation
container; it took 193 seconds including setup and file checks. Actual GPU
inference is recorded separately from the producer's unclassified
`training_simulation: null`. This experiment remains ineligible for release.

[`base-checkpoint.json`](base-checkpoint.json) records the unchanged original
model weights and tokenizer rebuilt independently from original pinned inputs,
using the production supervision-template binding. Vocabulary, template, EOS/PAD
and bounded token rendering matched the collected tokenizer without borrowing
files from a synthetic descendant. The original model-config EOS is 2 and the
SFT/tokenizer EOS is 4; this likelihood screen does not use generation stopping.

The earlier dense-64K capacity checkpoint separately scored 13/16, 11/16, 9/16
and 9/16 on those tasks. Its training inputs were synthetic and its evidence
remains `simulation: true`; it is not the parent or baseline for this SFT
comparison. [`dense-checkpoint.json`](dense-checkpoint.json) preserves that scope.

Private archives retain native per-item likelihoods, prompts, source snapshots,
requests, process logs, selection policies and provenance. Model tensors and
benchmark source rows are not committed. Failed preparation attempts are kept:
source timestamp serialization, an initial base-template mismatch, and a private
qualifier's Path/string mistake before SFT inference. Corrected attempts have
separate evidence. Successful checkpoint loading does not establish cross-runtime
numerical parity.
