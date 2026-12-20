# Compare checkpoints on a shared evaluation round

The hub tracks evaluation policies and review evidence; the pinned
[`oellm-eval`](../integrations/oellm-eval/README.md) integration runs
benchmarks, grades outputs, and computes checkpoint comparisons.

Start from any identified HF inference export—base, SFT or RL. Evaluation does
not require a campaign or an earlier hub training run. For Prime-RL, use its
completed `weights/step_N` export, not the DCP training-state directory.

Every candidate in a round must run on the exact same frozen problem subset,
suite, generation settings, and graders so comparisons are paired per question.
Today, the fastest runnable path is an 8-question AIME 2025 development screen;
full-matrix policies remain blocked until open calibration choices are resolved.

## Quickstart: run an 8-question screen

In the prepared `oellm-eval` checkout, install the `posttrain` extra for CPU
subsetting, grading, and scoring. Run generation in your execution site's vLLM
GPU environment.

### 1. Freeze a problem subset

```sh
python -m oellm.posttrain_subsets \
  --suite oellm/resources/posttrain-taskboard-suite.yaml \
  --benchmarks aime_2025 --per-group 8 --scan-limit 30 --seed 464 \
  --output /retained/round-01/problems
```

This scans a bounded source window and writes deterministic item IDs. Reuse this
directory for every candidate in the round. Pass `--source` to build the subset
from local retained files without downloading (useful for offline or gated
datasets). This is a fast development screen, not an unbiased full-benchmark
estimate.

### 2. Generate, grade, and export each candidate

Copy [`case.sampled.example.json`](../models/prelude/next/evaluation/case.sampled.example.json)
once per candidate (for example `incumbent.json` and `treatment.json`). Fill in
the model, suite, and local paths, giving each attempt a fresh output directory.
Inspect the rendered prompts before scaling up. *(The example caps generation at
8k tokens, so it cannot supply a 64k budget curve.)*

```sh
python -m oellm.posttrain_eval generate --case incumbent.json
python -m oellm.posttrain_eval grade --case incumbent.json
python -m oellm.posttrain_eval report --case incumbent.json
python -m oellm.posttrain_selection \
  --native-case incumbent.json --name incumbent --round-id round-01 \
  --simulation false --output incumbent-scores.json
```

Run `generate` in the site's GPU allocation, then `grade`, `report`, and export
on CPU. Repeat for the challenger with `--name treatment`. Use
`--simulation true` for synthetic inputs or mock inference. Export verifies the
retained inputs and grades and recomputes per-item scores.

### 3. Compare candidates

```sh
python -m oellm.posttrain_selection \
  --policy /path/to/hub/models/prelude/next/evaluation/selection-rapid.json \
  --candidate incumbent-scores.json --candidate treatment-scores.json \
  --output comparison.json
```

### Adding native `lm-eval` tasks

For bounded native `lm-eval` tasks, run `python -m oellm.posttrain_routes` (see
`docs/posttrain-native-routes.md` in the `oellm-eval` integration) to produce
native per-item metrics on exact retained sample IDs. Combine disjoint sampled
and native exports for one candidate with:

```sh
python -m oellm.posttrain_combine \
  --candidate sampled.json --candidate native.json --output combined.json
```

Keep both component files alongside the combined export. Do not fill a paired
slot with an aggregate score from an older harness run.
Each component must identify the same checkpoint bytes; matching candidate names
are insufficient. The integration's `docs/posttrain-model-identity.md` explains
local pins and the separate, unverified identity declaration for model endpoints.

For a multilingual retention screen, the native integration now provides
`python -m oellm.posttrain_retention retain --output round/sources --scan-limit 32`.
It freezes real Belebele English/Finnish and Global-MMLU-Lite English/German
windows using the installed native prompts and likelihood metrics. Follow
with one command per checkpoint in the site's evaluation runtime:

```sh
python -m oellm.posttrain_retention evaluate --source round/sources \
  --model /retained/checkpoint --candidate incumbent --round-id retention-01 \
  --output round/incumbent --subset-items 16
```

This writes `candidate.json` alongside the full native attempt. Use a fresh
output directory for each candidate or retry. The integration's
`docs/posttrain-retention.md` covers portable input binding and advanced commands.
For an optional check of the weights used during native scoring, see
[resident-weight verification](../integrations/oellm-eval/RESIDENT_WEIGHTS.md).
Global-MMLU-Lite retains separate five-shot examples; Belebele is zero-shot.

Freeze either `selection-retention-original.json` (tournament rule) or
`selection-retention-incumbent.json` (incumbent rule with a practical margin)
before viewing scores. These runnable development policies exercise the two
selection methods on one partial retention slot. They do not fill missing
matrix slots or resolve the full policy proposals. The native route has
[compared the base and actual SFT export on 64 real questions on LUMI](../qualification/lumi/retention/RESULTS.md).
Both development policies completed without promoting the challenger. The separate
capacity-checkpoint result retains synthetic training ancestry; the actual SFT
producer retains its unclassified training marker and experiment-only status.

## Policies and selection rules

Choose and freeze your policy before looking at candidate scores. The
[policy directory](../models/prelude/next/evaluation/README.md) separates runnable
development profiles (`selection-rapid.json`, `selection-budget-auc.json`,
`selection-translation.json`, `selection-maime.json`,
`selection-multiif.json`, `selection-mifeval.json`)
from two full-matrix proposals (`selection-original.json`,
`selection-incumbent.json`). Both full profiles refuse to run while their
`unresolved` settings remain open. [Taskboard #464](https://github.com/OpenEuroLLM/Taskboard/issues/464)
is an open proposal, not an adopted consortium release rule.

How the scorer evaluates a round:

- **Paired differences:** computes question-paired deltas, pools benchmarks with
  declared weights, and requires a lead exceeding both the uncertainty threshold
  and the practical margin.
- **Gates vs. missing evidence:** supports evidence-backed admission checks,
  language floors, reference non-regression, and recipe-family caps. Missing or
  broken evidence leaves the round **incomplete**; complete evidence of a failed
  gate legitimately **excludes** a candidate.
- **Budget curves (`selection-budget-auc.json`):** scores retained completions
  that finished within each declared token cap and averages across budget points.
  This does not predict rerunning at a shorter generation cap, and the Pareto
  frontier is diagnostic only.
- **Scope:** tiny subsets, correlated translated items, and multiple comparisons
  still need calibration. The scorer supports development triage and never
  grants release approval.

## What can run today

Implementation status below is separate from site runtime qualification:

| Matrix area | Status | Notes |
|---|---|---|
| Competition math, PolyMath, MMLU-ProX-Lite | Sampled route ready | Fixed subsets, generation, and grading implemented. Tiny AIME 2025, PolyMath, and MMLU-ProX-Lite integration screens completed GPU generation on TensorWave and local CPU grading with zero infrastructure losses and retained truncations ([ledger](reviews/tensorwave-native-screen-20261220.json)); cross-route composition completed, not a quality qualification. |
| GPQA Diamond | Needs access & qualification | Source mapping and scoring implemented; dataset access may be gated and runtime qualification is pending. |
| IFBench | Needs qualification | Official grader interface source-pinned; offline CPU parity verified on eight retained rows across two instruction types, with broader checker and runtime qualification still pending. |
| Multilingual retention, IFEval sanity | Native bridge ready (partial) | Belebele en/fi and Global-MMLU-Lite en/de scored on LUMI. Other task/language exports still need qualification. |
| Translation | Bounded sampled route | WMT24++ forward mapping and sentence chrF++; reversed references remain diagnostics. Full locale/reverse choices are open. |
| mAIME | Bounded sampled route | Danish/Finnish sources, avg@16 and Math-Verify; a reviewed 2026 source flaw is explicitly quarantined. |
| Multilingual instruction following | Bounded official routes | Multi-IF T3 in five languages and M-IFEval in three; official CPU grader parity qualified. Tiny M-IFEval and Multi-IF integration screens completed GPU generation on TensorWave and local CPU grading with zero infrastructure losses and retained truncations ([ledger](reviews/tensorwave-native-screen-20261220.json)); cross-route composition completed, not a quality qualification. |
| Language ID | Diagnostic ready | Pinned final-answer detector with explicit abstentions and language/mode groups; calibration still required for floors. |
| RULER (NIAH subset) | Bounded native route | Existing [LUMI run](../qualification/lumi/ruler/20261218-v2.json) scored 1.0 on all 8 selected NIAH cases (from 16 retained documents, nominal 4096, independently regraded); full RULER and 64K context capacity remain open. |
| Chat (m-ArenaHard v2) | Saved-artifact reader available (unqualified) | Optional local `judgearena.patch` ([guide](../integrations/oellm-eval/JUDGEARENA.md); local native `docs/posttrain-judgearena.md`) reads completed ordinary `pairwise_win_rate` artifacts offline. Real generation and judging remain unqualified. |
| BFCL non-live (`posttrain_bfcl`) | Diagnostic only | Seven non-live categories (`generation_profile: "native_non_live"`, dev selector `1,1,1,3,3,3`, `legacy_python` re-export retained; see [`BFCL.md`](../integrations/oellm-eval/BFCL.md)). CPU suites, real retained-source preparation, and synthetic HTTP replay verified; no multi-turn or tool execution, no real model inference or GPU/site qualification, and dataset admission is not approved. |
| Code | Pending | The [corrected LiveCodeBench prototype](reviews/lcb-synthetic-successor-20261220.json) passes its authored synthetic checks, including the prior PID-limit false-zero regression. [Four retained v6 questions](reviews/lcb-v6-retained-inputs-20261220.json) passed independent input-integrity review without decoding tests. The [native preparation command](../integrations/oellm-eval/LCB.md) now freezes those inputs; generation, grading, executor qualification, dataset admission and the Taskboard date window remain open. |

For translation, use `oellm/resources/posttrain-translation-suite.yaml` and the
integration’s `docs/posttrain-translation.md`, then compare with
`selection-translation.json`. The example declares German, Finnish and French.

For Danish/Finnish math, select `maime_2025,maime_2026` from the Taskboard suite
and use `selection-maime.json`. The integration’s `docs/posttrain-maime.md` explains
the known source flaw and how to sample across each exam’s difficulty range.

For instruction following, use the integration’s `docs/posttrain-instructions.md`
and the route-specific `selection-multiif.json` or `selection-mifeval.json`.
The language diagnostic is described in `docs/posttrain-language-id.md`; its
uncalibrated scores do not enter a selection slot.

The native route catalog preserves all 13 original slots and documents each gap.
Track remaining integration work in [upstream gaps](UPSTREAM_GAPS.md) and actual
site runtime results in [LUMI qualification](../qualification/lumi/README.md).

## Review and artifact retention

- **Commit to Git (experiment branch):** small authored suite/policy changes and
  the compact comparison report. Keep raw traces and restricted datasets out of
  Git.
- **Retain in shared artifact storage:** full requests, rendered prompts,
  generations, grader receipts, and runtime logs, linked from the PR so
  reviewers can access the exact retained files.
- **Include in the PR:** link to the issue/round, exact code/model/data
  identities, complete comparison results, failures or retries, and the decision
  requested. See [collaboration](COLLABORATION.md) for the full branch and
  evidence workflow.
- **Round hygiene:** if a grader, prompt, or generation setting changes, keep
  the prior attempt and open a new round. Never relabel incompatible runs as
  comparable, count infrastructure failures as model losses, or use held-out
  scores to pick a development checkpoint.
