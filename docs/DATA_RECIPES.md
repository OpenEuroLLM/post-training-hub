# Data recipes and retained judgments

`hub materialize data.yaml` builds one bounded source and selects training
examples from a flat, committed recipe. `hub inspect --schema data` prints the
authoring shape. Keep a real source subset in ignored storage; commit synthetic
fixtures freely. Paths are relative to the recipe file and never identify data.

```yaml
schema_version: 1
source: samples/conversations.jsonl
adapter: openai
namespace: example/conversations@aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/default/train
key_policy: id
max_rows: 100
mapping:
  retain:
    source_component: component
    task_family: task
  dimensions:
    component: {metadata: component}
    task: {metadata: task}
    answer_language: {value: en}
cleaning:
  reject_unused_tokens: true
  reject_tasks: [long-context-retrieval]
  assistant_max_chars: 16000
judge: judge-a
threshold: 2
preparation:
  supervision: all_assistant
  reasoning: preserve
  max_tokens: 8192
  truncation: reject
```

The namespace example must be replaced with the actual immutable dataset
revision. Every row needs a stable upstream ID, or an explicitly chosen `content`
key policy. The bounded reader defaults to at most 100 rows and refuses files
over 2 MB. A recipe may additionally pin `review` and `suite` to full 64-hex
`sha256:` artifact IDs (not short prefixes; copy `Full ID:` from
`hub register dataset-review` or run `hub inspect <ref>`).
An unreviewed or simulated quality review cannot grant final-training eligibility.

The returned `source`, `canonical`, and `selection` IDs identify different things.
Changing a threshold, judge, preparation policy, or review preserves the canonical
population. Changing the cleaner changes it. The canonical artifact retains the
authored source/cleaning fields; the selected build retains the complete authored
recipe and its digest. Rebuilding the same recipe and source bytes with the same
implementation reproduces the same selection ID in another workspace.
The exact authored recipe remains part of provenance: spelling out defaults in
one recipe can produce a different artifact from another recipe that omits them.
The experiment planner compares their effective scientific choices and rejects
an attempted ablation that changes only this authoring provenance. Numeric
thresholds use one normalized floating-point policy.

After importing a private evidence packet, run
`hub materialize --reproduce SELECTION --output ./private-rebuild` to recover
the retained source bytes and authored recipes into a new directory and rebuild
them in an isolated state store seeded with the verified closure. Nested mix
members are rebuilt recursively. The command checks the exact selection IDs,
counts producer invocations, and rejects any request to regenerate a missing
judge observation. It never writes into the original evidence store or needs the original
author's source paths. The destination must be new, and neither it nor its parents
may be symlinks. The result is `data_rebuild_from_retained_inputs` evidence, not
producer authentication or dataset-quality approval. Its recovered source files
remain private evidence and should not be committed.

To compare cleaners, keep judge, threshold, preparation and decontamination scope
fixed and set `population_control: same_source` in the experiment. The ordinary
`same_canonical` control requires both arms to share the exact pre-judge population.
An intentional source addition or removal uses `declared_sources`; the plan exposes
the source differences and per-source row/token budgets.

## Explicit dimensions and cleaning

`mapping.dimensions` recognizes `component`, `task`, `prompt_language`,
`reasoning_language`, and `answer_language`. Each uses either a named explicitly
retained metadata field or a declared constant. Every mapped value must be nonempty
text on every source row. This records source declarations, not detected language.
Unmapped metadata remains retained but never becomes a taxonomy by inference.

`reject_components` and `reject_tasks` filter the respective typed dimensions.
A nonempty filter fails if a required dimension is absent. `assistant_max_chars`
limits each assistant's content plus separate reasoning field; it does not impose
a token budget or filter the user's long prompt. The existing reasoning repetition,
script, length, answer-pattern and unused-token checks retain explicit rejection
reasons. Judge annotation and preparation consume only the cleaned eligible rows.

## Authoring and revising a judge

The short built-ins `judge-a` and `judge-b` remain convenient deterministic
fixtures. A versioned authored judge records its model label, full prompt, rubric,
producer contract, response format and parser:

```yaml
schema_version: 1
id: curation-quality@2
adapter: deterministic-shim@1
model: reference-shim@1
rubric: Prefer complete multilingual answers and faithful tool use.
prompt: Review the complete canonical conversation. Return a score from 1 to 5.
response_format: json
parser: json-score@1
```

Save this as `judge.yaml` for `hub select CANONICAL --judge judge.yaml`, or put the
same mapping directly under `judge` in a data recipe. These are simulated judges:
the model label records configuration and does not contact an inference service.

Raw observations are immutable artifacts keyed by the exact canonical
message/tool view and the complete inference descriptor. Changing the prompt,
rubric, model, version or response contract requires new observations. Changing
only the threshold uses the same observations and makes zero producer calls.
The cache can also reuse unchanged views across a new cleaned population or
stable-ID source redelivery. A request-specific process lock prevents duplicate
calls from concurrent users of the same state directory.

Parsing is a separate retained choice. `json-score@1` accepts a finite score from
1 to 5 and an optional text reason. `fenced-json-score@1` additionally accepts a
JSON code fence. A failed parse remains an error and blocks selection. Correct the
parser in a copy of the authored recipe and run `select` again; the retained raw
verdicts are reparsed with zero producer calls. The earlier failed annotation
remains inspectable. No threshold can turn an unparsed verdict into eligibility.

## Weighted source mixes and report evidence

`hub mix mix.yaml` composes at least two pinned selections:

```yaml
schema_version: 1
members:
  - selection: sha256:<complete-selection-id>
    weight: 2
  - selection: sha256:<another-complete-selection-id>
    weight: 1
```

Weights are positive integers from 1 to 100. Members must have disjoint stable
source-row identities and the same preparation policy. The CPU reference repeats
prepared examples deterministically according to each member's weight, assigning
each draw a distinct variant ID. Unique rows and unweighted capacity remain
separate. Admission propagates the most restrictive member assessment.

Report exports add four tables:

| Table | Evidence |
| --- | --- |
| `source_dimensions` | Declared component/task/language values, source basis and stage membership |
| `preparation_spans` | Disjoint actual token intervals for format, user, tool, assistant reasoning/answer/tool calls, with label-mask counts |
| `mixture_capacity` | Per-source unique rows, weighted prepared occurrences and token shares |
| `source_exposure` | Per-source delivered and committed occurrences/tokens for each retained training run |

The weighted preparation table describes capacity and ordering. The exposure table
describes observed training delivery and commitment. A checkpoint-only receipt
leaves committed source quantities null. Missing older token-span or dimension
schemas appear as `missing_capture_contract`; missing row commitment appears as
`measurement_not_observed`. Neither becomes zero or a GPU qualification claim.
Reports hash private labels and identifiers; raw data and full judge verdicts stay
in the private artifact closure.
