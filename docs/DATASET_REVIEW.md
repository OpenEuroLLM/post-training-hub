# Dataset Admission and Quality Review

Before proposing a new dataset—or a new mix—for Prelude training, review representative samples for **data quality, provenance, and project license eligibility**. Parsing bounded samples without errors (including the 34/48 top-level + 48/48 Propella sample checks), an aggregate judge score, or a permissive label on a top-level dataset card is **not** a dataset-quality review.

For the full generated-report contract and URI rules, see [**docs/DATASET_ADMISSION_CONTRACT.md**](DATASET_ADMISSION_CONTRACT.md) and [`examples/policies/dataset-admission-v1.yaml`](../examples/policies/dataset-admission-v1.yaml).

> **Policy boundary:** Dataset admission evaluates **attested review records and evidence pins** against a versioned project policy. It does **not** fetch remote URLs, authenticate reviewer identities or model effort levels, establish legal rights, certify an unseen full corpus, or qualify GPU training. Humans remain responsible for checking effective terms, upstream provenance, and actual readability of pinned evidence.

---

## 1. Decompose aggregates before judging licenses or quality

Many post-training corpora are **aggregates** assembled from dozens of upstream sub-sources (for example, Propella's 48 named components). A permissive parent card never hides a restrictive or unverified component inside it.

1. **Pin the source** with an immutable `dataset@revision/config/split` identifier (a 40-character Git commit SHA or `sha256:<64-hex>` digest—never a mutable branch like `main`).
2. **Inventory every named component** (`expected_components`), including rejected or unresolved ones, and record whether decomposition is `complete`, `partial`, or `unknown` with retained evidence. A single-source dataset lists itself as one component.
3. **Record each component's own effective licenses and model lineage** (`llama_derived: true | false | null`), each backed by pinned evidence. Leave unknowns explicit instead of guessing.

**Most-restrictive propagation:** One missing, unreviewed, non-allowlisted, or Llama-derived component restricts the entire dataset—and that restriction propagates automatically through weighted mixes (`hub mix`), selections, frozen locks, checkpoint ancestry, comparisons, and review reports.

---

## 2. Review representative samples by group and language

Quality defects in multilingual and tool-use data rarely appear in a global average. Strong English prose can easily mask broken translations, malformed tool calls, or truncation in smaller European languages.

1. **Define representative `(group, language)` strata up front** for each component.
2. **Retain bounded, pinned samples** for every stratum in ignored/retained storage (never commit restricted source text to Git).
3. **Run frontier agentic quality reviews** on each stratum, parallelizing independent groups or languages where practical. The default `dataset-admission@1` policy recognizes `claude-opus-5-5` and `gemini-4-neon`; record the actual reviewer and model selector used, and mark `simulation: true` for CPU-lab exercises.
4. **Inspect all seven risk dimensions** on every stratum:
   - `near_duplicates` — repetitive templates, near-duplicates, or synthetic collapse
   - `contamination` — overlap or leakage with evaluation benchmarks
   - `correctness` — factual, mathematical, code, or reasoning defects
   - `tools` — malformed tool schemas, broken call/result pairing, or empty targets (use `not_applicable` with a reason when a stratum has no tools)
   - `language` — wrong language, translationese, script corruption, or declared vs. actual mismatch
   - `length` — degenerate short replies, runaway loops, or truncated answers/reasoning
   - `source_mix` — hidden sub-sources, unbalanced domain shares, or unexpected generators
5. **Preserve findings, cleaning decisions, and unresolved risks.** Each check records `pass`, `fail`, `unknown`, or `not_applicable` with a `reason`; each stratum gets `accept`, `experiment_only`, `reject`, or `unknown`. Any missing stratum or `unknown` check blocks admission.

---

## 3. Versioned allowlist, Llama restriction, and experiment-only overrides

The default policy (`dataset-admission@1`) allows exact standard license identifiers:

`Apache-2.0`, `MIT`, `BSD-2-Clause`, `BSD-3-Clause`, `ISC`, `CC0-1.0`, `CC-BY-4.0`, `CDLA-Permissive-2.0`.

- **No silent policy merges:** A custom policy replaces the entire policy and carries its own versioned ID and content digest.
- **Llama-derived data never enters final training:** Any component with `llama_derived: true`—or any license identifier naming Llama—is excluded from `final_candidate: true`, even under a custom allowlist. Unresolved lineage (`llama_derived: null`) is also blocked from final training.
- **Explicit experiment-only override:** To run a controlled ablation comparing a non-allowlisted, license-incomplete, or Llama-derived source, record an explicit `experiment_override` (`owner`, `reason`, pinned `evidence`).
  - **Allows:** Scoped ablations (`purpose: ablation`) when quality reviews and coverage still pass.
  - **Never allows:** Bypassing missing, unknown, or rejected quality evidence—or qualifying as `final_candidate: true` for `purpose: final_training`.

| Review state | `purpose: ablation` | `purpose: final_training` |
|---|---|---|
| Complete decomposition, all strata accepted (non-simulated), allowlisted licenses with evidence, `llama_derived: false`, human signoff | Eligible | **Eligible (`final_candidate: true`)** |
| Non-allowlisted/unknown license or Llama/unknown lineage, **with** pinned `experiment_override` and admissible quality reviews | Eligible (experiment-only) | **Blocked** |
| Simulated quality review or `experiment_only` quality disposition | Eligible (experiment-only) | **Blocked** |
| Missing component, missing stratum, missing evidence pin, `unknown` risk check, or `reject` disposition | **Blocked** | **Blocked** |
| No dataset review attached (omitting `review:` / `--review`) | Diagnostic CPU ablation only | **Blocked** |

---

## 4. Registering and binding a review in the CLI

Start from a scaffolded draft derived from your bounded canonical population (observed components and `(group, language)` accounting are prefilled, while licenses, Llama lineage, quality findings, and signoff remain explicitly unresolved so an incomplete draft cannot pass accidentally); humans inspect the findings and sign off.

```bash
# 1. Build the bounded canonical source (prints canonical rows, rejected rows, source:, and canonical:)
uv run hub --workspace "$WS" build ./samples/my-slice.jsonl \
  --adapter openai \
  --namespace "org/dataset@0123456789abcdef0123456789abcdef01234567/default/train"

# 2. Scaffold an editable review draft (or inspect the blank schema with: hub inspect --schema dataset-review)
uv run hub --workspace "$WS" register dataset-review \
  --scaffold canonical:<canon-prefix> \
  --output ./path/to/review-draft.yaml

# 3. After reviewing samples and completing licenses/findings/signoff, register the review
#    (`source` and `canonical` accept typed prefixes or full sha256: IDs)
uv run hub --workspace "$WS" register dataset-review ./path/to/review-draft.yaml

# 4. Bind the review when selecting (or pin its full sha256: ID under `review:` in a `hub materialize` recipe)
uv run hub --workspace "$WS" select canonical:<canon-prefix> \
  --judge judge-b \
  --review dataset-review:<review-prefix>
```

Keep five practical rules in mind:
- **Scaffolding is a draft, not an approval:** `--scaffold` works on single-source canonical populations (never a mix—review each source before mixing) and refuses to overwrite an existing file or follow symlinks.
- **Registration retains ineligible assessments:** `hub register dataset-review` always prints `Experiment eligible`, `final-training candidate`, and `Reasons`. Exit code `0` means the assessment was stored, **not** that the data passed.
- **Selection enforces experiment eligibility:** `hub select --review` (and `hub materialize` with `review:`) verifies that the review matches the exact `canonical` build and rejects ineligible reviews (`DATASET_NOT_ADMITTED`).
- **Experiment `purpose` enforces final-training eligibility:** Setting `purpose: final_training` causes `hub plan` and `hub freeze` to require `final_candidate: true` on **both** arms and across all checkpoint ancestors (`FINAL_DATA_INELIGIBLE` / `FINAL_ANCESTRY_INELIGIBLE`). On CPU shims this exercises the policy gate only.
- **Revising a cleaner requires a new review binding:** Because a review binds exact `source` and `canonical` digests, changing cleaning rules or column mappings produces a new `canonical:` artifact that needs a newly bound review.

---

## 5. Evidence handling in Git and PR review

Never commit restricted source text, credentials, or temporary signed URLs to Git. Every evidence pin uses a stable `{uri, sha256}` pair (`https`, `hf`, `artifact`, `internal`, `s3`, or `urn`, without query strings, fragments, or credentials). When proposing new data in a PR, commit the sanitized review summary/config alongside the authored recipe, name the retention owner and access instructions for the raw samples and reviewer traces, and follow [**docs/COLLABORATION.md**](COLLABORATION.md).
