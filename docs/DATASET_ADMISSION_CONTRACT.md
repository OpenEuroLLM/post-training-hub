# Dataset admission contract, version 1

Agents and tooling generate a dataset review; humans review its findings and
eligibility summary. This is evidence about a proposed source, not another
hand-authored experiment configuration. A passing parser, dataset-card label or
aggregate quality score cannot replace the review.

The pure assess_admission(review, policy=None) function in admission.py evaluates
**attested project policy**. It validates coverage and evidence pins; it does
not fetch references, authenticate reviewers, establish legal rights or qualify
a release. Pinned evidence must be readable and independently reviewable.
Actual training remains subject to its own contracts and simulation restrictions.

## Review process

1. Inventory the pinned source and all named components. Decompose an aggregate
   rather than inheriting one permissive label from its card. Record the expected
   component list and evidence for complete, partial or unknown decomposition.
   A single-source dataset lists its own one component.
2. Establish each component's effective licenses, model lineage and retained
   license evidence. Unknowns stay explicit. Do not guess which branch of an
   SPDX expression applies or use an aggregate license for every component.
3. Define representative group/language pairs before review. Retain bounded
   samples with exact pins. Use frontier reviewers, recording their effective
   model selectors; run independent groups or languages in parallel where useful.
   The current policy recognizes claude-opus-5-5 and gemini-4-neon, whose access
   was verified in this session. A selector alone neither establishes effort
   level nor authenticates a reviewer.
4. Review near duplicates, benchmark contamination, correctness, tools, language,
   length and source mix. Retain findings, cleaning decisions and unresolved
   risks. Every expected stratum needs sample and review evidence. Strong scores
   in one language cannot average away a missing or rejected language.
5. Bind the generated report to exact source and canonical artifact IDs. A changed
   cleaner/canonical build needs a newly bound review. Human signoff concerns
   this dataset-policy evidence; it is not blanket deployment or release approval.
   Preserve earlier review artifacts.
6. Bind the admission artifact when selecting data. Inspect its eligibility;
   successful registration means a record was retained, not that data was accepted.

Keep raw samples and detailed reviewer traces in retained storage. Commit concise
findings, component accounting, policy and pins appropriate for the repository's
readers. Evidence references contain a stable URI and SHA-256 digest, never
credentials or signed temporary URLs. Owners provide reviewer access under the
[collaboration contract](COLLABORATION_CONTRACT.md).

## Generated report schema

    uv run hub inspect --schema dataset-review

The template starts with unknown evidence and cannot qualify a source without
review. Required fields must be present. Null evidence, empty lists and explicit
unknown statuses represent incomplete work. Malformed fields and unknown keys
fail with a field location and correction.

| Field | Meaning |
|---|---|
| schema_version | Integer 1. |
| dataset | dataset@revision/config/split, with a full 40-hex commit or sha256: followed by 64 hex digits. |
| source, canonical | Full artifact SHA-256 IDs. Registration checks the canonical artifact belongs to that source. |
| expected_components | Unique IDs from the source inventory, including rejected or unresolved components. |
| decomposition | Status complete, partial or unknown, plus evidence or null. |
| components | The accounted components with the fields below. |
| human_signoff | Reviewer and evidence, or null. Required for final-candidate status. |
| experiment_override | Owner, reason and evidence, or null. Always experiment-only. |
| policy | Optional complete policy; otherwise the versioned default applies. |

Every component has id, its own pinned dataset, licenses, llama_derived, strata
and reviews. Licenses are {id, evidence} entries for **all** effective licenses;
an empty list means unknown. The lineage flag is true, false or null. True is
always final-excluded, even with a custom allowlist. A license identifier naming
the Llama family is also final-excluded despite an incorrect false lineage flag.

Strata are unique {group, language} pairs. Reviews must cover exactly those pairs.
Several independent reviews may cover a stratum; every included disposition
must be compatible with the proposed use.

Each quality review supplies group, language, sample_rows, sample, evidence,
reviewer, model, simulation, disposition, findings and checks. The two evidence
fields pin the sampled rows and the retained review. Positive sample_rows is
required; zero means incomplete coverage. Disposition is accept, experiment_only,
reject or unknown. Simulation is explicit.

Checks contains all seven risk keys: near_duplicates, contamination, correctness,
tools, language, length and source_mix. Each value is {status, reason}, where
status is pass, fail, unknown or not_applicable. Not-applicable findings require
a reason.

Every evidence pin uses:

    uri: https://artifact.example.org/retained/immutable-object
    sha256: sha256:<64 lowercase hex digits>

This URI is illustrative. Supported forms are https, hf, artifact, internal, s3
and opaque urn references. Recognizing a URI form does not implement its transport
or assert that a location exists. Missing evidence is null; invented hashes are
not a substitute for retained evidence.

## Policy and outcomes

The default [dataset-admission-v1.yaml](../examples/policies/dataset-admission-v1.yaml)
uses exact standard license identifiers and explicit frontier model selectors.
It has no SPDX expression parser. A custom policy replaces the whole policy;
there is no hidden merge or inheritance. Its content digest accompanies its
versioned ID. Built-in policy IDs pin exact contents: changing either list while
retaining `dataset-admission@1` fails with `ADMISSION_POLICY_ID`. Give a custom
policy its own versioned ID; its eligibility is relative to that policy, not an
approval under the default. Conflicting API and embedded policies fail.

The result includes source, canonical and dataset identities, review_digest,
policy_digest, the effective policy, overall eligible_experiment and
final_candidate, reasons and per-component license/quality status and coverage.
The most restrictive component controls the aggregate.

| Evidence state | Experiment | Final candidate |
|---|---|---|
| Complete inventory and accepted representative reviews; allowlisted licenses; non-Llama lineage | Eligible | Requires human signoff and non-simulated quality evidence |
| Unknown/nonallowlisted license, missing license evidence, or Llama/unresolved lineage | Requires a documented pinned experiment override and admissible quality review | Ineligible |
| Simulated quality review or experiment_only quality disposition | May qualify with complete evidence | Ineligible |
| Known quality failures explicitly scoped to experiment_only | May support the documented ablation | Ineligible |
| Missing component, stratum or evidence; unresolved quality checks; rejected review | Ineligible | Ineligible |

A license override never bypasses missing quality coverage, unknown quality
findings or rejection. Any declared override keeps the report outside final
eligibility, including a redundant override. Removing it does not cure the
underlying licensing or lineage condition.

Final_candidate means only that recorded dataset evidence meets this policy.
It does not establish all underlying rights, a corpus-wide clean scan, real
training readiness or release quality.

## Application binding

    uv run hub --workspace CAMPAIGN register dataset-review generated-review.yaml
    uv run hub --workspace CAMPAIGN select CANONICAL --review dataset-review:ID

The registered artifact retains the generated review, assessment and source/
canonical dependencies. Selection binds it to the exact canonical population.
Exploratory shim selection without a review remains possible but is not a final
candidate.

An experiment's purpose is ablation or final_training; ablation is the default.
Final-training proposals need qualifying admission for both selections. This
purpose never turns a shim into real training. The admission artifact travels
in the normal dependency closure, allowing independent review of the same
policy and component evidence.

These operations do not publish data, grant licenses or request deployment
approval. Review source material and policy changes through the ordinary
issue/PR workflow.
