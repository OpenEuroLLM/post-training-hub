# Dataset Audit Card: `stack-v3`

| Field | Value |
|---|---|
| **Registry ID** | `stack-v3` |
| **Upstream Repo** | `HuggingFaceCode/stack-v3` (midtrain-v1 snapshot) |
| **Stage / Mode** | `replay` · `no_think` |
| **Governance Status** | **`do_not_use`** |
| **License Status** | **`rejected_unspecified`** *(~95% `no_license` code)* |
| **Quality Grade** | `N/A` (rejected on license) |
| **Audit Date** | `2026-12-10` |

## License & Provenance
- **License:** **`~95%` of long code documents carry `no_license`** — fails OpenEuroLLM's strict licensing hygiene policy (`license_status: rejected_unspecified`).
- **Provenance:** Whole-repository source code replay used alongside `UltraData-Stack-v3-L2` (`21.72%` / `~977M` tok combined) in `Marianna midtrain-v1`.

## Scope & Volume
- **Languages:** 11+ programming languages (whole-repo long-context code).

## Quality Findings

```quality-review
{"decision": "pending"}
```
- No text-quality defects detected, but repository-level licensing compliance fails OpenEuroLLM release standards (`~95%` `no_license`).

## Cleaning Recipe
- **None (`do_not_use`).** Do not include in OpenEuroLLM mid-training or post-training mixes.

## Ablation Evidence
- **Not scheduled (disqualified upfront on licensing grounds).**

## Decision Rationale
**Do not use.** Strictly excluded under OpenEuroLLM licensing hygiene due to `~95%` `no_license` code content.
