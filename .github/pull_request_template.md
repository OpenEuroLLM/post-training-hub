<!-- Lead with the concrete problem and resulting behavior. Delete prompts that do not apply. -->

<What changes, and why?>

Issue: <link to the live research question or component issue>
Model/release: <line/release, or the component's affected model homes>
Scientific impact: <contract-preserving component change, or controlled experiment>

## Evidence

Committed report: [<experiment or change>](models/<line>/<release>/reports/<experiment>/report.md)
<!-- Omit packet/storage lines when all evidence is committed; keep applicable validation rows only. -->
Experiment packet digest: `<sha256:…; omit for component-only evidence>`
Retained location: <immutable location or access-controlled resolver>
Reviewer read access: <who can read it and how access was checked; no credentials>
Retention: <owner and retain-until date or release-lifetime policy>

| Validation | Result and retained evidence |
|---|---|
| Focused contract/impact tests | <command, outcome, code pin> |
| Full CPU qualification | <command or CI run, outcome, dependency lock> |
| Relevant fresh agent scenarios | <scenario/evaluator versions and independently checked outcome, or reason none apply> |
| Scientific comparison, if applicable | <baseline/treatment locks, controlled differences, budgets and comparison ID> |
| Dataset admission, if sources change | <component/license/quality review, representative coverage and experiment/final eligibility> |

## Review request

<What conclusion should the reviewer verify? Name any remaining uncertainty.>

The report contains the independent checkout/evidence verification and reproduction
steps. A component-only PR uses test and impact evidence; a scientific change
uses newly frozen, controlled paired evidence. Merging this PR does not promote
a model or change a recommendation.

Dataset changes follow the [admission contract](docs/DATASET_ADMISSION_CONTRACT.md);
experiment-only license exceptions never qualify final training.
