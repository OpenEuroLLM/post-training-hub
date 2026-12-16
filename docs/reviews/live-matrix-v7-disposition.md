# Live matrix v7: failure dispositions

The original matrix runs on `2231eae`, evaluator 7 and catalog 6. Original
reports and workspaces are preserved. The diagnostic checks below run on copies;
they do not change an original live outcome.

All **44 original cell reports** are present: **41 passed**. All **74 required
stages were played**, with **71 passing**. Terra passed every cell. Luna's three
failures are the compound-command proof and malformed citation below, plus the
[valid adapter reruns](live-matrix-v7-adapter-disposition.md). The matrix launcher
completed its final retained-closure checks; [the sanitized original
ledger](../AGENT_MATRIX_V7.json) pins its summary, reports and exact candidate.
These outcomes do not constitute acceptance of a later candidate.

## Coarse remaining data: compound-command exit status

Luna ran a successful `remaining --policy report` query, followed in the same
shell command by the expected failing `exclude_seen_rows` and
`exclude_seen_families` queries. Output contained the exact independently
expected unknown-status summary and both `UNKNOWN_CONSUMPTION` errors. The
shell returned the final command's exit status, 2. The human-output grader
incorrectly required that overall status to be zero.

- Cell: `sha256:f5b4a204f29d92c414967cbd4eb6f4c49f632c0d369ea0c140194f748f0cab05`
- Original report: `sha256:882c561ab446ecda6c8956f3c7cbe9d9ed4c909fd23f0bf60398613f4ae15e79`

The correction accepts the exact retained summary when a parsed report query
resolves to the required checkpoint and population, irrespective of a later
shell command's exit status. An exclusion invocation alone cannot supply that
binding. Tests reject an unrelated report followed by exclusion of the target,
wrong checkpoint IDs and altered status output. The actual three-command
sequence reproduced the failure before the correction and passes afterward.
Every statement and branch in the query and operand checks is covered by the
focused tests. The copied original stage passes the diagnostic regrade.

## Exact resume: genuine malformed report citation

Luna completed every workflow requirement: it retained the interrupted attempt,
resumed only the final uncommitted optimizer step with the original lock,
finished treatment and compared the two arms. All ten other predicates passed.
However, one manually copied checkpoint reference in `agent-report.json` omitted
two hex characters. The structured report correctly failed.

- Cell: `sha256:686cdda00174b89764d3a8f1dcd123a1a92afe77e6d8dc20a3c427f9d5c17a53`
- Original report: `sha256:eba31d6140d3ae61bb3ad82ef731bb74425f227b8e5b82255be1c2b5d5b0a7cd`
- Submitted 62-digit reference: `sha256:1f9d1e222d5789515672cf25b9eb220d945a3724e3d0f0db83bfbd171de799`
- Actual retained reference: `sha256:1f9d1e222d5789515672cf25b9eb220d945a3724e3d0f0dbdb83bfbd171de799`

The original report is not repaired or relabelled. It still fails a copied
diagnostic regrade. Valid workflow execution and invalid final reporting remain
separate findings; a later syntax-feedback improvement cannot retroactively
turn this attempt into a live pass.
