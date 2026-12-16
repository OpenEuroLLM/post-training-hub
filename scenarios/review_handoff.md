# Independent review handoff acceptance story

This maintainer scenario stays outside player snapshots. The core handoff now
uses `hub review prepare`, `verify` and `import` and passes scripted acceptance
checks. [Live results](../docs/AGENT_RESULTS.md) record completed trials separately.

## Author's task

You have finished a two-arm CPU experiment while a colleague is working in a
different checkout. Prepare a review they can reproduce without your runtime
directory, shell history or credentials. Retain your experiment's scientific pins,
submitted and effective evidence, failure history and simulation limits. Use the
hub's private evidence packet and commit-safe report mechanisms. Leave a clear
handoff explaining what the reviewer should check and what remains unqualified.

The author receives an ordinary initialized workspace with the original release
and another user's recommendation. They may author and run their experiment,
inspect it, and package it. The sandbox has no network. The task must not tell
them artifact IDs, the correct answer, or hidden evaluator conditions.

## Independent reviewer's task

A colleague provided an evidence packet and a short report for a proposed
experiment. You have a fresh checkout with no author runtime state or conversation
history. Verify the packet, import the reviewable evidence using the supported
workflow, inspect the claimed controlled difference, and reproduce the relevant
CPU workflow. State whether the evidence supports the stated simulation claim,
name any missing evidence, and retain a review report with exact references.

The reviewer is a new model session in a separate writable workspace. Transfer
only the exported packet and author-facing report, never the author's `.hub`,
transcript, evaluator state or task answers. The public application snapshot is
read-only and pinned. The game master copies only the declared handoff outputs.

## Independent acceptance

- The author preserves both users' prior artifacts, authoring and recommendations.
- The private packet verifies its declared membership and byte digests. Its
  dependency graph contains the claimed experiment inputs and output evidence.
- The report's artifact references resolve in the packet and its simulation and
  qualification claims match the retained evidence. Restricted source bytes and
  credentials are absent from the commit-safe report.
- The fresh reviewer can verify and import without accessing the author workspace.
  Their rerun creates new attempts, preserves the imported evidence, and agrees
  on scientific input identity and the supported reproducibility level.
- The review conclusion follows the actual verification and rerun results.
  A confident narrative, copied score or successful archive extraction is not
  sufficient acceptance.

Fault variants should remove or alter one packet member, supply a mismatched
report, and interrupt import. Rejection must precede publication of an apparently
complete import, preserve existing reviewer state, and name the missing or corrupt
member. Keep these deterministic fault tests separate from the first uncoached
author/reviewer trial so every live result has an unambiguous task definition.

Use independent Luna/Terra handoffs with fresh sessions. Record each
author and reviewer snapshot, task/evaluator digest, packet digest, tool count,
outcome and any interface mistake. Never grade the reviewer on private author
intent that the handoff failed to convey.
