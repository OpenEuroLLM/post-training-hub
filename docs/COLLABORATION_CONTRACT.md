# Collaboration and review evidence contract

This reference separates authored changes, retained execution evidence and live
discussion. GitHub issues own the research question and live task status; PRs
own the proposed change and review. Git owns the authored configuration and a
compact, pinned result report. Artifact storage retains the larger dependency
closure needed to inspect and reproduce that result. A comment or CI link alone
is not a durable experiment record.

## From question to a reviewable change

1. Open an experiment or component issue. State the question, affected model
   home, intended outcome and unresolved choices. Work on a branch or worktree;
   give each independent question its own experiment/report directory.
2. Author the change. Scientific choices belong in the experiment, recipe or
   adapter; cluster paths and scheduler bindings belong in the execution site.
   A scientific change creates new locks and a controlled baseline/treatment
   comparison. Preserve prior runs, failures and recommendations.
3. Run focused contract and impact tests, then `make check`. Changes to commands,
   hints or recovery behavior also replay relevant agent scenarios in fresh
   sessions. Retain scenario/evaluator/application pins and independent outcome
   checks; an agent's success message is not the test result.
4. Prepare a compact report under
   `models/<line>/<release>/reports/<experiment>/`. Commit its sanitized pins
   with the authored change. Keep large traces, source bytes and the portable
   experiment evidence packet in retained storage outside Git. Choose the storage owner,
   retention policy and reviewer read access before requesting review.
5. Open the PR with the issue, committed report, packet digest, retained location
   and validation outcomes. The independent reviewer refreshes the current
   issue/PR, head/base, discussion, CI and dependencies before using a fresh
   checkout and separate state directory to verify the packet and reproduce
   the stated claim.
6. Record the review outcome on the PR. Accepted changes merge through normal
   Git review; a model recommendation remains a separate, scoped decision with
   evidence and its expected prior decision. Link the merged report from the
   issue and retain its evidence for the declared lifetime.

No command in this local reference publishes an issue, PR, remote artifact or
model. Local preparation and import do not establish remote availability.

## Author and reviewer command boundary

The author can use a laptop, CPU development node or HPC checkout. Keep authored
work on its own branch/worktree; use a suitable CPU allocation for checks on an
HPC system rather than running workers on a busy login node. `make check` and
the focused tests need no GPU. Bind an experiment to `local` or `slurm-shim`
for CPU reference work. Real cluster execution requires a separately qualified
adapter/backend and site configuration; the reference never submits real jobs.

Commit the implementation and authored scientific configuration before freezing.
Then freeze and run from that code with the locked environment and explicit site
binding. The later report commit records the result without changing the
scientific Python/dependency digest. If implementation or scientific inputs
change after execution, produce new locks and evidence; do not rewrite the old
code pin to the new PR head.

For an experiment with an eligible comparison, the local handoff is:

```sh
uv run hub --workspace /path/to/author-campaign review prepare COMPARISON --output /retained/private/packet
uv run hub review verify /retained/private/packet
```

`COMPARISON` is the full artifact ID or a supported typed prefix. The output
contains `packet.json`, a sanitized `review.json`, and the complete dependency
closure under `objects/<digest>/`. The packet is classified
`PRIVATE_NOT_CLEARED_FOR_REDISTRIBUTION`: it includes raw source and runtime
evidence. Copy only `review.json` into the report directory in Git, beside a
short authored `report.md` explaining the outcome, limitations, retention owner,
read access and reproduction. Large/private artifacts stay in retained storage.

The author commits the report and, when authorized, pushes the branch and opens
the PR using the repository's normal GitHub workflow. These are user operations,
not side effects of `hub review`.

The independent reviewer uses a fresh checkout of the current PR head, installs
from its lock, and supplies their own readable retained packet location:

```sh
uv sync --locked --group dev
uv run hub review verify /readable/private/packet --report models/LINE/RELEASE/reports/EXPERIMENT/review.json
uv run hub review import /readable/private/packet --workspace /tmp/reviewer-campaign
```

`--report` binds verification to the committed sanitized pins. Import verifies
before copying objects into the reviewer's separate artifact state; it does not
copy the author's mutable recommendation pointers. Follow the report's `rerun`
instructions to run its imported locks with a local or Slurm shim site. Check
that the report's code and dependency digests match the intended checkout
before reproducing. `--json` may appear anywhere for machine-readable results.

These commands package experiments, not arbitrary component PRs. For a
component-only change, commit `report.md` with the code/dependency pins,
executed commands and outcomes, impact tests, and any consumer or agent evidence
digests/locations. The reviewer reruns those checks in their fresh checkout.
Do not fabricate a comparison or launch training just to obtain a packet.

The Python APIs behind the commands are `prepare_review(hub, comparison_ref,
output)`, `verify_review(packet, report=None)` and `import_review(hub, packet)`
in `review.py`. Verification reconstructs the sanitized experiment report from
the retained artifact closure and checks its packet binding. Location/access
descriptors are operator declarations; they do not prove successful retrieval.

`verified: true` means retained bytes and cross-artifact claims are internally
consistent. Both the compact report and verification response state
`verification_scope: retained_bytes_and_claims_consistency` and
`producer_authenticated: false`. This local store does not authenticate the
producer or prove that claimed execution occurred. Someone able to construct a
self-consistent root bundle and run receipt can fabricate generations and scores;
hashes and replayed repairs cannot establish their origin. Review the producer's
trust and independently reproduce the claimed result where needed. No signature
or trusted execution attestation is implied.

## Choose evidence that matches the claim

| Change | Evidence required for its claim |
|---|---|
| Documentation, refactor or component change preserving scientific behavior | Exact code and dependency pins, executed test results, affected-interface checks and relevant agent scenarios. Explain why scientific outputs remain equivalent. Training is not required merely because code changed. |
| Cleaner, selection, supervision, trainer, evaluator, judge or scorer change affecting scientific behavior | Contract tests plus a newly frozen controlled paired experiment. Retain both arm locks, starting-state/ancestry evidence, actual exposure budgets, complete runtime receipts and an eligible comparison. |
| Execution site or storage adapter change | Interface tests plus qualification on the intended site/store. Preserve scientific identity across site bindings. Local CPU or POSIX tests cannot qualify a different remote system. |
| Failure, rejected hypothesis or inconclusive result | Preserve the failing attempt and exact reproduction, explain the limitation, and record retain/defer/blocked as appropriate. A useful report does not require promotion. |

CPU simulation remains visible in reports and all descendant artifacts. A
successful shim run establishes workflow behavior; it cannot establish model
quality, GPU compatibility or remote storage durability.

Source-row freshness is scoped to the declared dataset revision and identity
scheme. Changing a revision creates a distinct source identity; it does not
prove that the content is new. Use the versioned structural family policy for
content reuse. Changing key policies or switching between sampled-file and
declared namespace forms for the same dataset revision is ambiguous until the
retained identities are made consistent. Old checkpoint IDs are never silently
remapped.

New dataset proposals also carry the generated component/license and
representative quality review described in
[DATASET_ADMISSION_CONTRACT.md](DATASET_ADMISSION_CONTRACT.md). An admission
artifact is tied to exact source/canonical IDs. Its policy eligibility travels
with selected-data evidence; a license exception permits only an experiment,
and merging a report cannot convert it into final-training eligibility.

## Retention and storage qualification

Select storage for the evidence's access rules, required lifetime and size.
Retain the portable packet's full artifact dependency closure, not only a
comparison summary or the final checkpoint. Source samples, preparation and
runtime receipts, raw evaluation attempts, checkpoint ancestry and decisions
must remain available where the claim depends on them. Credentials and signed
temporary URLs are not durable locations and never belong in committed reports.

| Storage choice | What the reference can establish | What the owner must establish |
|---|---|---|
| Retained local POSIX directory | Local packet byte/dependency verification and import into another local state directory | Backup, access for the named reviewer, retention lifetime and restore on the actual shared mount; atomic rename/fsync/flock behavior is site-specific. |
| Internal artifact store | A declared immutable location and the packet/content digests | Authenticated retrieval, immutable version identity, complete transfer and restore, read access, retention owner and policy. A descriptor does not implement a transport adapter. |
| Optional Hugging Face repository | An exact repository, full immutable revision and subdirectory descriptor | Permission to retain those artifacts there, reviewer access at that revision, and retrieval/restore verification. Mutable branches/tags do not pin evidence. No access is inferred from a public repository name. |

The author records the retention owner and policy; the reviewer demonstrates
read access with their own approved environment. If evidence is unavailable,
the review records that limitation and cannot certify its dependent claim.
Storage transport can be replaced behind this boundary as long as it returns
the pinned packet and preserves verification. The current remote descriptors
are location declarations, not qualified upload/download implementations.

Keep accepted packets and the pinned code/environment for the report's declared
lifetime. Superseding a recommendation does not delete its history or change
earlier report pins. Before retiring storage, restore a representative accepted
packet into separate state, verify it, and update the retained location while
preserving content identity. There is no automatic garbage collection.

### Optional location metadata

The committed copy of review.json may add a locations list. Omit it or use an
empty list for a local-only handoff. Content verification checks the retained
packet, while these declarations provide retrieval and ownership context.
Verification validates descriptor syntax and returns locations_verified: false
because it performs no network or access check.

An optional Hugging Face declaration has this shape:

```json
{
  "locations": [{
    "backend": "huggingface",
    "repo": "organization/evidence",
    "revision": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    "subdir": "packets/prelude-v2/experiment",
    "retention_owner": "model-evidence-team",
    "retention": "Through the declared release archival lifetime",
    "access": "Restricted; named reviewers need read access"
  }]
}
```

This is a syntax example, not a claim that the repository or access exists.
Use the actual full lowercase 40-hex revision and a normalized relative
subdirectory. Branches such as main and tags are rejected.

An internal-store entry instead uses backend: internal, uri and version, with
the same retention_owner, retention and access fields. Its version must equal
the report's full packet_id SHA-256 identity. Accepted URI schemes are https,
internal, artifact, s3, gs and az, all with a host. URIs reject credentials,
whitespace, backslashes, query strings and fragments. Unknown fields fail.
Descriptor validation never replaces the reviewer's independent read/restore
check and does not upload or fetch anything.

## Independent review and later reproduction

The reviewer starts from the PR's current commit and the committed report,
not the author's mutable work directory. Verify code/dependency pins and the
packet digest, import into a separate state directory, then recursively verify
the roots needed by the claim. Inspect runtime-effective settings and failures,
not just submitted configuration. Reproduce at the level claimed by the report:
byte verification, selected-data replay, CPU preparation, full-state resume or
a separately qualified real execution.

A reviewer records the exact head commit, packet digest, commands, outcomes and
limitations in their review. Re-review after a material change uses the new
head and evidence; keep the earlier review history. A merge does not rewrite
execution pins to the merge commit, rerun training, or promote a model. New
recommendations use the ordinary compare-and-swap decision history for the
correct model line, release and task.

Component review follows the same handoff: the reviewer checks the pinned test
evidence and reruns the relevant tests. Only a component that changes scientific
behavior needs the controlled experiment evidence described above. Shared
components can have several affected model homes; state those homes explicitly
without copying large evidence into every directory.

See [SPEC.md](SPEC.md) for artifact and evidence invariants,
[OPERATIONS.md](OPERATIONS.md) for concurrency and compatibility, and
[ADAPTERS.md](ADAPTERS.md) for framework and execution boundaries.
