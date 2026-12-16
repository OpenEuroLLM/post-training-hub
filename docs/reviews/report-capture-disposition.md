# Report capture implementation disposition

The delivery audit found four schemas missing from the report requirements;
these were CPU-testable implementation gaps, not GPU measurement limitations.

- R07: optional exact scan evidence is rederived from immutable canonical and
  suite inputs during review and export. Complete match/coverage and malformed
  input tests include a rehashed forgery rejected before packet publication.
- R11: raw per-step loss accounting binds committed supervised labels, ordered
  timezone-aware clocks and no smoothing. Old v1 curves keep unknown raw fields.
- R14: protocol v2 retains bounded immutable source pins and ordered few-shot
  rows. Source digests are rederived; source or order changes cannot be hidden
  from controlled comparisons. A small optional preset produces synthetic facts.
- R21: actual CPU BPE capture retains requested length units, fixed-token/needle
  controls, generation facts and unsupported attempts. Generator seeds remain
  separate from decoding seeds. Model context qualification remains unavailable.

Reports use schema 3 while preserving exact v1/v2 readers and original fixture
bytes. New exports from old receipts do not invent the new observations. Full
private-packet handoffs reproduce report bytes in empty reviewer workspaces.
The sandbox report story exercises the new captures, including failed/rejected
attempts and private-text canaries.

Focused results before full frozen qualification: 46 scan tests, 153 training
tests plus two curve-report handoffs, 98 context/provenance checks, and ten
retained-corpus compatibility cases passed. The two report-oracle sandbox
regressions passed after all report hooks were integrated. A mixed-source
broad harness run is preserved as diagnostic evidence only. Full frozen
qualification and the fresh live matrix remain independent gates.

The Opus14 snapshot precedes three small independently tested follow-ups:
malformed scan-sidecar rejection, explicit rejection of context-generator
requests under protocol v1, and separate generator/decoding seeds. Review
dispositions must identify this difference rather than imply an exact-head
approval.

## Opus15 follow-up and provisional contract boundary

[Opus15](opus-code-15.md) reviewed the scientific implementation represented by
`ae537c2` and found B1 and S1–S3 resolved, with no new blocker in its source review.
The original response is retained unchanged. The reviewer did not run tests;
its verdict recommends proceeding to qualification, not a claim that the frozen
suite or live Luna/Terra matrix passed. Those remain separate acceptance gates.

Context capture v1 becomes a supported reference contract with the tokenizer and
separate generation/decoding seed semantics defined at `ae537c2`. The earlier
Opus14/`2fdf23d` captures were produced during development of this unreleased
contract. They remain diagnostic evidence for their exact source snapshots and
must be read with those snapshots; they are not accepted historical captures
under the delivered contract. No completed live acceptance matrix relied on
them. This boundary does not narrow the existing compatibility commitment:
retained report schemas 1 and 2 and their original synthetic corpora remain
supported and are tested without rewriting their bytes. Subsequent changes to
supported context semantics require explicit versioning and compatibility tests.

The exact target-content exclusion is intentionally limited to identical prompt
and reference pairs. It does not claim semantic leakage detection. Fixed-token
and needle generators require zero demonstrations in protocol v2 because adding
demonstrations changes their token positions; the current rejection is correct,
although its wording could explain that condition more directly.

A subsequent independent probe established that Opus15's malformed-sidecar note
is reachable from a report rooted at a frozen lock with no evaluation. A rehashed
annotation with empty rows and no sidecar kind raises `KeyError` before the capture
validator. A correctly shaped decontamination sidecar with forged capture coverage
is rejected as `SCAN_EVIDENCE`. However, relabelling that sidecar as `dedup` skips
capture validation: the lock report exports mislabeled observation rows and omits
the invalid scan capture. Evaluation/comparison reports already validate every
captured annotation before rendering. This newly reproduced lock-only gap is
separate from Opus15's original source verdict; it was not fixed by that review.

The follow-up correction validates every present scan capture before consulting
its claimed sidecar kind and performs that validation before ordinary observation
rendering. Four full report regressions use an unrun frozen lock and rehashed
annotations: absent sidecar, missing kind, disguised kind and forged coverage.
Before the correction, the first two crashed and the disguised capture was
accepted; the ordinary forged coverage was already rejected. Afterward all four
fail with actionable `SCAN_EVIDENCE` and publish no report directory. Historical
non-scan annotations and decontamination annotations without the optional capture
retain their existing behavior. All 50 focused scan tests pass, covering all
98 statements and 26 branches. The ten historical compatibility cases and an
independent report-packet handoff also pass, preserving original report bytes.
Full frozen qualification and fresh live acceptance remain required for the
corrected candidate.


## Opus16 confirmation

[Opus16](opus-code-16.md) reviewed the source exactly at `d5c4bb0`. It confirms the
lock-only correction closes the bypass and found no confirmed bug or regression
in this delta. It explicitly corrects the original Opus15 characterization: the
relabelled capture was reachable and failed open, rather than merely producing
an unactionable error. The original Opus15 and Opus16 responses remain intact.

The reviewer confirmed that valid capture output and legacy annotation behavior
are unchanged by the validation order. It did not execute tests or review the
documentation delta. The reported 50-test scan result and compatibility checks
remain implementation validation, not tests run by Opus. Its verdict supports
proceeding to full frozen qualification and fresh Luna/Terra acceptance; it does
not establish either gate has passed. Malformed legacy annotations without a
capture still fail with ordinary Python errors, and legacy observation rows are
reported as retained observations rather than independently rederived facts.
