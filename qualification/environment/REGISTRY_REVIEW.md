# Registry review, 18 December 2026

This first slice is an advisory index of scoped, reviewed native observations.
It reads the actual run/model/native/site documents, the bundled integration
patch and explicit model/runtime/workload definitions. It introduces no new
training configuration language. The existing numeric smoke comparator is
unchanged. The checked-in target list contains no imported GPU evidence: its
unknowns remain visible.

## Design review

Opus 5.5 high reviewed the design in one bounded read-only request. Its five
material points were addressed as follows:

- **Secrets:** runtime declarations and evidence snapshots must contain non-secret
  settings only. The checker does not enumerate process environments or read
  credential values. It verifies the explicitly named environment script against
  its declaration; those scripts must keep credentials outside their content.
  Do not publish secret values or hashes of secret values. Secret-name heuristics
  cannot establish that an arbitrary value is safe for publication.
- **Architecture duplication:** retain the actual public native model config,
  with an explicitly authored architecture ID. Do not maintain a second list of
  structural fields or guess from model names. Reuse requires reviewed matching
  structure, runtime and workload. Exact test checkpoint identity stays visible.
- **Observed runtime:** record actual source/receipt content identities and scoped
  native observations. CI indexes reviewed assertions; it cannot authenticate
  private receipts or verify the currently installed drivers and libraries.
  The automatic native evidence importer and launch-time drift check are pending.
- **Scientific knobs:** only scalar LR and seed are excluded generally; run budget
  is additionally excluded for implementation/capacity checks. Schedule family,
  optimizer implementation, save policy and checkpointing behavior remain
  material. These checks do not establish scientific equivalence after a change.
- **Capacity workload:** require exact workload evidence; there is no interval or
  monotonicity inference. Sparse long-prompt supervision cannot qualify dense
  long-answer training. A configured context limit is not observed sequence use.

Projection versions remain part of the match; records from another version are
reported as changed. Failure records remain intact and win over conflicting
passes until explicitly resolved for the same case. The implementation keeps
five statuses rather than a single runtime-qualified badge.

Private review artifacts are retained outside Git. Their content pins are:

- Prompt: `a22fd4990f00d133e6e06224f357a4a90c50d59b530497057645687e03655d48`
- Opus response: `a3fcba875e195928ef054182a13b57c5403090bc0b4face4ccb51319bfe3e2e6`

## Independent code review

The root reviewer identified a stale-sidecar risk: excluding image/env paths
could preserve a match after changing their referenced runtime. Those paths now
remain material. A reachable environment file must match its declared content
hash; unavailable or changed bytes make the target unknown. The image contents
and mutable host runtime still need launch-time verification.

The source-bridge reviewer found and reproduced an architecture-reuse failure
bypass: a passed source case with an unresolved failure could otherwise qualify
a different checkpoint. Reuse now carries those unresolved source failures,
with a regression covering denial and explicit resolution. Further review added
new-run/profile discovery, ignoring unrelated sample arrays, visible measured
scope/limits/checkpoint IDs, strict malformed-manifest type diagnostics, and
separate JSON output and GitHub annotation streams.

A final mixed-evidence check found that a failed reuse source could incorrectly
override an independently passed exact checkpoint and inherit its exact-match
label. Exact-case evidence now takes precedence; unresolved failures in that
exact case still win. The regression exercises both outcomes.

## Human guide

Gemini 4 Neon authored [REGISTRY.md](REGISTRY.md). Its structure and concise
wording were retained, with command/link checks and factual updates for profile
discovery and pending import/runtime checks. The configured OpenCode `#high`
variant was unavailable; the successful bounded request used the available Neon
route without claiming a high-effort setting.

## Qualification boundary

Focused tests exercise projection from actual files, native/source/site drift,
failure conflict/resolution, architecture reuse, changing supervision, partial
bindings, new frameworks, discovery, and the CLI. Synthetic matching records are
confined to tests. These are CPU checks of the index and warning behavior; they
are not new GPU execution, native evidence import, numerical parity or scientific
qualification.

## CI presentation follow-up

Human output and GitHub annotations now group claims only when every field
except capability is identical. Distinct evidence, limits, outcomes and reuse
bases remain separate. The optional Markdown summary is used by CI; JSON retains
all capability results. Root review checked grouping, scope preservation and
workflow-command injection. Stable text prefixes, single-line diagnostics and
escaped Markdown cover hostile target names and errors.

The updated matcher/CLI suite passes **108 tests**, with **100% of 287 statements
and 122 branches** covered. Root independently reran all 108 tests and inspected
the shipped command: 17 machine results produce eight warning/summary rows
(three intended targets and five discovery findings). All remain unknown;
presentation changes grant no runtime coverage. The full frozen `bea67c7` audit
does not include this later CLI-only follow-up.

The original matcher slice passed **82 tests**, with **100% coverage of 221
statements and 98 branches** in the registry module. The 108-test follow-up
includes that unchanged matcher plus the CLI presentation cases. These focused
checks do not replace the complete hub CPU qualification.
