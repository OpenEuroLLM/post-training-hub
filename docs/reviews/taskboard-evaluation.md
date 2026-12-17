# Taskboard evaluation integration review

17 December 2026. The source is the open [Taskboard #464 discussion](https://github.com/OpenEuroLLM/Taskboard/issues/464),
refreshed at implementation time. The original tournament and Jonathan's
incumbent/floor/efficiency proposals remain distinct calibration profiles.

## Independent correctness review

Opus 5.5 high reviewed the actual selection/subset/sample/native-route source and
tests, then reviewed the fixes and native/sampled composition. It confirmed the
paired question arithmetic, benchmark weighting, discrete budget mean,
incumbent invariance, exact-population matching and fail-closed release scope.
Its initial verdict withheld approval; that failed review is preserved.

| Finding | Disposition |
|---|---|
| Native protocol/population labels could conceal different settings | Derive identities from retained task/data/sampling/metric controls. Declared labels remain evidence only. |
| Tiny constant differences could produce zero-SE wins without an explicit policy choice | Require declared minimum question count and practical margins. Development profiles use eight questions; thresholds still need calibration. |
| A failed job could disappear and leave a completed tournament | Distinguish missing/broken evidence from a verified failed gate. Evidence failures suppress completion, winner and promotion. |
| Generation-to-grade chain and grader identity were incomplete | Verify receipt/input hashes, retain exact grader/source identities and independently rederive native reports. |
| Real candidates could lack content hashes; simulations could mix | Require real item hashes and uniform simulation status. |
| Sanity floors, implicit family identities and lower-is-better budget scores | Correct role whitelist, require declared families for caps, reject incompatible budget direction. |
| Native/sample route composition was missing | Add a separate composition command preserving each component's protocol/population and evidence. |
| Task-local Python loaded with `!function` was not pinned | Preserve function tags in typed protocol encoding; pin every bounded task-local resource. Changed, extra, missing, symlinked or cached bytecode files block reuse. |

The follow-up accepted all previous selection fixes and composition, conditional
on closing the task-local-code gap. The pinned integration closes it and includes
a real CPU native task with a custom scoring hook. Targeted follow-up accepted
the fixes in code; the tag/resource regressions pass and the qualifier source
hash matches the committed module. It separately recorded conservative limits:
no multiple-comparison correction, question independence assumptions, explicit
zero practical margins permitting small constant improvements, and promotion by
mean slot points even when another slot has a decisive loss. Hard floors express
regressions that must block promotion. None of these checks authenticates a
fabricated producer history or qualifies a release policy.

## Human documentation

Gemini 4 Neon high rewrote the evaluation walkthrough and policy README. Its
three-step quickstart, status tables and concise operational language were
accepted. Detailed statistical/receipt caveats stay in domain documentation;
high-level guides explain how to run a round and what to retain for review.

## Executed evidence

- Native sampled preparation, real Math-Verify CLI grading/reporting, candidate
  export and selection passed with simulated inference and a hand-authored
  paired-score oracle. Simulation remains visible.
- Real bounded source acquisition parsed 2 AIME rows, 24 PolyMath rows across six
  languages/two tiers, and 20 MMLU-ProX-Lite rows across ten languages. GPQA's
  unauthenticated gated-access failure remains explicit; no full corpus was read.
- Actual LUMI vLLM generated four real MATH500 answers. CPU Math-Verify graded
  the retained outputs with the original case/receipt unchanged. Two answers
  truncated at the 512-token probe cap. This is a harness sanity probe, not model
  quality, historical training provenance or release approval.

The integration manifest links the exact patched source, focused qualification
and retained public ledgers. Full model/dataset traces remain outside Git.

## Translation follow-up

Opus reviewed the WMT24++ mapping and found gaps in role enforcement, requested
mode labeling and qualifier assertions. The fixes validate retained roles at
generation/report boundaries, preserve reversed references as sanity-only, bind
mode to the actual requested template settings, and identify the metric as mean
sentence chrF++ with its SacreBLEU signature. The qualifier now verifies source
revision/bytes, exact cohorts, window counts and excluded IDs, and demonstrates
that a reversed diagnostic cannot enter selection. The follow-up accepted these
fixes, conditional on checking effective template kwargs; a regression confirms
the suite overrides conflicting case settings in the retained requests.

Real bounded WMT24++ acquisition retained 12 rows across German, Finnish and
French in both directions. The official source is English-to-X; reversed
references are explicitly derived diagnostics. Actual CPU grading, reports,
candidate export and paired selection passed against direct SacreBLEU calls,
with synthetic inference permanently marked. The full 15-locale cohort and a
curated reverse benchmark remain explicit decisions.

## mAIME follow-up

Opus 5.5 high reviewed the bounded Danish/Finnish mapping and required the
qualification to pin the exact observed subset population and the quarantine
to bind source content, revision and reason. These fixes are implemented, with
regressions for fixture substitution, malformed exclusion keys, changed questions,
unobserved exclusions, language-answer disagreement and exam-ID mismatch. The
follow-up accepted the code and requested a scope wording correction, which was
applied: language/exam subsets are ranked independently, and 2026 Danish exam I
additionally excludes `da/0`. No cross-language paired claim is made.

The source problem mixes km and mil; its original text is retained privately and
never repaired in place. Sixteen actual source rows passed native Math-Verify,
reporting, candidate export and paired selection with constructed synthetic
answers. The first-four-row qualification window favors easier problems. The
reproducible source population and acquisition command are retained in the eval
integration. This qualifies bounded plumbing, not the full official benchmark.

## Multilingual instruction following and final-answer language

Opus 5.5 high initially withheld approval of the instruction route. Follow-up
reviews required endpoint controls, complete Python/NLP runtime pins, official
entrypoint parity, consistent parser/thinking settings, and hashing the exact
bytes parsed by language annotation. These fixes are implemented. The last review
conditionally accepted the bounded design and bootstrap omission, then found an
undeclared-mode edge case: an unclosed `<think>` block could reach language
classification. The fix abstains with `missing_final_answer`; regressions also
exercise case-level thinking flags and reject nonpositive sample counts.

The final conditions were checked against the retained evidence:

- Actual bounded source acquisition uses revision-verified language filters,
  reading 12 rows per language. The prepared cohorts have 50 Multi-IF
  conversations across English/French/Spanish/Italian/Portuguese and 30 M-IFEval
  prompts across English/French/Spanish. A French source conversation missing
  T3 remains an explicit structural exclusion.
- Production HTTP generation, offline official grading, candidate export and
  paired selection passed with synthetic endpoint responses. An actual HTTP503
  response suppresses comparison completion. Both authored hub policies produce
  the expected complete tie. Grading receipts and outputs remain hash-bound in
  exported evidence.
- Four varied response fixtures reproduce the reviewed golden for 720
  turn-response cases through official DataFrame/file entrypoints. Production
  grading repeats strict per-instruction parity on every run. Multi-IF's unused
  aggregate bootstrap is omitted because it rejects one-item language cohorts;
  official strict checks are unchanged and paired uncertainty belongs to the
  selection command. The singleton qualifier also exercises the production
  generation → grading → export path with one conversation per language.
- Actual language annotation runs against native sampled candidates and verified
  request/generation/problem bytes, without mocking candidate export. It checks
  12 translation reference answers and 256 constructed numeric completions;
  all numeric outputs abstain. The sampled producer stores raw vLLM completion
  text and resolved `chat_template_kwargs` in requests, which are the views this
  adapter consumes. Parser-separated HTTP instruction output is a separate route.

The focused suite passes with full statement/branch coverage on the selected
integration modules; exact counts and reproducible ledgers are in the manifest.
The final Opus verdict remains a conditional review whose listed conditions were
independently checked, not a claim that the reviewer executed those tests.
Gemini 4 Neon high rewrote both human guides; its three-step instruction workflow
and separate site-maintainer setup were accepted.

Limits remain explicit: served checkpoint bytes are declared rather than proven;
the grader pin does not capture external native shared libraries; T1/T2 use the
complete-three-turn cohort; supported thinking/parser combinations are narrow;
official aggregate CIs are not reproduced. Language ID is uncalibrated,
diagnostic-only, and omits unsupported Serbian. Set thinking behavior explicitly
for new sampled runs: an unspecified template default cannot establish intended
mode. No new instruction-route GPU, cross-container or release qualification is
claimed.

## Independent checkpoint identity across routes

A later independent-run design review reproduced a composition bug: two disjoint
exports with the same candidate label but different checkpoint identities were
accepted. The original failing inputs and result remain in
`qualification/model-identity-original-failure-20261217.json` in the integration.
The correction belongs to the evaluator: local producers bind a complete HF
inference artifact at run boundaries, carry its identity through receipts and
exports, and require every combined component to match. Endpoint declarations
remain distinct from checked local files and never become runtime proof.

The independent reviewer found and verified fixes for access-time changes caused
by hashing itself and native model arguments that could select unpinned GGUF,
subfolder or config bytes. Its 36 adversarial checks and 174 existing producer
checks passed on unchanged source. Relocated files with different filesystem
timestamps keep their identity; changed config, tokenizer or weights do not.
The final focused suite passed 313 tests with 100% of 1,673 statements and 506
branches across the selected integration modules.

Actual tiny-model native CPU inference and bounded mAIME, translation and official
Multi-IF grading passed together, with sampled/HTTP inference explicitly shimmed.
Their exports compose under one retained model identity. Missing, conflicting
and tampered identities are refused; old exports stay inspectable but cannot
compose without their original pin. Downstream CPU grading/export uses small
receipts and does not reopen the model weights.

The contract identifies the entire export directory, including sidecars. Use a
dedicated inference export, retain its complete contents across clusters, and
keep runtime logs outside it. This is conservative byte identity, not weight-only
semantic equivalence or a claim that an endpoint loaded the declared model.
