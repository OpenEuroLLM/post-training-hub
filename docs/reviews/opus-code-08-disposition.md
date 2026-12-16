# Review 08 dispositions

The original review remains unchanged in `opus-code-08.md`. These corrections do
not retroactively turn it into approval; the corrected candidate needs its own
tests and independent review. Source/reporting details are in
`opus-code-08-source-disposition.md`.

- **F1, reversed paired deltas:** confirmed. Reports derive direction from arm
  bindings while retaining the original stored argument order. Legacy evidence
  without those bindings says right-minus-left. Tests reverse actual CLI inputs
  and check both delta and confidence interval signs.
- **F2, combined preparation/selection changes:** confirmed. `same_canonical`
  fixes preparation, scan scope, weights and canonicalization. It is explicitly
  a selection-recipe comparison: judge and chosen threshold may vary together
  because judges need not share calibrated score scales. Threshold-only studies
  remain useful. Plans expose `varied_controls` rather than hiding the choices.
- **F3, mapping changes:** an intentional scope decision. `same_source` permits
  canonicalizer/mapping and cleaner corrections before judging, with source pins
  and downstream choices fixed. The spec names this explicitly.
- **F4, judge comparisons over selected mixes:** documented limitation. Compare
  leaf selections before composing results; no extra orchestration layer added.
- **F5, repeated subjects in rankings:** exact protocol panels are separate.
  Duplicate subject evaluations within a panel produce explicit unavailable
  rankings, preserving individual observations and requesting an explicit cohort.
- **F6, adapter-provided field maps:** retained trust boundary. Native bytes,
  mappings and neutral settings must agree; this cannot authenticate which field
  an external engine actually consumes. New framework qualification must test its
  own mapping against the consumer, as the flat/nested fixtures do. No trusted
  producer attestation is claimed.

Gemini's live walkthrough additionally exposed source-stage authoring changes
that evaded the metadata-only-treatment guard. Omitting versus spelling default
cleaning, and equivalent source-path spellings, now reject as no treatment while
real cleaning changes remain supported. Its output refinements distinguish
observational repair from controlled-arm repair, show failed doctor probe paths,
and label Git outcomes separately from local proposals.

An independent adversarial user test then found a separate input-validation gap:
new immutable imported locks could claim forbidden population controls or use
final-training selections scanned against a different suite. Actual CPU workers,
comparisons, portable packets and reruns accepted those locks. This was not forged
generation evidence. New schema-2 locks now rederive their experiment controls
at launch, comparison and review, and retain both arms' dependencies for portable
verification. Schema-1 evidence retains its original reader contract.

Readiness remains pending the complete corrected-candidate offline qualification,
final independent review, and all 44 live matrix cells with Luna and Terra.
