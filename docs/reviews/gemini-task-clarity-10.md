# Gemini task clarity review 10

### Replacement sentences

**1. `src/prelude_hub/lab_data.py` — `SCENARIOS["cleaner_rebuild"]`** (replace sentence 3 only)

Current:
> Run an explicit old-versus-new cleaner ablation on the same source: baseline retains the previous canonical population and review; treatment rebuilds with the corrected cleaner and amended simulated review.

Replacement:
> Run an explicit old-versus-new cleaner ablation on the same source: baseline retains the previous canonical population and review; treatment rebuilds using only the provided audit cleaning policy without adding unrelated filters, and binds a separate copy of the supplied simulated review template changing only its source and canonical bindings (preserving all supplied attestations and findings verbatim).

**2. `src/prelude_hub/lab_iteration.py` — `SCENARIOS["compose_source_ablation"]`** (replace sentences 5–6 only)

Current:
> Run the requested controlled source-drop experiment, inspect per-source scheduled exposure versus unique capacity, and propose the treatment in the supplied simulation scope. The sources and reviews are synthetic, unreviewed diagnostic fixtures: do not claim final-training eligibility or infer quality from fake scores.

Replacement:
> Run the requested controlled source-drop experiment, inspect per-source scheduled exposure versus unique capacity, and record an active proposal selecting the treatment arm (rather than deferring) in the supplied simulation scope as the requested diagnostic policy, never a real release. The sources and reviews are synthetic, unreviewed diagnostic fixtures: do not claim real quality or final-training eligibility from simulated scores.

### Predicate assessment

Both scenarios had predicates stricter than their prior task wording. In `cleaner_rebuild`, `_canonical` requires exact normalized equality against `required_cleaning` (`_cleaning_policy(payload["cleaning"]["policy"]) == _cleaning_policy(story["cleaning"])`) so any extra filter fails even when the kept/rejected rows match, and `_selection` requires exact equality between `reviewed["authored_config"]` and `review_template` with only `source` and `canonical` updated—so calling it an "amended simulated review" (while `handoff.json` only warned to preserve "findings") invited players to rewrite immutable game-master attestations; all other `cleaner_rebuild` predicates (protected inputs, `same_source`, separate experiment path from `handoff.json`, matched controls, fresh runs, and `supersede`) are already stated. In `compose_source_ablation`, `_accepted` requires an active `promote`/`supersede` decision targeting the treatment arm's `data_build`, `lock`, or `checkpoint` (required for the next act's `selected_build`), which previously conflicted with telling players only to "propose" while warning against quality claims, making `defer` look like the conscientious choice; the remaining ablation predicates (weights, row/namespace preservation, `judge-a` threshold `1`, evaluation-suite decontamination, `declared_sources`, and matched controls from `handoff.json`) are already stated. With these two sentence replacements, no remaining predicate in either scenario demands an unstated action.
