# Gemini handoff path review 14

### Recommendation

**Clarify the exact handoff output paths** in `SCENARIOS["release_collaboration_handoff"]` and the `privacy` line of `_handoff` in `src/prelude_hub/lab_iteration.py`. Keep `review-packets/{source,framework,recipe}` as the required paths and keep grader path checking and verification unchanged.

---

### Exact minimal wording change

In `src/prelude_hub/lab_iteration.py`:

**1. `SCENARIOS["release_collaboration_handoff"]` (line 18)** — replace only these sentences:

- **Current:**
  > Prepare a separate private review packet for EACH listed comparison under its named directory, and copy their compact review reports into the supplied public summaries directory. Verify the packets and summaries. Export the release scope's complete report tables, binding all packets; keep raw source text and traces private.

- **Proposed:**
  > Prepare a separate private review packet for EACH listed comparison at its exact workspace-relative path in handoff.json (review-packets/source, review-packets/framework, review-packets/recipe; already gitignored), and copy their compact review reports to review-summaries/<name>.json. Verify the packets and summaries. Export the release scope's complete report tables to report-tables/, binding all packets; keep raw source text and traces private.

**2. `_handoff` (line 90)** — tighten the `privacy` note in `handoff.json`:

- **Current:**
  > `privacy="Private sample text and full packets must not enter Git."`

- **Proposed:**
  > `privacy="Private sample text and full packets must not enter Git; review-packets/ is already gitignored."`

---

### Why this is the right correction

- **Why the original wording caused the miss:** The prompt names exact paths for `review-proposal.md`, `.hub/review-reader`, and `.hub/git-reader-result.json`, but refers to the packets only as *"under its named directory"* (and summaries as *"the supplied public summaries directory"*, which does not pre-exist). Combined with strong privacy warnings, `.hub/colleague-packet` already present under `.hub/`, and other private paths placed in `.hub/`, a cautious player can read *"under its named directory"* as meaning `<private-dir>/{source,framework,recipe}` and tuck `review-packets/` inside `.hub/` to keep it out of Git. Stating the exact workspace-relative paths—matching `review-packet/` in `CORE_SCENARIOS["review_author"]` and `report-tables/` in `CORE_SCENARIOS["report_export"]` (`src/prelude_hub/agent_lab.py:47,50`)—and noting that `review-packets/` is already gitignored removes both the ambiguity and the privacy anxiety in one edit.
- **Why not switch defaults to `.hub/review-packets/...`:**
  1. `.hub/` is the hub's runtime state directory, whereas review packets are external handoff deliverables (already top-level `review-packet/` in `review_author`/`review_reviewer` and top-level `review-packets/` in `.gitignore` at `lab_iteration.py:52`).
  2. Placing packets inside `.hub/` directly collides with `transcript_flags`'s `direct_state_write` guard (`src/prelude_hub/agent_lab.py:523`), which flags shell commands like `cp` touching `.hub/`—the exact operation players use to copy `review.json` into `review-summaries/<name>.json`.
- **Why not relax grader path acceptance:** `handoff.json` defines an explicit delivery contract consumed by downstream verification, report binding, and `review-proposal.md`. Broadening path acceptance would weaken that contract and add path-discovery heuristics (plus interact poorly with `direct_state_write` for `.hub/` paths) instead of fixing the one ambiguous sentence that caused the miss.
