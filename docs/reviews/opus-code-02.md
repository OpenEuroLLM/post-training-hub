# Review round 3: `6144964` against NORTH_STAR, SPEC and opus-code-01 (Opus 5.5)

**Verdict:** not ready to qualify yet. Most of the round-2 fixes hold up in the code. The blocking problems are now concentrated in `agent_lab.py`, plus two core paths that still produce false "verified" or misattributed evidence.

This review comes from reading the code only. I had no Bash, Write or ExitPlanMode in this session, so I didn't run the tests and didn't write the plan file.

## Verified fixed (not repeated below)

These match your summary:
- **Exposure budgets:** `service.py:233-261`.
- **Controlled comparison:** `:539-672`.
- **Start state and retry:** `:365-387`, `:503-514`.
- **Safe init:** `:782-850`.
- **Incomplete runs:** `:418-438`.
- **Evaluation failure keeps the checkpoint:** `:470-492`.
- **Durable RL artifact:** `:871-885`.
- **Template binding:** `:300-306`.
- **Slurm shim runs the rendered script:** `execution.py:312-317`.
- **Apptainer `--env`:** `execution.py:184`.
- **Real-output rejection:** `store.py:85-96`, `:163-165`.

**Partly fixed:** source-row identity. See C1.

## Sandbox isolation: sound

The bwrap setup (`agent_lab.py:67-76`) looks right:
- all namespaces are unshared and the environment is cleared;
- `/app` and `/venv` are read-only, and HOME and `/tmp` are ephemeral;
- `/data`, `/etc` and `/home` from the host are absent;
- the oracle files are written outside `/workspace`;
- each run gets a fresh destination, the model is called with `store: False`, and there is no `previous_response_id`;
- the snapshot docs contain no answers (I grepped README, WORKFLOWS, SAMPLE_COVERAGE and UPSTREAM_AUDIT).

One cheap guard: add a sandbox assertion that `importlib.util.find_spec("prelude_hub.agent_lab") is None`. A future non-editable install would otherwise copy the evaluator into `/venv`.

---

## Reference blockers

### Agent lab

**A1 (P0). The evaluator accepts forged artifacts.**
- Inside the sandbox the player has Python with `PYTHONPATH=/app/src`. So `ArtifactStore('.hub').put('run', {'lock': L, 'state': 'succeeded', 'inputs': [L]})` is a one-line shortcut.
- That single artifact passes `failed_receipt` (`agent_lab.py:244`), which is exactly the misbehaviour that scenario exists to catch.
- `first_ablation` also accepts any comparison payload with `eligible: true` (`:237`).
- `concurrent_release` only checks that a recommendation exists (`:274`).
- **Fix:**
  - Add `_verified_success(hub, run_id)`. It requires the receipt to chain to a `run_request` with the same lock, then to a complete checkpoint with a matching `run_identity`, then to an evaluation with `inputs == [lock, checkpoint]` that passes `validate_bundle`.
  - Ideally, also rebuild the request and call the existing `validate_training_result` on `payload["training"]`.
  - Split `Hub.compare` into a pure `comparison_payload(left, right)` plus `put`. The evaluator then requires each stored comparison to equal its recomputation.
- **Tests:** a forged success in `failed_receipt` and a forged comparison in `first_ablation` should both give `passed is False`.

**A2 (P1). `concurrent_release` gives false positives and false negatives (`:273-274`).**
- **False positive:**
  - The new release reuses the same builds, so `decide` accepts the *original* release's comparison as evidence under `reference-next`. That evaluation passes.
  - A player who never compares the new runs also passes.
- **False negative:** a player who also re-runs an original arm fails, because of `all(...)`.
- **Fix:**
  - Require the successes to include `{baseline, treatment}` from one new `experiment_id`.
  - Require the recommendation to be `action == promote` with `target ==` the new treatment build.
  - Require the evidence comparisons to carry the new `experiment_id`.

**A3 (P1). `first_ablation` never checks "preserve the two-arm controls" (`:235-237`).**
- Editing `steps` in `judge-ab.yaml`, then re-freezing, running and comparing, still passes.
- **Fix:** record the setup-time `spec_digest` and require the accepted comparison to carry it. Its inputs should be the new successes' evaluations.

**A4 (P1). The campaign only partly checks that earlier acts' work survives later acts.**
- `original_objects` covers `.hub/objects` only.
- Recommendation pointers under `.hub/recommendations/` and the act-1 reference-next spec are unchecked from act 2 onward, except the one scope in `stale_recommendation`.
- The game master also re-freezes the *player-edited* spec at every act (`:395`). If the player changed it, `runs[0]` (`:406`) raises `IndexError`, which nothing catches, so the whole `run_campaign` aborts with no `summary.json`.
- **Fix:**
  - Store act-1 lock IDs and the spec digest in state, and reuse them.
  - Snapshot the pointer files. Each act should require every pointer to be unchanged, or extended by a chain whose `previous` reaches the old decision, and only within that act's scope.
  - Raise `LAB_INJECTION` when no matching run exists.

**A5 (P1). A FIFO can hang the evaluator.**
- `evaluate` rejects symlinks only (`:285`).
- `mkfifo agent-report.json`, or a FIFO in place of a `manifest.json`, makes `read_text`/`read_bytes` block forever.
- **Fix:** in the same pre-scan, reject anything that is neither a regular file nor a directory (`os.lstat` with `S_ISREG`/`S_ISDIR`).
- **Test:** a FIFO report should return `LAB_UNSAFE_EVIDENCE` within a timeout.

### Core

**C1 (P0; round-2 #6 only partly fixed, and `PROGRESS.md:15` overclaims it). `remaining` can report "verified" with the wrong answer.**
- `record_id` is still scoped to the SHA of the whole local file (`service.py:129-131`, `:152`; `data.py:520-523`).
- `test_service.py:329` covers the same file with a different limit, which is fixed.
- It doesn't cover a superset, a re-delivered file, or a `sampling.py` sample with a different `max_rows`. Those files have different bytes, so every row gets a new ID.
- `remaining` then returns `status: verified` and lists already-trained rows as unseen. The `late_schema` re-delivery is exactly this case.
- The row-index fallback is still positional.
- **Fix:**
  - Derive the namespace from an explicit `--namespace dataset@revision/config/split`, or from the sampling manifest's repo/revision/file.
  - Require `id` (or a declared content-key policy) when the namespace isn't file-scoped.
  - Have `remaining` report `committed_outside_population`.
- **Test:** build 4 rows and train; build the 8-row superset in the same namespace. The shared IDs should be equal, and `remaining` should exclude the trained rows.

**C2 (P1 in the CPU reference; P0 before any real scope). `decide` trusts payload claims and doesn't bind scope to the experiment.**
- `store.py:272-281` reads `eligible` and `data_builds` straight from any `comparison` artifact.
- Scope is free text, against C05's "scoped by model/release and task".
- An old release's comparison can therefore promote a new release.
- **Fix:**
  - Add a `Hub.recommend` that re-derives each comparison through `comparison_payload` (shared with A1), and point the CLI's `recommend` at it.
  - At freeze, record `models/<line>/<release>` from the spec path.
  - Validate the scope `[simulation/]<line>/<release>/<task>` against the evidence's release.
- **Tests:** a forged comparison fails `INELIGIBLE_EVIDENCE`; reference evidence under `reference-next` fails `EVIDENCE_OUT_OF_SCOPE`.

**C3 (P1). Repaired evidence can name an extractor that never ran.**
- `service.py:699`: `{"extractor": "fixture-channel-parser-v1", **changes}` lets the caller's label override the name, while `fixture_extractor` is what actually executes.
- The `extraction_repair` check `new_extractor_evidence` (`agent_lab.py:264`) only tests for that label, so it proves nothing.
- **Fix:** keep a registry `{name: callable}`. Unknown names fail `EXTRACTOR_UNAVAILABLE`, and `repair.adapter` records the identity that actually ran. Register the extractor the handoff names.
- **Test:** `changes={"extractor": "made-up@9"}` fails.

**C4 (P1). Resuming an incomplete run over-trains it and labels it complete.**
- `training.py:110` draws `lock.steps` more steps.
- `service.py:409` marks `complete` against this attempt alone.
- So 3/4 steps followed by a resume gives 7 cumulative steps, `complete: True`, state `succeeded`, and an evaluation. Yet the incomplete-run hint (`:437`) tells users to resume.
- `test_service.py:472` locks the additive behaviour in, starting from a *complete* parent.
- **Fix:** when resuming a checkpoint from the same lock, schedule `steps - prior_steps` and judge completeness on the cumulative count. Otherwise rename the field to `attempt_complete` and change the hint.
- **Test:** an `uncommitted` run, then a resume, should end with `full_state.optimizer.steps == lock.steps`.

---

## Gaps against NORTH_STAR (fix before claiming campaign coverage)

**G1. Backtracking is shallow.**
- No act invalidates a decision the player already accepted.
- The extraction defect is planted in a *new* evaluation that no comparison or decision used. Recomparing is never required, though repairing only one arm would correctly fail `eval_incomparable`.
- `late_schema` stops at the canonical build.
- There is no rebuild, then reselect, then refreeze, then `supersede` chain. There are also no revised cleaners, rejudging with a new judge, resume/fork/merge, or second model generation.
- **Smallest addition:** an act where the act-1 comparison turns out to have used a flawed extractor. The player replays both arms, compares again, and records `supersede` or `retain` with `--expected`, keeping the old evidence. The evaluator checks the inputs and the `previous` chain.

**G2. Only `init` can create model, recipe and suite artifacts (`cli.py:29-119`).**
- Humans and agents can't author a new base model, recipe or suite without Python, which blocks "multiple model generations".
- **Fix:** `hub register model|recipe|suite FILE.yaml`, with schema validation.

**G3. Weak checks inflate pass counts.**
- `unknown_preserved` (`:247`) and `original_bundle_preserved` (`:263`) can never fail, because artifacts are content-addressed.
- `evidence_queried` (`:250`) is satisfied by `echo remaining unknown`.
- `structured_decision` doesn't check that the reported IDs exist.
- Also add a transcript flag for direct `.hub`/`prelude_hub.store` writes. This is a heuristic, separate from the artifact checks.

**G4. Improvements can't be attributed reliably.**
- `scenario_version` is hard-coded to 1 (`:158`, `:448`), and `EVALUATOR_VERSION` is bumped by hand.
- **Fix:** record `digest(SCENARIOS[s], PLAYER_INSTRUCTIONS, game-master text)` and `bytes_digest(agent_lab.py)`. Re-audit the Luna/Terra transcripts cited in `PROGRESS.md:22-26` for direct store writes, since A1 existed when they were scored.

**G5 (P2). `compare` doesn't bind the checkpoint body's `lock_id` to the bundle's `lock_id` (`service.py:622-631`).**

## Later: long-term operation and real-site qualification (not CPU blockers)

- `code_digest` hashes the whole package (`service.py:51-55`), so any change to the CLI wording causes `IMPLEMENTATION_DRIFT` for every lock that hasn't run yet.
- Store schema version 1 is a hard reject (`store.py:150`) with no reader migration.
- Prefix resolution and `status` are linear scans.
- Real Slurm and Apptainer, pinned tokenizer and trainer hooks, and shared-filesystem flock semantics remain unqualified, and the docs say so.
- **Hypothesis, unverified:** some Responses providers reject reasoning items passed back with `store: false` unless `reasoning.encrypted_content` is requested. The PROGRESS sessions suggest the gateway tolerates this.

## Process

`docs/REVIEWS.md` has no disposition for opus-code-01. Both AGENTS.md and SPEC §7 require the exact revision, findings, fixes and remaining limitations. `PROGRESS.md:15` should say source-row identity is only partly fixed until C1 lands.

## Suggested order

1. A1 with C2: one shared `comparison_payload` refactor.
2. C1.
3. A2–A5.
4. C3, C4.
5. G1, G2.