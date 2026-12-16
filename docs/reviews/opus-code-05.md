I re-read the current working tree to check the corrections. Your three findings from `opus-code-04` are fixed in the source. One forgery path is still open: a forged root evaluation backed by its own run receipt. I didn't run any tests or write any files. `review.py` changed while I was reading it, so this reflects the `_report` that contains `ancestry_admission_policies`.

**Disposition: the corrections are accepted. Before the review verifier's "verified" claim can be trusted, that remaining path needs a check or a documented limit.**

## The four checks

**1. Forged evaluations through the repair chain: fixed.**
- An evaluation with no repair metadata must now be the evaluation of a run that passed validation (`review.py:114-116`).
- `_validate_repairs` now walks every evaluation in the closure, so intermediate parents are replayed too.
- Each repair step must keep the same generation facts and runtime bindings as its parent (`:129-133`). Those facts include raw output, status, error, finish reason, token counts and tools, so they are tied back to the root.
- Reproductions A and B from the previous review are both rejected.
- Tests: `test_review.py:489-509`.

**2. Unavailable historical extractor: the semantics are correct.**
- Skipping an extraction step whose extractor is unavailable is allowed only if:
  - the step is at extraction level,
  - it isn't one of the compared evaluations,
  - and it changes only extraction, judging or scoring settings (`:138-143`).
- A child at extraction level must reproduce its stored result. It must also match a forced rejudge of every successful attempt (`:146-151`).
- The forced rejudge works because the evaluation replay (`evaluation.py:408`) rejudges whenever `judge` is one of the changed keys, even if the value is the same.
- A numeric or judge-level child leaves the evaluation unverified, and it fails if it is being compared.
- Tests: `test_review.py:390-411` and `:520-557`.

**3. Inherited final-training admission and model family: fixed.**
- `_checkpoint_admission` (`service.py:136-176`):
  - re-derives the admission of every ancestor lock,
  - rejects a `final_training` lock whose ancestry includes experiment-only or unreviewed data,
  - and requires every checkpoint to share its parents' model signature, which covers merges too.
- This runs when a run starts (`_continuation_admission`, `:575`), when comparing (`:903`) and in the review verifier's `_validate_run` (`review.py:184-185`).
- Resume can't cross families because a resume needs the same lock (`training.py:104`).
- The signature covers base model, tokenizer and template, not `model_home`. So a release experiment can reuse an earlier base model and fork from it.

**4. Policy identity visibility: fixed.**
- A built-in policy ID can't be given different content (`admission.py:139-146`).
- Custom versioned IDs are accepted.
- The review report includes, for each arm:
  - the current policy `id` and `policy_digest` (`review.py:313`),
  - and the ancestry policies per checkpoint, with each one's `final_candidate` (`:315-320`).
- Tests: `test_admission.py:149` and `test_ancestry_admission.py:60-79`.

## Remaining risks and limits

**R1 (P1): a forged root evaluation with its own run receipt still verifies.** This is the same threat model as the previous P0, with one more `put`. `_validate_run` takes the run's evaluation bundle as given. Neither `validate_bundle` nor `_validate_adapter_execution` binds the verdict or score to anything, and nothing limits a checkpoint to one run receipt.

Reproduction from source, using the `campaign` fixture names:
```python
real = deepcopy(hub.store.get(runs[2]["run"])["payload"])
ev = deepcopy(hub.store.get(real["evaluation"])["payload"])
ev["bundle"]["attempts"][0]["verdict"]["value"] = 0
ev["bundle"]["attempts"][0]["score"] = 0.0
ev["bundle"] = _seal(ev["bundle"])
fe = hub.store.put("evaluation", ev)
hub.store.put("run", {**real, "evaluation": fe, "inputs": [real["request"], real["lock"], real["checkpoint"], fe]})
c = hub.compare(runs[1]["evaluation"], fe)          # expected to pass
prepare_review(hub, c["comparison"], out); verify_review(out)  # expected verified: True
```
- In a local store, the report lists two runs for the same checkpoint, but nothing flags it.
- In a hand-built packet, the real run receipt can simply be left out, which leaves no trace.

Fix:
- **Required:** state in SPEC §9 and the review report's wording that "verified" means internally consistent with the runtime claims at the root, not authenticated. Forging raw output with matching hashes can't be detected without signatures in any case.
- **Optional:** since every accepted bundle is a simulation, also check that a `judge` replay of each root, with its own judge and scorer, reproduces its verdicts and scores. You could also reject more than one terminal run receipt per checkpoint. Neither of these covers forged generations.

**R2 (P3):** `_validate_repairs` still defaults `run_evaluations=None` to every succeeded run in the store, without validating them (`review.py:104-105`). Only tests use that default (`test_review.py:386`), but it is an easy mistake for a future caller. Making the argument required would remove it.

**R3 (P3), policy display:**
- A custom policy can take an official-looking ID such as `dataset-admission@2`. It is visible, but the report doesn't say whether an ID is built-in or custom; a `builtin` flag would.
- The `plan` CLI output prints "final candidate" with no policy ID (`cli.py:477`).
- If a future built-in reuses an ID that a custom policy already took, existing reviews will fail with `ADMISSION_POLICY_ID`. That failure is safe, but worth noting.

**R4 (limit, conservative):** reusing a base model works only if a release reuses the same registered model artifact. Registering the same model again with a different `home` changes its artifact ID, so a fork from the earlier release fails with `FORK_MODEL_MISMATCH`.

**Not rechecked:** `lineage.py`, `agent_lab.py`, `reporting.py` beyond the policy fields, or how tests trace to the contracts.
