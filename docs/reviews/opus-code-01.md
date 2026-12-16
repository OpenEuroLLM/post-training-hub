# Implementation review: `0e36066` against SPEC v1 and NORTH_STAR (Opus 5.5)

**Verdict:** not ready to qualify, even as a CPU reference. The data, preparation, execution and evaluation import layers are strict and mostly well tested. The problems are in the orchestration layer (`service.py`, `store.py`, `cli.py`, `lineage.py`) and in `config.py`. That layer is where success is declared, arms are compared and recommendations are written, and none of those five modules has a single test. Six of the issues below let the system record success or an eligible comparison that the evidence doesn't support.

The review is in chat only. This session had read-only tools (no Bash, no Write), so I didn't run tests, write the plan file or edit `docs/reviews/`. Every finding comes from reading source and tests at `0e36066`. I skipped the known evaluation default on the `arm` string (`evaluation.py:239`).

---

## P0: false success, confounding or evidence loss

**1. A partially trained run is recorded as `succeeded` and becomes eligible evidence.**
- `worker.py:16` commits `steps-1` under the `uncommitted` fault.
- `training.py:144` accepts any `0 <= committed_steps <= steps`.
- `service.py:285-319` then writes `state: "succeeded"`, evaluates, and the result can be compared and promoted.
- `tests/test_training.py:80-89` checks that this returns normally. A run that commits 0 steps is also "succeeded".
- **Fix:** in `Hub.run`, succeed only if `consumption.committed_steps == lock.steps`. Otherwise write an `incomplete` run receipt that keeps the checkpoint ID (it is still useful for resume). `compare` should also require both checkpoints to have committed the planned budget.
- **Test:** `hub.run(lock, fault="uncommitted")` gives a run receipt with state `incomplete`, not `succeeded`, and `compare` on its evaluation fails with `ARM_INCOMPLETE`.

**2. The matched budget unit isn't what training actually consumes.**
- `service.py:164-191` computes `supervised_tokens` and `selected_rows` from whole-build totals (`preparation.receipt`).
- The sampler, however, draws exactly `steps` examples (`training.py:103-110`).
- So `matched_unit: supervised_tokens` can pass while the arms train on very different token counts, and the plan report shows build totals as if they were exposure.
- **Fix:** have `plan` call `training_schedule` for the planned steps and report and match planned *consumed* tokens and rows. Keep build capacity as a separate field.
- **Test:** two builds with equal total supervised tokens but different per-example lengths fail `UNMATCHED_BUDGET` under `supervised_tokens` with `steps < len(examples)`.

**3. `compare` checks protocol equality only, not that the two evaluations belong to the same experiment.**
- `evaluation.py:321-327` and `service.py:352-358` never load the locks.
- Any two evaluations with the same protocol produce `eligible: true`: different base models, different experiments, or the same checkpoint twice.
- Two tests lock this in: `tests/test_evaluation.py:164` (`compare_bundles(b, b)`) and `:180` (same checkpoint).
- `store.decide` (`store.py:223-232`) then accepts that comparison as promotion evidence.
- **Fix:** in `Hub.compare`, load both locks and require:
  - the same `experiment_id`/`spec_digest`;
  - different arms;
  - lock fields identical except the plan's `changes`;
  - different checkpoints.
  
  Record the realized diff in the comparison payload.
- **Test:** comparing evaluations from two different experiments, or two evaluations of one checkpoint, fails with `INCOMPARABLE_ARMS`.

**4. Evaluation tokenizer and template are never checked against the trained model's.**
- The lock binds `tokenizer`/`template` from the model (`service.py:232-233`; the demo uses `reference-byte-bpe@1` and `all-assistant-tools@1`, `service.py:454-455`).
- The suite protocol states `fixture-tokenizer-v1` and `fixture-chat-v1` (`evaluation.py:41`).
- Nothing compares them, so the demo already evaluates under a different template from the one it trained with. This is the E01 binding, and it matters for think/no_think.
- **Fix:** in `freeze`, require `protocol.tokenizer == lock.tokenizer` and `protocol.template == lock.template`, unless an explicit `eval_template_override` is declared and recorded. Fix the fixtures to match.
- **Test:** freezing with mismatched suite and model fails with `EVAL_TEMPLATE_MISMATCH`, and the demo still passes once the fixtures agree.

**5. Starting weights aren't part of scientific identity, and `retry` silently changes them.**
- `parent` and `continuation` are run-time options (`service.py:252-262`). They are absent from the lock and from the `run_request` payload (`:263-272`).
- So a fresh run and a fork from someone else's checkpoint share one `lock_id`, and nothing downstream can tell them apart.
- `cli.py:263-265` `retry` re-runs with only `prior["lock"]`. Retrying a resume or fork turns it into a fresh run, which silently changes ancestry and the result of `remaining`. It also falls back to the `local` site.
- **Fix:**
  - Record `parent`, `continuation`, `granularity` and `site` in `run_request`.
  - Have `retry` reuse all of them; changing any must be explicit.
  - Either freeze `initial_checkpoint` into the lock, or include the parent in the run's effective identity and require compare to check it.
- **Test:** retrying a failed `--continuation resume --parent X` run produces a checkpoint whose `parents == [X]` and continuation is `resume`.

**6. Record identity depends on the sampling limit, so re-extraction breaks `remaining`.**
- `data.py:521` sets `record_id = digest(source_id, key)`.
- `source_id` is the digest of the source artifact (`service.py:78-89`), which includes all rows and `limit: max_rows`.
- Re-sampling the same upstream file with a different limit, or one added row, gives every row a new ID. `remaining` then reports already-trained rows as unseen. The dedup-family overlap only partly hides this, and D09 says a family must never substitute for row identity.
- It also falls back to `str(index)` when a row has no `id`, so identity becomes positional.
- **Fix:** derive `record_id` from the upstream `{dataset, revision, config/split, stable key}`. Keep the sample artifact ID only as provenance. Require an explicit key, or a declared content-key policy, for real sources.
- **Test:** building the same file with `max_rows=4` and `max_rows=8` gives identical IDs for the shared rows, and `remaining` excludes rows trained from the first build.

**7. `hub init` and `hub demo` overwrite user files.**
- `service.py:441-444` overwrites `fixtures/conversations.jsonl`, and `:484` overwrites `.gitignore`. The only guard is whether `judge-ab.yaml` exists.
- `hub demo` with no `--workspace` uses the current directory (`cli.py:170-171`, `:294`), so running it in a repo root replaces that repo's `.gitignore`.
- **Fix:** refuse a non-empty target unless `--force`, and create files with mode `"x"`.
- **Test:** `init` into a directory with an existing `.gitignore` fails `WORKSPACE_NOT_EMPTY` and leaves the file's bytes unchanged.

---

## P1: likely defects or contract gaps

| # | Where | Problem | Small fix / test |
|---|---|---|---|
| 8 | `service.py:320-342` | If evaluation fails after the checkpoint is stored, the failure receipt omits the checkpoint. That evidence is orphaned, and retry retrains instead of re-evaluating | Track partial artifacts and include `checkpoint` in the failure receipt. Test: `ShimEvaluationAdapter` raising leads `status` to show the failed run with its checkpoint |
| 9 | `execution.py:182-185` | `env -i K=V … apptainer exec --cleanenv IMAGE argv`: with `--cleanenv`, Apptainer doesn't pass host variables, so the explicit job env (for example `HF_HUB_OFFLINE`) is silently dropped inside the container. `tests/test_execution.py:145` locks this rendering in. *I haven't confirmed this against a pinned Apptainer version* | Render `--env K=V` per variable before the image. Golden-file test |
| 10 | `execution.py:303-309` | The Slurm shim writes the script but runs argv directly, so the rendered script (quoting, `cd`, `env -i`) is never executed. The shim crosses a different boundary from the real adapter (AGENTS.md) | Shim runs `bash <script>` (`#SBATCH` lines are comments). Test: a value containing a space reaches the worker byte-exact |
| 11 | `store.py:66-74` | Simulation taint only flows through `payload["inputs"]`. An artifact with no inputs can claim `simulation: false`, and a missing flag counts as real (`.get("simulation", False)`). Safe today only because every service path hardcodes `True` | Treat a missing flag as simulated. Reject `simulation: false` unless the kind and producer are on a pinned real-adapter allowlist. Test: `put("comparison", {"eligible": True, "simulation": False})` is rejected |
| 12 | `store.py:212-240` | `decide` trusts the comparison payload's `eligible` field and doesn't validate the scope: `prelude/ref/sft` and `prelude/reference/sft` silently start separate histories | Re-verify the comparison's inputs are evaluations, and validate scope against `models/<line>/<release>/<task>`. Test: a typo'd scope fails `UNKNOWN_SCOPE` |
| 13 | `store.py:267-268` | The temporary pointer name is derived from `decision_id`. After a crash, retrying the identical decision hits `FileExistsError`, surfacing as the generic `OPERATION_FAILED`, and the only recovery is deleting the file by hand | Use a uuid temporary name. Test: a leftover `.pending` file doesn't block the retry |
| 14 | `store.py:150-154` | `read_file` verifies through `get`, then re-reads the bytes without checking them | Hash the returned bytes against the manifest entry |
| 15 | `store.py:175-184`, `service.py:50-54`, `:383-395` | `list()` fully re-hashes every artifact. All data (rows, token IDs) is stored inline in `manifest.json` and `files` is never used. Prefix resolution and `status` run three such scans. One corrupt artifact makes `resolve`/`status` fail for every user | `list` reads manifests only and reports corrupt entries instead of raising; resolve fully verifies only the match. Move records and examples into `files` |
| 16 | `training.py:277-301`, `service.py:505` | RL preflight evidence and its archive live only in the scratch `work/` directory and never enter the store. `archive_id` isn't a store ID | `put("rl_preflight", …, files=…)`. Test: `verify` on the returned ID |
| 17 | `lineage.py:81-98`, `service.py:262` | `merge` doesn't check parent compatibility (base model or tokenizer). Using a merged checkpoint as `--parent` raises a bare `KeyError` (`payload["checkpoint"]`) | Check compatibility, and refuse merged parents with an actionable error |
| 18 | `config.py:107-114` | No changes at all, or a declared `allowed_diff` that changes nothing, both pass | Fail `NO_TREATMENT` / `STALE_ALLOWED_DIFF` |
| 19 | `cli.py:44` vs `data.py:374` | The CLI offers `prompt_response`; the adapter accepts only `prompt-response`. That CLI choice always fails | Align the names, with a CLI test for each adapter choice |
| 20 | `preparation.py:182` | Literal `<|im_end|>` inside data is probably tokenized as the special EOS token, giving spurious turn ends. *I haven't confirmed that transformers adds the token at this version* | Reject or escape special-token strings in content. Test: a user turn containing `<|im_end|>` |

---

## P2: brief

- `preparation.py:232` records `prefix_history_reasoning: "strip"` whatever the policy.
- `config.py` still resolves YAML 1.1 octal and sexagesimal integers (`0042`, `1:30`). `DUPLICATE_KEY` gives no file:line, and a non-string key is reported as a duplicate.
- `doctor` always returns `ready: True` (`cli.py:188-195`).
- `main` constructs `Hub(cwd)`, which creates `./.hub` even for `init DIR`.
- `docs/TEST_MATRIX.md` (required by spec §7) doesn't exist.
- `.gitignore` patterns are still unanchored.

---

## Prior design review: what's fixed and what remains

| Prior | Status at `0e36066` |
|---|---|
| 1 Work/store boundary | **Partly fixed.** Exclusive attempt directories, request/receipt binding, expected outputs and checkpoint recomputation are good. Remaining: the default `work_root` and `storage_root` sit under the store root (`service.py:259-260`); extra output files aren't rejected; the shim's boundary differs (#10) |
| 2 Simulation enforcement | **Partly fixed.** Input taint and simulation-only scopes in `decide`. Remaining: #11, and a single boolean that can't distinguish real data + shim judge from synthetic data |
| 3 Three identities | **Fixed for site** (`lock_id` excludes the site). **New gap:** #5 (starting weights) |
| 4 Mask oracle | **Mostly fixed.** Decoded text must equal the intended targets including end-of-turn, multibyte offsets are handled, `packing: none`. Spans still come from HF generation tags, but the text-equality check makes that acceptable. Remaining: #20 and the receipt constant above |
| 5 YAML | **Fixed** for booleans, timestamps, duplicates, anchors and merge keys, **but untested**. Octal and sexagesimal remain |
| 6 Lifecycle | **Partly.** Unresolved requests show as `unknown`; `--no-requeue` is rendered. No start receipt, no `lost` or `abandon` state |
| 7 Arm exposure | **Partly.** Same population and a repeat-factor gate. Remaining: #1 and #2 |
| 8 flock CAS | Accepted as a local-POSIX scope limit (REVIEWS.md) |
| 10 Environment | **Mostly fixed** (empty env, secret names rejected). Logs aren't redacted |
| 11 attempt/trial naming | **Not fixed** (`evaluation.py:164`, `attempt_id` per item) |
| 12 Eval population | Fixed population and denominator. Tiered qualification isn't implemented |
| 13 Store scale | **Not fixed, and worse** (#15) |
| 16 Late-shard sampling | Not fixed. Listed as under iteration |
| 19 Error rewards | **Fixed** (null reward plus status) |
| 20 sbatch injection | **Fixed.** New container env problem (#9) |
| 21, 29, 30 | Not addressed |

## REVIEWS.md overstates what's applied

`docs/REVIEWS.md:11-20` lists strict YAML, scoped CAS recommendations, simulation propagation and JSON errors as "Applied". None of `store.py`, `config.py`, `service.py`, `cli.py`, `lineage.py` or `identity.py` is imported by any test (`tests/` imports only data, preparation, evaluation, execution, training and worker). With `fail_under = 100` (`pyproject.toml:31`), the coverage gate can't currently pass. I'd change the status to "implemented, untested". Then add, at minimum:
- store put/get corruption, collision and symlink tests;
- a `decide` CAS race with two processes;
- YAML cases: `no`, duplicate keys, anchors, `<<`;
- plan/freeze/run/status through `Hub`;
- a CLI `--json` envelope test;
- `remaining` with branches, merges and cycles;
- the regression tests for #1–#7 above.