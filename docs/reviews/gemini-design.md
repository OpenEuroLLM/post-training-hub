**Tool-Read Confirmation:** Confirmed — I read `AGENTS.md` (30 lines), `NORTH_STAR.md` (43 lines), `docs/SPEC.md` (179 lines), and `docs/PROGRESS.md` (26 lines) directly via the `read` tool at commit `1aa5578fcf844c2039e379d81f0700ce5c3ef384`. No files were modified, nothing was published or downloaded, and no GPUs were used.

---

### Overall Assessment

The spec is unusually disciplined: separating scientific plans from site bindings, making receipts immutable, banning global consumed-data pools, and insisting on CPU-executable real parsing/tokenization/masking are all high-leverage architectural choices.

The main pre-implementation risks fall into three buckets:
1. **Multi-user & multi-generation boundaries** (Git vs `.hub/`, CAS locking on shared filesystems, cross-release lineage and `remaining` semantics).
2. **Scientific false-success loopholes** (where a naive implementation satisfies the literal wording of a contract while letting simulated/truncated/confounded/broken evidence turn green).
3. **Human & agent CLI friction** (18 flat commands with overlapping verbs, stale-lock hazards, missing schema/error contracts, and binary-only `baseline`/`treatment` rigidity).

Below are concrete, prioritized findings with smallest fixes and acceptance tests, followed by a proposed simplest first-run workflow.

---

## Prioritized Findings

### P0 — Resolve in Spec Before Implementation (Architectural & False-Success Blockers)

#### F01. Git-Tracked Workspace vs `.hub/` Runtime Store & Multi-User Concurrency Boundary
- **Contracts:** Section 1, C02, C03, C04, C05, C06, Section 7
- **Issue / Ambiguity:** Section 1 puts `models/<line>/<release>/{model.yaml,experiments,configs,reports,release}` in the repo and says runtime state defaults to `.hub/` (ignored by Git). It does not state where generated locks, reports, and C05 recommendation pointers live.
  - **Likely user mistakes:**
    1. Two users running concurrently in the same checkout clobber each other if `freeze`/`recommend` writes into tracked `experiments/` or `release/`, OR hit `PermissionError` on `.hub/` subdirectories created with default `umask`.
    2. C05's "short process lock" (`flock`/`fcntl`) breaks across compute/login nodes on shared HPC filesystems (NFS/Lustre) and does not coordinate across separate Git clones/worktrees.
- **Smallest Fix:**
  - Define an explicit two-zone boundary:
    - **Git-tracked (human-authored):** `model.yaml`, `experiments/*.yaml`, shared recipes, `clusters/*.yaml`. Never mutated by `plan`/`freeze`/`run`/`recommend`.
    - **Store (`--store` / `HUB_STORE`, default `.hub/`):** content-addressed artifacts, locks, attempts, receipts, and CAS recommendation pointer history. (An optional read-only `export` or `report` command writes snapshots to `reports/`/`release/` only when explicitly requested.)
  - Implement C05 CAS via **atomic `O_CREAT | O_EXCL` lockfile (with PID/host/timestamp metadata) + compare `expected_prev` + `fsync` + atomic `rename`**, failing cleanly with `CAS_CONFLICT` (showing expected vs actual pointer) rather than blocking indefinitely or clobbering.
  - Add permission/shared-store checks to `hub doctor` and document `--store <per-user-or-shared-dir>`.
- **Acceptance Test:** Two concurrent processes in the same repo simultaneously execute `freeze`, `run`, and `recommend` on the same experiment: assert zero modifications to Git-tracked files, all attempts retained in the store, exactly one concurrent `recommend` succeeds while the other fails with `CAS_CONFLICT` + current pointer ID, and readers always observe a complete old or new pointer.

#### F02. Scientific False Success: Transitive Simulation & Provenance Leakage
- **Contracts:** Spec Header, C06, D01, D07, D10, T03, T07, E04, E07
- **Issue / False-Success Case:** The spec states simulated artifacts carry `simulation: true` through descendants, but does not define provenance propagation across **non-training inputs** (e.g., a shimmed LLM judge sidecar in D07 feeding a "real" trainer, a checkpoint merge in T03 combining one real and one simulated branch, or a bounded real sample / synthetic fixture in D01/D10 feeding a "real" release promotion). Without a monotonic lattice across *all* transitive inputs, a real trainer on shimmed judge selections or tiny samples could pass E07's real promotion check.
- **Smallest Fix:**
  - Make `ArtifactStore` / lineage resolution automatically compute two monotonic fields across **every transitive dependency (C06)**:
    1. `simulation: bool` + `simulation_sources: [artifact_id, ...]` — `true` if the artifact OR any transitive input (data snapshot, sidecar judge, verifier preflight, training/eval adapter, merged parent, replay source) is simulated.
    2. `data_coverage_class: "synthetic" | "bounded_sample" | "full_corpus"` — monotonically takes the lowest class across all data ancestors.
  - `hub compare` (E04) rejects mixed `simulation: true` vs `simulation: false` comparisons.
  - `hub recommend` (E07) requires explicit `--scope simulation | release` and hard-fails `--scope release` if `simulation == true` OR `data_coverage_class != "full_corpus"`, listing the offending ancestor IDs.
- **Acceptance Test:** Build three DAGs: (a) real-mode step consuming a shimmed judge sidecar, (b) checkpoint merge of one real + one simulated parent, (c) real-mode run on a `bounded_sample` dataset. Assert all descendants inherit `simulation: true` (or `bounded_sample`), `compare` blocks mixed real/sim pairs, and `recommend --scope release` fails with exact ancestor IDs.

#### F03. Scientific False Success: Circular Mask Oracle & Partial-Turn Truncation in D04/D05
- **Contracts:** D04, D05, T01, E01
- **Issue / False-Success Case:** D05 requires "Independently assert precise label masks, not merely nonempty output" and D04 rejects "empty answer/tool targets and truncated-away supervision." Three classic post-training bugs still slip through naive implementations:
  1. **Circular oracle:** Asserting masks with the same template/collator helper being tested hides off-by-one BPE merge shifts, unmasked tool-response/user tokens, or masked-out assistant turn-end (`<|im_end|>`/EOS) tokens (causing runaway generation).
  2. **Multi-turn partial truncation:** In a 4-turn conversation where `max_seq_len` clips Turn 4's assistant answer while Turns 1–3 remain supervised, `sum(labels != -100) > 0` passes, silently training on half-truncated final answers.
  3. **Incomplete tokenizer fingerprint:** Binding only tokenizer name or `tokenizer_config.json` misses `tokenizer.json`, external `chat_template.jinja`, `special_tokens_map.json`, and `tokenizers`/`transformers` versions.
- **Smallest Fix:**
  - Specify the **D05 Independent Mask Verification Contract**: verify via independent incremental-prefix / sentinel span alignment that: (i) zero system/user/tool-result tokens are unmasked, (ii) every supervised assistant turn's declared channels (reasoning if enabled, tool calls, final content) **and its closing EOT/EOS token** are unmasked, and (iii) any record whose final supervised turn is truncated mid-turn is rejected (or explicitly governed by D04 policy, never silently admitted).
  - Bind a `tokenizer_bundle_digest` covering all tokenizer files + template + library versions in D05, P01, T01, and E01.
- **Acceptance Test:** Inject 4 Prelude-style mask bugs — masked-out EOT/EOS, unmasked tool output token, 1-token BPE boundary bleed into role header, and 4-turn sample with Turn 4 truncated while Turns 1–3 have labels — and assert D05 rejects all 4 with record ID, turn index, and exact token-span diff.

#### F04. Scientific False Success: Eval Denominator Shrinkage, Silent Input Truncation & Cross-Arm Confounders
- **Contracts:** D08, E01, E02, E03, E04, E06
- **Issue / False-Success Case:**
  1. **Denominator shrinkage:** If 25% of eval items fail extraction, hit infra/judge errors, or truncate, scoring over "usable answers" inflates accuracy on broken models. Conversely, silently scoring infra failures as `0` makes infrastructure outages look like model regressions.
  2. **Silent prompt clipping:** E03 checks `prompt + output` fits context, which can falsely pass if the runner clipped the prompt before reporting token counts.
  3. **Cross-arm training confounders:** Under D08, Arm A and Arm B share a pre-judge canonical population, but if Judge A admits half the tokens or drops low-resource EU languages, `compare` (E04) only checking eval-protocol equivalence will present a confounded win as a clean judge improvement.
  4. **Degenerate repetitions:** `repetitions > 1` with `temperature == 0` (greedy) or identical seeds across repetitions manufactures fake low variance.
- **Smallest Fix:**
  - Fix headline metric denominator strictly to `total_expected_items`; always report `usable_rate`, `truncated_rate`, and `infra_error_rate` alongside headline score; **disqualify** any eval run with `infra_error_rate > max_allowed` (default `0.0` for qualification).
  - Verify E03 against **untruncated rendered prompt tokens + requested `max_output_tokens` <= effective `context_length`**, flagging any prompt truncation as a protocol violation.
  - Require `hub compare` to validate both **eval comparability** (suite, item IDs, `scored_channel`, `think`/`no_think`, metric unit, denominator, simulation flag) AND print **unmatched upstream lock quantities** from D08 (effective tokens, unique examples, epochs, language-share deltas).
  - Reject `repetitions > 1` with `temperature == 0` or duplicate repetition seeds at `plan`/`validate`.
- **Acceptance Test:** (a) Eval with 10% infra errors -> disqualified from recommendation, headline denominator stays 100%; (b) Prompt exceeding `context_length - max_output_tokens` -> E03 fails; (c) Compare runs differing in `scored_channel` (`raw` vs `final`) or `think` vs `no_think` -> refused with exact field mismatch; (d) Judge arms with mismatched admitted token budgets -> `compare` surfaces unmatched budget warning explicitly.

#### F05. Scientific False Success: Runtime Effective-Config Echo & Hidden Adapter Defaults
- **Contracts:** P03, P05, P06, E01, E03
- **Issue / False-Success Case:** P06 tests "ignored overrides" and E01 requires submitted/resolved/runtime-effective layers. If an adapter or shim constructs `effective_config` by echoing `submitted_config` (or omits keys it didn't parse, or silently activates hidden trainer defaults like `packing: true` or `bf16: true`), reconciliation falsely passes on exit 0.
- **Smallest Fix:**
  - Define strict **Submitted vs Effective Reconciliation**:
    1. Every scientific parameter in `submitted_config` must appear in `effective_config` with an exact typed match (never backfilled from submitted).
    2. Any *extra* key in `effective_config` outside an explicit non-scientific telemetry allowlist (`pid`, `hostname`, `wall_seconds`, etc.) fails with `EFFECTIVE_CONFIG_DRIFT`.
    3. Reference shims must build `effective_config` from their actual post-parse runtime configuration object so injected override/clamp faults genuinely surface.
- **Acceptance Test:** Subprocess exits `0` while returning (a) missing effective key, (b) mutated/clamped value, (c) unexpected extra runtime key (`packing: true`). Assert hub marks attempt `FAILED` with `EFFECTIVE_CONFIG_DRIFT` and exact key diff.

#### F06. Scientific False Success: Suite-Unbound Decontamination & Exact-Duplicate "Remaining" Leakage
- **Contracts:** D07, D09, P01, T02, T03, E06, E07
- **Issue / False-Success Case:**
  1. Storing a boolean `clean: true` on a data build without binding *which* benchmark suite item-set digests were scanned lets an experiment evaluate on a newly added holdout suite that was never decontaminated against that build.
  2. In T03, `remaining` tracks `source_record_id` / `occurrence_id`. If a corpus has 3 copies of the same example (same `exact_dedup_family_id`, distinct `source_record_id`s) and Checkpoint 1 trains on 1 copy, `remaining` reports the other 2 copies as "remaining," causing accidental re-training on exact duplicates.
- **Smallest Fix:**
  - Bind decontamination sidecar receipts to `(data_build_id, suite_item_set_digest, normalizer_version, match_method)`. At `freeze`/`recommend`, require matching scans for every declared `selection`/`holdout` suite or mark `decontamination: unverified_for_suite` and block clean qualification.
  - Have `hub remaining` report both `unseen_source_records` AND `unseen_records_in_seen_dedup_families`, with selection policy explicitly choosing `exclude_seen_rows` vs `exclude_seen_dedup_families`.
- **Acceptance Test:** (a) Freeze experiment referencing a holdout suite absent from the data build's decontamination receipt -> fails clean check citing missing suite digest; (b) Train on 1 of 2 exact-duplicate rows -> `remaining` reports 1 unseen row and explicitly flags `1 unseen row shares seen exact_dedup_family`.

---

### P1 — High-Value Usability, Agent Ergonomics & Multi-Generation Fixes

#### F07. Command Overlap, Stale-Lock Hazard & Typed Artifact IDs
- **Contracts:** Section 1, C01, C02, P01, P05, P06
- **Issue / User Mistakes:**
  - 18 flat commands (`validate`, `verify`, `doctor`; `build`, `plan`, `freeze`; `inspect`, `status`, `diff`, `compare`) create high cognitive load for new humans and agents.
  - **Classic mistake:** User edits `experiment.yaml`, forgets `hub freeze`, and runs `hub run` — either hitting a cryptic error or running a stale lock.
  - Raw 64-char SHA256 IDs make it easy to paste a `build` ID where a `lock` ID is expected and painful to use interactively.
- **Smallest Fix:**
  - Use **typed artifact IDs** (`<kind>:<sha256>`, e.g., `lock:7f3a...`, `ckpt:91bc...`, `build:4e21...`, `attempt:22fe...`) with unambiguous short-prefix matching (e.g., `lock:7f3a91c2`, failing loudly on prefix ambiguity).
  - Group `--help` into 4 workflow phases and give sharp 1-line boundaries:
    - `validate` = static authored YAML/reference checks (also run automatically inside `plan` and `freeze`).
    - `verify` = cryptographic/contract integrity audit of immutable artifacts & transitive dependencies (C02/C06).
    - `doctor` = local environment, tokenizer, permissions, and adapter readiness.
    - `diff` = pre-run authored/resolved plan comparison (baseline vs treatment or two locks); `compare` = post-run evidence/metric comparison (E04).
  - `hub run` accepts `lock:<id>` OR `<experiment.yaml>`: if given `<experiment.yaml>`, it refuses to run if authored files drifted from the latest lock (hint: `Run 'hub freeze <exp>' first, or pass 'lock:<id>' explicitly`).
- **Acceptance Test:** CLI tests verifying: (a) passing `build:<id>` to `hub run` yields immediate kind-mismatch error; (b) short prefix resolves uniquely and errors on collision; (c) editing `experiment.yaml` after `freeze` causes `hub run experiment.yaml` to fail with `STALE_LOCK` and exact hint.

#### F08. Agent Machine-Checkability: Exit Codes, Always-JSON Errors & Schema Discovery
- **Contracts:** Section 1
- **Issue / Friction:** Agents need deterministic exit codes, stable `error.code` values, valid JSON even when CLI flag parsing fails, bounded output sizes (`inspect` on large builds/rollouts can flood context), and a way to discover valid YAML keys without reading Python code (since unknown keys are rejected).
- **Smallest Fix:**
  - Document a small frozen **exit code table** (`0` ok, `2` usage/validation/schema error, `3` contract/integrity/qualification failure, `4` concurrency/CAS conflict, `5` adapter/IO/external access failure) and canonical `error.code` enum.
  - Wrap argument parsing and top-level exceptions so `--json` **always** emits `{ok: false, error: {code, message, location, hint}}` on stdout (never raw argparse stderr or Python tracebacks), with `location` naming `file:line:yaml.path`.
  - Add `hub inspect --schema <model|experiment|recipe|site|mapping>` and default summary/pagination (`--limit`) on list/inspect commands.
- **Acceptance Test:** Invoke CLI with `--json` for bad flag, malformed YAML, unknown YAML key, missing file, and injected unexpected exception; assert valid JSON envelope on stdout, documented exit code, non-empty `code`/`location`/`hint`, and `hub inspect --schema experiment` outputs valid schema.

#### F09. Cross-Generation Model Lineage, Alias Pinning & Multi-Arm Authoring
- **Contracts:** Section 1, C05, D08, P01, P02, T03, T04
- **Issue / Ambiguity:**
  - How does `models/prelude/v2/` reference `models/prelude/v1/`'s promoted checkpoint, and what happens to `remaining` if `v2` changes preparation policy (D04) while inheriting `v1`'s checkpoint?
  - P01 hardcodes binary `baseline` + `treatment`, creating friction for baseline-only first runs, 3-arm sweeps, or comparing a new treatment against an already-completed baseline without wasting compute. Also, P02 must clarify that `allowed_diffs` gates *authored scientific inputs*, not downstream derived digests (`selected_variant_id`).
- **Smallest Fix:**
  - Support cross-release alias refs (`ref:<line>/<release>/<task>@<alias>`) in authored configs that **`freeze` resolves to immutable `ckpt:<id>`** (recording both `resolved_from_alias` and `checkpoint_id` in the lock per C05).
  - Have `remaining` traverse the full checkpoint DAG across releases and report both `unseen_source_records` and `seen_under_different_prep_policy`.
  - In `experiment.yaml`, make `arms` (with `treatment` as 1-arm shorthand) optional for baseline-only runs; each arm declares explicit overrides checked bidirectionally against `allowed_diffs` (reject both undeclared diffs AND unused `allowed_diffs` entries); allow reusing an identical verified baseline via C01 request-key lookup.
- **Acceptance Test:** (a) `v2` freezes against `ref:prelude/v1/sft@recommended`, then `v1`'s alias advances -> `v2`'s lock still points to the original checkpoint, and `remaining` on `v2` accounts for `v1`'s committed rows; (b) Baseline-only experiment freezes/runs cleanly; (c) Unused key in `allowed_diffs` fails validation.

#### F10. RL Verifier Crash-as-Zero & Multilingual Reward-Hacking Gaps
- **Contracts:** C01, T05, T06, P01, E06
- **Issue / False-Success Case:** T05 says "errors never produce positive reward," which still allows a crashing verifier to return `0.0` (indistinguishable from a valid wrong answer, silently corrupting RL advantages or hiding 100% verifier failure). Also, for OpenEuroLLM multilingual RL, a model answering an EU-language prompt in English or placing the answer only in reasoning (`<think>`) can pass naive verifiers.
- **Smallest Fix:**
  - Require structured verifier output `{status: "scored" | "verifier_error" | "timeout" | "missing_resource", reward: float | null, reason: str}` where non-`scored` statuses MUST set `reward: null` (never numeric `0.0`).
  - Expand T05 mandatory preflight cases to include `reasoning_only_empty_final` and `wrong_language` (when a language constraint is active), and bind `preflight_receipt_id` (pinned to `verifier_digest`) into the RL lock (P01).
- **Acceptance Test:** Inject verifiers that return `0.0` on missing resource, `NaN`, or `+1.0` on reasoning-only/wrong-language outputs -> T05 fails loudly and blocks RL `freeze`/`run`.

#### F11. Secret Passthrough Without Leakage & Async Slurm Shim Lifecycle
- **Contracts:** Section 1, P03, P04, P05, P07
- **Issue / Friction & Risk:**
  - Section 1 forbids implicit env interpolation and P05 forbids secret values in receipts, yet real gated HuggingFace/cluster workflows require forwarding runtime tokens (`HF_TOKEN`, etc.). Without an explicit passthrough declaration, users will paste secrets into `clusters/<site>.yaml` (leaking them into Git and receipts).
  - If the P04 Slurm shim only runs synchronously, async cluster states (`PENDING`/`RUNNING`/`CANCELLED`) and `hub status` polling go untested.
- **Smallest Fix:**
  - In `clusters/<site>.yaml`, separate literal `env` (recorded in receipt) from `secret_env_refs: [VAR_NAME, ...]` (forwarded at runtime only; never written to rendered `sbatch` scripts, logs, or receipts — receipt records only `{name, present: bool}`).
  - Exercise real async lifecycle in the Slurm shim (`submitted` -> `running` -> `completed`/`failed`/`cancelled`) via detached CPU worker processes, with `--wait` flag on `run` and explicit cancel support.
- **Acceptance Test:** (a) Run local and Slurm-shim jobs with `secret_env_refs: [HUB_TEST_SECRET]`: verify worker sees the value while zero occurrences appear anywhere in `.hub/` or rendered scripts; (b) Launch async Slurm-shim job, observe `status`, cancel a stalled job, and confirm terminal failure receipt is written (C04).

#### F12. Ambiguous `retry` vs Full-State `resume` vs Weights-Only `fork`
- **Contracts:** P06, T02, T03, T04
- **Issue / Likely User Mistake:** When a run crashes at step 47 after checkpointing at step 40, users running `hub retry <attempt_id>` won't know whether it restarts cleanly from step 0 or resumes from step 40. Conflating the two risks wasting compute or silently violating T04.
- **Smallest Fix:**
  - `hub retry <attempt_id>` always creates a **fresh attempt** from the lock's original `base_checkpoint`.
  - `hub retry <attempt_id> --resume-from ckpt:<id>` performs **full-state resume** (verifying optimizer/scheduler/sampler compatibility per T04).
  - Weights-only continuation is strictly a **new experiment/lock** referencing `base_model: ckpt:<id>` (never `--resume-from`), preserving ancestry without mislabeling it as resume.
- **Acceptance Test:** Crash run at step 47 after committing `ckpt@40` (steps 41–47 delivered but uncommitted): assert `remaining` counts only steps 1–40 (T02), `retry --resume-from ckpt@40` succeeds only with full compatible state and rejects a weights-only checkpoint with a hint to author a forked experiment.

---

### P2 — Ergonomic & Spec-Clarity Refinements

#### F13. D02 Nested-Field Exhaustiveness vs Dynamic Tool Payloads & Quarantine UX
- **Contracts:** D02, D03
- **Issue / Friction:** Requiring mapping specs to enumerate every nested key breaks on dynamic JSON subtrees like OpenAI tool `function.parameters.properties` or `function.arguments`. Also, "Diagnostic quarantine cannot finalize" lacks an explicit UX contract.
- **Smallest Fix:**
  - Allow explicit `opaque_json` / `opaque_json_schema` field declarations *only* for genuinely dynamic subtrees (still syntax/type-validated), while enforcing strict accounting on all structural fields and late-shard unknowns.
  - Expose `--diagnostic-quarantine` as an inspection mode that collects all malformed rows in one pass and emits a `diagnostic:` artifact ID (structurally rejected by `plan`/`freeze` which require `build:`).
- **Acceptance Test:** Tool-calling sample with arbitrary nested argument keys passes under `opaque_json` while an undeclared top-level field on row 50 fails with `(file, record, field, adapter)`; `--diagnostic-quarantine` reports all bad rows and cannot be passed to `plan`/`freeze`.

#### F14. Streaming `ArtifactStore.put` for Bounded Real Samples
- **Contracts:** C02, C03, D10, T06
- **Issue:** `files: dict[str, bytes]` forces full in-memory buffering for bounded Parquet/Arrow samples and rollout archives.
- **Smallest Fix:** Accept `bytes | Path | BinaryIO` in `ArtifactStore.put` while hashing during staged copy into the temp directory (never trusting caller-owned paths after staging) and preserving C02's verified manifest contract.
- **Acceptance Test:** Stage a multi-MB synthetic file via streaming `Path`/`BinaryIO`, mutate the caller's source file immediately after `put`, and assert stored bytes verify cleanly against the manifest digest.

---

## Proposed Simplest First-Run Workflow

Designed so a new researcher can understand the full loop in 5 minutes and an AI agent can drive it deterministically with `--json` and zero manual hash-hunting:

### Path A: 60-Second Guided Proof (Offline Synthetic Fixtures)
```bash
hub doctor                               # 1. Verify Python, CPU tokenizer, store perms, adapters
hub demo --workspace /tmp/prelude-demo   # 2. Runs full 2-arm workflow (local + Slurm shim), prints summary
```

### Path B: First Real Experiment Iteration (Linear, 7 Commands)
```bash
# 1. Scaffold a campaign (Git-tracked authoring separated from .hub/ runtime state)
hub init my-hub && cd my-hub

# 2. Inspect available datasets/samples, schemas, and the starter experiment
hub inspect --schema experiment
hub inspect models/prelude/v1/experiments/judge_ab.yaml

# 3. Edit ONE choice in models/prelude/v1/experiments/judge_ab.yaml
#    (e.g., treatment override + allowed_diffs)

# 4. Plan: validates YAML & allowed_diffs, runs/reuses data build + D05 mask checks,
#    and prints admitted/rejected rows, language/token budgets, and exact config diff
hub plan models/prelude/v1/experiments/judge_ab.yaml

# 5. Freeze: resolves all digests/aliases into an immutable scientific lock
hub freeze models/prelude/v1/experiments/judge_ab.yaml
# -> Emits typed short ID, e.g. lock:7f3a91c2 (site-independent)

# 6. Run: bind the frozen lock to a site template (local CPU or Slurm shim)
hub run lock:7f3a91c2 --site local --wait
hub run lock:7f3a91c2 --site slurm-shim --wait   # Optional portability check (P07)
hub status                                       # Derived from immutable receipts (C04)

# 7. Compare evidence, query remaining data, and record a scoped recommendation
hub compare lock:7f3a91c2                        # Shows paired metrics, truncation/usable rates, SIMULATION banner
hub remaining ckpt:<short_id>                    # Ancestry-scoped unseen rows + dedup-family overlap
hub recommend --model prelude/v1 --task sft \
  --candidate ckpt:<short_id> --scope simulation \
  --expect-prev none --rationale "Plumbing verified on two judge arms"
```

### Why This Loop Minimizes Mistakes for Humans & Agents
- **No silent drift:** `plan` previews everything before spending compute; `freeze` produces a typed `lock:<id>`; `run` refuses stale YAML.
- **No raw 64-char hash juggling:** Typed short IDs (`lock:`, `build:`, `ckpt:`, `attempt:`, `eval:`) prevent cross-kind copy-paste mistakes and make `hub status` immediately copyable.
- **Agent parity:** Every command above supports `--json` with stable exit codes, deterministic `error.code` + `location` + `hint`, and summary-by-default output.
- **Safe concurrency by construction:** Multiple users can run Steps 4–7 concurrently in the same repo without touching Git-tracked files or clobbering receipts/recommendations.