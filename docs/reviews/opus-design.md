# Architecture review: reference hub spec at `1aa5578` (Opus 5.5, high)

**Scope.** I reviewed `AGENTS.md`, `NORTH_STAR.md`, `docs/SPEC.md`, `docs/PROGRESS.md` and `.gitignore` on branch `review-opus`, commit `1aa5578`. The commit contains only documentation. I modified nothing, ran nothing and published nothing. This session had no Write tool, so the review below is the only copy. Copy it into `docs/REVIEWS.md` when that file exists.

**Verdict.** The spec has the right instincts, but it isn't ready to implement. Seven gaps (P0 below) would let the implementation report success without real evidence, or contradict itself between sections. Most fixes are one or two sentences of spec plus one test.

---

## P0: blocks implementation (false success or contradiction)

### 1. There is no boundary between where a job runs and the artifact store (P03, P04, P06, C02, C04)
The spec never says where a worker writes or how its outputs enter the `ArtifactStore`. On a real cluster the worker writes to site storage, not to `.hub/`. If the shim writes straight into the store, it crosses a different boundary from the real adapter, which AGENTS.md forbids. P06 says "success requires verified evidence" but never defines the success test.

- **Fix:**
  - Each attempt gets a fresh `site_work_root/<attempt_id>/`, created exclusively; it is an error if it already exists.
  - Workers never receive the store path.
  - A separate `collect(attempt)` step checks the output contract and then calls `put`.
  - Success requires **all** of these:
    - the scheduler reports a completed terminal state;
    - exit code 0;
    - the runtime receipt parses;
    - the receipt's `attempt_id` and `lock_id` match;
    - every declared output file verifies, with no extra files;
    - adapter-specific checks pass (for example, the checkpoint's committed steps equal the receipt's).
  - Any disagreement gives `failed` or `unknown`, never `succeeded`.
- **Acceptance tests:**
  - A table-driven test over the disagreement cases: exit 0 with a receipt saying failed; a success receipt with a nonzero exit; a receipt from another attempt planted in the work directory; a `lock_id` mismatch; an extra output file; a truncated output. Each must end non-success with a distinct error code.
  - A shim worker that is given the store path fails a guard test.

### 2. The simulation flag is self-declared, not enforced (preamble, D07, E07, C05)
"Carry `simulation: true` through all descendants" doesn't say who computes the flag. Three paths can launder it:
- An adapter writes `simulation: false`.
- Real Prelude samples selected using **shim judge** verdicts (D07) produce a build that looks real.
- A real-mode plan resolves an alias that points at a simulated checkpoint.

- **Fix:**
  - `put()` computes the flag itself: it is set if the producing adapter is not in a pinned registry of real adapters, OR if any referenced input is simulated. A payload that claims otherwise is rejected.
  - Use three states (`real | simulated | unverified`). Unknown counts as simulated.
  - Keep simulation aliases in a physically separate namespace (`sim/...`).
  - P01 resolution refuses simulated inputs when the lock is not simulated.
  - Apply the same scoping to decontamination done only against fixture benchmarks (`evidence_scope: fixture`).
- **Acceptance tests:**
  - `put` with a forged `simulation: false` on a shim-produced or simulated-input artifact is rejected.
  - Real samples plus a shim judge produce a simulated build.
  - A real plan whose alias points at a simulated checkpoint fails with an actionable error.
  - Every artifact from `hub demo` is simulated.

### 3. Identity mixes scientific content with where it ran; some site settings change the science (C01, P02, P07, P01)
- C01 puts "provenance" in the identity. If provenance includes the site, paths or timestamps, then P07 ("scientific identity survives site changes") cannot hold.
- P02 calls containers and modules mere "site bindings", yet they decide torch/kernel versions. P01 needs "dependency digests" without saying from which site.
- The resource request (GPU count) changes the **global batch size** unless the recipe pins it.

- **Fix:**
  - Define three IDs:
    - `lock_id` covers scientific content only.
    - `job_spec_id` = `lock_id` + site binding.
    - Receipt IDs cover runtime evidence.
  - Site YAML may set only allowlisted execution-only fields: paths, partition, account, modules that resolve to a declared software digest.
  - The software environment digest, precision, global batch and sequence length belong to the lock. The recipe pins global batch; gradient accumulation is derived from it, and any mismatch blocks.
  - Timestamps never appear in identities.
- **Acceptance tests:**
  - The same plan bound to sites A and B gives an identical `lock_id` and different `job_spec_id`s.
  - Site B with a different container digest, or a GPU count that changes global batch, fails validation unless the change is declared in `allowed_diffs`.

### 4. The mask oracle isn't independent, and known template hazards are untested (D04, D05)
"Independently assert precise label masks" is the right goal, but four real false-success paths aren't named:
- **Silent all-zero masks.** HF `return_assistant_tokens_mask` with a template that lacks `{% generation %}` returns all zeros and only warns.
- **Historical reasoning stripped.** Qwen-style templates drop `<think>` from earlier assistant turns. "All-assistant supervision" in one sequence then silently loses the reasoning for those turns, which contradicts D04's "preserves every intended assistant turn".
- **End-of-turn token.** Nothing says whether `<|im_end|>`/EOS is supervised. If it isn't, the model doesn't learn to stop.
- **BPE boundaries.** Tokenizing the prefix and the full sequence separately produces different tokens at the boundary.

- **Fix:**
  - The oracle renders the full conversation once, takes character spans of each intended target (reasoning, content, tool-call text and end-of-turn marker) by rendering incrementally, and maps spans to tokens through offset mappings on a single tokenization.
  - It then asserts that the decoded masked-in tokens equal the expected target text for **every** intended turn.
  - It must not use the collator's code path or HF assistant masks.
  - The policy declares end-of-turn supervision.
  - If the template drops historical content that the policy supervises, the policy must use prefix expansion, otherwise it fails.
  - Partial truncation of a target is declared as one of drop-row, drop-trailing-complete-turns or reject. A truncated tool-call JSON is always rejected.
  - Packing is mentioned nowhere. Declare it, mask labels at packing boundaries, and include the packing layout in the mask receipt.
- **Acceptance tests:**
  - Commit three tiny CPU templates: (a) one with `{% generation %}`, (b) one that strips historical reasoning, (c) one that renders tool calls as JSON. For each, multi-turn tool conversations with parallel calls and null content produce byte-exact target text.
  - A template without generation tags fails loudly rather than producing zero labels.
  - A packed batch has no label on the first token of the second sequence.

### 5. The YAML loader will silently corrupt configs (§1)
"Unknown keys rejected" doesn't cover these:
- PyYAML accepts **duplicate keys** (last one wins).
- YAML 1.1 coerces `no`/`on`/`off`/`yes` to booleans. The Norwegian language code `no` becomes `False`, which matters directly for EU language shares.
- Dates become `date` objects.
- Merge keys `<<` and anchors are **implicit inheritance**, which §1 forbids.

- **Fix:** Use a strict loader:
  - YAML 1.2 core schema, or the safe loader with the bool resolver limited to `true`/`false`.
  - Reject duplicate keys, anchors, aliases, merge keys, non-string mapping keys and implicit timestamps.
- **Acceptance tests:** Configs containing `languages: [no, de]`, a duplicated key, `<<: *base` and `date: 2026-01-01` respectively each fail or parse to strings exactly as specified, and errors give the file and line.

### 6. The attempt lifecycle has no lost, unknown, duplicate-terminal or requeue states (C04, P06)
- "Derived from immutable receipts" means a worker killed with `kill -9` never writes a terminal receipt and shows `running` forever.
- A timeout watchdog and a late worker success can both write terminal receipts.
- Slurm `--requeue` reruns under the **same job ID**, which can overwrite the attempt.
- The fault list omits preemption, `NODE_FAIL`, `OUT_OF_MEMORY` and jobs that have aged out of `sacct`.

- **Fix:**
  - Write a start receipt containing host, PID, process start time and boot ID.
  - Create the terminal receipt with `O_EXCL`, so the first writer wins and later writers record a conflict.
  - Derived states: `pending | running | unknown | lost | succeeded | failed | abandoned`. `hub retry --abandon <id>` appends an abandonment receipt.
  - Render `--no-requeue`, or have the worker refuse to run when a start receipt already exists for its attempt.
  - Attempt ID ≠ scheduler job ID.
- **Acceptance tests:**
  - Kill a worker with SIGKILL: status reports `lost` or `unknown`, not `running` or `failed`.
  - Race the watchdog against a late success: exactly one terminal receipt plus a conflict record.
  - A simulated requeue leaves the first attempt's evidence intact.
  - When the Slurm shim loses a job from accounting, the result is `unknown`.

### 7. The two arms can differ in data exposure (D08)
"Explicit budget unit" doesn't say what happens when a filter arm's unique capacity falls below the budget. Silently repeating data, or silently training on fewer tokens, confounds data quality with data quantity.

- **Fix:**
  - Both arms reference the same pre-judge population **artifact ID**, asserted by the plan.
  - If an arm's unique capacity is below the budget, the plan fails unless the policy declares repetition.
  - The plan report shows epochs or repeat factor per arm.
- **Acceptance tests:**
  - Arms built from different population IDs fail.
  - An arm under capacity fails, then passes with a declared repetition and a reported repeat factor.

---

## P1: missing invariants and likely defects

| # | Contracts | Problem | Simplest fix | Acceptance test |
|---|---|---|---|---|
| 8 | C05 | A "short process lock" is fragile on shared NFS/Lustre (`flock` behaviour varies; locks go stale after a crash) | Remove the lock. Do compare-and-swap by exclusively creating `pointers/<scope>/<prev_id>.next` with `O_EXCL`. The head is found by following the chain; a second creation attempt fails as a conflict | Two processes promote from the same previous pointer: one wins, the other gets `conflict` with the winner's ID. A crash between steps leaves no stale lock |
| 9 | §1, C05 | It isn't specified whether locks, decisions and reports live in Git or `.hub/`. `models/.../{reports,release}` sit in Git next to the rule "no user edits generated…". Two users with different `--state` directories get silently divergent recommendation pointers | Locks and decisions are store artifacts. Git holds authored inputs only; reports are regenerable exports that cite artifact IDs. Decisions record the store root ID; `doctor` warns when several stores exist | A second store with a conflicting pointer is reported by `doctor`. Regenerating a report reproduces it byte for byte |
| 10 | P03, P05 | A "digest" of the environment either hashes secrets (allowing offline guessing; token rotation looks like drift) or misses them. Workers that inherit the environment break "no hidden defaults" (`HF_TOKEN`, `HF_HUB_OFFLINE`, `PYTHONHASHSEED`). Logs may print tokens | Workers start with an empty environment plus an explicit allowlist. Non-secret variables are recorded in full; secrets are recorded by name only, never hashed. Known secret values are redacted from captured logs | A sentinel variable set in the parent is absent in the worker. A sentinel secret and its SHA256 are absent from the receipt and logs |
| 11 | E02 vs C04 | "Attempt" means both a job attempt and a per-item generation retry | Rename the per-item one to `trial` | A lint or schema test rejects `attempt_id` in item records |
| 12 | E01, E02, E04, E08 | Upstream evaluators won't provide most runtime-effective fields, so every real eval is either blocked or tempts someone to infer the missing fields. The expected item set and denominator aren't required to be fixed before the run | Tiered status: `qualified`, `partial(missing=[…])`, `unqualified`. E04 defines the minimum fields needed for a comparison to be eligible. The suite fixes item IDs × repetitions and the denominator policy before launch | Dropping an item, or counting a failure as excluded rather than incorrect, changes nothing silently: the run fails coverage. Two replicas yield N items, not 2N |
| 13 | C06, C02 | Recursively hashing every ancestor's bytes is O(total checkpoint bytes) per CLI call. `files` as in-memory bytes won't hold real checkpoints, so the port contract would change when the adapter is swapped | Recursive checks cover the manifest closure. Bytes are verified on `read_file` and at the consumer's direct inputs. `verify --deep` does everything. Make `files: Mapping[str, Path \| bytes]`, hashed while streaming. Add an `external_ref` kind (URI, size, digest, verification state) that stays `unverified` until hashed | A corrupt grandparent file is caught by `verify --deep` and when read. A deep chain's manifest check costs O(manifests) |
| 14 | §1, P01 | TOCTOU: `validate`, `plan` and `freeze` may each re-read authored files while another user edits them | Each command reads authored inputs once, hashes those bytes and uses only the snapshot | A test hook edits the file mid-command: the lock reflects exactly one version, and `diff` reports the file as stale |
| 15 | D02, D03 | "Account for ALL nested fields" can't work for free-form subtrees (tool `arguments`, metadata). ShareGPT `function_call`/`observation` data and Hermes `<tool_call>` text have no call IDs, so association is effectively guessed. Malformed inline `<think>` tags are unspecified | Mapping specs use JSON-pointer patterns with `map \| retain_opaque \| omit(reason)`. Positional tool association is allowed only when the adapter declares it **and** there is one call per turn; parallel calls without IDs are rejected. Unclosed or repeated think blocks are rejected | Fixtures for each case produce the specified error with file, record, field and adapter |
| 16 | D01, D10, D02 | Reading the first N rows hides late-shard drift. Qualifying an adapter on a sample can be mistaken for qualifying the corpus | Default sampling: seeded rows from the first, last and one random shard, within the byte limit. Build receipts state `sample-qualified` vs `corpus-built`, plus rows seen vs rows expected | A late-shard fixture with a new field fails at build. The coverage matrix shows sample-qualified only |
| 17 | D10 | "EVERY dataset considered" can't be checked | The inventory cites the upstream commit, file and line where each dataset was considered | A test scans the pinned upstream configs for dataset IDs and diffs them against the inventory; nothing may be missing |
| 18 | T04 × P07 | Full-state resume on a site with a different world size changes the sampler order | Resume compatibility includes the data-parallel layout. A mismatch becomes a fork with ancestry, or fails | Resuming at a different world size is rejected or recorded as a fork |
| 19 | T05 | "Never positive reward" still allows reward 0 on infrastructure errors, which silently penalizes the policy | Errors carry `status=error` and are excluded from advantage computation. The error rate has a declared threshold that fails the run | Malformed or missing-resource cases give `error`, not 0. Exceeding the threshold fails |
| 20 | P04, P03 | Rendered sbatch scripts are shell, so values with a newline can inject `#SBATCH` lines or `$(…)` | Render argv with `shlex.quote` per element. Reject control characters in directive values. The script only `exec`s a Python argv | Adversarial job names and arguments render inert (golden-file test) |
| 21 | Multi-user | A shared `.hub/` created under one user's umask blocks the second user | `doctor` checks setgid group directories and umask; the store creates directories group-writable when configured | A second UID (simulated with a permission fixture) gets an actionable `doctor` error |

---

## P2: complexity, ergonomics and repo hygiene

22. **Traceability holes.** §1 (authoring and CLI) and §7 have no contract IDs, yet they hold testable rules: JSON envelope, unknown keys, init/demo, concurrent second user. Add A01–A06 and Q01–Q03. `docs/TEST_MATRIX.md` and `docs/REVIEWS.md` are referenced but don't exist. The "16 December 2026 design proposal" isn't referenced by path or digest, so drift from it can't be reviewed. Record at least its title and digest in `PROGRESS.md`.
23. **"replay" means two things.** It is the eval repair of E05 and a reproducibility level in T07. Either define `hub replay` as eval-only, with subcommands `rescore | rejudge | regenerate`, or rename it.
24. **Error hints for agents.** Make `hint` carry `next: [argv...]` as well as prose, and keep a tested registry of stable error codes. 18 commands are acceptable only if `hub status` always names the next valid command.
25. **`allowed_diffs` semantics** are undefined.
    - Diffs are computed over resolved authored config by JSON pointer.
    - A declared diff that produces no difference fails as stale.
    - Differences in derived artifacts (build IDs, token counts) are reported, not blocked.
    - Overlays are one level deep and apply only to declared paths. Referencing a shared recipe is whole-object only, with no field overrides; otherwise §1 and P02 ("flat resolution") contradict each other.
26. **Coverage vs. the real backend.** A real Slurm backend that "is never invoked in tests" can't reach 100% branch coverage honestly. Either don't ship it yet (render only), or cover it with a fake `sbatch` on `PATH` and display `unqualified` permanently.
27. **C01 canonical JSON is underspecified.**
    - Reject `-0.0`, infinities, non-string keys and integers above 2^53 in identity payloads.
    - State that key ordering is Python code-point order, not RFC 8785.
    - Normalize relative file names to NFC. Reject `..`, absolute paths, backslashes, NUL, case-colliding names and symlinks (open with `O_NOFOLLOW`).
28. **No GC policy.** State "no garbage collection in v1; `verify` reports unreachable artifacts". Otherwise someone will add deletion, which races with concurrent readers.
29. **Offline isn't enforced.** Add a socket-blocking fixture (for example `pytest-socket`) and set `HF_HUB_OFFLINE=1` in the CI tests.
30. **`.gitignore` patterns are unanchored.**
    - `build/` and `dist/` match a future `src/hub/build/` package.
    - `samples/` matches `tests/fixtures/samples/`, so committed synthetic fixtures would be silently untracked.
    - Fix: change them to `/build/`, `/dist/` and `/samples/`, and add a test that every file under `tests/fixtures` is tracked.
31. **E01 is too long to live in the spec.** Move the field list into the protocol schema. Keep one rule in the spec: every protocol field carries submitted, resolved and effective layers, and a missing effective value is `unknown`.

---

## Remaining limitations of this review

- I didn't see the design proposal, the upstream post-training-hub incident history or the oellm-eval code. Findings 15–17 and 12 should be rechecked against them at pinned commits.
- The HF `assistant_masks` and Qwen history-stripping behaviours in finding 4 come from my knowledge of current transformers releases. I didn't observe them in this repo. Confirm them against the pinned versions before citing them as incidents.
- AGENTS.md also asks for a Gemini 4 Neon readability review; that is still outstanding.