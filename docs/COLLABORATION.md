# Collaboration, Developer Loop, and Review Handoff

A passing local run is only half the workflow. On a large team maintaining parallel model releases across laptops, CPU dev nodes, and HPC clusters, teammates need clean separation between authored Git files and large/restricted runtime bytes, independent verification without trusting pasted tables, and conflict-free promotion decisions.

For everyday local CLI commands, see [**docs/WORKFLOWS.md**](WORKFLOWS.md); for dataset admission before proposing new data, see [**docs/DATASET_REVIEW.md**](DATASET_REVIEW.md); for exporting technical-report tables, see [**docs/REPORTS.md**](REPORTS.md); for executable verification contracts, see [**docs/COLLABORATION_CONTRACT.md**](COLLABORATION_CONTRACT.md).

> **Local evidence handoff:** `hub review` and `hub decision export` operate on local files. No hub command pushes Git branches, opens PRs, or uploads packets to GitHub, Hugging Face, or object storage. The separate opt-in [GPU workflow](GPU_WORKFLOW.md) launches real worker steps inside an explicitly bound, existing owned Slurm allocation.

---

## Where everything lives

Keep human discussion, small verifiable Git records, and large or restricted bytes cleanly separated:

| Surface | What belongs here | What stays out |
|---|---|---|
| **GitHub Issues & PRs** | Research questions, affected model release, review discussion, and live task status. | Raw data dumps, unverified tables standing in as the sole evidence record. |
| **Git Commits** | Authored code, flat scientific YAML (`models/<line>/<release>/...`), reusable site templates (`clusters/...`), pretty sanitized `review.json` + short `report.md`, and the one scoped team decision file `models/<line>/<release>/release/decisions/<stage>.json`. | Filled private execution-site files, restricted source text, raw model outputs/traces, `.hub/` runtime state, private local paths, credentials, signed temporary URLs. |
| **Private Review Packet** (e.g. `.hub/reviews/<name>`) | Full local dependency closure (`packet.json`, `review.json`, `objects/<digest>/`): source snapshots, dataset reviews, data builds, locks, checkpoints, and raw evaluation traces. | Default public sharing (`PRIVATE_NOT_CLEARED_FOR_REDISTRIBUTION`). |
| **Durable Retained Storage** (internal store or optional Hugging Face) | Long-term immutable copies of private packets, source samples, and reviewer traces, with explicit access rules, retention owner, and pinned revision/digest. | Ephemeral scratch mounts, personal laptop paths, or private/licensed data uploaded to public hubs. |

---

## Right-sized evidence by change type

Match the evidence to the claim—never launch training just to manufacture a packet for a refactor, and never treat unit tests as scientific evidence:

- **Tooling / refactor PRs:** Focused unit, regression, and contract tests (`uv run pytest`, `make check`), plus relevant isolated agent story replays when CLI ergonomics change, and a short `report.md` with exact code pins.
- **Data, cleaning, tokenization, or loss-mask fixes:** Targeted regression tests proving the defect and exact mask spans, plus CPU consumer checks (`scripts/qualify_prelude.sh` for Prelude tokenizer/TRL changes; see [**docs/PRELUDE_CONSUMER.md**](PRELUDE_CONSUMER.md)). If training inputs change, follow up with newly bound dataset reviews, newly frozen locks, and paired comparisons.
- **New dataset or mix proposals:** Complete the representative quality, aggregate-decomposition, and license/Llama admission review first ([**docs/DATASET_REVIEW.md**](DATASET_REVIEW.md)), bind `review:` / `--review`, and keep raw samples/traces in retained storage.
- **Scientific & experiment changes:** Commit authored code and YAML before freezing, run both arms, compare eligible paired evaluations, prepare a private packet + sanitized `review.json`, and keep `simulation: true` visible on CPU-shim work.

---

## Full Git/PR developer loop (dev machine, HPC login, and cluster bindings)

### 1. Start in an isolated checkout or worktree

```bash
git worktree add ../wt-my-experiment -b exp/my-question
cd ../wt-my-experiment
uv sync --locked --group dev
uv run hub doctor
```

- **Dev machine vs. HPC login vs. compute allocation:** Use an HPC login node for Git operations, light editing, and inspecting small files. Run `uv run pytest`, `hub build`/`materialize`, and CPU workers inside a CPU allocation. Bind execution sites explicitly via `--site local`, `--site slurm-shim`, or a filled site YAML outside Git. Real GPU execution additionally requires explicit GPU adapters and `--allocation JOB_ID`; follow [GPU_WORKFLOW.md](GPU_WORKFLOW.md). Site changes preserve the scientific lock when its code, adapter and numerical-runtime pins remain the same.
- **Existing checkouts:** Use `hub init . --in-place` if bootstrapping starter files into an existing Git repo (refuses conflicts/symlinks and ensures `/.hub/` and `/samples/` are ignored).

### 2. Commit authored code and configs BEFORE freezing

Finish tests and dataset reviews, then commit every code change, `uv.lock`, data/mix recipe, adapter config, and experiment YAML **before** running `hub freeze`:

```bash
uv run pytest
git add <code and models/<line>/<release>/... authored YAML>
git commit -m "Author <experiment or component change>"
```

**Why commit before freezing?** `hub freeze` records `code_digest`, `dependency_digest`, and clean Git checkout provenance so exact `resume` can later print a restorable `git worktree add <dir> <commit>` command on drift. Adding report/decision commits afterward does **not** alter `code_digest` or `dependency_digest`. If you later edit code or scientific inputs, freeze new locks and rerun.

### 3. Freeze, run, compare, and package evidence

```bash
SPEC=models/<line>/<release>/experiments/<name>.yaml

uv run hub plan "$SPEC"
uv run hub freeze "$SPEC"
uv run hub run lock:<baseline-prefix> --site local
uv run hub run lock:<treatment-prefix> --site slurm-shim
uv run hub compare eval:<left-prefix> eval:<right-prefix>

# Prepare the PRIVATE packet (never overwrites an existing directory) and sanity-check it
uv run hub review prepare compare:<cmp-prefix> --output .hub/reviews/<name>
uv run hub review verify .hub/reviews/<name>

# Copy ONLY the sanitized pretty JSON review.json into Git beside a brief report.md
mkdir -p models/<line>/<release>/reports/<experiment>
cp .hub/reviews/<name>/review.json models/<line>/<release>/reports/<experiment>/review.json
```

**What is in v2 `review.json`:** Pretty-printed JSON (`indent=2, sort_keys=True`) containing immutable digests, `purpose`, `final_data_candidate`, realized budgets, paired outcomes, `simulation`, **separate `tool_checkout` and `workspace_checkout` Git provenance**, explicit `rerun.starts` (arm origins) and `rerun.repairs` (ordered repair recipes, empty when none), `producer_authenticated: false`, and `verification_scope: retained_bytes_and_claims_consistency`. No raw text, traces, or local paths appear.

**Optional `locations` pin:** If you copy `.hub/reviews/<name>` to durable storage, you may record its locator in `report.md` or add a validated `locations` list to committed `review.json` (inspect `uv run hub inspect --schema review-location`):

```json
"locations": [
  {
    "backend": "internal",
    "uri": "https://artifacts.example.org/prelude/reviews/judge-ab",
    "version": "sha256:<packet_id>",
    "retention_owner": "post-training-team",
    "retention": "two years after release",
    "access": "team restricted"
  }
]
```

For Hugging Face (only where licenses and consortium rules allow), use `"backend": "huggingface"` with `"repo"`, full 40-character `"revision"`, `"subdir"`, `"retention_owner"`, `"retention"`, and `"access"`. A location entry is a **locator, not proof** until a reviewer fetches the bytes and verifies them.

### 4. Propose and reconcile a team decision (optional, separate from code-only PRs)

Local `hub recommend` updates a pointer inside your private/shared runtime `--state` and remains a **proposal**. `hub recommendation <scope>` reads the scoped Git decision file first (so even a Git-only third checkout with an empty `--state` sees the current team record) and separately displays `local_proposal` and `local_proposal_differs` when your local store diverges. To publish a scoped team decision for PR review, export it to Git:

```bash
# 1. Record a local proposal (target build:, lock:, or ckpt: from the comparison)
#    When updating an existing local proposal, pass --expected <local-proposal-id>
uv run hub recommend simulation/<line>/<release>/sft ckpt:<winner-prefix> \
  --evidence compare:<cmp-prefix> \
  --rationale "PR #<num>: treatment passed CPU workflow and budget checks."

# 2. Export to models/<line>/<release>/release/decisions/sft.json
#    When updating an existing Git record, pass --expected decision:<current-git-prefix> (or full sha256:)
uv run hub decision export simulation/<line>/<release>/sft
```

- **Two distinct `--expected` IDs:** `hub recommend --expected` compares against your **local proposal ID**; `hub decision export --expected` compares against the **current Git decision ID** and accepts both typed `decision:<prefix>` short refs and full `sha256:` digests.
- **Shared checkout, two `--state` roots:** `hub decision export` acquires a checkout-scoped lock and enforces compare-and-swap via `--expected`, serializing concurrent exports against the same checkout.
- **Reconciling independent local histories:** If your local proposal does not descend from the current Git decision, `hub decision export` stops with `DECISION_RECONCILIATION`. Import and review **both** evidence packets (`hub review import`), then re-run `hub decision export <scope> --expected decision:<current-git-prefix> --reconcile`. **Both** histories survive in the exported JSON (`reconciled_from`), and any third Git-only checkout immediately reads the new current decision.
- **Independent cluster clones & ownership:** Two teammates exporting from separate clones write the same scoped path (`models/<line>/<release>/release/decisions/<stage>.json`); Git surfaces the competing change in PR review. No publication or merge occurs automatically—the **reviewed, merged scoped decision file in Git** owns the team outcome, never an unmerged branch, a PR comment, or a local `--state` pointer.

Commit `review.json`, `report.md`, and (when proposing a decision) `models/<line>/<release>/release/decisions/<stage>.json`, then push your branch and open a PR using your normal Git/GitHub workflow.

---

## Independent reviewer workflow: verify, import, rebuild, and rerun

Reviewers always start from a **fresh checkout of the current PR head** (after refreshing live PR state, head/base commits, discussion, and CI)—never from the author's mutable workspace:

```bash
# 1. Fresh checkout with exact locked dependencies
git clone <repo-url> reviewer-checkout && cd reviewer-checkout
git checkout <pr-head-commit>
uv sync --locked --group dev

# 2. Fetch the private packet from the declared retained location to /path/to/packet

# 3. Verify every retained byte, dependency, and recomputed comparison against Git review.json
uv run hub review verify /path/to/packet \
  --report models/<line>/<release>/reports/<experiment>/review.json

# 4. Import the verified closure into a clean reviewer workspace (does NOT import local recommendations)
uv run hub review import /path/to/packet --workspace /tmp/reviewer-ws --json

# 5. (Optional) Rebuild authored data/mix selections from retained source bytes without new judge calls
uv run hub --workspace /tmp/reviewer-ws materialize \
  --reproduce build:<selection-prefix> \
  --output /tmp/reviewer-rebuilt-data

# 6. Rerun imported locks (matching rerun.starts / rerun.repairs in review.json, plus --adapters if used)
uv run hub --workspace /tmp/reviewer-ws run lock:<baseline-prefix> --site local
uv run hub --workspace /tmp/reviewer-ws run lock:<treatment-prefix> --site local
```

**What verification establishes—and what it does not:**
- `hub review verify` checks **retained bytes and claims consistency** (hashes, closure completeness, run/repair receipts, recomputed comparison, and match against committed `review.json`). It does **not** authenticate the original producer (`producer_authenticated: false`).
- `hub materialize --reproduce` stages retained source bytes and authored recipes into a fresh non-symlink directory and rebuilds exact selection IDs (recursively for mixes) reusing cached judge observations with zero new judge calls. Recovered source files remain private—never commit them.
- **Human judgment still matters:** Check `tool_checkout` and `workspace_checkout` cleanliness, confirm `code_digest`/`dependency_digest` match the PR head, verify `allowed_diffs`, unmatched budgets, dataset admission (`purpose` vs. `final_data_candidate`), and ensure `simulation: true` limits are stated honestly.

---

## Durable retention and multi-release team habits

- **Assign retention ownership up front:** Personal laptops and auto-cleaned scratch mounts are fine while iterating, never for a reviewed record. Name the owner, access group, and retention period before citing a packet location.
- **Use Hugging Face only when allowed:** Keep gated, licensed, or private corpora and raw traces in an access-controlled internal artifact store or qualified shared filesystem. When a reviewer cannot access restricted bytes, record that boundary explicitly instead of leaking data into Git.
- **Stay conflict-free across parallel releases:** Keep specs, reports, and decision files scoped under `models/<line>/<release>/` (never a central mutable catalog). Use `--state DIR` for personal scratch runs; share a store only on a filesystem verified for POSIX atomic rename, `fsync`, and `flock` (see [**docs/OPERATIONS.md**](OPERATIONS.md) for scale and backup boundaries).
- **Reproducing months later:** Check out the commit pinned by `tool_checkout`/`code_digest`, run `uv sync --locked`, retrieve and verify the pinned packet from durable storage, import into a clean workspace, and inspect, replay, rebuild data, or fork without touching active releases.
