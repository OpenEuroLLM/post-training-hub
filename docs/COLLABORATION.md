# Collaboration and Review Workflow

This guide covers how teammates author, run, review, and retain post-training experiments without colliding on branches, leaking private paths into Git, or losing provenance.

Native standalone SFT (`hub sft`) is the primary workflow. For exact native commands, locking, and scheduler receipts, see [**docs/NATIVE_INTEGRATION.md**](NATIVE_INTEGRATION.md); for run layout and campaign notes, see [**docs/STAGE_COMPOSITION.md**](STAGE_COMPOSITION.md); for dataset admission, see [**docs/DATASET_REVIEW.md**](DATASET_REVIEW.md).

> **Local-only CLI:** No `hub` command pushes Git branches, opens PRs, or uploads artifacts to GitHub, Hugging Face, or object storage.

---

## Where everything lives

| Surface | What belongs here | What stays out |
|---|---|---|
| **GitHub Issues & PRs** | Research question, target model/release, review discussion, and live status. | Raw data dumps or unverified tables standing in as the sole evidence record. |
| **Git Commits** | Authored native run configs (`models/<line>/<release>/sft/<name>/`), code, sanitized summary notes, campaign notes, and scoped decisions. | Private bindings, local site paths, credentials, raw data/traces, and blind dumps of private raw JSON. |
| **Access-Controlled Artifact Store** (outside Git) | Bounded raw samples, prepared handoffs, full logs, weights, outputs, receipts, and CPU review packets. | Personal laptops or auto-cleaned scratch mounts (fine while iterating, never final retention). |
| **Optional Hugging Face** | Only artifacts whose licenses and policy explicitly allow it, cited by full immutable commit revision. | Private/licensed data, mutable branch/tag pointers, or assumed hub upload (the hub does not upload). |

---

## Native SFT developer loop

### 1. Start from an issue in your own worktree

Open or link a GitHub issue stating the research question and affected model/release, then work in an isolated Git worktree so parallel experiments do not collide:

```bash
git worktree add ../wt-my-run -b sft/my-run
cd ../wt-my-run
uv sync --locked --group dev
```

Author configs and run CPU checks on a laptop or CPU dev host (or do light editing on an HPC login node). Run real training only inside an owned compute allocation.

### 2. Copy a standalone run and author your change

Copy the baseline SFT run directory to a new sibling folder with its own name:

```bash
cp -r models/prelude/next/sft/baseline models/prelude/next/sft/my-run
```

- Set a new `name` and keep `owner` / model pins explicit in `run.yaml` and `model.yaml`.
- Put scientific changes in `train.yaml`.
- Keep private bindings and site paths outside Git (start from [`examples/bindings/prelude-local.yaml`](../examples/bindings/prelude-local.yaml)).
- Complete dataset quality and license review before using any new dataset or mix ([**docs/DATASET_REVIEW.md**](DATASET_REVIEW.md)).

### 3. Check, prepare, and open the initial PR

Validate the authored files without bindings or downloads, then prepare a fresh handoff:

```bash
uv run hub sft check models/prelude/next/sft/my-run/run.yaml
uv run hub sft prepare models/prelude/next/sft/my-run/run.yaml \
  --bindings /path/to/private/bindings.yaml \
  --output /path/to/fresh-handoff
```

During `hub sft prepare`, the native producer validates its own schema and writes an immutable manifest, resolved config, token/mask reference, and `command.json` (recording exact `argv` and `cwd`).

> **Note:** `hub freeze` belongs to the offline CPU fixture workflow and does **not** accept native `sft/run.yaml`.

Match evidence to the PR: for tooling, refactor, or initial config/component PRs, provide focused CPU tests (`uv run pytest`, `make check`) and the relevant `hub sft check` / `prepare` results. Claims about training behavior need their own execution evidence. Commit authored changes and a short test summary before opening the PR.

### 4. Launch, collect, and append findings

Execute `command.json`'s exact `argv` and `cwd` through one outer scheduler task per node inside an owned allocation. The native launcher is the sole owner of the container and distributed processes (see [**docs/NATIVE_INTEGRATION.md**](NATIVE_INTEGRATION.md) for locking and scheduler-receipt rules).

After the attempt stops, collect into a new directory:

```bash
uv run hub sft collect /path/to/fresh-handoff \
  --output /path/to/fresh-evidence \
  --execution-receipt /path/to/attempt-process-result.json
```

Failed attempts are retained as evidence—do not delete them. Append execution and evaluation findings in follow-up commits or PRs, and link decisions in a plain Markdown campaign note once known ([**docs/STAGE_COMPOSITION.md**](STAGE_COMPOSITION.md)).

### 5. Resume vs. new run (and standalone RLVR)

- **Same-state recovery (new attempt):** Collect the stopped attempt first, then prepare a fresh handoff of the same unchanged run with `continuation: resume` and `resume_handoff` pointing to the parent handoff.
- **New scientific config or parent checkpoint (new run):** Copy the run directory and start a new run. Neither choice requires a campaign schema.
- **Standalone RLVR (`prime-rl`):** The native component preparer works directly on trainer/orchestrator templates and JSON bindings under [`models/prelude/v0.1/rlvr/`](../models/prelude/v0.1/rlvr/README.md). RL GPU launch is not yet qualified, and there is no unified `hub rl` command.

---

## Reviewing native runs

Existing `hub review prepare`, `hub review verify`, and `hub review import` commands are for artifact-store CPU/diagnostic pipeline objects and do **not** accept native prepared or collected directories. Full portable storage and handoff automation for native runs is still incomplete.

**What to commit for review:** Include a brief, sanitized Markdown summary in Git with:

- Code and config revision (commit).
- Selected parent checkpoint (run name, local step, and content identity if known).
- Exact command and environment/qualification scope.
- Result and status (including failures or incomplete runs).
- Retained evidence location, digest, access group, and retention owner.

Do not paste private raw JSON receipts or logs blindly into Git.

**What a reviewer does:** Start from a fresh checkout of the PR head, inspect the handoff manifest/report, process receipts, code/data/model pins, and retained native outputs, and rerun `hub sft prepare` with your own bindings when verifying preparation. Local path hashes check byte integrity only—they do not authenticate provenance.

---

## Team habits across parallel releases

- **Independent run folders:** Give every user and experiment its own run directory with pinned inputs. Avoid central mutable consumed pools and never rely on a `latest` shortcut.
- **Explicit retention:** Name the retention owner, access group, and durable storage location before citing evidence. Treat personal laptops and cluster scratch as ephemeral.

---

## Offline CPU workflow, review packets, and team decisions

For synthetic-fixture experiments (`hub freeze`, `hub run`, `hub compare`), portable review packets (`hub review prepare` / `verify` / `import`), and compare-and-swap scoped Git team decisions (`hub recommend` / `hub decision export`), see [**docs/CPU_WORKFLOW.md**](CPU_WORKFLOW.md) and [**docs/COLLABORATION_CONTRACT.md**](COLLABORATION_CONTRACT.md). Those commands and decision mechanics apply only to the artifact-store CPU/diagnostic workflow.
