# Collaborating on Post-Training Experiments

This guide walks through how teammates take a post-training experiment from an initial idea to reviewed, discoverable evidence—without stepping on each other's branches, leaking private cluster paths into Git, or losing track of which checkpoint came from where.

**Local assets and explicit publication:** These SFT commands never push Git branches, open PRs, download models or datasets, request or release cluster allocations, or upload artifacts anywhere. You stay in control of Git, your allocation, and durable storage.

## Where everything lives

Keeping scientific intent in Git and heavy or private state outside it lets many people run parallel experiments and releases without colliding.

| Surface | Put here | Keep out |
| --- | --- | --- |
| **GitHub Issues & PRs** | Open research questions, follow-up work, target model/release, review discussion, and live task/run status. | Raw log dumps or unverified tables treated as the only record. |
| **Git** | Scientific code, authored run directories (`models/<line>/<release>/sft/<YYYY-MM-DD-tag>/`), settled decisions, short sanitized result summaries, and optional campaign notes. | Research backlogs, task trackers, private site/model bindings, local cluster paths, credentials, raw data, logs, and weights. |
| **Durable, access-controlled storage** (outside Git) | Attempt directories, full logs, checkpoints, execution evidence, and bounded raw data samples/review traces. Always name the retention owner, access group, and durable path. | Personal laptops or auto-cleaned scratch mounts as final storage. |
| **Hugging Face** *(optional)* | Only artifacts whose licenses and project policy explicitly allow external hosting, always pinned by an immutable commit revision. | Restricted data, mutable branches/tags, or assumed automatic uploads. |

Track a follow-up in a GitHub issue and link the relevant run evidence or PR.
Keep its owner, discussion and status there; do not duplicate an open-questions
list in the repository. Record the settled decision alongside the affected
configuration or result when the work is reviewed.

## The SFT collaboration loop

Native SFT and RL runs are authored independently—you never need to plan an entire multi-stage pipeline up front just to launch an SFT experiment.

### 1. Start in your own checkout or worktree

Open or link a GitHub issue that states the research question and target model or release. Use your own checkout or worktree and branch—either on a laptop/dev host or directly on an HPC login host—so parallel experiments do not interfere:

```bash
git worktree add ../wt-new-mix -b sft/2026-12-18-new-mix
cd ../wt-new-mix
```

### 2. Author an independent run

Give each new scientific experiment its own directory named with the UTC authoring date and a short tag: `YYYY-MM-DD-tag` (see [experiment naming](../models/prelude/next/NAMING.md)). Dates are labels only; always pin the exact parent checkpoint explicitly in config rather than relying on directory dates or a `latest` pointer.

A fast way to start is copying an existing run directory, such as the dated continued-SFT walkthrough:

```bash
cp -r models/prelude/next/sft/2026-12-18-release-continuation \
  models/prelude/next/sft/2026-12-18-new-mix
```

> **Note on the copy example:** `2026-12-18-release-continuation` is a tiny 4-step, 2-row continued-SFT runtime walkthrough for exercising the 9B training and export path—not full-scale training. For full Stage 1 scale settings, see [`models/prelude/next/sft/prelude-v01-scale/`](../models/prelude/next/sft/prelude-v01-scale/README.md).

Keep changes small and self-contained inside your new directory:

- **`run.yaml`**: Update `name` to match the new directory and keep owner/trainer pins explicit.
- **`model.yaml`**: Pin the exact base/parent model, tokenizer, and chat template.
- **`train.yaml`**: Put scientific hyperparameter and schedule changes here.
- **`source.yaml` & data review**: If you change the dataset or mix, update `source.yaml` ([source interface](SOURCE_INTERFACE.md)) and complete a quality and license review before training ([dataset review](DATASET_REVIEW.md)). **A copied `data-selection.json` is not evidence for changed data**—replace it with your own review.

Private cluster paths, model asset locations, and output directories stay outside Git in a private JSON profile ([cluster setup](CLUSTER_SETUP.md)).

### 3. Validate early and open an initial PR

Before spending GPU hours, commit your authored config or code change and open a PR (draft or ready for review) with:

- The research question and target model/release.
- The exact parent checkpoint you are starting from.
- Focused validation matching your change: inspect the config diff, and if you edited hub Python code locally, run focused tests in your dev environment (see [CPU workflow](CPU_WORKFLOW.md)).

Opening the PR early lets teammates catch config, data-review, or lineage mistakes before you launch.

### 4. Run inside an owned allocation, monitor, and recover

On an HPC login host, daily `./hub sft` commands (`run`, `status`, `finish`, `resume`) need only **system Python 3.11+ and JSON profiles**—you do **not** need `uv sync` on login hosts. Native training dependencies live inside the configured container.

Before launching, make sure you have:

- Already-prepared local model/tokenizer/container assets.
- A reviewed, source-compatible UTF-8 JSONL dataset.
- Your private JSON site/model profile ([cluster setup](CLUSTER_SETUP.md)).
- An existing, owned Slurm allocation (`$SLURM_JOB_ID`). You acquire and release allocations yourself.

Launch from your checkout:

```bash
./hub sft run models/prelude/next/sft/2026-12-18-new-mix \
  --bindings /private/prelude-lumi.json \
  --data /private/reviewed.jsonl \
  --allocation "$SLURM_JOB_ID"
```

`./hub sft run` prints the resolved model, dataset, site, attempt directory, and log paths. From there, use three commands to track or recover the attempt:

- **Check saved state and log paths (no allocation needed):**
  ```bash
  ./hub sft status <attempt-dir>
  ```
  `status` reads saved attempt evidence and prints where logs live—it does not poll the cluster scheduler live. Follow the next-step guidance it prints.

- **Collect delayed outputs without retraining:**
  ```bash
  ./hub sft finish <attempt-dir> --allocation "$SLURM_JOB_ID"
  ```
  Use `finish` if scheduler accounting or collection was still pending when the step ended. It observes and collects the original step and never relaunches training.

- **Resume an interrupted run:**
  ```bash
  ./hub sft resume <attempt-dir> --allocation "$SLURM_JOB_ID"
  ```
  `resume` creates a fresh attempt using the exact frozen science, data, and site from the run. It requires an unfinished parent attempt that has already been collected—run `status` or `finish` first if prompted.

**Same run vs. new run:**

- **Unchanged science, data, and site:** keep the same run directory. Use `./hub sft resume` for a collected interrupted attempt with a resumable checkpoint; use `./hub sft run` for a fresh attempt from the original parent.
- **Changed hyperparameters, data, or parent checkpoint**: copy to a new dated run directory and start a new run.

### 5. Append findings, link lineage, and get independent review

**Keep failed and stopped attempts.** Retain their attempt directories and record what happened—failed trials save teammates from repeating dead ends and keep checkpoint history honest.

Once training and any separate evaluation (`oellm-eval`) finish, commit a brief, sanitized Markdown summary and link it from your PR (or a follow-up PR) so anyone searching Git can reconstruct the run:

- **Research question & scope** (what this run tested and what it did not test).
- **Exact code/config commit** and **parent checkpoint** (run name, step, and content identity if known).
- **Command and site/allocation context** (without private paths or secrets).
- **Outcome** (metrics, qualitative checks, or why the attempt failed/stopped).
- **Retained evidence pointer** (durable storage location, content digest, access group, and retention owner—never paste private raw JSON receipts or full logs into Git).

When multiple runs start forming a story across stages or forks, connect the chosen checkpoints afterward in a plain Markdown campaign note (see [`models/prelude/v0.1/rlvr/RUN_HISTORY.md`](../models/prelude/v0.1/rlvr/RUN_HISTORY.md) for an example). Campaign notes are purely documentary—they never override runtime configs or block resuming a run.

**Independent review:** A reviewer checks out the PR head, inspects the config/code diff, data review, parent checkpoint pins, and retained outputs/evidence in durable storage, and checks that claims match what actually ran.

> **What review and checks do *not* prove:** Merging a PR, seeing a zero exit code, or passing CPU tests does not establish trained-model quality or release readiness. Model and release claims require real training outputs and independent evaluation evidence.

## Native Prime-RL and current limits

- **Native Prime-RL:** Prime-RL recipes stay native with separate site config, and you run and audit them via `./hub prime-rl run` and `./hub prime-rl postrun`. A bounded TensorWave GPU run has completed through public postrun, though RL qualification remains unassessed and the workflow is not yet turnkey—see [Running native Prime-RL](PRIME_RL_POSTRUN.md) for current status, commands, and exact limits.
- **Native handoff review tooling:** The `hub review prepare` / `verify` / `import` commands in [CPU workflow](CPU_WORKFLOW.md) are for the artifact-store CPU/diagnostic workflow—they do not import or verify native SFT/RL run directories. Full portable handoff automation for native runs is still incomplete, so native reviews rely on sanitized Git summaries paired with retained evidence in access-controlled shared storage.
- **Lower-level SFT commands:** Daily work uses `./hub sft run`, `status`, `finish`, and `resume`. If you need the lower-level `check`, `prepare`, or `collect` commands or the underlying lock and receipt protocol, see [native integration](NATIVE_INTEGRATION.md) and [reference](REFERENCE.md).
