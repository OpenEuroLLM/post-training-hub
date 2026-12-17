# The Prelude RLVR forks

The retained campaign includes **Run 1, Run 2, and all four Run 3 variants**.
Run 3d is the selected continuation. Runs 3a and 3b were superseded; Run 3c was
halted. Keep their results when comparing decisions and diagnosing failures.
Prelude v0.1 itself is the earlier SFT release.

```mermaid
flowchart LR
  S["S2-Merge-Trio-Safe · g0"] --> A["Run 1 · job 66833 · g60"]
  A --> B["Run 1 restart · job 66852 · local90/g150"]
  B --> C["Run 2 · job 67029 · local150/g300"]
  B -. "later stopped after KL spike" .-> X["Run 1 beyond g150"]
  C --> D["Run 3a · job 67141 · local80/g380"]
  D --> E["Run 3b · job 67403 · local32/g412"]
  C --> F["Run 3c · job 67483 · halted local110/g410"]
  C --> G["Run 3d · job 67615 · selected local150/g450"]
```

**A checkpoint needs its run name and local step.** “g400” identifies different
models on the 3b, 3c and 3d branches. Run 3c and Run 3d both restart from Run 2's
g300 checkpoint; neither continues the immediately preceding attempt.

| Run | Starting checkpoint | Retained outcome | Configuration available here |
|---|---|---|---|
| Run 1 initial, `66833` | S2-Merge-Trio-Safe | g60 used for the restart | Initial files missing |
| Run 1 restart, `66852` | Run 1 g60 | Local90/g150 selected; later continuation stopped after a KL spike | Exact trainer/orchestrator templates |
| Run 2, `67029` | Run 1 restart local90/g150 | Local150/g300 selected | Exact templates; original schedule horizon remains 250 |
| Run 3a, `67141` | Run 2 local150/g300 | 80 recorded steps, through g380; superseded | Partial settings and telemetry; not runnable |
| Run 3b, `67403` | Run 3a local80/g380 | 32 recorded steps, through g412; superseded | Partial settings and telemetry; not runnable |
| Run 3c, `67483` | Run 2 local150/g300 | Halted at local110/g410 for a checkpoint comparison | Exact templates recovered from TensorWave outputs |
| Run 3d, `67615` | Run 2 local150/g300 | 150 recorded steps, through g450; selected lineage | Exact templates; runtime inputs still required |

## What changed along the forks

The historical telemetry records these settings. They are useful for understanding
the decisions; they do not replace missing executed configurations.

- **3a:** learning rate `4.5e-7 → 1e-7`, KL coefficient `0.001`, oversampling `1.0`,
  seed `300`, and 31,596 previously seen prompts excluded.
- **3b:** continued 3a at a higher `8e-7 → 5e-7` cosine schedule with five warmup
  steps. Oversampling became `2.0`; the mixer used headroom `1.25` and zero slack.
  The summary records group reward/std filters at `0.95` and `1e-6`.
- **3c:** returned to g300 with `4e-7 → 1.5e-7`, ten warmup steps, KL coefficient
  `0.003` and gradient norm limit `0.5`. Its group filters remained in the summary.
- **3d:** returned to g300 with the same recorded rate/KL/norm settings, removed
  those group thresholds, and included the monitor-filter bypass fix. NLTK
  verifier resources were repaired during this run at local44/g344.

The old dashboard deliberately plotted the selected lineage and omitted retired
branches. This history preserves them separately. It also retains an unresolved
Run 1 detail: the stop record says g249, while its stitched telemetry extends to
g252. A telemetry row is not sufficient proof of a completed optimizer update.

## Evidence and remaining gaps

[run-history.json](run-history.json) contains source hashes, field-level provenance,
checkpoint relationships, and the exact partial settings available for 3a and 3b.
The pinned [original telemetry](https://github.com/OpenEuroLLM/post-training-hub/blob/34f57176b7bb82cb1e7292ae066870ab6a6e8a4e/results/rl/rl_trio_32k_live.json)
retains their complete step series. The
[3c halt commit](https://github.com/OpenEuroLLM/post-training-hub/commit/40b042f7612cae01cc77de50b87ac1724c2c9264)
records the g300–g370 comparison. The existing [provenance record](provenance.json)
describes all eight retained templates and their binding substitutions. Run 3c's
two files were recovered from retained TensorWave outputs on 17 December; they
have observed content hashes and no invented Git revision. Their original
150-step horizon remains intact despite the run stopping at step 110.

A bounded search of repository history, issues and local retained snapshots did
not find the initial Run 1 or 3a–3b executed TOMLs. Recover those files before
trying to reproduce these branches; filling gaps from 3d would create a new
experiment. Even the exact templates need verified model/data bytes, exclusion
cursors, dependency and container identities, and the historical runtime repairs.
