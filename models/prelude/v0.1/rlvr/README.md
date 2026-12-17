# RLVR Continuations

These native `prime-rl` recipes capture the unreleased RLVR continuations that follow **Prelude v0.1** (the pre-RL SFT release). They are organized as simple native trainer and orchestrator templates pinned to engine commit `bd555379`.

## Available Recipes

| Recipe | Starts From | Horizon | Outcome |
| :--- | :--- | :--- | :--- |
| [`run1_j66852`](run1_j66852/) | Run 1 (g60) | 240 | Selected local 90 / g150 (later stopped on KL) |
| [`run2_j67029`](run2_j67029/) | `run1_j66852` (g150) | 250 | Selected local 150 / g300 |
| [`run3c_j67483`](run3c_j67483/) | `run2_j67029` (g300) | 150 | Halted at local 110 / g410 (recovered from TensorWave files) |
| [`run3d_j67615`](run3d_j67615/) | `run2_j67029` (g300) | 150 | Selected local 150 / g450 |

Preserve each recipe's configured horizon, as it controls the training schedule.

**Incomplete history:** The initial Run 1 config (job 66833, g0–60) is missing. Run 3a (job 67141, g300–380) and Run 3b (job 67403, from 3a local 80 to g412) have only partial settings and are not runnable recipes yet. Because Run 3a, 3c, and 3d branch independently from Run 2 (g300), global step numbers collide across branches.

## Preparing a Run

Install the local component-preparer patch documented in the [prime-rl integration guide](../../../../integrations/prime-rl/README.md), then render a recipe into a fresh output directory:

```bash
uv run python -m prime_rl.utils.prepare_components \
  --trainer run3d_j67615/train_config.toml \
  --orchestrator run3d_j67615/orch_config.toml \
  --bindings my-bindings.json \
  --output /path/to/new-run-dir
```

Your bindings JSON must map only the selected recipe's `${NAME}` placeholders to strings. Use `bindings.example.yaml` as an inventory of expected inputs and site paths, but do not pass the YAML file directly to the preparer. Native `resume_step = -1` behavior is retained; see the integration guide for output-reuse and interface details.

## Validation & Scope

All four recipes pass native CPU config checks, and sampler and think-format CPU checks pass. These RLVR recipes have not been qualified on GPUs in this integration.

Running a recipe still requires supplying checkpoint and data bytes, external exclusion cursors, inference/judge servers, and runtime inputs. Substituting missing inputs or changing engine code creates a new named experiment derived from history rather than an exact replay.

## Reference

- **Lineage & Run 3 variants:** [RUN_HISTORY.md](RUN_HISTORY.md) and [run-history.json](run-history.json)
- **Engine pin, sources & hashes:** [provenance.json](provenance.json)
- **Native preparer & runtime behavior:** [../../../../integrations/prime-rl/README.md](../../../../integrations/prime-rl/README.md)
