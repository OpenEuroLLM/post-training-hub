# 2026-12-21-ordinary-bf16-ifeval

A bounded seven-update ordinary BF16 Prime-RL recipe on a reviewed four-row IFEval subset. It includes two native preparation templates—combined single-node (schema 1) and split three-node (schema 2)—that both feed the same `./hub prime-rl run` and `./hub prime-rl postrun` commands. The earlier two-step recipe ([`2026-12-18-bounded-ifeval`](../2026-12-18-bounded-ifeval/README.md)) remains historical.

This 2K recipe is a short integration check. New Prelude RL training targets at least **32,768 tokens**; this recipe's results do not qualify that target. See the [32K validation results](../../../../../docs/PROGRESS.md#tensorwave-32k-rl-target-22-december).

## Recipe summary

- **Schedule:** 7 nonzero-learning-rate updates (`lr = 4e-7`), context `2048`, batch `32` / group `8`, final full checkpoint and HF export at step `7`.
- **Numerics:** BF16 compute with FP32 optimization and reduction. The templates retain the native BF16 controls (`TP=1`, preserved HF ops, FP32 output head, disabled prefix caching/chunked prefill, `request_drain`); see the template files and native `docs/native_bf16.md` for details.
- **Observed executions:** Ordinary `run` and `postrun` (audit and `oellm-eval`, skipping FP32 readback) completed on:
  - **TensorWave (schema 1):** 4 trainer GPUs + 1 sampler GPU on one host (native `e53f624e`, executed Hub `724f267`; [ledger](../../../../../docs/reviews/tensorwave-bf16-postrun-20261221.json)).
  - **LUMI (schema 2):** 2 trainer hosts (4 GPUs each) + 1 policy/coordinator host across 3 hosts (native `8c510506`, executed Hub `a10f010`; [ledger](../../../../../docs/reviews/bf16-three-node-postrun-20261221.json)).
- **Scope and status:** The templates have focused CPU checks; no new GPU execution is claimed for this public packaging. These unbound examples do **not** qualify a new parent model, runtime, or layout, and do **not** establish learning quality, 64K context, efficient serving, or release/descendant reuse.

## Files in this directory

| File | Purpose |
| --- | --- |
| [PROVENANCE.json](PROVENANCE.json) | Authenticated source-template hashes and the limited sanitization applied here |
| `rl.template.toml`, `site.single-node.toml` | Combined single-node (schema 1) recipe and site layout |
| `trainer.template.toml`, `orchestrator.template.toml`, `inference.template.toml`, `deployment.three-node.toml` | Split three-node (schema 2) component configs and deployment layout |
| `paths.example.json` | Unbound template for `paths.json` (private placeholders for local parent, reviewed four-row IFEval `save_to_disk` data, fastText/NLTK assets, site interfaces, and four native BF16 hashes) |
| `retention.args.example.json` | Example `oellm-eval` options for `postrun` |

## Next steps

1. **Get your environment and operator files:** Use the pinned native Prime-RL environment ([native source setup](../../../../../integrations/prime-rl/ORDINARY_BF16.md)), an operator-filled `paths.json` (built from `paths.example.json` with local assets and native worker hashes—nothing is downloaded from this repo), and a separate operator `runtime.json` for Hub execution ([operator handoff](../../../../../integrations/prime-rl/OPERATOR_BF16.md)).
2. **Edit and prepare** a fresh, non-relocatable absolute shared path `/abs/PREP` under the runtime profile's `site.work_root`, outside source/parent directories. Use the operator's native environment/container with the shared paths mounted and `RUNTIME_PYTHON` set to its Python:

   **Combined single-node (schema 1):**
   ```bash
   uv run --no-project --offline --python "$RUNTIME_PYTHON" python -m prime_rl.utils.prepare_rl \
     --config rl.template.toml \
     --site site.single-node.toml \
     --bindings paths.json \
     --pin-parent \
     --output /abs/PREP
   ```

   **Split three-node (schema 2):**
   ```bash
   uv run --no-project --offline --python "$RUNTIME_PYTHON" python -m prime_rl.utils.prepare_components \
     --trainer trainer.template.toml \
     --orchestrator orchestrator.template.toml \
     --inference inference.template.toml \
     --deployment deployment.three-node.toml \
     --bindings paths.json \
     --pin-parent \
     --output /abs/PREP
   ```

3. **Run training and inspect/postrun** from the Hub checkout in an existing Slurm allocation (`JOB_ID`) using your copied `retention.args.json` (see [Running Native Prime-RL](../../../../../docs/PRIME_RL_POSTRUN.md) for status gating, optional resident-weight verification, and retry rules):

   ```bash
   ./hub prime-rl run /abs/PREP \
     --bindings runtime.json \
     --allocation JOB_ID

   ./hub prime-rl postrun /abs/PREP \
     --bindings runtime.json \
     --evaluation-options retention.args.json \
     --allocation JOB_ID \
     --output NEW_DIRECTORY
   ```
