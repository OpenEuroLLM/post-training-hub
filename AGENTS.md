# AGENTS.md — Operating Guide for AI Agents in `OpenEuroLLM/post-training-hub`

This repository is the **coordination home and glue** for OpenEuroLLM post-training — **not** the training engine (`OpenEuroLLM/post-training`) and **not** the evaluation harnesses (`lighteval`, `lm-eval`, `Harbor`, `JudgeArena`). Upstream repos are pinned in [`configs/external-repos.yaml`](configs/external-repos.yaml).

## Golden Rules (Enforced by Code)

1. **Always run the full validator + test suite before committing or opening a PR:**
   ```bash
   python3 scripts/validate_registry.py
   PYTHONPATH=. pytest -q
   ```
   Never bypass or weaken checks in `scripts/validate_registry.py` or `tests/`.
2. **Keep core configs and Python tools cluster-agnostic:**
   - Never hardcode cluster filesystem paths (e.g. `/shared_silo/...`, `/scratch/...`), usernames, or Slurm partitions inside `configs/mixes/`, `configs/eval-suites/`, `configs/views/`, `datasets/`, or portable `scripts/{clean,mixes,eval}/`.
   - Put all cluster-specific setup, Slurm wrappers, and path mappings under `clusters/<cluster>/`.
3. **Never vendor raw dataset text, benchmark prompts, weights, or secrets:**
   - Track only metadata, audit cards, declarative YAML specs, portable cleaning/materialization/rendering scripts, and compact aggregate result JSONs + figures.
4. **Enforce dataset & mix governance:**
   - Every dataset used in a mix must be registered in `datasets/registry.yaml` with a matching 6-section audit card in `datasets/audits/<id>.md`.
   - Hard **`<= 2.0×` max-epoch ceiling** across all mixes in `configs/mixes/*.yaml` (for full-scale runs, prefer `<= 1.80×` Stage 1 + `0.20×` Stage-2 reserve).
   - **Llama-derived datasets are strictly excluded** (viral license). Other license edge cases (`CC-BY-SA`, proprietary teachers) should be documented transparently in the dataset's audit card rather than silently assumed.
5. **Enforce evaluation & language standards:**
   - All European aggregates filter strictly to the **35 OpenEuroLLM release languages** in `configs/target-languages.yaml` (never include Russian `ru` or Georgian `ka` in EU roll-ups).
   - Anchor every comparison to a versioned suite in `configs/eval-suites/` (`sft-ablation-v1` for fast `0.5B–2B` pilots; `posttrain-broad-v1` + optional `+ruler`, `+tblite`, `+val-loss` for release candidates).
   - Never cite single-seed `1–4 pp` deltas on small-N generative tasks (`AIME25` `n=30`, `GPQA` `n=198`) as decisive wins.

## Common Agent Workflows

| Task | Exact Files to Touch | Verification Command |
|---|---|---|
| **Add / audit a dataset** | `datasets/registry.yaml`, `datasets/audits/<id>.md`, optional `scripts/clean/<script>.py` | `python3 scripts/validate_registry.py` |
| **Propose a new SFT mix** | `configs/mixes/<mix-id>.yaml` (strictly `<= 2.0×`) | `python3 scripts/mixes/materialize_mix.py --mix <yaml> --plan-only && python3 scripts/validate_registry.py` |
| **Log a new experiment** | `experiments/<exp>.yaml` (from `experiments/_template.yaml`) | `python3 scripts/validate_registry.py` |
| **Submit ablation eval results** | `results/canary/<run-tag>.json` + `results/canary/per_lang/<run-tag>.json`, then re-run renderers in `configs/views/ablation-view-v1.yaml` | `python3 scripts/validate_registry.py && PYTHONPATH=. pytest -q` |
| **Add a cluster adapter** | `clusters/<cluster>/README.md` + scheduler wrappers | `python3 scripts/validate_registry.py` |
| **Record an open question** | `docs/open-questions.md` | `python3 scripts/validate_registry.py` |
