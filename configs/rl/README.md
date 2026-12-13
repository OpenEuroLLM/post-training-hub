# Prelude 9B RLVR (`LumiOpen/prime-rl@poro3`) — Portable Recipe & Smoke Setup

Cluster-portable configuration templates, dual-LID prompt curation script, and step-timing profiler for running targeted **RLVR (Dr.GRPO + DPPO-Binary TV)** on **OpenEuroLLM Prelude 9B** (`openeurollm/prelude-base` SFT checkpoints) using [`LumiOpen/prime-rl`](https://github.com/LumiOpen/prime-rl/tree/poro3) (tested at commit `499fb3dd`).

## 1. Four Mandatory Prelude 9B Adaptations (vs. Poro 3 Qwen3.5)

1. **Default renderer (avoids `<|endoftext|>` crash):** `renderers/qwen3.py` hard-asserts `<|endoftext|>`, which does not exist in Prelude 9B's 256k vocab (`bos=1`, `eos=4`, `<|im_start|>=3`). Use:
   ```toml
   [renderer]
   name = "default"
   reasoning_parser = "think"
   tool_parser = "qwen3"
   enable_thinking = true
   ```
2. **Exact `</think>` token ID:** Prelude 9B uses `think_end_token_id = 17` (`<think>=18`, `</think>=17`; Poro 3 uses `248069`).
3. **Explicit length-penalty opt-out on `ifeval` and `/no_think` envs:**
   - Prelude `/no_think` pre-fills `<think>\n\n</think>\n\n` in the prompt, so `</think>` never appears in sampled tokens; without an explicit `[train.env.algo] type = "grpo"` opt-out, `_count_think_tokens` falls back to total output length and penalizes visible answer length.
   - Single-turn `ifeval-en`/`ifeval-fi` prompts can require minimum word counts that directly conflict with a length penalty, so they must also opt out via `[train.env.algo] type = "grpo"`.
4. **Single-node FSDP trainer + scalable rollout nodes:** Keep trainer FSDP (`dp_shard=8`) on 1 node (`8` GPUs, `enable_fp32_lm_head = false` on vLLM). Scale rollout throughput linearly by adding `N-2` rollout nodes (`-N 4` → `16` rollout GPUs; `-N 8` → `48` rollout GPUs).

## 2. Dual-LID Prompt Curation (`scripts/rl/build_prelude_rl_prompts.py`)

Before running RL with `language_reward` (`fastText lid.176.bin`, `scope = "answer"`), curate clean non-translated EU32 + balanced safety prompts:

```bash
python3 scripts/rl/build_prelude_rl_prompts.py \
  --eu-bridge /path/to/silo-sft-v1-eu-bridge.parquet \
  --eu-synth /path/to/euromultisynth-instruct-v0.1.parquet \
  --benign-verified /path/to/benign_contrast_verified.parquet \
  --safety-all /path/to/stage1_safety_all_extracted.parquet \
  --lid-model /path/to/lid.176.bin \
  --eval-xstest /path/to/xstest_prompts.csv \
  --out-dir /path/to/rl_data
```

**Validity gates enforced on every row:**
- **Dual fastText LID (`>= 0.70` on BOTH user prompt AND visible reference assistant answer with `<think>...</think>` stripped):** Ensures `prime-rl`'s runtime prompt-based `language_reward` predicts the exact right language AND confirms a valid answer is actually in that same language (catches subtle cross-lingual / code / translation prompts that prompt-only LID misses).
- **Translation-request filter:** Drops explicit translation prompts (`translate`, `traduis`, `übersetze`, `käännä`, etc.) so `language_reward` never penalizes obeying a translation instruction.
- **Eval decontamination:** Drops exact normalized SHA-256 and 80-char prefix matches against `XSTest`, `europa-alignment`, and `eu_fact_probe`.
- **Balanced 50/50 safety calibration:** `3,000` verified benign borderline (`SAFE_COMPLY` reference) + `3,000` harmful (`UNSAFE_REFUSE` reference), paired with `ZeroAdvantageFilter(enforce=true)` + `oversampling_factor = 2.0` so RL gradient concentrates on borderline splits.

## 3. Portable Launch & Step-Timing Profiling

```bash
# Step 1: Ultra-fast /no_think smoke & baseline floor (4 nodes, 30 steps)
PRIME_RL_DIR=/path/to/prime-rl \
POLICY_MODEL=/path/to/prelude-s2-final_clean \
JUDGE_MODEL=/path/to/Qwen3.6-35B-A3B \
RL_DATA_DIR=/path/to/rl_data \
RL_DATASETS_DIR=/path/to/datasets/RL \
CONTAINER=/path/to/primus_v26.2_moefix.sif \
RL_MODE=nothink_fast MAX_STEPS=30 BATCH_SIZE=256 \
  sbatch --account=<acct> --partition=<part> -N 4 --export=ALL scripts/rl/launch_prelude_9b_rlvr.sbatch

# Step 2: Mixed mode (hard math + EN/FI IF + MT-IFEval + EU32 + Safety) at 4 vs 8 nodes
RL_MODE=mixed MAX_STEPS=20 BATCH_SIZE=256 \
  sbatch --account=<acct> --partition=<part> -N 4 --export=ALL scripts/rl/launch_prelude_9b_rlvr.sbatch
RL_MODE=mixed MAX_STEPS=20 BATCH_SIZE=256 \
  sbatch --account=<acct> --partition=<part> -N 8 --export=ALL scripts/rl/launch_prelude_9b_rlvr.sbatch

# Step 3: Live monitoring via FastTrackML wandb_shim (TensorWave) or native W&B
#   On TensorWave, set WANDB_SHIM_DIR=/shared_silo/scratch/shared/tw-dashboard/wandb_shim
#   and FASTTRACKML_URL=http://tus1-vm-amd-k8s-001:5000 (no W&B API key required).
#   Every prime-rl `wandb.log(...)` call (per-env rewards, language_score, num_think_tokens,
#   pre_filters/all/zero_advantage/rate, time/step) streams straight into Tensorbase FastTrackML.

# Step 4: Offline step-timing & bottleneck breakdown
python3 scripts/rl/profile_rl_step_timing.py /path/to/prime-rl/outputs/<run_dir>
```

## 4. Files

- [prelude-9b-rlvr-mixed.toml.tmpl](prelude-9b-rlvr-mixed.toml.tmpl) — Full mixed recipe (`25%` math, `35%` EN/FI IF & MT-IFEval, `25%` EU32 `/think` + `/no_think`, `15%` safety calibration)
- [prelude-9b-rlvr-nothink-smoke.toml.tmpl](prelude-9b-rlvr-nothink-smoke.toml.tmpl) — Fast `/no_think` smoke recipe (`50%` EU32 + `50%` safety calibration, `2k` cap)
- `../../scripts/rl/build_prelude_rl_prompts.py` — Portable dual-LID + decontaminated prompt builder
- `../../scripts/rl/launch_prelude_9b_rlvr.sbatch` — Flexible N-node Slurm launcher (`>= 3` nodes)
- `../../scripts/rl/profile_rl_step_timing.py` — Step-level timing & bottleneck profiler
