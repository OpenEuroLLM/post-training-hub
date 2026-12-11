# Prelude 9B Post-Training (`r03`) — TensorWave MI325X Preparation

*Prepared: 2026-12-10 · Status: Staged & validated (no Slurm jobs submitted yet; awaiting launch green light)*

---

## 1. Upstream Recipe (`exps/sft-r03-hyperparameter-sweeps`)

- **Repository**: `https://github.com/OpenEuroLLM/post-training`
- **Branch / HEAD**: `exps/sft-r03-hyperparameter-sweeps` @ `491f3a402f610a92889f396e8c5dac6115e4a5ce` (`Add r03 SFT LR schedule sweep configs (HP1-HP4)`)
- **Cloned on `tw`**: `/shared_silo/scratch/jonathan.burdge/oellm-posttrain/post-training`
- **Framework**: TRL SFT (`backend: trl`, `method: sft`, **`trl==1.17.1`** required for selective activation checkpointing + TRL 1.x APIs) + **FSDP2** (`accelerate>=1.13.0`, `SHARDED_STATE_DICT`, `FULL_SHARD`, `TRANSFORMER_BASED_WRAP`)

### Shared `r03` Hyperparameters (all 4 sweep arms)

| Parameter | Upstream MN5 Value | TensorWave MI325X Port |
| --- | --- | --- |
| Base model | `prelude-long` (`openeurollm/prelude-long`) | `/shared_silo/scratch/models/prelude-base` (verified identical `18,187,181,536` B weights & `config.json` to `openeurollm/prelude-long`, `max_position_embeddings=262144`, `rope_theta=20000000`) |
| Tokenizer | `openeurollm/tokenizer-256k@qwen3-tokens` | Staged at `.../models/tokenizer-256k-qwen3-tokens` (SHA-256 `9f689afc8015be70...`) |
| Attention | `flash_attention_3` (NVIDIA Hopper-only) | **`flash_attention_2`** (ROCm `flash_attn 2.8.3` pre-installed in container) |
| Precision / Kernels | `bf16: true`, `use_liger_kernel: true` | `bf16: true`, `use_liger_kernel: true` (`liger-kernel==0.8.6` with native HIP/ROCm dispatch) |
| Activation Ckpt | `gradient_checkpointing: true`, `use_reentrant: false`, `early_stop: false`, `selective: true`, `selective_save_modules: [down_proj]` | Identical |
| Sequence / Packing | `max_seq_length: 32768`, `packing: true`, `truncated_span_action: "drop"` | Identical |
| Chat Template | `qwen3` (`assistant_only_loss=True`, EOS aligned to `<\|im_end\|>` id `4`) | Identical (verified on row 0) |
| Thinking Conditioning | `enable: true`, `default_mode_omission_probability: 0.5` | Identical |
| Batch Size | `effective_batch_size: 32` (`per_device=1`, 8×4 H100 = 32 GPUs, `grad_accum=1`, ~1.05M tok/step) | **4 nodes × 8 MI325X = 32 GPUs (`grad_accum=1`)** default; also valid: 2 nodes (`grad_accum=2`) or 1 node (`grad_accum=4`). *Note: 8 nodes (64 GPUs) is rejected by `post-training` unless `effective_batch_size` is raised to 64.* |
| Budget / Optim | `num_train_epochs: 2` (~2,688 steps), `lr: 2.0e-5`, `warmup_steps: 0.03`, `weight_decay: 0.0`, AdamW `(0.9, 0.95, 1e-8)`, `seed: 42` | Identical |
| Checkpointing | `save_steps: 250`, `save_total_limit: 2`, `inference_checkpoint_steps: 1000` | Identical |

### LR Schedule Sweep Arms (HP1–HP4)

| Arm | TensorWave Config | `lr_scheduler_type` | `lr_scheduler_kwargs` |
| --- | --- | --- | --- |
| **HP1** | `configs/sft-r03-hp1-linear-to-0-tw.yaml` | `linear` | `null` |
| **HP2** | `configs/sft-r03-hp2-linear-to-2e-6-tw.yaml` | `polynomial` | `{lr_end: 2.0e-6, power: 1.0}` |
| **HP3** | `configs/sft-r03-hp3-cosine-to-0-tw.yaml` | `cosine` | `null` |
| **HP4** | `configs/sft-r03-hp4-cosine-to-2e-6-tw.yaml` | `cosine_with_min_lr` | `{min_lr: 2.0e-6}` |

---

## 2. Dataset Audit & Staging (`en-dolci-75pct_eu-synthetic-35lang`)

- **Hub Repo**: `openeurollm/Prelude-SFT-ratio-study-mixes` (public, commit `9b5266a0f318f5e61df62aa1ac4cb930c5bd42c4`)
- **Staged Subset Only**: `en-dolci-75pct_eu-synthetic-35lang` (`mixes/r03_prelude20m-sft_en-dolci-75pct_eu-synthetic-35lang.{parquet,json}`)
- **Local Path on `tw`**: `/shared_silo/scratch/jonathan.burdge/oellm-posttrain/data/Prelude-SFT-ratio-study-mixes/`
- **Verified Stats**:
  - **Parquet size**: `2,730,433,394` bytes (**2.54 GiB**, valid `PAR1` header/footer, 97 row groups; ~4.49 GiB Arrow in-memory)
  - **Rows**: **1,936,222** (`1,452,166` `dolci_en` [75%] + `484,056` across 35 EU synthetic languages [25%, ~13,830 rows/lang])
  - **Tokens**: `1,408,511,915` (~1.41B tokens → ~1,344 packed 32k steps/epoch, ~2,688 steps for 2 epochs)
  - **Schema**: `id`, `source`, `lang`, `n_tokens` (`int32`), `tools` (`large_string`), `messages` (`large_list<struct<role, content, function_calls, functions>>`)
  - **Fast smoke slice**: `r03_smoke_20k.parquet` (row group 0 = `20,000` rows, ~28 MB) for quick 1-node smoke validation
- **Disk Space on `tw`**: `/shared_silo` has **5.3 TiB free** (223T / 228T used, 98% — keep `save_total_limit: 2` and avoid duplicating 13 GB SIFs).

---

## 3. Container & ROCm MI325X (`gfx942`) Compatibility Audit

| Container on `tw` | Python / ROCm / Torch | FlashAttn | Suitability |
| --- | --- | --- | --- |
| **`/shared_silo/scratch/containers/primus_v26.2_moefix.sif`** *(Selected)* | Python 3.12 · ROCm 7.2.0 (signal-pool leak fixed) · PyTorch 2.10 · Triton 3.6 | **`flash_attn 2.8.3` (cp312, gfx942) pre-installed** | **Primary**: Zero C++ rebuild; lightweight 526 MB Python 3.12 wheel overlay adds exact `trl==1.17.1` stack |
| `/shared_silo/scratch/containers/primus_v26.5-pytorch2.12-te2.15.sif` | Python 3.12 · ROCm 7.15 preview · PyTorch 2.12 · Triton 3.7.1 | `flash_attn 2.8.3` pre-installed | Backup (same overlay works via `CONTAINER_IMAGE=...`) |
| `.../model-factory-gpu-trial-20260914/.../rocm7.2.4-py3.12-torch2.9.1.sif` | Python 3.12 · ROCm 7.2.4 · PyTorch 2.9.1 · Triton 3.5.1 | None pre-installed | Matches LUMI base, but would require `sdpa` or compiling ROCm `flash-attn` |
| `/shared_silo/scratch/containers/rocm_primus_v25.11*.sif` | **Python 3.10** · ROCm 7.1 | `flash_attn 2.8.3` (cp310) | **Incompatible**: `trl==1.17.1` & `post-training` require Python `>=3.11` (3.12) |

### Prepared Python 3.12 Overlay (`/shared_silo/scratch/jonathan.burdge/oellm-posttrain/overlay/site-packages`, 526 MiB)
Pre-installed from locked wheels (`env/overlay-requirements.txt`, excluding `torch`/`triton`/`numpy`/`cuda-*` so container ROCm libraries stay authoritative):
- `trl==1.17.1`, `accelerate==1.16.0`, `transformers==5.24.1`, `datasets==5.0.0`, `huggingface-hub==1.33.0`, `tokenizers==0.23.3`, `safetensors==0.8.0`, `liger-kernel==0.8.6`, `kernels==0.19.1`, `pyarrow==26.0.1`, `omegaconf==2.4.0`, `wandb==0.31.3`, `tensorboard==2.22.0`
- **Conflict caught & resolved**: `datasets==5.0.0` requires `huggingface-hub<2.0`, whereas latest `transformers==5.27.0` requires `huggingface-hub>=2.4.0`. Pinning `transformers==5.24.1` + `huggingface-hub==1.33.0` resolves cleanly.
- **Note on `MFUCallback`**: `src/post_training/callbacks/mfu.py` only lists H200/H100/A100/MI250X; on MI325X it safely warns and skips `throughput/mfu` (does not fail). Adding `"MI325X": 1307.0` is an optional future 1-line enhancement.

### TensorWave Slurm & Networking Rules (Verified)
- Every `.sbatch` uses `#SBATCH --account=amd-tw-verification` and `#SBATCH --partition=amd-tw-verification` (with commented `--partition=amd-tw-backlog --qos=backlog` option) and **zero** references to `hissu` or nodes `g43`/`g56`/`g61`.
- Uses `apptainer exec --rocm` + conditional Broadcom RDMA provider bind (`/usr/local/lib/libbnxt_re-rdmav34.so:/usr/lib/x86_64-linux-gnu/libibverbs/libbnxt_re-rdmav34.so`), `NCCL_SOCKET_IFNAME=eno0`, `GLOO_SOCKET_IFNAME=eno0`, `RCCL_NET_GDR_LEVEL=2`, `RCCL_MSCCL_ENABLE=0`, `HSA_NO_SCRATCH_RECLAIM=1`, `PYTORCH_HIP_ALLOC_CONF=expandable_segments:True`, and unsets `CUDA_DEVICE_MAX_CONNECTIONS` for FSDP2 overlap.

---

## 4. Prepared Paths on `tw`

Root: `/shared_silo/scratch/jonathan.burdge/oellm-posttrain/`

- `post-training/` — git clone of `OpenEuroLLM/post-training` @ `491f3a4`
- `data/Prelude-SFT-ratio-study-mixes/r03_prelude20m-sft_en-dolci-75pct_eu-synthetic-35lang.{parquet,json}` — staged & verified
- `data/Prelude-SFT-ratio-study-mixes/r03_smoke_20k.parquet` — 20k-row slice for fast 1-node smoke test
- `models/prelude-base` → `/shared_silo/scratch/models/prelude-base` (verified)
- `models/tokenizer-256k-qwen3-tokens/` — staged & SHA-256 verified
- `env/tw.env`, `env/overlay-requirements.txt`, `env/overlay-full.lock`
- `overlay/site-packages/` — installed cp312 wheel overlay (`trl==1.17.1`)
- `configs/sft-r03-hp{1..4}-*-tw.yaml` & `configs/sft-r03-smoke-1node-tw.yaml` — all 5 validated via `PostTrainingConfig.load()`
- `scripts/`:
  - `stage_dataset.sh` & `stage_dataset.sbatch`
  - `check_container.sbatch`
  - `tokenize_sft_r03.sbatch`
  - `smoke_sft_r03_1node.sbatch`
  - `train_sft_r03_multinode.sbatch`

---

## 5. Launch Sequence (Once Green-Lit)

Run from `tw` (`ssh tw`):

```bash
ROOT=/shared_silo/scratch/jonathan.burdge/oellm-posttrain

# Step 1: 1-GPU container + TRL 1.17.1 + ROCm/FA2/Liger preflight (~2 min)
sbatch "$ROOT/scripts/check_container.sbatch"

# Step 2: 1-node (8 MI325X) 15-step smoke test (FSDP2 + selective ckpt + Liger + FA2 + ckpt save)
sbatch "$ROOT/scripts/smoke_sft_r03_1node.sbatch"

# Step 3: 1-GPU tokenize/pack full dataset into shared HF_DATASETS_CACHE (~15-40 min)
# IMPORTANT: Use the EXACT same config YAML, data.num_proc, sft.dataset_num_proc, container,
# and HF_DATASETS_CACHE as Step 4 — changing data.num_proc or Python/datasets version causes
# a full HF datasets cache miss and risks multi-node rank timeouts while rank 0 re-tokenizes.
sbatch "$ROOT/scripts/tokenize_sft_r03.sbatch" \
  "$ROOT/configs/sft-r03-hp1-linear-to-0-tw.yaml"

# Step 4: Full 4-node (32 MI325X) r03 SFT run (default HP1; pass HP2/HP3/HP4 YAML as $1)
sbatch "$ROOT/scripts/train_sft_r03_multinode.sbatch" \
  "$ROOT/configs/sft-r03-hp1-linear-to-0-tw.yaml"

# Optional 2-node (16 MI325X, grad_accum=2) or backlog QoS override:
# sbatch --nodes=2 --partition=amd-tw-backlog --qos=backlog \
#   "$ROOT/scripts/train_sft_r03_multinode.sbatch" \
#   "$ROOT/configs/sft-r03-hp1-linear-to-0-tw.yaml"
```
