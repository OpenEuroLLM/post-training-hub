# Stage-2 Cooldown, Safety Calibration, Training & BF16 Merge Scripts

Exact scripts used to build the three Stage-2 cooldown mixtures from the Stage-1 unused remainder, run Gemma-4 safety calibration, execute 8-node FSDP2 SFT training, and perform the 3-way CPU `float32 -> bfloat16` weight merge (`S2-Merge-Trio-Safe`).

## Execution Order

1. **Stage-1 remainder & base Stage-2 mixtures** (`s2_2s_eu_dense_stripped_1p1b.parquet` and `s2_lc_specialist_1p0b.parquet`):
   - `build_stage2_remainder_and_mixes.py`
   - `finish_stage2_mixes_step4.py`
   - `scrub_nullbytes_s2.py`
2. **Short-think arm** (`s2_4_short_think_1p1b.parquet`, EN `/think` capped at `<= 6,144` tokens):
   - `build_s2_4_short_think.py`
3. **Safety calibration arm** (`s2_2s_safe_1p1b.parquet`):
   - `prep_safety_and_lc131k_fast.py` (extracts raw safety rows & benign-compliance candidates)
   - `run_gemma4_safety_filter.sbatch` → `filter_benign_contrast_gemma4.py` (2-GPU `gemma-4-31B-it` verification retaining `1_full_compliance` benign-contrast rows)
   - `build_s2_2s_safe.py` (removes `17,575` unverified safety rows; injects `34,506` verified benign-contrast + `8,000` sampled true-refusal rows)
   - `build_and_tok_s2_2s_safe.sbatch` / `tokenize_all_s2_py310.sbatch` (pre-tokenization)
4. **8-node FSDP2 SFT training (Stage 1 and Stage 2):**
   - `train_sft_8node.sbatch` with the corresponding YAML in [`configs/sft-v3/`](../../configs/sft-v3/)
5. **3-way CPU BF16 linear weight merge (`0.55 / 0.25 / 0.20`):**
   - `merge_s2_trio_safe_bf16.sbatch` (`UPLOAD_HF=0` by default; set `UPLOAD_HF=1` and provide `HF_TOKEN` to push to HuggingFace).
