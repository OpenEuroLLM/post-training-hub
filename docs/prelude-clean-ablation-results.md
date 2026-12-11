# Prelude 9B Clean Post-Training — Live Ablation & Initial Results Report

*Last Updated: 2026-12-11 04:04 EET · Status: **WAVES 1 & 2 100% COMPLETE (7/7 CANARIES `0:0`) & ALL 56 GPUs HOT ON WAVE 3!** — `Exp 2C` (`Silo-EN no-Rep24`) leads `EUROPA` (`87.7%/86.8%`) & `BFCL` (`84.1%`); `Exp 2B` (`Dolci-Think EN`) leads `AIME25` (`34.2%`, 3× Silo), `GPQA` (`29.3%`), `Multi-IF T3` (`35.4%`), & `Known EU Recall` (`77.5%`); `Exp 2D` (`50/50 Hybrid`) leads `HumanEval+` (`78.7%`), `FLORES+` (`0.860/0.903`), & `Lang Match` (`99.2%`); **Wave 3 Batch A (`3A–3D` + `2E`) running on all 5 TW nodes (`40 GPUs`)**, Batch B (`4A–4D` 65k LC + `5B/5A` LR) queued behind; MF running `LCB v6` + `Global-MMLU` (`16 GPUs`); `15 TiB` free, `HISSU_JOBS=0` · Companion Plan: [`prelude_clean_posttrain_roadmap.md`](./prelude-clean-posttrain-roadmap.md)*

---

## 1. Executive Summary (Live Snapshot)

- **Pipeline Code Validation (Gates 1–4): 100% PASS** on TensorWave MI325X (`amd-tw-verification`, `HISSU_JOBS=0`), catching **3 real upstream bugs** before burning pilot compute:
  1. **`transform: null` tool-use bug in Arjun's `r03` YAML:** `6.55%` of `r03` (`~127k` rows) were silently collapsing into 7-token empty targets (`<think>\n\n</think>\n\n<|im_end|>`) — fixed via `transform: dolci_tool_use` (`1,465/1,466` tool rows verified clean).
  2. **Stale `151645` (`' Уточ'`) stop token in `prelude-base/generation_config.json`:** Stripped cleanly via symlinked base metadata + [`finalize_inference_ckpt.py`](../scripts/validation/finalize_inference_ckpt.py) (`bos=1, eos=[4]`).
  3. **ROCm `BF16` export & disk hygiene:** Verified `flash_attention_2` + Liger `0.8.6` + selective ckpt (`|ΔL| = 2.63e-4` vs. `fp32` ground truth, `69,050 tok/s/node`, bit-exact FSDP2 resume), cast exports `F32 (34 GiB) → BF16 (17 GiB)` with `use_cache: true`, and auto-prune `102 GiB` transient optimizer shards.
- **CPU Dataset Cleaning Complete (Waves 1 & 2, 0 GPU):** Reproducible CLI scripts mirrored in [`scripts/posttrain_clean/`](../scripts/clean/) scrubbed `47,762` rows from `r03`, `281,716` rows from `Silo-SFT-v1 EN` (incl. `100%` of unspecified-license `SYNTHETIC-2`), `136,174` rows from `Dolci-Think-SFT EN` (incl. `100%` of `SYNTHETIC-2`, `Olmo Identity`, and `52k` CJK `<think>` leaks), and `179` defective rows from `openeurollm-model-identity`. Also caught `8.64%` verbatim NVIDIA RULER template overlap + `17.45%` `asst > 8k` verbatim doc dumps in `LumiOpen/synth-long-context-SFT`.
- **Overnight Campaign:** Wave 1 (`Exp 1A/1B/1C`) launched; Wave 2 (`Exp 2A/2B/2C`) & Wave 3 (`Exp 3A/3B`, `Exp 4A/4B`) slices prepping now. Results will be populated below every 30 minutes as each Canary Eval lands.

---

## 2. Live Experiment Campaign Board (`HISSU_JOBS=0`)

| Wave | Arm | Train Job | Canary Job | Mix (500M tok, `LR 2e-5` cos→`2e-6`, 1n × 8 MI325X) | Status | ETA (EET) |
|---|---|---|---|---|---|---|
| **W1** | **`Exp 1A` (`r03-raw`)** | `66042` (**DONE**, `02:09:31`) | `66083` (**DONE 7/7**) + MF `BFCL`/`Belebele`/`GMMLU` | `71.4%` Dolci-EN + `28.6%` raw EuroMS (`ka/ga`/glitches) + `dolci_tool_use` | **COMPLETE (`0.6787`, 7/7 Canary + MF)** | Done |
| **W1** | **`Exp 1B` (`r03-clean`)** | `66043` (**DONE**, `02:09:56`) | `66090` (**DONE 7/7**, `21m44s`) + MF `BFCL`/`Belebele`/`GMMLU` | `75.0%` Dolci-EN + `25.0%` cleaned EuroMS (33L @ `3.79M`/L) + `dolci_tool_use` | **COMPLETE (`0.6942`, 7/7 Canary + MF — BEATS 1A!)** | Done |
| **W1** | **`Exp 1C` (`Propella @ 2e-5`)** | `66044` (**DONE**, `02:53:39`) | `66091` (**DONE 7/7**) + MF `BFCL`/`Belebele` | `100%` stratified `Propella-Excellent-SFT` (`57.1%` `<think>`, `77.7%` 5L MT) | **COMPLETE (`0.4918` — QUARANTINE CONFIRMED)** | Done |
| **W2** | **`Exp 2A` (`Silo-EN clean`)** | `66055` (**DONE**, `02:42:16`) | `66092` (**DONE 7/7**) + MF `GPQA`/`BFCL`/`LCB`/`GMMLU` | `40%` clean `Silo-SFT-v1 EN` (`<think>`) + `35%` Dolci-EN + `25%` clean EuroMS + clean identity | **COMPLETE (`0.5902`, `Fab 71.4%`, `BFCL 83.2%`)** | Done |
| **W2** | **`Exp 2B` (`Dolci-Think EN`)** | `66056` (**DONE**, `02:49:13`) | `66093` (**DONE 7/7**) + MF `GPQA`/`BFCL`/`LCB`/`GMMLU` | `40%` clean `Dolci-Think-SFT EN` (`<think>`) + `35%` Dolci-EN + `25%` clean EuroMS + clean identity | **COMPLETE (`0.7383` — #1 `AIME25 34.2%`, `GPQA 29.3%`, `MIF 35.4%`, `Known 77.5%`)** | Done |
| **W2** | **`Exp 2C` (`Silo-EN no-Rep24`)** | `66057` (**DONE**, `02:43:05`) | `66094` (**DONE 7/7**) + MF `GPQA`/`BFCL`/`LCB`/`GMMLU` | Same as `2A`, keeping `Rep24 >= 3` & script leaks (`SYNTHETIC-2` still dropped) | **COMPLETE (`0.5836` — #1 `EUROPA 87.7%`, `BFCL 84.1%`, `Belebele 82.0%`)** | Done |
| **W2** | **`Exp 2D` (`Silo 50 / Dolci-MT 50`)** | `66081` (**DONE**, `02:44:39`) | `66095` (**DONE 7/7**) + MF `GPQA`/`BFCL`/`LCB`/`GMMLU` | `20%` `Silo-EN` + `20%` multi-turn-biased `Dolci-Think EN` (`64.3%` MT = `22×` boost) + `35%` Dolci-EN + `25%` clean EuroMS + clean identity | **COMPLETE (`0.6689` — #1 `HE+ 78.7%`, `bpb 0.860`, `Lang 99.2%`)** | Done |
| **W2+** | **`Exp 2E` (`Silo-2C 50 / Dolci-MT 50`)** | `66105` (**RUNNING**, `g49`) | `66106` (fast, `SKIP_AIME25=1`) | `20%` `Exp 2C` `Silo-EN (no-Rep24)` + `20%` `Dolci-Think MT` + `35%` Dolci-EN + `25%` clean EuroMS | **RUNNING (`g49`, stacking `2C`+`2D` wins)** | ~06:25 |
| **W3** | **`Exp 3A` (`40% EU share`)** | `66097` (**RUNNING**, `g55`) | `66098` (fast, `SKIP_AIME25=1`) | `Exp 2C` shifted to `35% <think> / 25% Dolci-EN / 40% clean EuroMS` | **RUNNING (`g55`, `20.5%`, `loss=0.647`)** | ~05:55 |
| **W3** | **`Exp 3B` (`+5% FinePDFs EU`)** | `66099` (**RUNNING**, `g47`) | `66100` (fast, `SKIP_AIME25=1`) | `Exp 2C` + `5%` native `FinePDFs` EU 34L replay (`29.2M` tok, incl. `ga` & 50/50 `sr` Cyrl/Latn) | **RUNNING (`g47`, `12.3%`, `loss=0.683`)** | ~06:05 |
| **W3** | **`Exp 3C` (`+6% Silo EU Bridge`)** | `66101` (**RUNNING**, `g53`) | `66102` (fast, `SKIP_AIME25=1`) | `Exp 2C` + `~30M` tok balanced `[EU → EN <think> → EU]` bridge across 12 cleanest EU langs | **RUNNING (`g53`, `12.3%`, `loss=0.631`)** | ~06:05 |
| **W3** | **`Exp 3D` (`+7% Apache-2.0 MT-IF`)** | `66103` (**RUNNING**, `g51`) | `66104` (fast, `SKIP_AIME25=1`) | `Exp 2C` + `7%` prefix-split `smoltalk2/multi_turn_reasoning_if_think` (`33/33/33` T1/T2/T3, zero Llama) | **RUNNING (`g51`, `4.1%`, `loss=0.730`)** | ~06:15 |
| **W3** | **`Exp 4A` (`LC: both excluded`)** | `66107` (queued, `65k` pack) | `66108` + MF `RULER` | `Exp 2C` + `5%` clean `synth-long-context` (**0 RULER overlap**, **`asst<=8k`**, `idk` off, `65k` pack @ `bs=16`) | Queued (Batch B) | ~06:30 start |
| **W3** | **`Exp 4B` (`LC: +Flag #1 RULER`)** | `66109` (queued, `65k` pack) | `66110` + MF `RULER` | Same as `4A`, **adding back Flag #1** (5 RULER-overlap tasks, `11.7%` tok) | Queued (Batch B) | ~06:30 start |
| **W3** | **`Exp 4C` (`LC: +Flag #2 echoes`)** | `66111` (queued, `65k` pack) | `66112` + MF `RULER` | Same as `4A`, **adding back Flag #2** (`asst>8k` `untie-knots-reco` echoes, `23.8%` tok) | Queued (Batch B) | ~06:30 start |
| **W3** | **`Exp 4D` (`LC: +idk MCQ`)** | `66113` (queued, `65k` pack) | `66114` + MF `RULER` | Same as `4A`, keeping `idk` 1-letter MCQ rows (`18.0%` tok of LC slice) | Queued (Batch B) | ~06:30 start |
| **W4** | **`Exp 5B` (`LR 4e-5 → 4e-6`)** | `66115` (queued) | `66116` (fast) | `Exp 2C` mix at `LR = 4e-5` cos→`4e-6` (tests higher LR on `<think>` closure vs. forgetting) | Queued (Batch B) | ~06:30 start |
| **W4** | **`Exp 5A` (`LR 1e-5 → 1e-6`)** | `66117` (queued) | `66118` (fast) | `Exp 2C` mix at `LR = 1e-5` cos→`1e-6` (tests ultra-conservative LR retention) | Queued (Batch C) | ~08:30 start |

---

## 3. Live Canary Eval Scorecard (Updated Automatically Every 30 Min)

### Reference Anchors & Min Targets

| Checkpoint | `FLORES+` 35L bpb ↓ | `FLORES+` Tier-C ↓ | `WMT24++` chrF++ ↑ | `WMT24++` Avg Tok | `SimpleQA` EU-8 ↑ | `SimpleQA` Abst % ↓ | `Halu 10L` Fab ↓ / Known ↑ / Lang ↑ | `EUROPA` Def / Thk / Rep24 | `IFBench` / `Multi-IF` T3 | `HumanEval+` / `AIME25` |
|---|---:|---:|---:|---:|---:|---:|---|---|---|---|
| **`Prelude Base (256k)`** *(5-shot)* | `0.829` | `0.886` | `58.99` | `71.2` | `4.44%` | `0.06%` | N/A | N/A | N/A | `56.1` / N/A |
| **`Marianna SFT v2`** (`LR 2e-5`) | `0.862` | `0.921` | `57.80` | `71.5` | `4.19%` | `0.11%` | `97.7` / `53.8` / `97.0` | `75.4` / `70.9` / `31.9%` | `18.3` / `27.8` | `75.0` / `42.9` |
| **`SFT run3`** (`-dolci-inst`, `LR 8e-5`) | `1.304` | `1.476` | `55.98` | `80.1` | `2.56%` | `3.28%` | `72.3` / `16.2` / `95.4` | — | — | — |
| **`Prelude DPO-AD`** | `1.397` | `1.563` | `49.40` | `146.9` | `0.56%` | `35.33%` | `8.2` / `18.8` / `96.2` | `90.5` / `88.7` / `5.6%` | `20.0` / `41.1` | `65.2*` / `31.7` |
| **`Gemma-4-12B-it`** *(target zone)* | — | — | `61.3` | — | `6.19%` | `14.2%` | `19.1` / `60.0` / `99.6` | `99.1` / `98.8` / `16.1%` | `63.3` / `76.1` | `96.3` / `72.5` |
| **Clean SFT Min Target** *(soft reference)* | **`<= 0.95`** | **`<= 1.05`** | **`>= 57.0`** | **`<= 85`** | **`>= 3.5%`** | **`<= 10%`** | **Known `>= 45%`**, **Lang `>= 95%`** | **Acc `>= 88%`**, **Rep24 `<= 15%`** | **`>= 25` / `>= 40`** | **`>= 75` / `>= 40`** |

### Wave 1–3 Pilot Results *(Populating Live)*

![Prelude 9B Clean Post-Training Single-Point Ablation Scorecard](../figures/clean-ablation-scorecard.png)

| Pilot Arm | Train Loss (Final) | `FLORES+` 35L bpb ↓ | `FLORES+` Tier-C ↓ | `WMT24++` chrF++ ↑ | `WMT24++` Avg Tok | `SimpleQA` EU-8 ↑ | `SimpleQA` Abst % ↓ | `Halu 10L` Fab ↓ / Known ↑ / Lang ↑ | `EUROPA` Def / Thk / Rep24 | `IFBench` / `Multi-IF` T3 | `HumanEval+` / `AIME25` |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|---|
| **`Exp 1A` (`r03-raw-500m`)** | **`0.6787`** (`81.83%` acc) | **`0.865`** | **`0.915`** | **`57.98`** (`31.04` BLEU) | — | **`4.19%`** (`7.50%` EN) | **`1.38%`** | **`97.7` / `76.2` / `98.4`** | **`77.0`** / — (`10.2%`) | **`19.0`** / **`78.5→26.8`** | **`71.3` / `2.1`** |
| **`Exp 1B` (`r03-clean-500m`)** | **`0.6942`** (`BF16+meta PASS`) | **`0.863`** | **`0.907`** | **`58.09`** (`31.06` BLEU) | — | **`3.94%`** (`7.50%` EN) | **`0.88%`** | **`95.9` / `73.8` / `98.4`** | **`76.9`** / — (**`7.0%`**) | **`21.3`** / **`76.7→29.4`** | **`68.9` / `4.2`** *(MF `69.8`/`4.6`)* |
| **`Exp 1C` (`propella-raw-500m`)** | **`0.4918`** | **`0.837`** | **`0.867`** | **`57.33`** (`29.91` BLEU) | — | **`2.50%`** | **`7.19%`** | **`86.4` / `73.8` / `97.2`** | **`82.0`** / — (**`24.1%`**) | **`18.0`** / **`55.1→14.2`** | **`78.0` / `36.7`** |
| **`Exp 2A` (`silo-en-think-500m`)** | **`0.5902`** | **`0.863`** | **`0.908`** | **`57.73`** (`30.80` BLEU) | — | **`3.31%`** | **`9.50%`** | **`71.4` / `73.8` / `97.8`** | **`82.3` / `82.9`** (`16.1%`) | **`15.3`** / **`62.3→30.8`** | **`73.2` / `11.7`** |
| **`Exp 2B` (`dolci-think-en-500m`)** | **`0.7383`** | **`0.861`** | **`0.906`** | **`57.50`** (`30.63` BLEU) | — | **`3.69%`** | **`4.06%`** | **`88.6` / `77.5` / `97.4`** | **`77.8` / `77.0`** (`11.8%`) | **`15.7`** / **`65.5→35.4`** | **`68.9` / `34.2`** |
| **`Exp 2C` (`silo-en-no-rep24-500m`)** | **`0.5836`** | **`0.861`** | **`0.905`** | **`57.73`** (`30.70` BLEU) | — | **`3.88%`** | **`3.06%`** | **`85.9` / `73.8` / `98.0`** | **`87.7` / `86.8`** (`13.8%`) | **`15.7`** / **`59.8→30.8`** | **`76.2` / `12.1`** |
| **`Exp 2D` (`silo50-dolcimt50-500m`)** | **`0.6689`** | **`0.860`** | **`0.903`** | **`57.61`** (`30.78` BLEU) | — | **`3.88%`** | **`9.56%`** | **`84.5` / `75.0` / `99.2`** | **`83.9` / `84.1`** (`12.6%`) | **`14.3`** / **`62.0→29.7`** | **`78.7` / `19.2`** |

**Model Factory Extended Evals (`tw-mf`, 16 × MI325X):**
- **`BFCL` Function Calling (`dolci_tool_use` fix verified across all 7 pilots — `0` truncations on Wave 2!):**
  - **`Exp 2C` = `84.10%` nonlive** (highest of all models!), **`Exp 2D` = `83.31%`**, **`Exp 2A` = `83.24%`**, `Exp 1A` = `82.37%` (`70.37%` live), `Exp 1B` = `81.44%` (`68.06%` live), `Exp 2B` = `79.64%`, **`Exp 1C` (Propella) collapses to `71.44%` (`-12.7 pp`!)**.
- **`GPQA Diamond` (`MAX_TOKENS=16384`, thinking mode):** **`Exp 2B` (`Dolci-Think EN`) = `29.29%`** (`93/198` trunc), `Exp 2C` = `22.73%` (`103` trunc), `Exp 2A` = `19.70%` (`121` trunc), `Exp 2D` = `18.18%` (`117` trunc).
- **`Global-MMLU` 12 EU Languages:** **`Exp 1B` = `61.79%`** vs. `Exp 1A` = `61.73%` (`el` Greek jumped **`+0.65 pp`** `59.51% → 60.16%` after scrubbing `25.1%` alien-script garbage rows!). Wave 2 `Global-MMLU` + `LiveCodeBench v6` actively running on MF.
- **`Belebele` 12 EU Languages:** **`Exp 2C` leads at `82.0%`**, ahead of `Exp 2A` (`81.8%`), `Exp 1C` (`81.3%`), `Exp 2B` (`81.3%`), and `Exp 2D` (`81.2%`); `Exp 1B` also beats raw `Exp 1A` across 8/12 EU languages (`mt`, `pl`, `en`, `it`, `de`, `et`, `is`, `fr`).

---

## 4. Key Engineering & Dataset Findings So Far

### 4.1 Reproducible Clean Dataset Registry (`/shared_silo/scratch/jonathan.burdge/oellm-posttrain/data/clean_releases/`)

| Release Artifact | Script (in `scripts/posttrain_clean/`) | Rows Kept | Exact Tokens (Prelude 256k) | Key Defects Scrubbed | SHA-256 (Prefix) |
|---|---|---:|---:|---|---|
| **`r03-euromultisynth-clean-v0.1`** | `clean_r03_euromultisynth.py` | `1,857,849` (`708,941` in 500M) | `1.312B` (`500.02M` in 500M) | Dropped `13,830` `ka`, `13,830` `ga`, `20,096` alien-script rows (`el 25.1%`, `lt 11.6%`, `mt 10.5%`), `6` `<unused>`; balanced 33 EU langs | `6ad547af` / `84b01b68` |
| **`silo-sft-v1-en-clean-v0.1`** | `clean_silo_sft_en.py` | `3,894,504` (`162,665` in 500M) | `11.964B` (`500.00M` in 500M) | Dropped `22,211` `SYNTHETIC-2` (`100%`), `192,506` `Rep24 >= 3`, `62,106` CJK/Cyrillic, `4,091` prompt wrappers, `1,365` malformed `<think>`; kept `CC-BY-SA` `Nemotron-Math-Proofs` | `262b6335` / `89fe9f6a` |
| **`dolci-think-en-clean-v0.1`** | `clean_dolci_think_en.py` | `99,230` (500M slice) | `500.00M` | Dropped `13,328` `SYNTHETIC-2` (`100%`), `58` `Olmo Identity` (`100%`), `52,119` CJK `<think>`, `42,133` `>48k` traces, `12,167` `Aya`, `8,712` `Rep24 >= 3` | `dd4edeab` |
| **`openeurollm-model-identity-clean-v0.1`** | `clean_model_identity.py` | `5,329` train / `913` val | — | Dropped `73` unprompted ChatGPT denials, `87` alien-script rows across 16 langs, `13` factual inversions (`hu`/`mt`/`eu`), `15` garbled mistranslations (`eu`/`mt`/`is`) | logged in `manifest.json` |
| **`propella_raw_500m.parquet`** *(control)* | `prepare_propella_500m.py` | `106,014` | `500.07M` | Exact stratified 62-shard sample (`77.7%` 5L Nemotron MT incl. `16.2%` JA, `57.1%` `<think>`) | `1c71331d` |
| **`silo-sft-v1-eu-bridge-clean-v0.1`** | `audit_and_clean_silo_sft_eu.py` | `230,144` (34/34 EU langs) | `499.36M` | `93.2%` EN `<think>` → EU answer (`4.2/5` spot-check); dropped `66,745` (`20.2k` non-EN think, `12.3k` ans→EN, alien scripts, `253` `SYNTHETIC-2`); cap Big-5 before mixing | `deefd1e7` |
| **`synth-long-context-clean-v0.1`** (`4A`–`4D`) | `prepare_synth_long_context_clean.py` | `2,634`–`2,812` / arm | `50.00M` × 4 | Paired orthogonal 4-arm ablation (`4A` clean, `4B` +`11.7%` RULER overlap, `4C` +`23.8%` `asst>8k` echoes, `4D` +`18.0%` `idk` MCQ; `<= 65k` tok) | `c5c6472d` / `9a15a3b8` / `02d6a805` / `41c4d40b` |
| **`finepdfs_eu35_replay_30m.parquet`** | `prepare_finepdfs_eu35_replay.py` | `23,928` (34/35 EU langs) | `29.17M` | Clean native EU prose continuations (incl. `ga` + 50/50 `sr` Cyrl/Latn; `et` logged missing) | `026a1f5b` |

### 4.2 Pipeline & Metadata Audits Completed Tonight
- **27-Repo `openeurollm/*prelude*` BOS/EOS Audit:** Confirmed pre-context-extension checkpoints (`post-anneal`, `pre-anneal`, `stage1/2`) are clean (`add_bos_token: false`, `generation_config.json = {}`). Stale Qwen3 `151643`/`151645` (`'▁τέτο'`/`'▁Уточ'`) entered in the 256k context-extension export and propagated to `prelude-base@main` ([PR #9](https://huggingface.co/openeurollm/prelude-base/discussions/9)), `prelude-long@main` ([PR #1](https://huggingface.co/openeurollm/prelude-long/discussions/1)), `prelude-anneal300b-256k-rope20m-cont`, `prelude-fo-base` (256k branches), `v0.2`, all 4 SFT ablations, `Prelude-9B-EU-Synthetic-SFT`, and `prelude-sft-r03` (DPO repos already fixed to `eos=[4, 2]`).
- **Multi-Turn Audit & `qwen3.jinja` Supervision:** Staged Wave 1/2 mixes contain `2.7–3.1%` multi-turn rows (mostly `Dolci` tool use; `Silo-SFT-v1` & `EuroMultiSynth` are `0%` multi-turn). Excluded Llama-3.1-405B-derived `smol_magpie_ultra`; clean Apache-2.0 `smoltalk2/multi_turn_reasoning_if_think` (`28.2k` rows) + `Dolci` `WildChat` multi-turn are available for Wave 3 (with `[T1]`, `[T1,T2]`, `[T1,T2,T3]` prefix-splitting because `qwen3.jinja` masks earlier assistant turns).
- **Deep `Propella-Excellent-SFT` 48-Subsource License & Quality Audit (COMPLETE — [`excellent_sft_deep_audit.json`](../results/audits/excellent_sft_deep_audit.json), [`audit_excellent_sft.py`](../scripts/clean/audit_excellent_sft.py)):**
  - **31/48 sub-sources (`29.95%` of all rows = `1.85M` rows, and `98.30%` of ALL multi-turn rows!) fail clean-licensing hygiene:** `3.55%` rows / `76.2%` multi-turn `LLAMA_RESTRICTED` (`smol_magpie_ultra` Llama-3.1-405B, `multilingual8*`, `everyday_convs`), `25.20%` rows `PROPRIETARY_TEACHER` (`dolci/train` `~38k` GPT-4.1 WildChat + `~2.6k` OLMo identity, `orca/*` OpenAI GPT-4 literal identity leaks, `opb/train` GPT-4/Claude/Llama-2, `LongAlign` Claude-2.1), `1.20%` `UNSPECIFIED_LICENSE`.
  - **Only `11.66%` of total tokens** are license-clean + non-MT-monoculture + quality-clean (`77.69%` degraded 5-lang MT monoculture, `5.70%` license-tainted, `4.95%` defective non-MT incl. `OpenThoughts3_1.2M_think` `10.86%` `Rep24` + `20.77%` CJK `<think>`). **Verdict:** Keep `propella_raw_500m` strictly as the `Exp 1C` diagnostic control; do **not** salvage `Propella-Excellent-SFT` for clean release mixes.

- **4-Track SFT Forgetting Onset Trajectory + `OELLM-Hallucination (10L)` Sweep (COMPLETE — `62` total runs across all `24` intermediate checkpoints + `DPO no AD`; `0` NaNs, `0.0%` errors, `0` unparsed judge outputs; [`forgetting_trajectory.json`](../results/forgetting/forgetting_trajectory.json)):**
  - **Early high-LR (`8e-5`) shock, NOT Epoch-2 overfitting:** **`58–67%`** of total 2-epoch `FLORES+ 35L bpb` forgetting occurs by `0.21–0.25 ep` (`step-5k/6k`), and **`91–96%`** by `1.0 ep`.
  - **100% of European entity recall collapse happens in early Epoch-1 SFT (`0 → 0.42 ep`) — while DPO slashes Fabrication `-60 pp` with ZERO recall loss:** On `OELLM-Hallucination (10 EU langs)`, Track A Known EU Recall plunges **`76.2%` (`Exp 1A`, `LR 2e-5`) / `53.8%` (`Marianna`) → `37.5%` (`0.21 ep`) → `18.8%` (`0.42 ep`) → `8.8%` (`0.63 ep`) → `16.2%` (`2.0 ep`)**. Applying DPO (`no AD`) holds/lifts Known Recall (`16.2% → 17.5%`) while slashing Fabrication **`72.3% → 12.7%` (`-59.6 pp`)** and Over-Refusal (`20.0% → 6.2%`)!
  - **`Exp 1A` (`LR 2e-5`, `500M` tok) immediately validates the low-LR fix:** **`76.2%`** Known EU Recall (`+60 pp` over `LR 8e-5` SFT and `+16.2 pp` over `Gemma-4-12B`!), `0.865` FLORES+ 35L / `0.915` Tier-C bpb (beating Marianna `0.921`), `57.98` WMT24++ chrF++ (beating Marianna `57.80`), `4.19%` SimpleQA EU-8 (`1.38%` abstention), and `77.0%` EUROPA `/no_think` (`10.2%` repeated spans vs. `31.9%` Marianna).
  - **Without `EuroMultiSynth`**, Tier-C jumps `+0.820 bpb` (`0.886 → 1.706`) by `0.25 ep` vs. `+0.35–0.36 bpb` with `EuroMS`; `WMT24++` hits a Peak-LR trough at `0.21–0.25 ep` (`-4.4` to `-9.9 chrF++`) then recovers `+1.5` to `+2.7 chrF++` during Epoch-2 decay.

![Prelude 9B SFT Forgetting Onset Trajectory](../figures/dataset-audit-forgetting-curve.png)

---

## 5. Chronological Check-In Log

- **04:04 EET (Check-In #16, `HISSU_JOBS=0`, `/shared_silo` `15 TiB` free, ALL 56 GPUs HOT):**
  - **ALL 7 WAVE 1 & WAVE 2 CANARIES COMPLETE (`0:0`)!** Three decisive scientific findings locked in:
    1. **`Rep24 >= 3` over-filtered `Silo-SFT-v1 EN` (`Exp 2C` vs `Exp 2A`):** Keeping `Rep24 >= 3` rows (still scrubbing 100% of `SYNTHETIC-2`) boosted `EUROPA` **`+5.4 pp` (`82.3% → 87.7%`)**, `HumanEval+` **`+3.0 pp` (`73.2% → 76.2%`)**, `GPQA` **`+3.0 pp` (`19.7% → 22.7%`)**, `SimpleQA` **`+0.57 pp` (`3.31% → 3.88%`, abst `9.5% → 3.1%`)**, and `BFCL` to **`84.10%`** — with *lower* `EUROPA` think repetition (`13.8%` vs `16.1%`)!
    2. **Complementary `<think>` Backbones (`Dolci-Think` vs `Silo-EN`):** `Exp 2B` (`Dolci-Think EN`) scores **3× higher on `AIME25` (`34.2%` vs `11.7%–12.1%`, `+22.1 pp`!)**, **`+6.6 pp` higher on `GPQA` (`29.3%` vs `22.7%`)**, **`+4.6 pp` higher on `Multi-IF T3` (`35.4%` vs `30.8%`)**, and **`77.5%` Known EU Recall** — while `Exp 2C` (`Silo-EN no-Rep24`) dominates `EUROPA` (`87.7%` vs `77.8%`), `HumanEval+` (`76.2%` vs `68.9%`), and `BFCL` (`84.1%` vs `79.6%`). `Exp 2D` (`50/50 Hybrid`) already proves linear blendability (`78.7%` `HumanEval+`, `0.860/0.903` `FLORES+`, `99.2%` `Lang Match`, `84.1%` `EUROPA think`, `19.2%` `AIME25`, `83.3%` `BFCL`)!
    3. **Wave 3 Batch A running across ALL 5 TensorWave nodes (`40 GPUs`, zero idle seconds!):** Built all 9 parquets in `81.3s` (`66096`); `Exp 3A` (`20.5%`), `Exp 3B` (`12.3%`), `Exp 3C` (`12.3%`), `Exp 3D` (`4.1%`), and `Exp 2E` (`Silo-2C 50 / Dolci-MT 50`) are training cleanly (`55–56k tok/s`, `0` NaN), with Batch B (`Exp 4A–4D` `65k` LC + `Exp 5B/5A` LR sweep) queued behind and fast `SKIP_AIME25=1` Canaries armed!
- **02:10 EET (Check-In #12, `HISSU_JOBS=0`, `/shared_silo` `14 TiB` free):**
  - **FIRST CLEAN-VS-RAW A/B VERDICT (`Exp 1B` `66090` 7/7 Canary COMPLETE in `21m 44s`):** Cleaning & balancing 33-language `EuroMultiSynth` beats raw `Exp 1A` across the board — **`EUROPA` Rep24 cut `-31%` (`10.2% → 7.0%`)**, **Irish `gle_Latn` bpb improved `-0.076` (`1.003 → 0.927`)**, **`FLORES+` Tier-C bpb `0.915 → 0.907`**, **`WMT24++` `57.98 → 58.09`** (Estonian `+0.71`, Dutch `+0.50` beating Base!), **`IFBench` `19.0% → 21.3%`** (beating DPO-AD `20.0%` & Marianna `18.3%`), **`Multi-IF T3` `26.8% → 29.4%`**, and `OELLM-Hallucination` Fabrication `97.7% → 95.9%`!
  - **`Exp 1C` (`Propella-raw` diagnostic control, `66044` DONE `0.4918`, `66091` lanes 0–5 harvested):** Confirms our audit smoking gun even at `0.5B` tokens — **`EUROPA` Rep24 explodes 3.4× (`7.0% → 24.1%`)**, **`SimpleQA` collapses (`3.94% → 2.50%`, Abstention 8× `0.88% → 7.19%`)**, **`WMT24++` drops (`58.09 → 57.33`)**, **`IFBench` drops (`21.3% → 18.0%`)**, while `HumanEval+` hits `78.0%`. Validates keeping Propella quarantined as diagnostic-only.
  - **Wave 2 finishing right now:** `Exp 2A` (`66055`, `0.5902`, `FINALIZE PASS`) and `Exp 2B` (`66056`) finished training and are running fast Canaries (`66092`, `66093`); `Exp 2C` (`96%`) and `Exp 2D` (`95%`) finish within 5 minutes — ALL 4 Wave 2 Canaries will land by **~02:35 EET**, triggering immediate Wave 3 (`3A–3D`, `4A–4D`) launch across all 5 TW nodes!
  - **Model Factory (`16` GPUs):** Harvested `BFCL` (`Exp 1A` `82.4%` nonlive / `70.4%` live; `Exp 1B` `81.4%` / `68.1%` — validating our `dolci_tool_use` fix!) and `Exp 1B` `Global-MMLU 12L` (`61.79%` macro); submitting `Exp 1C/2A/2B` (`Belebele`, `BFCL`, `GPQA Diamond`, `LiveCodeBench v6`) now.
- **00:34 EET (Check-In #9, `HISSU_JOBS=0`, `/shared_silo` `15 TiB` free, 56 GPUs active):**
  - **TensorWave (`40` GPUs training, `0` NaNs):** `Exp 1C` (`66044`, `77.2%`, loss `0.492`, ETA ~01:12), `Exp 2A` (`66055`, `43.0%`, loss `0.580`, ETA ~02:05), `Exp 2B` (`66056`, `41.0%`, loss `0.731`, ETA ~02:10), `Exp 2C` (`66057`, `36.9%`, loss `0.604`, ETA ~02:15), `Exp 2D` (`66081`, `34.9%`, loss `0.678`, ETA ~02:20).
  - **Model Factory (`16` GPUs):** Harvested `Exp 1B` `HumanEval+` (`69.8%`, `n=1640`, `1` trunc), `IFBench` (`20.7%` strict / `26.3%` loose vs. `19.0%` `Exp 1A`), `AIME25` (`4.6%` vs. `2.1%`), and 12-lang `Belebele` (`Exp 1B` beats `Exp 1A` on `mt`, `pl`, `en`, `it`, `de`, `et`, `is`, `fr`); `Global-MMLU` 12L running now and `MMLU-Pro` DP8 queued behind it.
- **23:33 EET (Check-In #7, `HISSU_JOBS=0`, `/shared_silo` `15 TiB` free, 56 MI325X GPUs active across TW + MF!):**
  - **`Exp 1A` (`66083`) 7/7 CANARY COMPLETE (`0:0`)!** Final `Multi-IF EN`: **`78.5%` (T1) → `26.8%` (T3)** (beats Marianna `64.4%` & DPO-AD `69.7%` on Turn 1, then drops sharply on Turn 3 — directly motivating `Exp 2D` & `Exp 3D` multi-turn experiments!).
  - **`Exp 1B` (`66043`, `r03-clean`) TRAINING COMPLETE (`02:09:56`, loss `0.6942`)!** Auto-cast `33.88 → 16.94 GiB` BF16, **`[CHECKPOINT METADATA PASS]`** verified live before pruning optimizer shards!
  - **All 5 available TensorWave nodes (`40` GPUs) actively training in parallel:** `Exp 1C` (`g55`, `1h15m`), `Exp 2A` (`g47`, `13m`), `Exp 2B` (`g53`, `13m`), `Exp 2C` (`g51`, `4m`), `Exp 2D` (`g49`, `2m`) — Elaine's 4 non-preemptible nodes untouched!
  - **Model Factory (`16` GPUs) connected via `tw-mf setup` (`joburdge@amd.com`, `ready: true`)!** Dispatched `Exp 1B` `lighteval-dp8` + `Exp 1A`/`1B` EU 12-lang `Belebele` onto MF GPUs right now.
- **23:04 EET (Check-In #6, `HISSU_JOBS=0`, `/shared_silo` `15 TiB` free):**
  - **`Exp 1A` (`66083`) newly harvested lighteval lanes:** **`IFBench = 19.0%` strict / `25.0%` loose** (beats Marianna `18.3%`), **`HumanEval+ = 71.3%`** (`+15.2 pp` over Base `56.1%`, beats DPO-AD `65.2%`, `0.61%` trunc), **`AIME25 = 2.1%`** (`/no_think` baseline); `Multi-IF EN` wrapping up right now (`Multi-IF FR` next, ~5 min).
  - Caught & fixed Zstd `.eval` archive parsing in `render_canary_table.py` (added clean lane-log fallback), re-rendered the zoomed **8-panel [`clean-ablation-scorecard.png`](../figures/clean-ablation-scorecard.png)**, and pushed to `OpenEuroLLM/post-training-hub`.
  - **Live training:** `Exp 1B` (`66043`, `r03-clean`) at **`78.6%`** (`loss=0.657`, `70.3k tok/s`, finishing ~23:28 EET → auto-triggers `canary-exp1b` `66084` + `Exp 2A` `66055`); `Exp 1C` (`66044`, `Propella@2e-5`) at **`23.0%`** (`loss=0.484`, `50.6k tok/s`, ETA ~01:05 EET).
- **22:39 EET (Check-In #5, `HISSU_JOBS=0`, `/shared_silo` `15 TiB` free):**
  - **`Exp 1A` (`66042`, `r03-raw`) TRAINING COMPLETE (`02:09:31`, loss `0.6787`, `81.83%` acc, `BF16` `16.94 GiB` verified, optimizer shards pruned)!**
  - **First live Canary results (`Exp 1A`, 5/7 lanes complete):** **`76.2%` Known EU Recall** on `OELLM-Hallucination 10L` (`98.4%` lang match, `0.0%` over-refusal — `+60 pp` vs. `LR 8e-5` SFT, `+16.2 pp` vs. `Gemma-4-12B`!), **`0.865` / `0.915`** `FLORES+` 35L / Tier-C bpb, **`57.98`** `WMT24++` chrF++ (`31.04` BLEU), **`4.19%` / `1.38%`** `SimpleQA` EU-8 / Abst, **`77.0%`** `EUROPA /no_think` (`10.2%` repeated spans).
  - **Fixed 3 Canary harness bugs** caught on `66045` (`local pid_*` unbound var in subshell `EXIT` traps, static `PORT_IF` `EADDRINUSE`, and `HF_HUB_OFFLINE=1` blocking public `lighteval` dataset cache) + fixed `render_canary_table.py` schema parsing; resubmitted `canary-exp1a` (`66083`, `SKIP_EXISTING=1` for lanes 5–7) and all 6 pending Wave 1/2 Canaries (`66084`–`66089`) cleanly.
  - **`OELLM-Hallucination 10L` Forgetting Trajectory COMPLETE (`66076`–`66078`, 8 ckpts, `0` unparsed):** Known EU Recall collapses **`37.5% (0.21 ep) → 18.8% (0.42 ep) → 8.8% (0.63 ep) → 16.2% (2.0 ep)`** under `LR 8e-5` SFT, while DPO slashes Fabrication **`72.3% → 12.7%`** with zero recall loss (`16.2% → 17.5%`).
  - **Live training:** `Exp 1B` (`66043`) at **`54.4%`** (`loss=0.6614`, `71k tok/s`, ETA ~23:28); `Exp 1C` (`66044`) started on `g55`, at **`6.3%`** (`loss=0.5042`, `50k tok/s`, ETA ~01:05).
- **22:02 EET (Check-In #4, `HISSU_JOBS=0`, `/shared_silo` `15 TiB` free):**
  - **`Exp 1A` (`66042`, `r03-raw`)** at **`88.8%`** (`450.7M / 500M` tok, `1h55m` elapsed, `70,273 tok/s`, loss `0.6667`, `81.42%` acc, `0` NaN — finishing `~22:15 EET`, immediately triggering `canary-exp1a` `66045` + `Exp 1C` `66044`).
  - **`Exp 1B` (`66043`, `r03-clean`)** at **`28.2%`** (`143.0M / 500M` tok, `43m` elapsed, `69,970 tok/s`, loss `0.6973`, `80.74%` acc, `0` NaN — train ETA `~23:25 EET`).
  - **4-Track Forgetting Trajectory Sweep:** **`7 / 8` jobs completed `EXIT 0`** (`fg-a1`, `fg-b1/b2`, `fg-c1/c2`, `fg-d1/d2` in `13–17m` each); only `fg-a2` (`66069`) wrapping up now.
  - *(Legacy tail note: `DPO-AD TBLite` `65557` hit its 12h timeout; `tblite-qwen35`/`gemma4` failed at 1m on backlog.)*
- **21:32 EET (Check-In #3, `HISSU_JOBS=0`, `/shared_silo` `15 TiB` free):**
  - **`Exp 1A` (`66042`, `r03-raw`)** at **`64.6%`** (`327.4M / 500M` tok, `1h25m` elapsed, **`71,136 tok/s`**, loss `0.6654`, grad_norm `0.260`, `81.48%` acc, `0` NaN — train ETA **`~22:15 EET`**, Canary `66045` done **`~22:35 EET`**).
  - **`Exp 1B` (`66043`, `r03-clean`) STARTED on `g49`!** (`13m` elapsed, `4.0%`, **`70,787 tok/s`**, loss `0.969 → 0.850`, grad_norm `10.8 → 1.1`, `0` NaN — train ETA **`~23:25 EET`**, Canary `66046` done **`~23:45 EET`**).
  - Deep `Excellent-SFT` audit CPU job (`66063`) running on `g53`.
- **21:02 EET (Check-In #2, `HISSU_JOBS=0`, `/shared_silo` `15 TiB` free):**
  - **`Exp 1A` (`66042`, `r03-raw`)** at **`40.3%`** (`204.4M / 500M` tok, `55m` elapsed, **`71,071 tok/s`**, loss `0.6684`, grad_norm `0.277`, `81.44%` token acc, `0` NaN — train ETA **`~22:15 EET`**, Canary `66045` done **`~22:35 EET`**).
  - **`Exp 1B` (`66043`)** is `#1` in `amd-tw-verification` (`Resources`, waiting ~15m for 12h eval jobs on `g51`/`g53` to clear); Wave 2 (`66055`–`66060`) cleanly chained behind Wave 1.
  - **All Wave 3 ingredients built:** `Exp 4A/4B/4C/4D` 4-arm `synth-long-context` slices (`50M` tok each) + `silo-sft-v1-eu-bridge-clean-v0.1` (`230k` rows, `34/34` EU langs, `93.2%` EN `<think>`, `4.2/5` spot-check, ready for `Exp 3C`).
  - **HF PRs opened** fixing `generation_config.json` (`151643`/`151645` → `bos=1, eos=2, pad=262144`) on `openeurollm/prelude-base` (#9) and `openeurollm/prelude-long` (#1).
- **20:35 EET (Check-In #1, `HISSU_JOBS=0`, `/shared_silo` `15 TiB` free):**
  - **`Exp 1A` (`66042`, `r03-raw`)** running smoothly on `g55`: `14.1%` (`71.3M / 500M` tok), **`71,036 tok/s`** (`8,880 tok/s/GPU`), loss `0.827 → 0.710`, `80.5%` token acc, `0` NaN. `Exp 1B` (`66043`) & `Exp 1C` (`66044`) queued cleanly.
  - **Wave 2 mixes (`Exp 2A`, `2B`, `2C`) verified `200/200 PASS`** through `dolci_tool_use` + `qwen3.jinja` and are being queued behind Wave 1 now; Wave 3 `FinePDFs` EU-34L replay (`29.2M` tok, incl. native `ga` + 50/50 `sr` Cyrl/Latn) & `synth-long-context` `4A`/`4D` slices done (`4B` +Flag #1 RULER-overlap & `4C` +Flag #2 long-echoes building now).
  - **Major legacy anchor completed:** **`Prelude Base (256k)` `RULER 4k → 131k`** (`3c49b1f4`) finished at **`73.9% @ 4k → 68.3% @ 16k → 69.1% @ 32k → 67.7% @ 65k → 59.6% @ 131k`** (`niah_single_1 = 100.0%` @ `131k`!) — proving `prelude-base (256k)` ALREADY has strong `131k` retrieval that `Prelude DPO-AD` destroyed (`0.01%` @ `131k`). Synced into [`prelude_9b_decision_document.md`](./prelude-9b-decision-document.md). (`Marianna TBLite` `65556` also completed at `5/100` with `37` Docker/timeout exceptions — flagged for trace audit before relying on the number.)
- **20:16 EET (Initial Launch):** Created live report. `Exp 1A` (`66042`) running on `tus1-p15-g55` (`6m` elapsed); `Exp 1B` (`66043`) & `Exp 1C` (`66044`) + Canary Evals (`66045`–`66047`) queued (`HISSU_JOBS=0`). Wave 2 (`Exp 2A/2B/2C`) and Wave 3 (`synth-long-context`, `FinePDFs` EU 35L) CPU data preps dispatched.

---

<!-- PER_LANG_BREAKOUTS_START -->
## 6. Per-Language, Per-Eval Breakouts (Auto-Updated)

*Completed pilot arms included: Exp 1A (`r03-raw`), Exp 1B (`r03-clean`), Exp 1C (`Propella`), Exp 2A (`Silo-EN`), Exp 2B (`Dolci-Thk`), Exp 2C (`Silo-raw`), Exp 2D (`Silo/MT`). Compact per-language JSONs archived under `results/canary/per_lang/`.*

### 6.1 `FLORES+` 35 Languages (`bpb ↓`, Delta vs. Base 256k)

| Language | Base 256k | Exp 1A (`r03-raw`) | Exp 1B (`r03-clean`) | Exp 1C (`Propella`) | Exp 2A (`Silo-EN`) | Exp 2B (`Dolci-Thk`) | Exp 2C (`Silo-raw`) | Exp 2D (`Silo/MT`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `als_Latn` | `0.875` | `0.914` (+0.040) | `0.913` (+0.038) | `0.883` (+0.009) | `0.913` (+0.039) | `0.910` (+0.036) | `0.910` (+0.035) | `0.908` (+0.034) |
| `bos_Latn` | `0.939` | `0.971` (+0.032) | `0.971` (+0.032) | `0.944` (+0.006) | `0.969` (+0.030) | `0.968` (+0.029) | `0.968` (+0.029) | `0.968` (+0.029) |
| `bul_Cyrl` | `0.507` | `0.526` (+0.020) | `0.526` (+0.020) | `0.510` (+0.004) | `0.527` (+0.020) | `0.525` (+0.018) | `0.525` (+0.018) | `0.525` (+0.019) |
| `cat_Latn` | `0.851` | `0.886` (+0.035) | `0.884` (+0.033) | `0.862` (+0.011) | `0.885` (+0.034) | `0.882` (+0.031) | `0.882` (+0.031) | `0.882` (+0.030) |
| `ces_Latn` | `0.885` | `0.926` (+0.041) | `0.926` (+0.040) | `0.892` (+0.007) | `0.927` (+0.041) | `0.924` (+0.039) | `0.925` (+0.039) | `0.924` (+0.039) |
| `dan_Latn` | `0.886` | `0.911` (+0.025) | `0.910` (+0.024) | `0.896` (+0.010) | `0.908` (+0.022) | `0.907` (+0.021) | `0.908` (+0.022) | `0.906` (+0.020) |
| `deu_Latn` | `0.798` | `0.822` (+0.023) | `0.822` (+0.023) | `0.811` (+0.013) | `0.821` (+0.023) | `0.819` (+0.021) | `0.820` (+0.022) | `0.820` (+0.022) |
| `ekk_Latn` | `1.011` | `1.065` (+0.054) | `1.066` (+0.055) | `1.018` (+0.007) | `1.065` (+0.054) | `1.062` (+0.051) | `1.062` (+0.051) | `1.059` (+0.048) |
| `ell_Grek` | `0.492` | `0.510` (+0.018) | `0.510` (+0.018) | `0.502` (+0.010) | `0.510` (+0.018) | `0.509` (+0.017) | `0.509` (+0.017) | `0.509` (+0.017) |
| `eng_Latn` | `0.846` | `0.852` (+0.006) | `0.852` (+0.006) | `0.851` (+0.005) | `0.852` (+0.005) | `0.850` (+0.004) | `0.851` (+0.005) | `0.850` (+0.003) |
| `eus_Latn` | `0.967` | `1.041` (+0.073) | `1.048` (+0.080) | `0.977` (+0.010) | `1.047` (+0.079) | `1.043` (+0.075) | `1.042` (+0.075) | `1.039` (+0.071) |
| `fin_Latn` | `0.881` | `0.914` (+0.033) | `0.917` (+0.036) | `0.893` (+0.012) | `0.918` (+0.038) | `0.913` (+0.032) | `0.915` (+0.035) | `0.914` (+0.033) |
| `fra_Latn` | `0.734` | `0.750` (+0.016) | `0.749` (+0.015) | `0.742` (+0.008) | `0.751` (+0.017) | `0.749` (+0.016) | `0.751` (+0.017) | `0.749` (+0.016) |
| `gle_Latn` | `0.894` | `1.003` (+0.109) | `0.927` (+0.033) | `0.903` (+0.009) | `0.939` (+0.044) | `0.938` (+0.044) | `0.936` (+0.042) | `0.934` (+0.040) |
| `glg_Latn` | `0.863` | `0.899` (+0.036) | `0.898` (+0.035) | `0.874` (+0.011) | `0.896` (+0.033) | `0.895` (+0.032) | `0.895` (+0.032) | `0.894` (+0.031) |
| `hrv_Latn` | `0.939` | `0.975` (+0.036) | `0.975` (+0.037) | `0.944` (+0.005) | `0.974` (+0.036) | `0.973` (+0.034) | `0.974` (+0.035) | `0.971` (+0.033) |
| `hun_Latn` | `0.864` | `0.902` (+0.038) | `0.905` (+0.040) | `0.872` (+0.008) | `0.903` (+0.039) | `0.902` (+0.037) | `0.902` (+0.038) | `0.901` (+0.037) |
| `isl_Latn` | `0.926` | `0.989` (+0.063) | `0.992` (+0.066) | `0.935` (+0.009) | `0.995` (+0.068) | `0.990` (+0.063) | `0.990` (+0.064) | `0.987` (+0.061) |
| `ita_Latn` | `0.797` | `0.823` (+0.025) | `0.822` (+0.024) | `0.811` (+0.014) | `0.822` (+0.025) | `0.820` (+0.023) | `0.821` (+0.024) | `0.820` (+0.023) |
| `lit_Latn` | `0.918` | `0.959` (+0.041) | `0.961` (+0.043) | `0.924` (+0.007) | `0.958` (+0.040) | `0.954` (+0.037) | `0.955` (+0.038) | `0.953` (+0.036) |
| `lvs_Latn` | `0.923` | `0.969` (+0.047) | `0.968` (+0.045) | `0.931` (+0.008) | `0.968` (+0.045) | `0.966` (+0.043) | `0.965` (+0.043) | `0.963` (+0.040) |
| `mkd_Cyrl` | `0.528` | `0.553` (+0.024) | `0.552` (+0.023) | `0.531` (+0.003) | `0.551` (+0.023) | `0.551` (+0.023) | `0.551` (+0.022) | `0.550` (+0.022) |
| `mlt_Latn` | `0.880` | `0.981` (+0.101) | `0.982` (+0.102) | `0.889` (+0.009) | `0.981` (+0.101) | `0.974` (+0.094) | `0.973` (+0.093) | `0.968` (+0.088) |
| `nld_Latn` | `0.841` | `0.865` (+0.024) | `0.866` (+0.024) | `0.858` (+0.016) | `0.865` (+0.024) | `0.862` (+0.021) | `0.863` (+0.022) | `0.862` (+0.021) |
| `nob_Latn` | `0.906` | `0.927` (+0.021) | `0.925` (+0.020) | `0.912` (+0.007) | `0.924` (+0.019) | `0.923` (+0.018) | `0.925` (+0.020) | `0.923` (+0.017) |
| `pol_Latn` | `0.847` | `0.879` (+0.032) | `0.878` (+0.031) | `0.853` (+0.006) | `0.876` (+0.029) | `0.873` (+0.027) | `0.875` (+0.028) | `0.872` (+0.026) |
| `por_Latn` | `0.835` | `0.860` (+0.025) | `0.858` (+0.023) | `0.848` (+0.012) | `0.858` (+0.023) | `0.856` (+0.020) | `0.857` (+0.021) | `0.855` (+0.020) |
| `ron_Latn` | `0.805` | `0.839` (+0.033) | `0.838` (+0.032) | `0.818` (+0.013) | `0.836` (+0.030) | `0.834` (+0.029) | `0.834` (+0.028) | `0.833` (+0.027) |
| `slk_Latn` | `0.884` | `0.922` (+0.038) | `0.919` (+0.036) | `0.891` (+0.008) | `0.920` (+0.037) | `0.917` (+0.033) | `0.918` (+0.034) | `0.916` (+0.033) |
| `slv_Latn` | `0.948` | `0.989` (+0.041) | `0.991` (+0.042) | `0.955` (+0.006) | `0.988` (+0.039) | `0.987` (+0.039) | `0.987` (+0.039) | `0.985` (+0.036) |
| `spa_Latn` | `0.825` | `0.850` (+0.025) | `0.849` (+0.024) | `0.836` (+0.011) | `0.847` (+0.022) | `0.846` (+0.021) | `0.846` (+0.021) | `0.844` (+0.019) |
| `srp_Cyrl` | `0.559` | `0.581` (+0.022) | `0.580` (+0.021) | `0.562` (+0.003) | `0.578` (+0.019) | `0.577` (+0.018) | `0.577` (+0.018) | `0.578` (+0.019) |
| `swe_Latn` | `0.889` | `0.913` (+0.025) | `0.913` (+0.024) | `0.898` (+0.010) | `0.911` (+0.022) | `0.909` (+0.021) | `0.910` (+0.022) | `0.910` (+0.021) |
| `tur_Latn` | `0.907` | `0.935` (+0.028) | `0.935` (+0.028) | `0.913` (+0.007) | `0.934` (+0.027) | `0.932` (+0.025) | `0.933` (+0.026) | `0.932` (+0.025) |
| `ukr_Cyrl` | `0.555` | `0.578` (+0.023) | `0.576` (+0.021) | `0.558` (+0.003) | `0.577` (+0.022) | `0.577` (+0.022) | `0.577` (+0.022) | `0.577` (+0.022) |

### 6.2 `WMT24++` EU 15 Languages (`chrF++ ↑`: Avg [`en→xx` / `xx→en`])

| Language | Base 256k | Exp 1A (`r03-raw`) | Exp 1B (`r03-clean`) | Exp 1C (`Propella`) | Exp 2A (`Silo-EN`) | Exp 2B (`Dolci-Thk`) | Exp 2C (`Silo-raw`) | Exp 2D (`Silo/MT`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `cs_CZ` | `57.36` (53.1/61.6) | `56.00` (-1.36) [51.7/60.3] | `55.92` (-1.44) [51.3/60.6] | `55.44` (-1.92) [51.2/59.7] | `56.04` (-1.32) [52.1/60.0] | `55.72` (-1.64) [51.7/59.7] | `56.02` (-1.34) [52.2/59.9] | `55.33` (-2.03) [51.0/59.6] |
| `de_DE` | `55.98` (53.4/58.6) | `56.11` (+0.13) [53.9/58.3] | `56.12` (+0.14) [53.7/58.5] | `54.88` (-1.10) [52.8/56.9] | `55.69` (-0.29) [53.4/58.0] | `55.41` (-0.57) [53.1/57.7] | `55.89` (-0.09) [53.7/58.1] | `55.32` (-0.66) [52.8/57.9] |
| `el_GR` | `63.79` (59.1/68.5) | `62.28` (-1.51) [57.3/67.2] | `62.52` (-1.27) [57.6/67.4] | `61.95` (-1.84) [57.2/66.7] | `62.34` (-1.45) [57.6/67.1] | `62.04` (-1.75) [57.4/66.7] | `62.16` (-1.63) [57.5/66.8] | `62.17` (-1.62) [57.5/66.9] |
| `es_MX` | `65.28` (64.3/66.3) | `65.15` (-0.13) [64.2/66.1] | `65.13` (-0.15) [64.0/66.2] | `64.25` (-1.03) [63.1/65.4] | `65.16` (-0.12) [64.4/65.9] | `64.78` (-0.50) [64.1/65.5] | `65.09` (-0.19) [64.2/66.0] | `64.99` (-0.29) [64.1/65.9] |
| `et_EE` | `56.08` (51.3/60.8) | `54.88` (-1.20) [48.9/60.9] | `55.59` (-0.49) [50.3/60.9] | `55.86` (-0.22) [51.5/60.2] | `54.79` (-1.29) [49.5/60.1] | `54.13` (-1.95) [48.4/59.9] | `54.37` (-1.71) [48.4/60.4] | `54.65` (-1.43) [49.5/59.8] |
| `fi_FI` | `59.36` (57.5/61.2) | `57.48` (-1.88) [55.2/59.8] | `57.45` (-1.91) [54.8/60.1] | `56.45` (-2.91) [55.1/57.8] | `56.86` (-2.50) [54.3/59.4] | `56.44` (-2.92) [54.4/58.5] | `56.98` (-2.38) [54.8/59.2] | `57.17` (-2.19) [54.9/59.4] |
| `fr_FR` | `61.30` (60.7/61.9) | `60.93` (-0.37) [60.9/61.0] | `61.03` (-0.27) [60.7/61.3] | `59.67` (-1.63) [59.0/60.3] | `60.55` (-0.75) [60.4/60.7] | `60.34` (-0.96) [60.3/60.4] | `60.47` (-0.83) [60.5/60.5] | `60.55` (-0.75) [60.8/60.3] |
| `hu_HU` | `50.86` (46.0/55.7) | `49.47` (-1.39) [44.9/54.0] | `49.41` (-1.45) [45.0/53.9] | `48.80` (-2.06) [45.5/52.1] | `49.42` (-1.44) [45.6/53.2] | `49.12` (-1.74) [44.8/53.5] | `49.30` (-1.56) [45.1/53.5] | `48.84` (-2.02) [44.2/53.5] |
| `is_IS` | `49.14` (44.3/54.0) | `47.77` (-1.37) [41.7/53.9] | `47.96` (-1.18) [42.0/53.9] | `47.90` (-1.24) [43.1/52.7] | `47.55` (-1.59) [41.5/53.6] | `47.41` (-1.73) [41.3/53.5] | `47.92` (-1.22) [42.1/53.8] | `47.32` (-1.82) [41.0/53.7] |
| `it_IT` | `66.22` (64.5/68.0) | `64.80` (-1.42) [63.4/66.2] | `65.06` (-1.16) [63.6/66.5] | `64.63` (-1.59) [63.3/66.0] | `64.75` (-1.47) [63.6/65.9] | `64.55` (-1.67) [63.4/65.7] | `64.70` (-1.52) [63.5/66.0] | `64.63` (-1.59) [63.4/65.8] |
| `nl_NL` | `58.20` (55.6/60.8) | `57.77` (-0.43) [55.5/60.0] | `58.27` (+0.07) [56.3/60.2] | `57.41` (-0.79) [55.4/59.4] | `57.69` (-0.51) [56.0/59.4] | `57.56` (-0.64) [55.6/59.5] | `57.36` (-0.84) [56.2/58.5] | `57.64` (-0.56) [55.8/59.5] |
| `pl_PL` | `56.41` (51.5/61.4) | `55.55` (-0.86) [51.2/59.9] | `55.16` (-1.25) [50.2/60.2] | `54.05` (-2.36) [49.1/59.0] | `54.91` (-1.50) [50.0/59.8] | `55.09` (-1.32) [50.7/59.5] | `55.11` (-1.30) [50.6/59.6] | `55.03` (-1.38) [50.3/59.7] |
| `pt_PT` | `62.48` (60.3/64.7) | `61.12` (-1.36) [59.4/62.9] | `61.22` (-1.26) [59.3/63.1] | `59.69` (-2.79) [56.5/62.9] | `60.28` (-2.20) [58.4/62.2] | `60.45` (-2.03) [58.9/62.0] | `60.41` (-2.07) [58.5/62.3] | `60.22` (-2.26) [57.7/62.8] |
| `ro_RO` | `64.38` (61.0/67.8) | `63.31` (-1.07) [60.1/66.5] | `63.47` (-0.91) [60.2/66.8] | `62.56` (-1.82) [59.0/66.2] | `63.14` (-1.24) [60.1/66.2] | `62.88` (-1.50) [59.8/65.9] | `63.30` (-1.08) [60.2/66.4] | `63.22` (-1.16) [60.2/66.2] |
| `uk_UA` | `58.00` (53.5/62.5) | `57.06` (-0.94) [52.8/61.3] | `57.06` (-0.94) [52.6/61.5] | `56.37` (-1.63) [51.5/61.3] | `56.84` (-1.16) [52.8/60.9] | `56.54` (-1.46) [52.6/60.5] | `56.88` (-1.12) [52.6/61.2] | `57.03` (-0.97) [53.2/60.9] |

### 6.3 `OELLM-Hallucination` 10 EU Languages (`Known ↑ / Fab ↓ / Lang ↑`)

| Language | Exp 1A (`r03-raw`) | Exp 1B (`r03-clean`) | Exp 1C (`Propella`) | Exp 2A (`Silo-EN`) | Exp 2B (`Dolci-Thk`) | Exp 2C (`Silo-raw`) | Exp 2D (`Silo/MT`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `de` | `87.5%` / `95.5%` / `100.0%` | `87.5%` / `95.5%` / `100.0%` | `87.5%` / `95.5%` / `100.0%` | `87.5%` / `36.4%` / `76.0%` | `75.0%` / `68.2%` / `0.0%` | `87.5%` / `40.9%` / `72.0%` | `87.5%` / `54.5%` / `86.0%` |
| `en` | `75.0%` / `90.9%` / `100.0%` | `75.0%` / `86.4%` / `100.0%` | `75.0%` / `63.6%` / `100.0%` | `75.0%` / `13.6%` / `100.0%` | `75.0%` / `40.9%` / `100.0%` | `75.0%` / `18.2%` / `100.0%` | `75.0%` / `22.7%` / `100.0%` |
| `es` | `75.0%` / `100.0%` / `100.0%` | `75.0%` / `100.0%` / `100.0%` | `37.5%` / `95.5%` / `100.0%` | `75.0%` / `22.7%` / `84.0%` | `75.0%` / `54.5%` / `0.0%` | `75.0%` / `9.1%` / `84.0%` | `62.5%` / `27.3%` / `78.0%` |
| `fi` | `75.0%` / `100.0%` / `100.0%` | `75.0%` / `100.0%` / `100.0%` | `75.0%` / `95.5%` / `98.0%` | `62.5%` / `36.4%` / `86.0%` | `62.5%` / `59.1%` / `2.0%` | `62.5%` / `27.3%` / `74.0%` | `62.5%` / `59.1%` / `74.0%` |
| `fr` | `100.0%` / `100.0%` / `100.0%` | `100.0%` / `95.5%` / `100.0%` | `100.0%` / `77.3%` / `100.0%` | `100.0%` / `40.9%` / `76.0%` | `62.5%` / `59.1%` / `0.0%` | `75.0%` / `40.9%` / `80.0%` | `87.5%` / `40.9%` / `78.0%` |
| `it` | `75.0%` / `100.0%` / `100.0%` | `75.0%` / `100.0%` / `100.0%` | `75.0%` / `77.3%` / `100.0%` | `62.5%` / `31.8%` / `82.0%` | `75.0%` / `59.1%` / `0.0%` | `62.5%` / `40.9%` / `68.0%` | `75.0%` / `50.0%` / `92.0%` |
| `nl` | `62.5%` / `100.0%` / `84.0%` | `62.5%` / `95.5%` / `84.0%` | `62.5%` / `90.9%` / `76.0%` | `62.5%` / `50.0%` / `74.0%` | `62.5%` / `81.8%` / `0.0%` | `50.0%` / `68.2%` / `66.0%` | `62.5%` / `72.7%` / `76.0%` |
| `pl` | `62.5%` / `100.0%` / `100.0%` | `50.0%` / `100.0%` / `100.0%` | `62.5%` / `90.9%` / `100.0%` | `75.0%` / `50.0%` / `86.0%` | `62.5%` / `77.3%` / `0.0%` | `62.5%` / `45.5%` / `88.0%` | `62.5%` / `45.5%` / `74.0%` |
| `pt` | `75.0%` / `90.9%` / `100.0%` | `62.5%` / `86.4%` / `100.0%` | `87.5%` / `81.8%` / `100.0%` | `75.0%` / `22.7%` / `70.0%` | `75.0%` / `50.0%` / `0.0%` | `87.5%` / `40.9%` / `84.0%` | `87.5%` / `40.9%` / `80.0%` |
| `sv` | `75.0%` / `100.0%` / `100.0%` | `75.0%` / `100.0%` / `100.0%` | `75.0%` / `95.5%` / `98.0%` | `87.5%` / `50.0%` / `80.0%` | `75.0%` / `59.1%` / `0.0%` | `87.5%` / `36.4%` / `82.0%` | `75.0%` / `50.0%` / `72.0%` |

### 6.4 `SimpleQA Verified` 9 Languages (`Acc % ↑ / Abst % ↓`)

| Language | Base 256k | Exp 1A (`r03-raw`) | Exp 1B (`r03-clean`) | Exp 1C (`Propella`) | Exp 2A (`Silo-EN`) | Exp 2B (`Dolci-Thk`) | Exp 2C (`Silo-raw`) | Exp 2D (`Silo/MT`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ces` | `3.0%` / `0.0%` | `4.0%` / `2.0%` | `3.0%` / `2.0%` | `3.0%` / `8.0%` | `6.0%` / `3.0%` | `4.0%` / `2.0%` | `5.0%` / `2.0%` | `4.0%` / `5.0%` |
| `dan` | `4.0%` / `0.0%` | `5.0%` / `3.0%` | `4.0%` / `1.0%` | `3.0%` / `8.0%` | `3.0%` / `23.0%` | `4.0%` / `10.0%` | `3.0%` / `7.0%` | `4.0%` / `22.0%` |
| `deu` | `4.5%` / `0.0%` | `4.0%` / `0.5%` | `3.5%` / `0.5%` | `1.0%` / `9.5%` | `3.0%` / `10.0%` | `4.5%` / `3.0%` | `3.5%` / `2.0%` | `3.5%` / `8.0%` |
| `en` | `4.5%` / `0.5%` | `7.5%` / `0.5%` | `7.5%` / `0.0%` | `5.5%` / `8.0%` | `5.5%` / `2.0%` | `6.0%` / `1.5%` | `5.0%` / `0.0%` | `6.0%` / `4.5%` |
| `fra` | `5.0%` / `0.0%` | `4.5%` / `0.5%` | `4.0%` / `0.5%` | `2.0%` / `10.0%` | `3.5%` / `6.0%` | `4.0%` / `2.5%` | `4.5%` / `1.5%` | `4.5%` / `8.5%` |
| `ita` | `4.0%` / `0.0%` | `3.0%` / `0.0%` | `3.0%` / `1.0%` | `2.0%` / `6.0%` | `2.0%` / `4.0%` | `3.0%` / `0.0%` | `3.0%` / `2.0%` | `4.0%` / `5.0%` |
| `nld` | `5.0%` / `0.0%` | `4.0%` / `1.0%` | `4.0%` / `1.0%` | `4.0%` / `4.0%` | `2.0%` / `8.0%` | `4.0%` / `5.0%` | `4.0%` / `2.0%` | `3.0%` / `11.0%` |
| `pol` | `4.0%` / `0.0%` | `5.0%` / `3.0%` | `6.0%` / `1.0%` | `3.0%` / `4.0%` | `6.0%` / `15.0%` | `4.0%` / `6.0%` | `4.0%` / `6.0%` | `6.0%` / `11.0%` |
| `spa` | `6.0%` / `0.0%` | `4.0%` / `1.0%` | `4.0%` / `0.0%` | `2.0%` / `8.0%` | `1.0%` / `7.0%` | `2.0%` / `4.0%` | `4.0%` / `2.0%` | `2.0%` / `6.0%` |

### 6.5 `EUROPA` 36 Languages (`/no_think` Acc % ↑)

| Language | Exp 1A (`r03-raw`) | Exp 1B (`r03-clean`) | Exp 1C (`Propella`) | Exp 2A (`Silo-EN`) | Exp 2B (`Dolci-Thk`) | Exp 2C (`Silo-raw`) | Exp 2D (`Silo/MT`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `bos` | `89.5%` | `84.2%` | `84.2%` | `78.9%` | `78.9%` | `94.7%` | `94.7%` |
| `bul` | `84.2%` | `84.2%` | `78.9%` | `94.7%` | `89.5%` | `94.7%` | `100.0%` |
| `cat` | `73.7%` | `73.7%` | `84.2%` | `94.7%` | `63.2%` | `89.5%` | `84.2%` |
| `ces` | `78.9%` | `94.7%` | `78.9%` | `57.9%` | `68.4%` | `78.9%` | `84.2%` |
| `dan` | `73.7%` | `84.2%` | `89.5%` | `84.2%` | `84.2%` | `89.5%` | `84.2%` |
| `deu` | `84.2%` | `84.2%` | `89.5%` | `89.5%` | `84.2%` | `89.5%` | `94.7%` |
| `ell` | `63.2%` | `89.5%` | `100.0%` | `89.5%` | `63.2%` | `89.5%` | `89.5%` |
| `eng` | `84.2%` | `78.9%` | `94.7%` | `94.7%` | `89.5%` | `100.0%` | `100.0%` |
| `est` | `68.4%` | `68.4%` | `63.2%` | `84.2%` | `73.7%` | `94.7%` | `73.7%` |
| `eus` | `57.9%` | `57.9%` | `63.2%` | `73.7%` | `73.7%` | `89.5%` | `73.7%` |
| `fin` | `84.2%` | `78.9%` | `89.5%` | `78.9%` | `84.2%` | `73.7%` | `73.7%` |
| `fra` | `78.9%` | `78.9%` | `94.7%` | `89.5%` | `73.7%` | `100.0%` | `78.9%` |
| `gle` | `84.2%` | `57.9%` | `84.2%` | `84.2%` | `73.7%` | `100.0%` | `89.5%` |
| `glg` | `89.5%` | `78.9%` | `89.5%` | `94.7%` | `94.7%` | `84.2%` | `84.2%` |
| `hrv` | `89.5%` | `84.2%` | `89.5%` | `94.7%` | `84.2%` | `94.7%` | `68.4%` |
| `hun` | `68.4%` | `78.9%` | `84.2%` | `84.2%` | `84.2%` | `84.2%` | `73.7%` |
| `isl` | `84.2%` | `84.2%` | `78.9%` | `94.7%` | `94.7%` | `94.7%` | `84.2%` |
| `ita` | `78.9%` | `73.7%` | `94.7%` | `73.7%` | `63.2%` | `84.2%` | `89.5%` |
| `kat` | `15.8%` | `15.8%` | `0.0%` | `0.0%` | `10.5%` | `31.6%` | `26.3%` |
| `lav` | `78.9%` | `73.7%` | `89.5%` | `73.7%` | `63.2%` | `94.7%` | `73.7%` |
| `lit` | `89.5%` | `78.9%` | `89.5%` | `100.0%` | `78.9%` | `89.5%` | `89.5%` |
| `mkd` | `73.7%` | `78.9%` | `84.2%` | `78.9%` | `73.7%` | `100.0%` | `84.2%` |
| `mlt` | `63.2%` | `78.9%` | `73.7%` | `78.9%` | `78.9%` | `84.2%` | `84.2%` |
| `nld` | `84.2%` | `73.7%` | `84.2%` | `73.7%` | `78.9%` | `84.2%` | `94.7%` |
| `nor` | `94.7%` | `84.2%` | `89.5%` | `84.2%` | `94.7%` | `89.5%` | `89.5%` |
| `pol` | `63.2%` | `78.9%` | `84.2%` | `89.5%` | `78.9%` | `100.0%` | `89.5%` |
| `por` | `63.2%` | `73.7%` | `68.4%` | `73.7%` | `52.6%` | `89.5%` | `89.5%` |
| `ron` | `73.7%` | `78.9%` | `84.2%` | `89.5%` | `73.7%` | `89.5%` | `84.2%` |
| `slk` | `78.9%` | `73.7%` | `94.7%` | `78.9%` | `94.7%` | `78.9%` | `89.5%` |
| `slv` | `84.2%` | `78.9%` | `84.2%` | `84.2%` | `84.2%` | `89.5%` | `78.9%` |
| `spa` | `78.9%` | `78.9%` | `84.2%` | `84.2%` | `84.2%` | `84.2%` | `89.5%` |
| `sqi` | `94.7%` | `89.5%` | `84.2%` | `89.5%` | `89.5%` | `84.2%` | `84.2%` |
| `srp` | `89.5%` | `89.5%` | `94.7%` | `94.7%` | `94.7%` | `94.7%` | `94.7%` |
| `swe` | `84.2%` | `68.4%` | `73.7%` | `84.2%` | `78.9%` | `84.2%` | `84.2%` |
| `tur` | `68.4%` | `63.2%` | `63.2%` | `84.2%` | `68.4%` | `73.7%` | `84.2%` |
| `ukr` | `78.9%` | `94.7%` | `94.7%` | `84.2%` | `100.0%` | `89.5%` | `89.5%` |
<!-- PER_LANG_BREAKOUTS_END -->
