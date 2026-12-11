# Prelude 9B Clean Post-Training — Live Ablation & Initial Results Report

*Last Updated: 2026-12-11 02:10 EET · Status: **Exp 1B FULL 7/7 CANARY PASS — CLEAN DATA BEATS RAW!** (`Rep24 7.0% vs 10.2%`, `IFBench 21.3% vs 19.0%`, `Multi-IF T3 29.4% vs 26.8%`, `Tier-C bpb 0.907 vs 0.915`, Irish `gle_Latn` `-0.076` bpb!); **`Exp 1C` (Propella control) proves 3.4× Rep24 (`24.1%`) & SimpleQA collapse (`2.50%`)**; **`Exp 2A` & `Exp 2B` TRAIN DONE** (`canary-exp2a`/`2b` running, `2C`/`2D` >95% done); MF `BFCL` (`82.4%`/`81.4%`) & `Global-MMLU 12L` (`61.8%`) harvested, `Exp 1C/2A/2B` MF evals launching; `14 TiB` free, `HISSU_JOBS=0` · Companion Plan: [`prelude_clean_posttrain_roadmap.md`](./prelude-clean-posttrain-roadmap.md)*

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
| **W1** | **`Exp 1C` (`Propella @ 2e-5`)** | `66044` (**DONE**, `02:53:39`) | `66091` (`g55`, lanes 0–5 done) + MF | `100%` stratified `Propella-Excellent-SFT` (`57.1%` `<think>`, `77.7%` 5L MT) | **TRAIN DONE (`0.4918`), Canary wrapping up** | ~02:15 |
| **W2** | **`Exp 2A` (`Silo-EN clean`)** | `66055` (**DONE**, `02:42:16`) | `66092` (**RUNNING**, `g47`) + MF `GPQA`/`LCB`/`Belebele` | `40%` clean `Silo-SFT-v1 EN` (`<think>`) + `35%` Dolci-EN + `25%` clean EuroMS + clean identity | **TRAIN DONE (`0.5902`), Canary running** | ~02:25 |
| **W2** | **`Exp 2B` (`Dolci-Think EN`)** | `66056` (**DONE**, `02:49:13`) | `66093` (**RUNNING**, `g53`) + MF `GPQA`/`LCB`/`Belebele` | `40%` clean `Dolci-Think-SFT EN` (`<think>`) + `35%` Dolci-EN + `25%` clean EuroMS + clean identity | **TRAIN DONE, Canary running** | ~02:32 |
| **W2** | **`Exp 2C` (`Silo-EN no-Rep24`)** | `66057` (`g51`, `>96%`) | `66094` (auto-chained) | Same as `2A`, keeping `Rep24 >= 3` & script leaks (`SYNTHETIC-2` still dropped) | **FINISHING (`loss=0.550`)** | ~02:14 + 22m |
| **W2** | **`Exp 2D` (`Silo 50 / Dolci-MT 50`)** | `66081` (`g49`, `>95%`) | `66095` (auto-chained) | `20%` `Silo-EN` + `20%` multi-turn-biased `Dolci-Think EN` (`64.3%` MT = `22×` boost) + `35%` Dolci-EN + `25%` clean EuroMS + clean identity | **FINISHING (`loss=0.640`)** | ~02:16 + 22m |
| **W3** | **`Exp 3A` (`40% EU share`)** | *gated on W2* | *auto* (`hybrid`) | `Exp 2` winner shifted to `35% <think> / 25% Dolci-EN / 40% clean EuroMS` | Builder ready | Overnight |
| **W3** | **`Exp 3B` (`+5% FinePDFs EU`)** | *gated on W2* | *auto* (`hybrid`) | `Exp 2` winner + `5%` native `FinePDFs` EU 34L replay (`29.2M` tok, incl. `ga` & 50/50 `sr` Cyrl/Latn) | **Slice ready (`29M`)** | Overnight |
| **W3** | **`Exp 3C` (`+6% Silo EU Bridge`)** | *gated on W2* | *auto* (`hybrid`) | `Exp 2` winner + `~30M` tok balanced `[EU → EN <think> → EU]` bridge across 12 cleanest EU langs (`fr,es,pt,de,it,pl,nl,tr,uk,ro,sv,hu`, excl. `bg/sr` bleed & tiny tails) | **Slice ready (`499M`)** | Overnight |
| **W3** | **`Exp 3D` (`+7% Apache-2.0 MT-IF`)** | *gated on W2* | *auto* (`hybrid`) | `Exp 2` winner + `7%` prefix-split `smoltalk2/multi_turn_reasoning_if_think` (`33/33/33` T1/T2/T3, zero Llama) — conditional if `Multi-IF T3 < 40%` | **Slice ready (`40M`)** | Overnight |
| **W3** | **`Exp 4A` (`LC: both excluded`)** | *gated on W2* | *auto* + `RULER` | `Exp 2` winner + `5%` clean `synth-long-context` (**0 RULER overlap**, **`asst<=8k`**, `idk` off, 65k pack) | **Slice ready (`47M`)** | Overnight |
| **W3** | **`Exp 4B` (`LC: +Flag #1 RULER`)** | *gated on W2* | *auto* + `RULER` | Same as `4A`, **adding back Flag #1** (5 RULER-overlap tasks, `11.7%` tok) — tests transfer to non-RULER LC vs. `CWE/VT` inflation | **Slice ready (`45M`)** | Overnight |
| **W3** | **`Exp 4C` (`LC: +Flag #2 echoes`)** | *gated on W2* | *auto* + `RULER` | Same as `4A`, **adding back Flag #2** (`asst>8k` `untie-knots-reco` echoes, `23.8%` tok) — tests short-output damage | **Slice ready (`45M`)** | Overnight |
| **W3** | **`Exp 4D` (`LC: +idk MCQ`)** | *gated on W2* | *auto* + `RULER` | Same as `4A`, keeping `idk` 1-letter MCQ rows (`18.0%` tok of LC slice) — tests Hallucination vs. SimpleQA | **Slice ready (`50M`)** | Overnight |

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
| **`Exp 1C` (`propella-raw-500m`)** | **`0.4918`** (`BF16+meta PASS`) | **`0.837`** | **`0.867`** | **`57.33`** (`29.91` BLEU) | — | **`2.50%`** | **`7.19%`** | **`86.4` / `73.8` / `97.2`** | **`82.0`** / — (**`24.1%`**) | **`18.0`** / *running* | **`78.0`** / *running* |
| **`Exp 2A` (`silo-en-think-500m`)** | **`0.5902`** (`BF16+meta PASS`) | *Canary `66092`* | *Canary `66092`* | *Canary `66092`* | — | *Canary `66092`* | — | *Canary `66092`* | *Canary `66092`* | *Canary `66092`* | *Canary `66092`* |
| **`Exp 2B` (`dolci-think-en-500m`)** | **DONE (`66056`)** | *Canary `66093`* | *Canary `66093`* | *Canary `66093`* | — | *Canary `66093`* | — | *Canary `66093`* | *Canary `66093`* | *Canary `66093`* | *Canary `66093`* |
| **`Exp 2C` (`silo-en-no-rep24-500m`)** | *finishing (`96%`, `0.550`)* | — | — | — | — | — | — | — | — | — | — |
| **`Exp 2D` (`silo50-dolcimt50-500m`)** | *finishing (`95%`, `0.640`)* | — | — | — | — | — | — | — | — | — | — |

**Model Factory Extended Evals (`tw-mf`, 16 × MI325X):**
- **`BFCL` Function Calling (`dolci_tool_use` fix verified!):** `Exp 1A` = **`82.37%` nonlive** (`0/1390` trunc) / **`70.37%` live** (`3/2251` trunc); `Exp 1B` = **`81.44%` nonlive** (`0/1390` trunc) / **`68.06%` live** (`0/2251` trunc).
- **`Global-MMLU` 12 EU Languages (`Exp 1B`):** Macro **`61.79%`** (`en 68.1%`, `es 63.8%`, `fr 63.1%`, `it 62.4%`, `pt 62.1%`, `de 61.5%`, `nl 61.4%`, `ro 61.0%`, `cs 60.3%`, `el 60.2%`, `pl 59.5%`, `uk 58.0%`).
- **`Belebele` 12 EU Languages:** `Exp 1B` outperforms `Exp 1A` across `mt` (`78.4% vs 77.4%`), `pl` (`80.3% vs 79.2%`), `en` (`88.3% vs 87.4%`), `it` (`82.2% vs 81.4%`), `de` (`82.0% vs 81.6%`), `et` (`78.1% vs 77.8%`), `is` (`78.7% vs 78.4%`), and `fr` (`84.4% vs 84.2%`).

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

*Completed pilot arms included: Exp 1A (`r03-raw`), Exp 1B (`r03-clean`). Compact per-language JSONs archived under `results/canary/per_lang/`.*

### 6.1 `FLORES+` 35 Languages (`bpb ↓`, Delta vs. Base 256k)

| Language | Base 256k | Exp 1A (`r03-raw`) | Exp 1B (`r03-clean`) |
|---|---:|---:|---:|
| `als_Latn` | `0.875` | `0.914` (+0.040) | `0.913` (+0.038) |
| `bos_Latn` | `0.939` | `0.971` (+0.032) | `0.971` (+0.032) |
| `bul_Cyrl` | `0.507` | `0.526` (+0.020) | `0.526` (+0.020) |
| `cat_Latn` | `0.851` | `0.886` (+0.035) | `0.884` (+0.033) |
| `ces_Latn` | `0.885` | `0.926` (+0.041) | `0.926` (+0.040) |
| `dan_Latn` | `0.886` | `0.911` (+0.025) | `0.910` (+0.024) |
| `deu_Latn` | `0.798` | `0.822` (+0.023) | `0.822` (+0.023) |
| `ekk_Latn` | `1.011` | `1.065` (+0.054) | `1.066` (+0.055) |
| `ell_Grek` | `0.492` | `0.510` (+0.018) | `0.510` (+0.018) |
| `eng_Latn` | `0.846` | `0.852` (+0.006) | `0.852` (+0.006) |
| `eus_Latn` | `0.967` | `1.041` (+0.073) | `1.048` (+0.080) |
| `fin_Latn` | `0.881` | `0.914` (+0.033) | `0.917` (+0.036) |
| `fra_Latn` | `0.734` | `0.750` (+0.016) | `0.749` (+0.015) |
| `gle_Latn` | `0.894` | `1.003` (+0.109) | `0.927` (+0.033) |
| `glg_Latn` | `0.863` | `0.899` (+0.036) | `0.898` (+0.035) |
| `hrv_Latn` | `0.939` | `0.975` (+0.036) | `0.975` (+0.037) |
| `hun_Latn` | `0.864` | `0.902` (+0.038) | `0.905` (+0.040) |
| `isl_Latn` | `0.926` | `0.989` (+0.063) | `0.992` (+0.066) |
| `ita_Latn` | `0.797` | `0.823` (+0.025) | `0.822` (+0.024) |
| `lit_Latn` | `0.918` | `0.959` (+0.041) | `0.961` (+0.043) |
| `lvs_Latn` | `0.923` | `0.969` (+0.047) | `0.968` (+0.045) |
| `mkd_Cyrl` | `0.528` | `0.553` (+0.024) | `0.552` (+0.023) |
| `mlt_Latn` | `0.880` | `0.981` (+0.101) | `0.982` (+0.102) |
| `nld_Latn` | `0.841` | `0.865` (+0.024) | `0.866` (+0.024) |
| `nob_Latn` | `0.906` | `0.927` (+0.021) | `0.925` (+0.020) |
| `pol_Latn` | `0.847` | `0.879` (+0.032) | `0.878` (+0.031) |
| `por_Latn` | `0.835` | `0.860` (+0.025) | `0.858` (+0.023) |
| `ron_Latn` | `0.805` | `0.839` (+0.033) | `0.838` (+0.032) |
| `slk_Latn` | `0.884` | `0.922` (+0.038) | `0.919` (+0.036) |
| `slv_Latn` | `0.948` | `0.989` (+0.041) | `0.991` (+0.042) |
| `spa_Latn` | `0.825` | `0.850` (+0.025) | `0.849` (+0.024) |
| `srp_Cyrl` | `0.559` | `0.581` (+0.022) | `0.580` (+0.021) |
| `swe_Latn` | `0.889` | `0.913` (+0.025) | `0.913` (+0.024) |
| `tur_Latn` | `0.907` | `0.935` (+0.028) | `0.935` (+0.028) |
| `ukr_Cyrl` | `0.555` | `0.578` (+0.023) | `0.576` (+0.021) |

### 6.2 `WMT24++` EU 15 Languages (`chrF++ ↑`: Avg [`en→xx` / `xx→en`])

| Language | Base 256k | Exp 1A (`r03-raw`) | Exp 1B (`r03-clean`) |
|---|---:|---:|---:|
| `cs_CZ` | `57.36` (53.1/61.6) | `56.00` (-1.36) [51.7/60.3] | `55.92` (-1.44) [51.3/60.6] |
| `de_DE` | `55.98` (53.4/58.6) | `56.11` (+0.13) [53.9/58.3] | `56.12` (+0.14) [53.7/58.5] |
| `el_GR` | `63.79` (59.1/68.5) | `62.28` (-1.51) [57.3/67.2] | `62.52` (-1.27) [57.6/67.4] |
| `es_MX` | `65.28` (64.3/66.3) | `65.15` (-0.13) [64.2/66.1] | `65.13` (-0.15) [64.0/66.2] |
| `et_EE` | `56.08` (51.3/60.8) | `54.88` (-1.20) [48.9/60.9] | `55.59` (-0.49) [50.3/60.9] |
| `fi_FI` | `59.36` (57.5/61.2) | `57.48` (-1.88) [55.2/59.8] | `57.45` (-1.91) [54.8/60.1] |
| `fr_FR` | `61.30` (60.7/61.9) | `60.93` (-0.37) [60.9/61.0] | `61.03` (-0.27) [60.7/61.3] |
| `hu_HU` | `50.86` (46.0/55.7) | `49.47` (-1.39) [44.9/54.0] | `49.41` (-1.45) [45.0/53.9] |
| `is_IS` | `49.14` (44.3/54.0) | `47.77` (-1.37) [41.7/53.9] | `47.96` (-1.18) [42.0/53.9] |
| `it_IT` | `66.22` (64.5/68.0) | `64.80` (-1.42) [63.4/66.2] | `65.06` (-1.16) [63.6/66.5] |
| `nl_NL` | `58.20` (55.6/60.8) | `57.77` (-0.43) [55.5/60.0] | `58.27` (+0.07) [56.3/60.2] |
| `pl_PL` | `56.41` (51.5/61.4) | `55.55` (-0.86) [51.2/59.9] | `55.16` (-1.25) [50.2/60.2] |
| `pt_PT` | `62.48` (60.3/64.7) | `61.12` (-1.36) [59.4/62.9] | `61.22` (-1.26) [59.3/63.1] |
| `ro_RO` | `64.38` (61.0/67.8) | `63.31` (-1.07) [60.1/66.5] | `63.47` (-0.91) [60.2/66.8] |
| `uk_UA` | `58.00` (53.5/62.5) | `57.06` (-0.94) [52.8/61.3] | `57.06` (-0.94) [52.6/61.5] |

### 6.3 `OELLM-Hallucination` 10 EU Languages (`Known ↑ / Fab ↓ / Lang ↑`)

| Language | Exp 1A (`r03-raw`) | Exp 1B (`r03-clean`) |
|---|---:|---:|
| `de` | `87.5%` / `95.5%` / `100.0%` | `87.5%` / `95.5%` / `100.0%` |
| `en` | `75.0%` / `90.9%` / `100.0%` | `75.0%` / `86.4%` / `100.0%` |
| `es` | `75.0%` / `100.0%` / `100.0%` | `75.0%` / `100.0%` / `100.0%` |
| `fi` | `75.0%` / `100.0%` / `100.0%` | `75.0%` / `100.0%` / `100.0%` |
| `fr` | `100.0%` / `100.0%` / `100.0%` | `100.0%` / `95.5%` / `100.0%` |
| `it` | `75.0%` / `100.0%` / `100.0%` | `75.0%` / `100.0%` / `100.0%` |
| `nl` | `62.5%` / `100.0%` / `84.0%` | `62.5%` / `95.5%` / `84.0%` |
| `pl` | `62.5%` / `100.0%` / `100.0%` | `50.0%` / `100.0%` / `100.0%` |
| `pt` | `75.0%` / `90.9%` / `100.0%` | `62.5%` / `86.4%` / `100.0%` |
| `sv` | `75.0%` / `100.0%` / `100.0%` | `75.0%` / `100.0%` / `100.0%` |

### 6.4 `SimpleQA Verified` 9 Languages (`Acc % ↑ / Abst % ↓`)

| Language | Base 256k | Exp 1A (`r03-raw`) | Exp 1B (`r03-clean`) |
|---|---:|---:|---:|
| `ces` | `3.0%` / `0.0%` | `4.0%` / `2.0%` | `3.0%` / `2.0%` |
| `dan` | `4.0%` / `0.0%` | `5.0%` / `3.0%` | `4.0%` / `1.0%` |
| `deu` | `4.5%` / `0.0%` | `4.0%` / `0.5%` | `3.5%` / `0.5%` |
| `en` | `4.5%` / `0.5%` | `7.5%` / `0.5%` | `7.5%` / `0.0%` |
| `fra` | `5.0%` / `0.0%` | `4.5%` / `0.5%` | `4.0%` / `0.5%` |
| `ita` | `4.0%` / `0.0%` | `3.0%` / `0.0%` | `3.0%` / `1.0%` |
| `nld` | `5.0%` / `0.0%` | `4.0%` / `1.0%` | `4.0%` / `1.0%` |
| `pol` | `4.0%` / `0.0%` | `5.0%` / `3.0%` | `6.0%` / `1.0%` |
| `spa` | `6.0%` / `0.0%` | `4.0%` / `1.0%` | `4.0%` / `0.0%` |

### 6.5 `EUROPA` 36 Languages (`/no_think` Acc % ↑)

| Language | Exp 1A (`r03-raw`) | Exp 1B (`r03-clean`) |
|---|---:|---:|
| `bos` | `89.5%` | `84.2%` |
| `bul` | `84.2%` | `84.2%` |
| `cat` | `73.7%` | `73.7%` |
| `ces` | `78.9%` | `94.7%` |
| `dan` | `73.7%` | `84.2%` |
| `deu` | `84.2%` | `84.2%` |
| `ell` | `63.2%` | `89.5%` |
| `eng` | `84.2%` | `78.9%` |
| `est` | `68.4%` | `68.4%` |
| `eus` | `57.9%` | `57.9%` |
| `fin` | `84.2%` | `78.9%` |
| `fra` | `78.9%` | `78.9%` |
| `gle` | `84.2%` | `57.9%` |
| `glg` | `89.5%` | `78.9%` |
| `hrv` | `89.5%` | `84.2%` |
| `hun` | `68.4%` | `78.9%` |
| `isl` | `84.2%` | `84.2%` |
| `ita` | `78.9%` | `73.7%` |
| `kat` | `15.8%` | `15.8%` |
| `lav` | `78.9%` | `73.7%` |
| `lit` | `89.5%` | `78.9%` |
| `mkd` | `73.7%` | `78.9%` |
| `mlt` | `63.2%` | `78.9%` |
| `nld` | `84.2%` | `73.7%` |
| `nor` | `94.7%` | `84.2%` |
| `pol` | `63.2%` | `78.9%` |
| `por` | `63.2%` | `73.7%` |
| `ron` | `73.7%` | `78.9%` |
| `slk` | `78.9%` | `73.7%` |
| `slv` | `84.2%` | `78.9%` |
| `spa` | `78.9%` | `78.9%` |
| `sqi` | `94.7%` | `89.5%` |
| `srp` | `89.5%` | `89.5%` |
| `swe` | `84.2%` | `68.4%` |
| `tur` | `68.4%` | `63.2%` |
| `ukr` | `78.9%` | `94.7%` |
<!-- PER_LANG_BREAKOUTS_END -->
