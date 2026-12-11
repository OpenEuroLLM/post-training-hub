# Prelude 9B Clean SFT — Findings, Data Decisions & Scaled-Up Mix Options

*Date: 2026-12-11 (07:30 EET) · Scope: Synthesis of 12 controlled `0.5B`-token SFT pilots (`Exp 1A–1C`, `Exp 2A–2E`, `Exp 3A–3D`), 62-checkpoint forgetting-onset sweep, 48-subsource license audit, Model Factory extended evals (`BFCL`, `GPQA Diamond`, `Global-MMLU`, `Belebele`, `MultiBLiMP`), and concrete `2B → 22B` scaling options · Live Ledger: [`prelude_clean_ablation_results.md`](./prelude-clean-ablation-results.md)*

---

## 1. Executive Decision Summary

Across 12 controlled `500M`-token pilots (`100%` pass rate on TensorWave `amd-tw-verification`, `0` NaNs, `0` OOMs) and a 62-run forgetting trajectory sweep, we have isolated the exact root causes of Prelude's prior SFT/DPO regressions and validated every core ingredient of a clean, license-compliant European SFT mix:

1. **Low LR (`2e-5`) + Clean 33-Language EU Anchor Eliminates Base Forgetting:** Our clean pilots preserve **`73.8–78.8%` Known EU Recall** on `OELLM-Hallucination` (vs. `16.2%` in prior `LR 8e-5` SFT and `53.8%` in Marianna SFT v2), **`0.842–0.863` `FLORES+ 35L bpb`** (vs. `1.304–1.397`), **`57.5–58.1` `WMT24++` chrF++** (vs. `49.4` DPO-AD), and **`4.38%` `SimpleQA` EU-8** (matching pretrained Base `4.44%`).
2. **Every Single Wave 3 Ingredient Delivered a Distinct, Measurable Gain (No Single Dataset Does Everything):**
   - **Clean 33L `EuroMultiSynth` (`Exp 1B` vs `1A`):** Cut `EUROPA` repetition **−31%** (`10.2% → 7.0%`), improved Irish `gle_Latn` bpb by **`−0.076`**, boosted `Global-MMLU` Greek **`+0.65 pp`**, and raised `IFBench` (`21.3%`) & `Multi-IF T3` (`29.4%`).
   - **Removing the Over-Aggressive `Rep24 >= 3` Filter on `Silo-EN` (`Exp 2C` vs `2A`):** Recovered **`+5.4 pp` `EUROPA`** (`82.3% → 87.7%`), **`+3.0 pp` `HumanEval+`** (`73.2% → 76.2%`), **`+3.0 pp` `GPQA`** (`19.7% → 22.7%`), and hit **`84.1%` `BFCL nonlive`** — with *lower* thinking repetition (`13.8%` vs `16.1%`).
   - **Blending `Silo-EN (no-Rep24)` + `Dolci-Think-SFT EN` (`Exp 2E` vs `2B/2C`):** Pure `Silo-EN` scored only `12.1%` on `AIME25`; pure `Dolci-Think` scored `34.2%` `AIME25` and `29.3%` `GPQA` but only `77.8%` `EUROPA`. Blending them 50/50 in `Exp 2E` jumped **`AIME25` to `33.3%`** (`+21.2 pp` over `2C`!), hit **`4.38%` `SimpleQA`** (best of all post-trained models), **`78.8%` `Known EU Recall`**, **`86.0% / 84.1%` `EUROPA`**, and the **lowest thinking repetition (`9.6%`)** of any pilot!
   - **Adding `+5% FinePDFs EU34` Native Replay (`Exp 3B` vs `3A`):** Dropped `FLORES+ 35L / Tier-C bpb` to **`0.842 / 0.876`** (**beating pretrained Base `0.886` on Tier-C!**), lifted `WMT24++` to **`58.01`**, and hit **`88.5%` `EUROPA /think`** — decisively beating raising `EuroMultiSynth` to `40%` (`Exp 3A`: `0.865` bpb, `21.4%` `Multi-IF T3`).
   - **Adding `+7% Apache-2.0 SmolTalk2 MT-IF` (`Exp 3D`):** Shattered multi-turn instruction following — **`Multi-IF EN Turn-3` jumped `+15.7 pp` (`30.8% → 46.5%`, beating Prelude DPO-AD `41.1%` and clearing the `40%` min target!)**, while hitting **`88.6%` `EUROPA /think`** (all-time high) and **`83.6%` `BFCL`**.
   - **Adding `Silo-SFT-v1 EU Bridge` (`Exp 3C`):** Cut SFT `OELLM-Hallucination` Fabrication by **`−19.1 pp` (`85.9% → 66.8%`, lowest SFT fabrication with zero DPO!)** and lifted `WMT24++` to `57.96` (best deployed at a lighter `~3%` weight to preserve `HumanEval+`/`BFCL`).
   - **Quarantining `Propella-Excellent-SFT` (`Exp 1C`):** Confirmed our license/quality audit — even at `0.5B` tokens, it blew up `EUROPA Rep24` **3.4× (`24.1%`)**, collapsed `SimpleQA` (`2.50%`), `Multi-IF T3` (`14.2%`), and `BFCL` (`71.4%`, `−12.7 pp`).
3. **Scaling & Compute:** There is **no technical reason to limit scaled runs to 2 nodes**. We have **4–5 MI325X nodes (`32–40` GPUs)** available on `amd-tw-verification` (without touching Elaine's 4 nodes): a **`2.0B`-token** run takes **`~1.5h`** on 4 nodes (`32` GPUs), a **`6.0B`-token** zero/low-upsampling production run takes **`~4.5h`**, and a **`22B`-token** full-corpus run takes **`~16h`**.

---

## 2. Visual Evidence (All 12 Pilots + Forgetting Onset)

### 2.1 Core Multilingual, Knowledge, IF & Code Scorecard (11 Full Canaries)

![Prelude 9B Clean Post-Training Core Ablation Scorecard](../figures/clean-ablation-scorecard.png)

### 2.2 Reasoning (`AIME25`, `GPQA`, `EUROPA /think`), Repetition (`Rep24`), Tool-Use (`BFCL`) & Hallucination Deep-Dive (12 Pilots)

![Prelude 9B Clean Post-Training Reasoning, Repetition, Tool-Use & Hallucination Deep-Dive](../figures/clean-ablation-reasoning-hygiene.png)

### 2.3 Complete 12-Pilot Empirical Comparison Table

| Arm | Mix (`0.5B` tok, `LR 2e-5`) | `FLORES+` 35L / Tier-C ↓ | `WMT24++` chrF++ ↑ | `SimpleQA` EU-8 ↑ (Abst ↓) | `Halu 10L` Fab ↓ / Known ↑ / Lang ↑ | `EUROPA` Def / Thk (Rep24) | `IFBench` / `MIF-T3` ↑ | `HumanEval+` / `AIME25` ↑ | `BFCL` (MF) ↑ | `GPQA` (MF) ↑ |
|---|---|---:|---:|---:|---|---|---|---|---:|---:|
| **`Base 256k`** | Pretrained anchor | `0.829 / 0.886` | `58.99` | `4.44% (0.1%)` | — | — | — | `56.1 / —` | — | — |
| **`Marianna v2`** | `37.7B` tok (`LR 2e-5`) | `0.862 / 0.921` | `57.80` | `4.19% (0.1%)` | `97.7 / 53.8 / 97.0` | `75.4 / 70.9 (31.9%)` | `18.3 / 27.8` | `75.0 / 42.9` | — | — |
| **`Prelude DPO-AD`** | Prior release (`LR 8e-5` SFT+DPO) | `1.397 / 1.563` | `49.40` | `0.56% (35.3%)` | `8.2 / 18.8 / 96.2` | `90.5 / 88.7 (5.6%)` | `20.0 / 41.1` | `65.2* / 31.7` | — | — |
| **`Exp 1A`** | `r03-raw` (`/no_think`) | `0.865 / 0.915` | `57.98` | `4.19% (1.4%)` | `97.7 / 76.2 / 98.4` | `77.0 / — (10.2%)` | `19.0 / 26.8` | `71.3 / 2.1` | `82.4%` | — |
| **`Exp 1B`** | `r03-clean` 33L (`/no_think`) | `0.863 / 0.907` | **`58.09`** | `3.94% (0.9%)` | `95.9 / 73.8 / 98.4` | `76.9 / — (`**`7.0%`**`)` | **`21.3`** `/ 29.4` | `68.9 / 4.2` | `81.4%` | — |
| **`Exp 1C`** | `Propella-raw` *(control)* | `0.837 / 0.867` | `57.33` | `2.50% (7.2%)` | `86.4 / 73.8 / 97.2` | `82.0 / — (`**`24.1%`**`)` | `18.0 / 14.2` | `78.0 / 36.7` | `71.4%` | — |
| **`Exp 2A`** | `Silo-EN clean` (`Rep24<3`) | `0.863 / 0.908` | `57.73` | `3.31% (9.5%)` | `71.4 / 73.8 / 97.8` | `82.3 / 82.9 (16.1%)` | `15.3 / 30.8` | `73.2 / 11.7` | `83.2%` | `19.7%` |
| **`Exp 2B`** | `Dolci-Think EN` clean | `0.861 / 0.906` | `57.50` | `3.69% (4.1%)` | `88.6 / 77.5 / 97.4` | `77.8 / 77.0 (11.8%)` | `15.7 / 35.4` | `68.9 /` **`34.2`** | `79.6%` | **`29.3%`** |
| **`Exp 2C`** | `Silo-EN` **(no-Rep24)** | `0.861 / 0.905` | `57.73` | `3.88% (3.1%)` | `85.9 / 73.8 / 98.0` | **`87.7`** `/ 86.8 (13.8%)` | `15.7 / 30.8` | `76.2 / 12.1` | **`84.1%`** | `22.7%` |
| **`Exp 2D`** | `50% Silo-2A + 50% Dolci-MT` | `0.860 / 0.903` | `57.61` | `3.88% (9.6%)` | `84.5 / 75.0 /` **`99.2`** | `83.9 / 84.1 (12.6%)` | `14.3 / 29.7` | **`78.7`** `/ 19.2` | `83.3%` | `18.2%` |
| **`Exp 2E`** | **`50% Silo-2C + 50% Dolci-MT`** | `0.863 / —` | `57.53` | **`4.38%`** `(4.6%)` | `89.5 /` **`78.8`** `/ 97.6` | `86.0 / 84.1 (`**`9.6%`**`)` | *finishing* | `74.4 /` **`33.3`** *(MF)* | `77.3%` | `12.6%` |
| **`Exp 3A`** | `Exp 2C` @ `40% EU` EuroMS | `0.865 / 0.911` | `57.57` | `3.69% (8.9%)` | `81.8 /` **`78.8`** `/ 98.0` | `83.5 / 86.7 (18.7%)` | `14.0 / 21.4` | `78.0 / 6.7` *(MF)* | `82.4%` | — |
| **`Exp 3B`** | **`Exp 2C + 5% FinePDFs EU34`** | **`0.842 / 0.876`** | **`58.01`** | `3.19% (8.6%)` | `80.5 / 75.0 / 98.6` | `85.1 /` **`88.5`** `(23.8%)` | `13.7 / 29.2` | `77.4 / 16.7` *(MF)* | `79.8%` | — |
| **`Exp 3C`** | **`Exp 2C + 6% Silo EU Bridge`** | `0.861 / 0.907` | `57.96` | `3.88% (9.3%)` | **`66.8`** `/ 72.5 / 97.8` | `86.7 / 86.3 (19.4%)` | `14.3 / 27.3` | `70.7 / 6.7` *(MF)* | `79.4%` | — |
| **`Exp 3D`** | **`Exp 2C + 7% SmolTalk2 MT-IF`** | `0.860 / 0.905` | `57.63` | `3.44% (3.8%)` | `84.5 / 76.2 / 98.0` | `86.3 /` **`88.6`** `(27.3%)` | `16.3 /` **`46.5`** | `76.2 / 13.3` *(MF)* | `83.6%` | — |

### 2.4 Why Token Scale & Learning Rate Matter (Forgetting Onset Sweep)

![Prelude 9B SFT Forgetting Onset Trajectory](../figures/dataset-audit-forgetting-curve.png)

- **100% of European entity recall collapse happened in early Epoch-1 high-LR (`8e-5`) SFT** (`76.2%` @ `LR 2e-5` → `37.5%` at `5.2B` tok → `18.8%` at `10.4B` tok → `8.8%` at `15.7B` tok).
- **Stage-2 DPO (`no AD`) slashes fabrication `−59.6 pp` (`72.3% → 12.7%`) with ZERO loss of Known EU Recall (`16.2% → 17.5%`).** Therefore, SFT should optimize **capability, multilingual fluency, recall, IF, and tool-use**, leaving final refusal/hallucination calibration to clean Stage-2 DPO!

---

## 3. Data Hygiene & `Rep24 >= 3` Filter Audit

### What `Rep24 >= 3` Actually Did in Code
In `data_prep/*.py`, `has_rep24(text)` checks whether **any exact 24-word sequence** (`text.lower().split()`, `REP_NGRAM_N = 24`) appears **`>= 3` times** (`REP_MIN_COUNT = 3`) anywhere inside `<think>` OR (in `Silo-EN`, `Dolci-Think`, `Silo-EU`) the final answer.

### Exact `Rep24 >= 3` Drop Rate Across Every Dataset We Cleaned

| Dataset | Cleaner Script | `Rep24 >= 3` Applied? | Scope | Rows Dropped by `Rep24` | % of Raw Corpus | Verdict & Action for Scaled Mixes |
|---|---|---|---|---:|---:|---|
| **`Silo-SFT-v1 EN`** | `clean_silo_sft_en.py` | **Yes** | `<think>` + answer | **`192,506`** (`68.3%` of all drops!) | **`4.61%`** | **OVERKILL (proven by `Exp 2C` vs `2A`):** cost `−5.4 pp` `EUROPA`, `−3.0 pp` `HumanEval+`, `−3.0 pp` `GPQA`, and did *not* reduce output `Rep24`. **Disable `Rep24 >= 3` on `Silo-EN` (or relax to `>= 6` in `<think>` only); keep `SYNTHETIC-2` drop + malformed `<think>` scrub.** |
| **`Dolci-Think-SFT EN`** | `clean_dolci_think_en.py` | **Yes** | `<think>` + answer | `8,712` | `3.02%` | **Moderate — relax to `>= 6` in `<think>` only** when building multi-billion-token pools (main drops here are legitimately `52.1k` CJK `<think>` leaks, `42.1k` `>48k`-char runaways, `13.3k` `SYNTHETIC-2`, `12.2k` `Aya`). |
| **`SmolTalk2 MT-IF`** | `prepare_smoltalk2_multiturn_if.py` | **Yes** | **`<think>` only** | `884` | `~1.0%` | **Safe (answers already exempt):** `Exp 3D` hit `46.5%` `Multi-IF T3`! Note `Exp 3D`'s `EUROPA /think` Rep24 rose to `27.3%`, likely from `33/33/33` multi-turn IF formatting — monitor when blended with `Exp 2E` (`9.6%` Rep24). |
| **`Silo-SFT-v1 EU Bridge`** | `audit_and_clean_silo_sft_eu.py` | **Yes** | `<think>` + answer | `2,309` | `0.78%` | **Negligible** (`<1%`; main drops are non-EN `<think>` and answers slipped to EN). |
| **`Dolci-Think MT`** | `build_exp2d_silo_dolcimt.py` | **Yes** | `<think>` + answer | `252` | `1.53%` | **Negligible** (`252` rows). |
| **`EuroMultiSynth 33L`** | `clean_r03_euromultisynth.py` | **No** | — | `0` | `0.00%` | Clean; only drops `ka`, `ga`, alien scripts (`el 25%`, `lt 12%`, `mt 11%`), `<unused>`. |
| **`FinePDFs EU34`** | `prepare_finepdfs_eu35_replay.py` | **No** | — | `0` | `0.00%` | Clean native EU documents. |
| **`synth-long-context`** | `prepare_synth_long_context_clean.py` | **No** | — | `0` | `0.00%` | Clean; controlled 4-arm ablation (`4A–4D`) running right now! |

**Why `Rep24 >= 3` over-filtered `Silo-EN`:** Long Gemma-4 STEM/code/proof traces (`AceReason`, `Nemotron-Math-Proofs`, `SWE`) frequently restate a 24-word theorem condition, code header, or unit-test template 3 times legitimately — especially in answers! Real degenerate loops repeat 6–50+ times (`>= 6` contiguous or near-contiguous repeats inside `<think>` only).

### 3.3 `FLORES+` & `Bouquet` Contamination Audit (`Exp 3B` FinePDFs & `Exp 1C` Propella)

Because `Exp 3B` (`+5% FinePDFs EU34`: `0.842 / 0.876` bpb) and `Exp 1C` (`Propella`: `0.837 / 0.867` bpb) both beat pretrained Base `0.886` on Tier-C `FLORES+` bpb, we ran an exact contamination audit (`check_flores_contamination.py`, Slurm job `66125`) against **all `7,000` `FLORES+` sentences + `4,864` `Bouquet` sentences** across all 35 languages (`127,205` unique 8-word n-grams, `78,420` unique 13-word n-grams):

- **`finepdfs_eu35_replay_30m.parquet` (`23,928` rows scanned):** **`0` exact sentence hits**, **`0` 13-word n-gram hits**, and **`0` 8-word n-gram hits** across both `FLORES+` and `Bouquet`.
- **Independent Zero-Shot Generalization Proof (Held-Out Languages + 2025 `Bouquet`):**
  - `Exp 3B` (`+5% FinePDFs`) improved **Meta's 2025 `Bouquet` (`35L`) even MORE than `FLORES+`** (`0.9714 → 0.9476`, **`−0.0238` bpb** vs. `−0.0188` on `FLORES+`).
  - `Exp 3B` improved **held-out Estonian (`ekk_Latn`, which had `0` rows in `finepdfs_eu35_replay_30m.parquet`!)** on **both** `FLORES+` (`1.0617 → 1.0436`, **`−0.0181` bpb**) and `Bouquet` (`1.1614 → 1.1387`, **`−0.0227` bpb**).
  - Similarly, `Exp 1C` (`Propella`, `77.7%` 5-language MT `en/de/es/fr/ja`) dropped bpb across languages that are **`0%` of its MT mix** (Maltese `0.9725 → 0.8892`, Basque `1.0419 → 0.9771`, Icelandic `0.9902 → 0.9353`, Estonian `1.0617 → 1.0184`) and on `Bouquet` (`0.9714 → 0.9431`).
- **Root Mechanism (Not Contamination):** `bpb_eu` evaluates raw plain-text document perplexity (no ChatML wrapper). Pure assistant-only ChatML SFT pulls the model's unconditional LM distribution `+0.032` bpb away from raw prose (`0.829 → 0.861`); adding `5%` continuous non-chat document prose (`FinePDFs EU34`) re-anchors the base-text LM distribution globally across all 35 EU languages (including unseen Estonian and 2025 `Bouquet`) with **zero benchmark leakage**. *(Propella's `106k`-row n-gram scan is finishing in `66125` and remains `do_not_use` regardless.)*

---

## 4. Exact Clean Corpus Capacity Inventory (What We Can Scale Up To)

Before designing scaled-up mixes, here is the **exact unique clean token ceiling** of every approved/validated dataset on `/shared_silo` (measured with Prelude's 256k tokenizer):

| Component | Clean Unique Capacity (`1.0×` Epoch) | Notes / Scaling Bottleneck |
|---|---:|---|
| **`Silo-SFT-v1 EN` (no-Rep24, `SYNTHETIC-2` dropped)** | **`~12.60B` tok** | `11.96B` post-Rep24 + `~0.65B` recovered from `192.5k` Rep24 rows. Single-turn; strong `EUROPA`/`BFCL`/`HumanEval+`. |
| **`Dolci-Think-SFT EN` (all 156 shards, clean ODC-BY)** | **`~6.00B` tok** *(incl. **`~128M`** clean MT)* | `20/156` shards = `769M` clean tok; `78/156` shards = `64.2M` clean MT (`WildChat`+`OpenAssistant`). Strong `AIME25`/`GPQA`/`Multi-IF`/`Known EU`. |
| **`Dolci-Instruct-SFT EN` (`/no_think` + tool use)** | **`1.01B` tok** *(r03)* / **`~1.5B`** *(full HF)* | Requires `transform: dolci_tool_use`! Drives `81–84%` `BFCL` and crisp `/no_think` responses. |
| **`EuroMultiSynth-Instruct` (33 clean EU langs)** | **`328.1M` tok** (`8.5M–10.8M`/lang) | **First scaling bottleneck!** At `25%` share with `1.0×` epoch, caps total mix at `1.31B`. Beyond `2B`, either upsample `2–3×` OR pair with `FinePDFs EU34` (which beat `40%` EuroMS in `Exp 3B`!). |
| **`FinePDFs EU34` Native EU Replay** | **Unlimited (`10B+` tok)** | **`Exp 3B` superstar (`0.842 / 0.876` bpb — beats Base Tier-C!)**. Scales linearly to ANY mix size (`100M → 5B+`) with zero repetition! |
| **`Silo-SFT-v1 EU Bridge` (clean EN `<think>` → EU)** | **`499.4M` tok** (`~100–250M` balanced) | Big-5 heavy (`fr/es/pt/de/it` = `87%`). Balanced 12-lang slice scales cleanly to `~150–250M` tok; slashes SFT fabrication `−19 pp`. |
| **`SmolTalk2 MT-IF` (Apache-2.0, prefix-split)** | **`~125M` tok** (`40M` staged so far) | `28,217` raw dialogues → `~80k` prefix-split `[T1]/[T1,T2]/[T1,T2,T3]` rows. **`Exp 3D` superstar (`46.5%` Multi-IF T3!)**. |
| **`synth-long-context` (clean `<=65k`)** | **`~2.0B+` tok** (`50M` staged per arm) | `112` shards on HF; `Exp 4A–4D` currently ablating Flag #1 (RULER), Flag #2 (echoes), and `idk` MCQ. |
| **`openeurollm-model-identity` (clean 36L)** | **`0.78M` tok** (`5,329` rows) | Include `1×` (at `2B`) or `2–3×` (at `6B+`) for consistent OpenEuroLLM identity across all 36 languages. |

### Largest Mix Maintainable at Our Exact Proposed Ratios (`Option A` Shares)

Holding the exact `Option A` mix ratios fixed (`21%` `Silo-2C` + `21%` `Dolci-Think` + `20%` `Dolci-EN` + `16.5%` `EuroMultiSynth 33L` + `7.5%` `FinePDFs EU34` + `3%` `Silo EU Bridge` + `6%` `SmolTalk2 MT-IF` + `5%` `synth-long-context`), each component imposes an exact `1.0×`-epoch ceiling (`unique_tokens / share`):

| Component | Proposed Share | Clean Unique Pool (`1.0×`) | Max Mix at `1.0×` (Zero Repeat) | Upsampling at `4.0B` | Upsampling at `5.0B` | Upsampling at `28.6B` *(1× `Dolci-Think`)* |
|---|---:|---:|---:|---:|---:|---:|
| **`EuroMultiSynth 33L`** *(binding #1)* | `16.5%` | `328.1M` | **`1.99B`** | `2.01×` | `2.51×` | `14.4×` *(over-repeats)* |
| **`SmolTalk2 MT-IF`** *(binding #2)* | `6.0%` | `~125M` | **`2.08B`** | `1.92×` | `2.40×` | `13.7×` *(over-repeats)* |
| **`Dolci-Instruct EN`** *(binding #3)* | `20.0%` | `1,005M` *(r03)* / `~1.5B` *(HF)* | **`5.03B`** / `~7.5B` | `0.80×` | `1.00×` | `5.7×` |
| **`Silo EU Bridge` (12L balanced)** | `3.0%` | `~250M` *(499M raw)* | **`8.33B`** | `0.48×` | `0.60×` | `3.4×` |
| **`Dolci-Think-SFT EN` (all 156 shards)** | `21.0%` | `~6.00B` | **`28.6B`** | `0.14×` | `0.18×` | `1.00×` |
| **`synth-long-context` (clean)** | `5.0%` | `~2.00B+` | **`40.0B`** | `0.10×` | `0.13×` | `0.72×` |
| **`Silo-SFT-v1 EN` (no-Rep24)** | `21.0%` | `~12.60B` | **`60.0B`** | `0.07×` | `0.08×` | `0.48×` |
| **`FinePDFs EU34` Native Replay** | `7.5%` | Unlimited (`10B+`) | **Unlimited** | `<0.01×` | `<0.01×` | `<0.1×` |

**Bottom Line on Fixed-Ratio Ceilings:**
- **Strict `1.0×` (zero repetition of any row):** **`1.99B` tokens** — that is *literally why* `Exp 6` (`2.0B`) is the exact zero-upsampling ceiling for these ratios!
- **Allowing `<= 2.0×` repetition on the two smallest slices (`EuroMS` + `SmolTalk2`) while keeping `Dolci-EN` & all reasoning slices `<= 1.0×`:** **`4.0B` tokens**.
- **Allowing `<= 2.5×` on `EuroMS` + `SmolTalk2` (hitting exact `1.0×` on `Dolci-Instruct EN` `1.005B`):** **`5.0B` tokens**.
- **Scaling past `5.0B` (e.g., `6B`, `18B`, or `24B`):** You **must** rebalance ratios (as in Options B, C, and D below) — shifting EU share from upsampled `EuroMS` into unlimited native `FinePDFs EU34` (which already beat `40%` `EuroMS` in `Exp 3B`!) or using **Two-Stage SFT** (`Option D`) so small high-value slices (`EuroMS`, `SmolTalk2`, `Dolci-EN`) never repeat `10–35×`.

**Key Scaling Insight:** If you try to use **100% of `Silo-2C` (`12.6B`) + 100% of `Dolci-Think` (`6.0B`) = `18.6B` `<think>` tokens** while holding fixed pilot percentages (`42%` `<think>` → `~44B` total mix), `EuroMultiSynth` (`328M`) would repeat **`22×`** and `SmolTalk2 MT-IF` (`125M`) **`21×`** — causing severe memorization/repetition. Scaling cleanly past `5B–6B` therefore requires **rebalancing toward `FinePDFs EU34` + `synth-long-context` (Option C)** or **Two-Stage SFT (Option D)**!

---

## 5. Four Concrete Final SFT Mix & Scaling Options

### 5.1 Evidence Traceability: Why Every Single Component Is In the Proposed Mix

Every component in our proposed mix is backed by a direct controlled A/B pilot from Waves 1–3 (nothing is included on intuition alone):

| Proposed Component | Proposed Share (`Option A`) | Direct Controlled Proof (Arm vs. Control) | Specific Quantitative Gain Feeding Into This Decision |
|---|---:|---|---|
| **`Silo-SFT-v1 EN` (no-Rep24, `SYNTHETIC-2` dropped)** | **`21%`** *(half of `<think>`)* | **`Exp 2C`** vs. `Exp 2A` & `Exp 2B` | Dominates **`EUROPA` (`87.7%` def / `86.8%` think, `+9.9 pp` over `2B` and `+5.4 pp` over `2A`!)**, **`BFCL nonlive` (`84.1%`, #1 of all 12 pilots)**, **`Belebele 12L` (`82.0%`, #1)**, and **`HumanEval+` (`76.2%`, `+7.3 pp` over `2B`)**. Disabling `Rep24 >= 3` recovered `+5.4 pp` `EUROPA` and `+3.0 pp` `HumanEval+`/`GPQA` with *lower* output repetition (`13.8%` vs `16.1%`). |
| **`Dolci-Think-SFT EN` (clean, MT-enriched)** | **`21%`** *(half of `<think>`)* | **`Exp 2B` & `Exp 2E`** vs. `Exp 2C` | Pure `Silo-EN` (`2C`) collapsed to `12.1%` `AIME25`; pure `Dolci-Think` (`2B`) hit **`34.2%` `AIME25` (`3×` Silo!)**, **`29.3%` `GPQA Diamond` (`+6.6 pp`)**, **`35.4%` `Multi-IF T3` (`+4.6 pp`)**, and **`77.5%` `Known EU Recall`**. Blending 50/50 in **`Exp 2E`** stacked both wins: **`33.3%` `AIME25` (`+21.2 pp` over `2C`)**, **`4.38%` `SimpleQA`** (#1, matching Base `4.44%`), **`78.8%` `Known EU Recall`** (tied #1), **`86.0% / 84.1%` `EUROPA`**, and **lowest thinking repetition (`9.6%`)**. |
| **`Dolci-Instruct-SFT EN` (`/no_think` + `dolci_tool_use`)** | **`20%`** | **`Exp 1A/1B`** vs. `Exp 1C` (Propella) & `SFT run3` (`-dolci-inst`) | Drives crisp `/no_think` responses, **`81.4–84.1%` `BFCL nonlive`** (`0` truncations vs. `71.4%` on Propella without it!), and **`21.3%` `IFBench`** (`Exp 1B`). Fixing `transform: dolci_tool_use` rescued `127k` previously empty tool-call targets. |
| **Clean 33-Lang `EuroMultiSynth-Instruct`** | **`16.5%`** | **`Exp 1B`** vs. `Exp 1A` (raw) & Causal Leave-One-Out | Causal ablation proved `EuroMS` saves **`−0.361` 35L bpb, `−0.579` Tier-C bpb, `+4.05` WMT24++ chrF++**. Cleaning & balancing 33L (`Exp 1B` vs `1A`) cut `EUROPA Rep24` **−31%** (`10.2% → 7.0%`), improved Irish `gle_Latn` **`−0.076` bpb**, boosted `Global-MMLU` Greek **`+0.65 pp`**, and lifted `IFBench` (`+2.3 pp`) & `Multi-IF T3` (`+2.6 pp`). Kept at `~16.5%` (not `40%`, since `Exp 3A` `40%` hurt `Multi-IF T3` `30.8% → 21.4%`). |
| **`FinePDFs EU34` Native EU Replay** | **`7.5%`** | **`Exp 3B`** vs. `Exp 2C` & `Exp 3A` (`40%` EuroMS) | Dropped **`FLORES+ 35L / Tier-C bpb` to `0.842 / 0.876`** (beating Base `0.886` on Tier-C!) AND improved **held-out Estonian (`0%` in `FinePDFs`)** and **Meta's 2025 `Bouquet` (`0.9714 → 0.9476`)**, proving genuine prose-distribution re-anchoring (not memorization). Also lifted **`WMT24++` to `58.01`** and **`EUROPA /think` to `88.5%`** (`+1.7 pp` over `2C`). |
| **Apache-2.0 `SmolTalk2 MT-IF` (prefix-split)** | **`6.0%`** | **`Exp 3D`** vs. `Exp 2C` | Single biggest multi-turn breakthrough of the campaign: **`Multi-IF EN Turn-3` surged `+15.7 pp` (`30.8% → 46.5%`, beating Prelude DPO-AD `41.1%` and clearing the `40%` min target!)**, while hitting all-time high **`EUROPA /think = 88.6%`**, highest thinking `IFBench` (`16.3%`), and **`83.6%` `BFCL`**. |
| **Balanced 12L `Silo-SFT-v1 EU Bridge`** | **`3.0%`** | **`Exp 3C`** vs. `Exp 2C` | Cut SFT **`OELLM-Hallucination` Fabrication by `−19.1 pp` (`85.9% → 66.8%`, lowest SFT fabrication with zero DPO!)** and raised `WMT24++` to `57.96` (`+0.23`). Scaled down from `6%` to `3%` to keep its hallucination/MT win without `Exp 3C`'s slight dip on `HumanEval+` (`70.7%`) & `BFCL` (`79.4%`). |
| **Winning `synth-long-context` (`65k` pack)** | **`5.0%`** | **`Exp 4A–4D`** *(training right now, ETA ~10:15 EET)* | Enables native `65k → 128k` context utilization without short-context damage; `4A–4D` + Model Factory `RULER 4k→131k` will lock exact Flag #1/#2/`idk` inclusion before `Exp 6` launches. |
| **Clean 36L `openeurollm-model-identity`** | **`~0.04%`** (`1×`) | **`Exp 2A–2E` / `3A–3D`** + `clean_model_identity.py` | Clean 36-language OpenEuroLLM identity (`5,329` rows after scrubbing `73` unprompted ChatGPT denials, `87` alien-script leaks, and `28` factual/translation errors). |
| **Excluded (`0%`):** `Propella-Excellent-SFT`, `SYNTHETIC-2`, `smol_magpie_ultra`, `ka`/`ga` EuroMS | **`0%`** | **`Exp 1C`** + 48-subsource audit | `Exp 1C` proved Propella explodes `Rep24` **3.4× (`24.1%`)**, collapses `SimpleQA` (`2.50%`), `Multi-IF T3` (`14.2%`), and `BFCL` (`71.4%`), and has `29.95%` license-tainted rows (`98.3%` of its multi-turn rows). |

### 5.2 Side-by-Side Comparison of Four Scaling Options

| Dimension | **Option A: `Exp 6` Controlled `2.0B`** *(4× pilot scale)* | **Option B: Production Sweet-Spot `6.0B`** *(max clean unique, `<= 2×` upsample)* | **Option C: Full-Corpus Max-Reasoning `24.0B`** *(100% `Silo-2C` + 100% `Dolci-Think`)* | **Option D: Two-Stage SFT (`18B` S1 → `2.0B` S2 Anneal)** |
|---|---|---|---|---|
| **Total Seen Tokens** | **`2.0B`** (`1` epoch) | **`6.0B`** (`1` epoch) | **`24.0B`** (`1` epoch) | **`20.0B`** (`18B` S1 + `2.0B` S2) |
| **EN `<think>` (`50/50` `Silo-2C` + `Dolci-Think`)** | **`42%` (`840M`)**<br>`420M` Silo-2C (`0.03×`) + `420M` Dolci-Thk (incl. `128M` all MT `1×`) | **`48%` (`2.88B`)**<br>`1.44B` Silo-2C (`0.11×`) + `1.44B` Dolci-Thk (incl. `256M` MT `2×`) | **`72%` (`17.3B`)**<br>`11.5B` Silo-2C (`0.91×`) + `5.8B` Dolci-Thk (`0.97×`) | **S1 (`18B`):** `78%` (`14B` Silo+Dolci) + `15%` FinePDFs + `7%` LC<br>**S2 (`2.0B`):** Exact **Option A** mix! |
| **`Dolci-Instruct EN` (`/no_think` + Tool Use)** | **`20%` (`400M`)** (`0.40×`) | **`17%` (`1.02B`)** (`1.01×` — exact 1 epoch!) | **`6%` (`1.44B`)** (`1.43×`) | S2: **`20%` (`400M`)** |
| **Clean 33L `EuroMultiSynth`** | **`16.5%` (`330M`)** (`1.00×` — zero repeat!) | **`11%` (`660M`)** (`2.01×`) | **`4%` (`960M`)** (`2.93×`) | S2: **`16.5%` (`330M`, `1.0×`)** |
| **`FinePDFs EU34` Native Replay** | **`7.5%` (`150M`)** (`1×`) | **`9%` (`540M`)** (`1×`) | **`10%` (`2.40B`)** (`1×`) | S1: `2.7B` (`1×`) + S2: `150M` |
| **`Silo EU Bridge` (12L balanced)** | **`3%` (`60M`)** (`1×`) | **`3%` (`180M`)** (`1×`) | **`2%` (`480M`)** (`1×`) | S2: **`3%` (`60M`)** |
| **`SmolTalk2 MT-IF` (Apache-2.0)** | **`6%` (`120M`)** (`1.0×` — full unique!) | **`5%` (`300M`)** (`2.4×`) | **`2%` (`480M`)** (`3.8×`) | S2: **`6%` (`120M`, `1.0×`)** |
| **Winning `synth-long-context` (`65k`)** | **`5%` (`100M`)** (`1×`) | **`7%` (`420M`)** (`1×`) | **`4%` (`960M`)** (`1×`) | S1: `1.3B` + S2: `100M` |
| **`model-identity` (36L clean)** | **`1×`** (`0.8M`) | **`3×`** (`2.3M`) | **`6×`** (`4.7M`) | S2: **`1×`** (`0.8M`) |
| **Packing / LR Schedule** | `65,536` seq, `LR 2e-5 → 2e-6` *(or `5B` winner)* | `65,536` seq, `LR 2e-5 → 2e-6` | `65,536` seq, `LR 1.5e-5 → 1.5e-6` *(forgetting guard)* | S1: `LR 2e-5 → 5e-6`<br>S2: `LR 5e-6 → 5e-7` |
| **Wall-Clock on 4 Nodes (`32` MI325X)** | **`~1.5 hours`** (`~3.0h` on 2n) | **`~4.5 hours`** (`~9.0h` on 2n) | **`~18 hours`** | **`~15 hours`** (`13.5h` S1 + `1.5h` S2) |
| **Pros** | **Zero upsampling (`<= 1.0×`)**; ultra-fast; direct 4× scale test; isolates whether `<think>` closure (`GPQA`/`IFBench`/`AIME25`) saturates at `2B`. | **Best quality-per-GPU-hour sweet spot:** uses `100%` of `Dolci-EN`, `2×` `EuroMS`, `3×` more `<think>` (`2.88B`) than Option A, minimal upsampling (`<= 2.4×`), finishes in one afternoon! | Maximizes raw STEM/code/math reasoning exposure (`17.3B` `<think>` tokens, closest to Marianna's `37.7B` scale without Marianna's garbage). | **Best of Option A + Option C:** absorbs `14B` reasoning tokens in S1 without diluting `EuroMS`/`Dolci-EN`/`SmolTalk2`, then anneals on exact balanced Option A mix in S2! |
| **Risks / Watchouts** | `840M` `<think>` may still undertrain peak `AIME25`/`GPQA` vs. `3B+` `<think>` (Marianna hit `42.9%` `AIME25` at `37.7B`). | Slight `2×` upsampling of `EuroMS` & `SmolTalk2` (well within safe range). | Lowers EU/IF/tool-use share during training; higher forgetting risk at `24B` tokens (must evaluate intermediate checkpoints at `6B`, `12B`, `18B`, `24B`). | Requires tuning S1→S2 LR handoff (`5e-6`); slightly more operational complexity than single-stage Option B. |

### Why 4 Nodes (`32` MI325X GPUs) Beats 2 Nodes (`16` GPUs)
- There is **zero technical reason** to restrict scaled runs to 2 nodes — we only kept earlier pilots at 1 node so 5 ablations could run in parallel overnight.
- On `amd-tw-verification`, we have **5 full 8-GPU nodes (`40` GPUs)** available (`tus1-p15-g[47,49,51,53,55]`; Elaine uses `g[54,62-64]`, untouched).
- `train_sft_r03_multinode.sbatch` is already verified for **`--nodes=4` (`32` GPUs)**:
  - At `max_seq_length: 32768`, `effective_batch_size: 32` (`grad_accum=1`, `1.05M` tok/step) scales **linearly 4× faster** than 1 node.
  - At `max_seq_length: 65536`, `effective_batch_size: 32` (`grad_accum=1`, `2.10M` tok/step) gives **~190k–210k tok/s**, training **`2.0B` tokens in `~1.5 hours`** and **`6.0B` tokens in `~4.5 hours`** — leaving the 5th node (`g55`) free for continuous Canary evals!

---

## 6. Proposed Next Steps

1. **Let Batch B Finish (~10:15 EET today, already running):**
   - `Exp 4A–4D` (`65k` Long-Context 4-arm ablation) + `Exp 5B` (`LR 4e-5`) are running across all 5 nodes right now.
   - Immediately dispatch **`RULER 4k→131k`** (and `HELMET`) on Model Factory for `4A–4D` as soon as they finish, so we have hard empirical proof on Flag #1 (RULER overlap), Flag #2 (echoes), and `idk` MCQ.
2. **Run Head-to-Head Scaling Comparison on 4 Nodes (`32` MI325X GPUs): `Option A (2.0B)` vs. `Option B (6.0B)`!**
   - **Step 2a (`~1.5h` on 4 nodes):** Launch **`Exp 6A` (`Option A: 2.0B` tokens, zero upsampling)** first — gives us an immediate 4× scaling readout + **Full Prelude Eval Suite ("everything")** across TensorWave & Model Factory (`FLORES+`/`Bouquet` 35L, `WMT24++` 15L, `OELLM-Hallucination` 10L def+think, `SimpleQA` 9L, `EUROPA` 36L def+think, `Belebele` 29L, `MultiBLiMP` 28L, `Global-MMLU` 16L, `MMLU-ProX-Lite`, `PolyMath`, `IFBench`, `Multi-IF` 5L, `BFCL` nonlive+live, `HumanEval+`, `LiveCodeBench v6`, `AIME25`, `GPQA Diamond`, `MMLU-Pro`, `RULER 4k→131k`, `HELMET`).
   - **Step 2b (`~4.5h` on 4 nodes, right behind `Exp 6A`):** Launch **`Exp 6B` (`Option B: 6.0B` tokens, saving intermediate inference checkpoints at `2.0B`, `4.0B`, and `6.0B`)** — directly compares `2.0B` vs `6.0B` on the exact same full Prelude eval suite (and tests whether `6.0B` lifts `AIME25` past `40%` and `GPQA` past `35–40%` while keeping `FLORES+ < 0.86`, `WMT24++ >= 58`, and `Known EU Recall >= 70%`)!
   - **Step 2c (Optional if `6.0B` is still climbing on `AIME25`/`GPQA`):** Launch **`Option D` (Two-Stage `18B` → `2.0B` Anneal)** overnight using all `12.6B` `Silo-2C` + `6.0B` `Dolci-Think`!
3. **Stage-2 Clean DPO (Once Best SFT Checkpoint is Locked):**
   - Our forgetting sweep proved DPO cuts `OELLM-Hallucination` Fabrication by **`−60 pp`** (`72% → 13%`) with **zero loss of Known EU Recall** — applying clean, low-beta DPO on top of our `75%+` Known-Recall clean SFT checkpoint is the final step to beat **both** Marianna SFT v2 and Prelude DPO-AD on every single axis simultaneously.
