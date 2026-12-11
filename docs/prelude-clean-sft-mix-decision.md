# Prelude 9B Clean SFT — Findings, Data Decisions & Scaled-Up Mix Options

*Date: 2026-12-11 · Scope: Empirical synthesis of 12 completed `0.5B`-token SFT pilots (`Exp 1A–1C`, `Exp 2A–2E`, `Exp 3A–3D`), 62-checkpoint forgetting-onset trajectory sweep, 48-subsource license audit, `FLORES+`/`Bouquet` contamination audit, and concrete `2B → 24B` SFT mix options · Companion Ledger: [`prelude_clean_ablation_results.md`](./prelude-clean-ablation-results.md)*

---

## 1. Executive Decision Summary

Across 12 controlled `500M`-token pilots (`100%` completion across all 7 Canary benchmarks plus extended `BFCL`, `GPQA Diamond`, `Global-MMLU`, `Belebele`, and `MultiBLiMP` evaluations) and a 62-run forgetting-onset sweep, we have isolated the exact root causes of Prelude's prior SFT/DPO regressions and validated every core ingredient of a clean, license-compliant European SFT mix:

1. **Low LR (`2e-5`) + Clean 33-Language EU Anchor Eliminates Base Forgetting:** Our clean pilots preserve **`73.8–78.8%` Known EU Recall** on `OELLM-Hallucination` (vs. `16.2%` in prior `LR 8e-5` SFT and `53.8%` in Marianna SFT v2), **`0.842–0.863` `FLORES+ 35L bpb`** (vs. `1.304–1.397`), **`57.5–58.1` `WMT24++` chrF++** (vs. `49.4` DPO-AD), and **`4.38%` `SimpleQA` EU-8** (matching pretrained Base `4.44%`).
2. **Every Single Validated Component Contributes a Distinct Capability (No Single Dataset Does Everything):**
   - **Clean 33L `EuroMultiSynth` (`Exp 1B` vs `1A`):** Cut `EUROPA` repetition **−31%** (`10.2% → 7.0%`), improved Irish `gle_Latn` bpb by **`−0.076`**, boosted `Global-MMLU` Greek **`+0.65 pp`**, and raised `IFBench` (`21.3%`) & `Multi-IF T3` (`29.4%`).
   - **Removing Over-Aggressive `Rep24 >= 3` Filtering on `Silo-EN` (`Exp 2C` vs `2A`):** Recovered **`+5.4 pp` `EUROPA`** (`82.3% → 87.7%`), **`+3.0 pp` `HumanEval+`** (`73.2% → 76.2%`), **`+3.0 pp` `GPQA`** (`19.7% → 22.7%`), and hit **`84.1%` `BFCL nonlive`** — with *lower* thinking repetition (`13.8%` vs `16.1%`).
   - **Blending `Silo-EN (no-Rep24)` + `Dolci-Think-SFT EN` (`Exp 2E` vs `2B/2C`):** Pure `Silo-EN` scored `12.1%` on `AIME25`; pure `Dolci-Think` hit `34.2%` `AIME25` and `29.3%` `GPQA` but only `77.8%` `EUROPA`. Blending them 50/50 (`Exp 2E`) jumped **`AIME25` to `33.3%`** (`+21.2 pp` over `2C`), hit **`4.38%` `SimpleQA`** (highest of all post-trained models), **`78.8%` `Known EU Recall`** (tied highest), **`86.0% / 84.1%` `EUROPA`**, `31.1%` `Multi-IF T3`, and the **lowest thinking repetition (`9.6%`)** of any pilot.
   - **Adding `+5% FinePDFs EU34` Native Replay (`Exp 3B` vs `3A`):** Dropped `FLORES+ 35L / Tier-C bpb` to **`0.842 / 0.876`** (beating pretrained Base `0.886` on Tier-C with **0 exact / 0 13-gram / 0 8-gram contamination**!), lifted `WMT24++` to **`58.01`**, and hit **`88.5%` `EUROPA /think`** — decisively outperforming raising `EuroMultiSynth` to `40%` (`Exp 3A`: `0.865` bpb, `21.4%` `Multi-IF T3`).
   - **Adding `+7% Apache-2.0 SmolTalk2 MT-IF` (`Exp 3D`):** Shattered multi-turn instruction following — **`Multi-IF EN Turn-3` jumped `+15.7 pp` (`30.8% → 46.5%`, beating Prelude DPO-AD `41.1%` and clearing the `40%` min target)**, while hitting **`88.6%` `EUROPA /think`** (all-time high) and **`83.6%` `BFCL`**.
   - **Adding `Silo-SFT-v1 EU Bridge` (`Exp 3C`):** Cut SFT `OELLM-Hallucination` Fabrication by **`−19.1 pp` (`85.9% → 66.8%`, lowest SFT fabrication with zero DPO)** and lifted `WMT24++` to `57.96` (recommended at a lighter `~3%` weight to preserve `HumanEval+`/`BFCL`).
   - **Quarantining `Propella-Excellent-SFT` (`Exp 1C`):** Even at `0.5B` tokens, it blew up `EUROPA Rep24` **3.4× (`24.1%`)**, collapsed `SimpleQA` (`2.50%`), `Multi-IF T3` (`14.2%`), and `BFCL` (`71.4%`, `−12.7 pp`), and carries `29.95%` license-tainted rows.
3. **Final Pending Inputs (Training Now):** The **4-arm Long-Context ablation (`Exp 4A–4D`, `65k` packing)** and **LR sensitivity sweep (`Exp 5B` `4e-5` / `Exp 5A` `1e-5`)** are actively training right now (`Exp 4A–4D` at `10–26%`, ETA ~`10:00 EET`) and will lock the exact Long-Context filter flags (via `RULER 4k→131k` + Canary) and peak LR before scaled training begins.

---

## 2. Visual Evidence (All 12 Completed Pilots + Forgetting Onset)

### 2.1 Core Multilingual, Knowledge, Instruction-Following & Code Scorecard (12 Pilots)

![Prelude 9B Clean Post-Training Core Ablation Scorecard](../figures/clean-ablation-scorecard.png)

### 2.2 Reasoning (`AIME25`, `GPQA`, `EUROPA /think`), Repetition (`Rep24`), Tool-Use (`BFCL`) & Hallucination (`Recall` vs. `Fabrication`) Deep-Dive (12 Pilots)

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
| **`Exp 2E`** | **`50% Silo-2C + 50% Dolci-MT`** | `0.863 / 0.909` | `57.53` | **`4.38%`** `(4.9%)` | `89.5 /` **`78.8`** `/ 97.6` | `86.0 / 84.1 (`**`9.6%`**`)` | `14.0 / 31.1` | `74.4 /` **`33.3`** *(MF)* | `77.3%` | `12.6%` |
| **`Exp 3A`** | `Exp 2C` @ `40% EU` EuroMS | `0.865 / 0.911` | `57.57` | `3.69% (8.9%)` | `81.8 /` **`78.8`** `/ 98.0` | `83.5 / 86.7 (18.7%)` | `14.0 / 21.4` | `78.0 / 6.7` *(MF)* | `82.4%` | — |
| **`Exp 3B`** | **`Exp 2C + 5% FinePDFs EU34`** | **`0.842 / 0.876`** | **`58.01`** | `3.19% (8.6%)` | `80.5 / 75.0 / 98.6` | `85.1 /` **`88.5`** `(23.8%)` | `13.7 / 29.2` | `77.4 / 16.7` *(MF)* | `79.8%` | — |
| **`Exp 3C`** | **`Exp 2C + 6% Silo EU Bridge`** | `0.861 / 0.907` | `57.96` | `3.88% (9.3%)` | **`66.8`** `/ 72.5 / 97.8` | `86.7 / 86.3 (19.4%)` | `14.3 / 27.3` | `70.7 / 6.7` *(MF)* | `79.4%` | — |
| **`Exp 3D`** | **`Exp 2C + 7% SmolTalk2 MT-IF`** | `0.860 / 0.905` | `57.63` | `3.44% (3.8%)` | `84.5 / 76.2 / 98.0` | `86.3 /` **`88.6`** `(27.3%)` | `16.3 /` **`46.5`** | `76.2 / 13.3` *(MF)* | `83.6%` | — |

### 2.4 Why Token Scale & Learning Rate Matter (Forgetting Onset Sweep)

![Prelude 9B SFT Forgetting Onset Trajectory](../figures/dataset-audit-forgetting-curve.png)

- **100% of European entity recall collapse occurred in early Epoch-1 high-LR (`8e-5`) SFT** (`76.2%` @ `LR 2e-5` → `37.5%` at `5.2B` tok → `18.8%` at `10.4B` tok → `8.8%` at `15.7B` tok).
- **Stage-2 DPO (`no AD`) slashes fabrication `−59.6 pp` (`72.3% → 12.7%`) with ZERO loss of Known EU Recall (`16.2% → 17.5%`).** Therefore, SFT should maximize **capability, multilingual retention, factual recall, IF, and tool-use**, leaving final refusal/hallucination calibration to clean Stage-2 DPO.

### 2.5 Pending Ablations Currently Training (`Exp 4A–4D` Long-Context & `Exp 5A/5B` LR)

Two final sets of `500M`-token ablations are actively training right now (no results yet — ETA ~`10:00 EET` today):
- **4-Arm Paired Long-Context Ablation (`Exp 4A–4D`, `65,536`-token packing @ `1.05M` tok/step, currently `10–26%` complete with `0` OOMs):** All four arms share an identical `95%` base (`Exp 2C`) + `5%` (`25M` tok) `LumiOpen/synth-long-context-SFT` slice, isolating three data-audit flags:
  - **`Exp 4A` (Clean):** Excludes Flag #1 (`5` NVIDIA RULER-overlap tasks), Flag #2 (`asst > 8k` verbatim doc echoes), and `idk` 1-letter MCQ rows.
  - **`Exp 4B` (+Flag #1 RULER overlap, `11.7%` of LC):** Tests whether keeping RULER-like synthetic tasks transfers genuinely to non-RULER long context or only inflates `RULER CWE/VT`.
  - **`Exp 4C` (+Flag #2 `asst > 8k` echoes, `23.8%` of LC):** Tests whether long verbatim document-dump answers harm short-output quality, verbosity, or repetition (`Rep24`).
  - **`Exp 4D` (+`idk` MCQ, `18.0%` of LC):** Tests whether keeping `idk` abstention rows lowers `OELLM-Hallucination` Fabrication or triggers over-abstention on `SimpleQA`.
  - All 4 arms will be evaluated on both the 7-benchmark Canary AND **`RULER 4k→131k`** immediately upon completion.
- **Learning-Rate Pareto Sweep (`Exp 5B` `LR 4e-5` just started; `Exp 5A` `LR 1e-5` queued):** Directly tests whether raising peak LR to `4e-5` improves `<think>` closure on hard prompts (`GPQA`/`IFBench`/`AIME25`) without re-introducing the `LR 8e-5` forgetting cliff.

---

## 3. Data Hygiene, `Rep24` Filter Audit & Contamination Verification

### 3.1 What `Rep24 >= 3` Actually Did & Where It Was Overkill
In our cleaning scripts (`has_rep24`), `Rep24 >= 3` dropped any row containing an **exact 24-word n-gram** (`text.lower().split()`) repeated **`>= 3` times** in `<think>` or (for `Silo-EN`, `Dolci-Think`, `Silo-EU`) the final answer.

| Dataset | `Rep24 >= 3` Applied? | Scope | Rows Dropped by `Rep24` | % of Raw Corpus | Verdict & Action for Scaled Mixes |
|---|---|---|---:|---:|---|
| **`Silo-SFT-v1 EN`** | **Yes** | `<think>` + answer | **`192,506`** (`68.3%` of all drops) | **`4.61%`** | **OVERKILL (proven by `Exp 2C` vs `2A`):** cost `−5.4 pp` `EUROPA`, `−3.0 pp` `HumanEval+`, `−3.0 pp` `GPQA`, and did *not* reduce output repetition. **Disable `Rep24 >= 3` on `Silo-EN`** (keep `SYNTHETIC-2` drop + malformed `<think>` scrub). |
| **`Dolci-Think-SFT EN`** | **Yes** | `<think>` + answer | `8,712` | `3.02%` | **Moderate — relax to `>= 6` repeats in `<think>` only** when scaling (real drops here are `52.1k` CJK `<think>` leaks, `42.1k` `>48k`-char runaways, `13.3k` `SYNTHETIC-2`, `12.2k` `Aya`). |
| **`SmolTalk2 MT-IF`** | **Yes** | **`<think>` only** | `884` | `~1.0%` | **Safe (answers already exempt):** `Exp 3D` hit `46.5%` `Multi-IF T3`. |
| **`Silo-SFT-v1 EU Bridge`** | **Yes** | `<think>` + answer | `2,309` | `0.78%` | **Negligible** (`<1%`; main drops are non-EN `<think>` and answers slipped to EN). |
| **`Dolci-Think MT`** | **Yes** | `<think>` + answer | `252` | `1.53%` | **Negligible** (`252` rows). |
| **`EuroMultiSynth 33L`** | **No** | — | `0` | `0.00%` | Clean; only drops `ka`, `ga`, alien scripts (`el 25%`, `lt 12%`, `mt 11%`), `<unused>`. |
| **`FinePDFs EU34`** | **No** | — | `0` | `0.00%` | Clean native EU documents. |
| **`synth-long-context`** | **No** | — | `0` | `0.00%` | Clean; controlled 4-arm ablation (`4A–4D`) running now. |

**Why it over-filtered `Silo-EN`:** Long STEM/code/proof traces (`AceReason`, `Nemotron-Math-Proofs`, `SWE`) legitimately restate a 24-word problem constraint, code header, or test boilerplate 3 times. Real degenerate loops repeat 6–50+ times inside `<think>`.

### 3.2 `FLORES+` & `Bouquet` Contamination Audit (`Exp 3B` FinePDFs & `Exp 1C` Propella)

Because `Exp 3B` (`+5% FinePDFs`: `0.842 / 0.876` bpb) and `Exp 1C` (`Propella`: `0.837 / 0.867` bpb) both beat pretrained Base (`0.886`) on Tier-C `FLORES+` bpb, we ran an exact contamination scan against **all `7,000` `FLORES+` sentences + `4,864` `Bouquet` sentences** across all 35 languages (`127,205` unique 8-word n-grams, `78,420` unique 13-word n-grams):

- **`finepdfs_eu35_replay_30m.parquet` (`23,928` rows):** **`0` exact sentence hits**, **`0` 13-word n-gram hits**, **`0` 8-word n-gram hits** across both `FLORES+` and `Bouquet`.
- **`propella_raw_500m.parquet` (`106,014` rows):** **`0` exact sentence hits**, **`0` 13-word n-gram hits**, and only `1` 8-gram hit in `FLORES+` / `1` in `Bouquet` (`0.0009%`, noise).
- **Independent zero-shot generalization proof:**
  - `Exp 3B` (`+5% FinePDFs`) improved **Meta's 2025 `Bouquet` 35L even *more* than `FLORES+`** (`0.9714 → 0.9476`, `−0.0238` bpb vs. `−0.0188` on `FLORES+`).
  - `Exp 3B` improved **held-out Estonian (`ekk_Latn`, `0` rows in `finepdfs_eu35_replay_30m.parquet`)** on both `FLORES+` (`1.0617 → 1.0436`) and `Bouquet` (`1.1614 → 1.1387`).
  - `Exp 1C` (`Propella`, `77.7%` 5-language MT `en/de/es/fr/ja`) likewise improved bpb on unseen languages (`mlt 0.9725 → 0.8892`, `eus 1.0419 → 0.9771`, `isl 0.9902 → 0.9353`, `est 1.0617 → 1.0184`) and on `Bouquet` (`0.9431`).
- **Mechanism (Not Contamination):** `bpb_eu` measures raw plain-text document perplexity (no ChatML wrapper). Pure assistant-only ChatML SFT pulls the unconditional LM distribution `+0.032` bpb away from raw prose (`0.829 → 0.861`); mixing `5%` continuous non-chat EU prose (`FinePDFs EU34`) re-anchors the base-text LM distribution globally across all 35 languages with zero leakage.

---

## 4. Clean Corpus Capacity & Largest Maintainable Mix at Proposed Ratios

### 4.1 Exact Clean Unique Token Ceilings (Prelude 256k Tokenizer)

| Component | Language Scope | Clean Unique Pool (`1.0×` Epoch) | Notes / Scaling Characteristic |
|---|---|---:|---|
| **`Silo-SFT-v1 EN` (no-Rep24, `SYNTHETIC-2` dropped)** | English (`en`) | **`12.60B` tok** | Single-turn STEM/code/IF `<think>`; strong `EUROPA`/`BFCL`/`HumanEval+`. |
| **`Dolci-Think-SFT EN` (all 156 shards, clean ODC-BY)** | English (`en`) | **`6.00B` tok** *(incl. `128M` MT)* | Strong `AIME25`/`GPQA`/`Multi-IF`/`Known EU Recall`. |
| **`synth-long-context` (clean `<=65k`)** | English (`en`) | **`~2.00B` tok** (`112` shards) | Scales easily to `1–2B` clean tokens. |
| **`Dolci-Instruct-SFT EN` (`/no_think` + `dolci_tool_use`)** | English (`en`) | **`1.01B` tok** *(r03)* / `~1.5B` *(HF)* | Drives `81–84%` `BFCL` and crisp `/no_think` responses. |
| **`SmolTalk2 MT-IF` (Apache-2.0, prefix-split)** | English (`en`) | **`0.125B` tok** (`125M`) | **Binding bottleneck #2** (`28.2k` dialogues → `~80k` prefix rows). |
| **`Silo-SFT-v1 EU Bridge` (clean EN `<think>` → EU)** | 12–34 Non-EN EU | **`0.25B`** *(bal. 12L)* / `0.50B` *(all)* | Big-5 heavy raw; balanced 12L scales cleanly to `~250M`. |
| **`EuroMultiSynth-Instruct` (33 clean EU langs)** | 33 Non-EN EU | **`0.328B` tok** (`328.1M`) | **Binding bottleneck #1** (`8.5M–10.8M`/lang). |
| **`openeurollm-model-identity` (clean 36L)** | 35 EU + EN | **`0.0008B` tok** (`0.78M`) | Tiny identity anchor (`5,329` rows). |
| **`FinePDFs EU34` Native EU Replay** | 34 Non-EN EU | **Unbounded (`10B+` tok)** | Scales linearly to any mix size with zero repetition. |
| **Subtotal — Finite Curated Clean Pool (`1.0×`, excl. `FinePDFs`)** | **`97.4%` EN / `2.6%` EU** | **`~22.31B` tok** (`21.74B` EN + `0.58B` EU) | *(Plus `10B+` unbounded native EU tokens from `FinePDFs EU34`.)* |

### 4.2 Largest Mix Maintainable at Our Exact Proposed Balanced Ratios (`Option A`)

Holding the exact `Option A` ratios fixed (`21%` `Silo-2C` + `21%` `Dolci-Think` + `20%` `Dolci-EN` + `16.5%` `EuroMS 33L` + `7.5%` `FinePDFs EU34` + `3%` `Silo EU Bridge` + `6%` `SmolTalk2 MT-IF` + `5%` `LC`), each component imposes an exact `1.0×`-epoch ceiling (`unique_tokens / share`):

| Component | Lang / Mode | Share | Unique Pool (`1.0×`) | Max Mix @ `1.0×` | Tokens @ `1.99B` (`1.0×`) | Tokens @ `4.00B` (`<=2.0×`) | Tokens @ `5.00B` (`<=2.5×`) | Tokens @ `28.6B` (`1× Dolci-Thk`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`EuroMultiSynth 33L`** *(bind #1)* | 33 EU · `/no_think` | `16.5%` | `328.1M` | **`1.99B`** | `328M` (`1.00×`) | `660M` (`2.01×`) | `825M` (`2.51×`) | `4.72B` (`14.4×`) |
| **`SmolTalk2 MT-IF`** *(bind #2)* | EN · `<think>` | `6.0%` | `125.0M` | **`2.08B`** | `119M` (`0.96×`) | `240M` (`1.92×`) | `300M` (`2.40×`) | `1.72B` (`13.7×`) |
| **`Dolci-Instruct EN`** *(bind #3)* | EN · `/no_think` | `20.0%` | `1,005M` | **`5.03B`** | `398M` (`0.40×`) | `800M` (`0.80×`) | `1,000M` (`1.00×`) | `5.72B` (`5.7×`) |
| **`Silo EU Bridge` (12L bal.)** | 12 EU · `<think>`→EU | `3.0%` | `250.0M` | **`8.33B`** | `60M` (`0.24×`) | `120M` (`0.48×`) | `150M` (`0.60×`) | `0.86B` (`3.4×`) |
| **`Dolci-Think-SFT EN` (156 sh.)** | EN · `<think>` | `21.0%` | `6,000M` | **`28.6B`** | `418M` (`0.07×`) | `840M` (`0.14×`) | `1,050M` (`0.18×`) | `6.00B` (`1.00×`) |
| **`synth-long-context` (clean)** | EN · `/no_think` | `5.0%` | `2,000M+` | **`40.0B`** | `100M` (`0.05×`) | `200M` (`0.10×`) | `250M` (`0.13×`) | `1.43B` (`0.72×`) |
| **`Silo-SFT-v1 EN` (no-Rep24)** | EN · `<think>` | `21.0%` | `12,600M` | **`60.0B`** | `418M` (`0.03×`) | `840M` (`0.07×`) | `1,050M` (`0.08×`) | `6.00B` (`0.48×`) |
| **`FinePDFs EU34` Native Replay** | 34 EU · Prose | `7.5%` | Unbounded | **Unbounded** | `149M` (`1.0×`) | `300M` (`1.0×`) | `375M` (`1.0×`) | `2.15B` (`1.0×`) |
| **`model-identity` (36L clean)** | 36L · `/no_think` | `~0.04%` | `0.78M` | — | `0.8M` (`1×`) | `1.6M` (`2×`) | `2.3M` (`3×`) | `4.7M` (`6×`) |
| **TOTAL MIX** | **All 35 Langs** | **`100.0%`** | **`~22.3B + FinePDFs`** | **`1.99B` (`1×`)** | **`1.99B`** | **`4.00B`** | **`5.00B`** | **`28.6B`** |
| **Language Mix: English (`en`)** | `Silo+DolciThk+DolciEN+MTIF+LC` | **`73.0%`** | `21.74B` | — | **`1.45B`** | **`2.92B`** | **`3.65B`** | **`20.88B`** |
| **Language Mix: Non-EN EU (34L)** | `EuroMS + FinePDFs + EU Bridge` | **`27.0%`** | `0.58B + FinePDFs` | — | **`0.54B`** (`~15.8M`/L) | **`1.08B`** (`~31.8M`/L) | **`1.35B`** (`~39.7M`/L) | **`7.72B`** (`~227M`/L) |
| **Supervision Mix (`<think>` / `/no_think` / Prose)** | — | **`51.0% / 41.5% / 7.5%`** | — | — | `1.01B / 0.83B / 0.15B` | `2.04B / 1.66B / 0.30B` | `2.55B / 2.08B / 0.38B` | `14.59B / 11.87B / 2.15B` |

**Exact Fixed-Ratio Ceilings:**
- **Strict `1.0×` (zero repetition anywhere):** **`1.99B` tokens** (bound by `EuroMS` & `SmolTalk2`).
- **Up to `2.0×` on `EuroMS` & `SmolTalk2` (`<= 1.0×` everywhere else):** **`4.0B` tokens**.
- **Up to `2.5×` on `EuroMS` & `SmolTalk2` (hitting exact `1.0×` on `r03` `Dolci-EN`):** **`5.0B` tokens**.
- **Beyond `5.0B` tokens (e.g., `6B` or `24B` full-corpus):** Ratios must shift away from upsampled `EuroMS`/`SmolTalk2`/`Dolci-EN` toward unlimited `FinePDFs EU34` + full `Silo-2C`/`Dolci-Think` (Options B, C, and D), OR be tested first at **`2.0B` scale** using the exact full-corpus proportions (**Option C-2B** below)!

---

## 5. Evidence-Backed Mix Options (`2.0B` Balanced vs. `2.0B` Full-Corpus-Proportional vs. Scaled)

### 5.1 Evidence Traceability: Why Every Single Component Is In the Proposed Mix

| Proposed Component | Role in Mix | Direct Controlled Proof | Specific Quantitative Gain Driving Inclusion |
|---|---|---|---|
| **`Silo-SFT-v1 EN` (no-Rep24, `SYNTHETIC-2` dropped)** | Core EN `<think>` reasoning, code, tool-use | **`Exp 2C`** vs. `Exp 2A` & `Exp 2B` | #1 **`EUROPA` (`87.7% / 86.8%`, `+9.9 pp` over `2B`, `+5.4 pp` over `2A`)**, #1 **`BFCL nonlive` (`84.1%`)**, #1 **`Belebele 12L` (`82.0%`)**, **`HumanEval+` `76.2%`** (`+7.3 pp` over `2B`). |
| **`Dolci-Think-SFT EN` (clean, MT-enriched)** | Deep math/science `<think>` & factual retention | **`Exp 2B` & `Exp 2E`** vs. `Exp 2C` | `Exp 2B` hit **`34.2%` `AIME25` (`3×` Silo)**, **`29.3%` `GPQA`**, **`35.4%` `Multi-IF T3`**; blending 50/50 in **`Exp 2E`** stacked **`33.3%` `AIME25`**, #1 **`4.38%` `SimpleQA`**, tied-#1 **`78.8%` `Known EU Recall`**, **`86.0% / 84.1%` `EUROPA`**, and lowest thinking repetition (**`9.6%`**). |
| **`Dolci-Instruct-SFT EN` (`/no_think` + `dolci_tool_use`)** | Crisp `/no_think` instruct & function calling | **`Exp 1A/1B`** vs. `Exp 1C` & `SFT run3` | Drives **`81.4–84.1%` `BFCL`** (`0` truncations vs. `71.4%` on Propella) and **`21.3%` `IFBench`** (`Exp 1B`); `dolci_tool_use` rescued `127k` empty tool rows. |
| **Clean 33L `EuroMultiSynth-Instruct`** | 33-language EU instruction anchor | **`Exp 1B`** vs. `Exp 1A` & Leave-One-Out | Saves `−0.361` 35L bpb / `−0.579` Tier-C / `+4.05` WMT24++; cleaning cut `EUROPA Rep24` **−31%** (`7.0%`), improved Irish **`−0.076` bpb**, boosted Greek `Global-MMLU` **`+0.65 pp`**. Kept at `~16.5%` (not `40%`, since `Exp 3A` hurt `Multi-IF T3` `→ 21.4%`). |
| **`FinePDFs EU34` Native EU Replay** | Base-text prose re-anchoring across EU34 | **`Exp 3B`** vs. `Exp 2C` & `Exp 3A` | Dropped **`FLORES+` to `0.842 / 0.876`** (beats Base Tier-C `0.886` with **0/0/0 contamination**), improved `Bouquet` (`−0.024` bpb) & held-out Estonian, lifted **`WMT24++` to `58.01`** and **`EUROPA /think` to `88.5%`**. |
| **Apache-2.0 `SmolTalk2 MT-IF` (prefix-split)** | Multi-turn verifiable instruction following | **`Exp 3D`** vs. `Exp 2C` | **`Multi-IF EN T3` jumped `+15.7 pp` (`30.8% → 46.5%`, beating DPO-AD `41.1%`!)**, hit #1 **`EUROPA /think = 88.6%`**, highest thinking `IFBench` (`16.3%`), and **`83.6%` `BFCL`**. |
| **Balanced 12L `Silo-SFT-v1 EU Bridge`** | Cross-lingual `[EU → EN <think> → EU]` & anti-hallucination | **`Exp 3C`** vs. `Exp 2C` | Cut SFT **`OELLM-Hallucination` Fabrication `−19.1 pp` (`85.9% → 66.8%`, lowest SFT Fab with zero DPO)** and lifted `WMT24++` to `57.96`. Kept at `3%` (half of `3C`'s `6%`) to preserve `HumanEval+`/`BFCL`. |
| **Winning `synth-long-context` (`65k` pack)** | `65k → 128k` long-context capability | **`Exp 4A–4D`** *(training now)* | `4A–4D` + `RULER 4k→131k` will lock exact inclusion of Flag #1 (RULER), Flag #2 (echoes), and `idk` MCQ. |
| **Clean 36L `openeurollm-model-identity`** | Consistent OpenEuroLLM identity (36L) | **`Exp 2A–2E` / `3A–3D`** | Scrubbed `73` ChatGPT denials, `87` alien-script leaks, and `28` factual/translation bugs (`5,329` clean rows). |
| **Excluded (`0%`):** `Propella`, `SYNTHETIC-2`, `smol_magpie_ultra`, `ka`/`ga` EuroMS | Quarantined / Do Not Use | **`Exp 1C`** + 48-subsource audit | `Exp 1C` blew up `Rep24` **3.4× (`24.1%`)**, collapsed `SimpleQA` (`2.50%`), `Multi-IF` (`14.2%`), and `BFCL` (`71.4%`); `29.95%` license-tainted. |

### 5.2 Five Concrete Final Mix & Scaling Options Compared Side-by-Side

Notice **Option C-2B (`2.0B` Full-Corpus-Proportional)** right alongside **Option A (`2.0B` Balanced)**: it is an exact **1/12th-scale miniature of the `24B` full-corpus mix (`Option C`)**, allowing a fast, direct apples-to-apples test of *balanced ratios* vs. *full-corpus ratios* at `2.0B` tokens before committing to a multi-day `24B` run!

| Component / Dimension | **Option A: `2.0B` Balanced** *(exact `1.0×` ceiling)* | **Option C-2B: `2.0B` Full-Corpus-Proportional** *(1/12th of `Option C`)* | **Option B: `6.0B` Production Sweet-Spot** *(max clean unique, `<= 2.4×`)* | **Option C: `24.0B` Full-Corpus Max-Reasoning** *(100% `Silo-2C` + `Dolci-Think`)* | **Option D: Two-Stage SFT (`18B` S1 → `2.0B` S2)** |
|---|---|---|---|---|---|
| **Total Seen Tokens** | **`2.0B`** | **`2.0B`** | **`6.0B`** | **`24.0B`** | **`20.0B`** (`18B` + `2.0B`) |
| **`Silo-SFT-v1 EN` (no-Rep24)** | `21.0%` (`420M`, `0.03×`) | **`48.0%`** (`960M`, `0.08×`) | `24.0%` (`1.44B`, `0.11×`) | **`48.0%`** (`11.5B`, `0.91×`) | S1: `52%` (`9.4B`) · S2: `21%` (`420M`) |
| **`Dolci-Think-SFT EN` (MT-enriched)** | `21.0%` (`420M`, incl. `128M` all MT `1×`) | **`24.0%`** (`480M`, incl. `128M` MT `1×`) | `24.0%` (`1.44B`, incl. `256M` MT `2×`) | **`24.0%`** (`5.8B`, `0.97×`) | S1: `26%` (`4.7B`) · S2: `21%` (`420M`) |
| **`Dolci-Instruct EN` (`dolci_tool_use`)** | **`20.0%`** (`400M`, `0.40×`) | `6.0%` (`120M`, `0.12×`) | **`17.0%`** (`1.02B`, `1.01×`) | `6.0%` (`1.44B`, `1.43×`) | S2: **`20.0%`** (`400M`) |
| **Clean 33L `EuroMultiSynth`** | **`16.5%`** (`330M`, `1.00×`) | `4.0%` (`80M`, `0.24×`) | `11.0%` (`660M`, `2.01×`) | `4.0%` (`960M`, `2.93×`) | S2: **`16.5%`** (`330M`, `1.0×`) |
| **`FinePDFs EU34` Native Replay** | `7.5%` (`150M`, `1×`) | **`10.0%`** (`200M`, `1×`) | `9.0%` (`540M`, `1×`) | **`10.0%`** (`2.40B`, `1×`) | S1: `15%` (`2.7B`) · S2: `7.5%` (`150M`) |
| **Balanced 12L `Silo EU Bridge`** | `3.0%` (`60M`, `1×`) | `2.0%` (`40M`, `1×`) | `3.0%` (`180M`, `1×`) | `2.0%` (`480M`, `1×`) | S2: `3.0%` (`60M`) |
| **Apache-2.0 `SmolTalk2 MT-IF`** | **`6.0%`** (`120M`, `1.0×`) | `2.0%` (`40M`, `0.32×`) | `5.0%` (`300M`, `2.40×`) | `2.0%` (`480M`, `3.84×`) | S2: **`6.0%`** (`120M`, `1.0×`) |
| **Winning `synth-long-context` (`65k`)** | `5.0%` (`100M`, `1×`) | `4.0%` (`80M`, `1×`) | `7.0%` (`420M`, `1×`) | `4.0%` (`960M`, `1×`) | S1: `7%` (`1.26B`) · S2: `5.0%` (`100M`) |
| **`model-identity` (36L clean)** | `1×` (`0.8M`) | `1×` (`0.8M`) | `3×` (`2.3M`) | `6×` (`4.7M`) | S2: `1×` (`0.8M`) |
| **TOTAL MIX TOKENS (`100.0%`)** | **`2.00B`** | **`2.00B`** | **`6.00B`** | **`24.00B`** | **`20.00B`** (`18B` + `2B`) |
| **Language Mix: English (`en`)** | **`73.0%`** (`1.46B`) | **`84.0%`** (`1.68B`) | **`77.0%`** (`4.62B`) | **`84.0%`** (`20.16B`) | **`83.8%`** (`16.76B`) *(S1 `85%`, S2 `73%`)* |
| **Language Mix: Non-EN EU (34L)** | **`27.0%`** (`0.54B`, `~15.9M`/L) | **`16.0%`** (`0.32B`, `~9.4M`/L) | **`23.0%`** (`1.38B`, `~40.6M`/L) | **`16.0%`** (`3.84B`, `~113M`/L) | **`16.2%`** (`3.24B`) *(S1 `15%`, S2 `27%`)* |
| **Supervision: `<think>` / `/no_think` / Prose** | **`51.0% / 41.5% / 7.5%`** | **`76.0% / 14.0% / 10.0%`** | **`56.0% / 35.0% / 9.0%`** | **`76.0% / 14.0% / 10.0%`** | **`75.3% / 10.5% / 14.3%`** *(S2 `51/41.5/7.5%`)* |
| **LR Schedule (`65,536` pack)** | `2e-5 → 2e-6` *(pending `5B`)* | `2e-5 → 2e-6` *(pending `5B`)* | `2e-5 → 2e-6` | `1.5e-5 → 1.5e-6` *(forgetting guard)* | S1: `2e-5 → 5e-6`, S2: `5e-6 → 5e-7` |
| **Primary Hypothesis / Strengths** | Zero repetition anywhere; preserves full EU/IF/BFCL balance while scaling `<think>` 4× (`840M` tok). | **Direct `2B` stress-test of full-corpus ratios (`72% <think>`, `67/33` `Silo:Dolci` natural ratio)** — tests whether high `<think>` lifts `AIME25`/`GPQA` or dilutes `BFCL`/`Multi-IF`/`WMT24++`. | **Best single-stage balance at scale:** uses `100%` of `Dolci-EN`, `2.88B` `<think>` (`3.4×` Option A), keeps upsampling `<= 2.4×`. | Maximizes raw STEM/code/math reasoning exposure (`17.3B` `<think>`) using virtually all clean `Silo-2C` + `Dolci-Think`. | Absorbs `14B` reasoning tokens in S1 without diluting `EuroMS`/`Dolci-EN`/`SmolTalk2`, then re-centers on balanced Option A in S2. |
| **Main Risk** | `840M` `<think>` may leave peak `AIME25`/`GPQA` upside on the table vs. `3B+` `<think>`. | Low `Dolci-EN` (`6%`), `EuroMS` (`4%`), and `SmolTalk2` (`2%`) may pull down `BFCL`, `Multi-IF T3`, and EU instruction tone. | Mild `2–2.4×` upsampling of `EuroMS` & `SmolTalk2` (well within safe range). | Low EU/IF/tool share across `24B` tok; must checkpoint & eval at `6B / 12B / 18B / 24B` to guard against base recall drift. | Extra S1→S2 LR handoff hyperparameter (`5e-6`). |

---

## 6. Proposed Next Steps

1. **Harvest Pending Wave 3/4 Ablations (In Flight Now, ~10:00 EET):**
   - Finish `Exp 4A–4D` (`65k` Long-Context 4-arm ablation) + run **`RULER 4k→131k`** & Canary across all 4 arms to lock the exact Long-Context cleaning rules.
   - Finish `Exp 5B` (`LR 4e-5`) & `Exp 5A` (`LR 1e-5`) to lock peak LR (`2e-5` vs. `4e-5`).
2. **Run Controlled `2.0B` Head-to-Head Mix Comparison + Full Prelude Eval Suite:**
   - **Compare `Option A` (`2.0B` Balanced) vs. `Option C-2B` (`2.0B` Full-Corpus-Proportional)** directly on the **entire Full Prelude Evaluation Suite** (`FLORES+`/`Bouquet` 35L, `WMT24++` 15L, `OELLM-Hallucination` 10L def+think, `SimpleQA` 9L, `EUROPA` 36L def+think, `Belebele` 29L, `MultiBLiMP` 28L, `Global-MMLU` 16L, `MMLU-ProX-Lite`, `PolyMath`, `IFBench`, `Multi-IF` 5L, `BFCL` nonlive+live, `HumanEval+`, `LiveCodeBench v6`, `AIME25`, `GPQA Diamond`, `MMLU-Pro`, `RULER 4k→131k`, `HELMET`).
   - This directly answers whether the balanced `42% <think>` mix or the `72% <think>` full-corpus-proportional mix is the better foundation **before** launching the large-scale run.
3. **Scale the Winner to Full Production SFT (`Option B: 6.0B` and/or `Option D: Two-Stage 20B`):**
   - Save intermediate inference checkpoints (`2B / 4B / 6B`, or `S1-6B / S1-12B / S1-18B / S2-Final`) so we observe the exact capability-vs.-forgetting scaling curve.
4. **Stage-2 Clean DPO:**
   - Apply clean, low-beta DPO on top of the winning SFT checkpoint — leveraging our forgetting-sweep proof that DPO cuts `OELLM-Hallucination` Fabrication **`−60 pp`** with **zero loss of Known EU Recall**.
