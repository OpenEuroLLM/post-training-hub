# Prelude 9B Clean SFT — Pilot Findings, Data Options & Candidate Mixes

*Date: 2026-12-11 · Scope: Working synthesis of 12 `0.5B`-token SFT pilots (`Exp 1A–1C`, `Exp 2A–2E`, `Exp 3A–3D`), prior-checkpoint forgetting analysis, license & contamination checks, 35-language `FinePDFs` & clean dataset inventory, high-reasoning-volume `10B` & `20B` candidate mixes (`<= 2.0×`, with and without `FinePDFs`), and targeted follow-on experiments · Companion Ledger: [`prelude_clean_ablation_results.md`](prelude-clean-ablation-results.md)*

---

## 1. Executive Summary & Important Methodological Caveats

Building on the consortium's earlier post-training runs (`Prelude v0.2`, `Prelude DPO-AD`, `Marianna SFT v2`, and `r03`), we ran 12 small-scale (`0.5B`-token, `LR 2e-5`) pilots to probe individual dataset ingredients, cleaning rules, and language/reasoning trade-offs before committing to larger runs. Before drawing conclusions, three important caveats frame how much weight to place on these results:

> [!IMPORTANT]
> **Three Methodological Caveats (Scale, Eval Noise & Pending Runs):**
> 1. **Scale gap vs. prior full-scale SFTs (`0.5B` vs. `37.7B–50B` tokens):** Our 12 pilots trained for only **`0.5B` tokens at `LR 2e-5`**, whereas earlier consortium runs (`Marianna SFT v2` at `37.7B` tokens; `Prelude SFT run3 / DPO-AD` at `50.0B` tokens, `LR 8e-5`) trained on **`75×–100×` more tokens**. At `0.5B` tokens, any `LR 2e-5` run naturally stays closer to the pretrained base distribution (`Base 256k`), and conversely cannot yet show how capabilities or forgetting evolve over multi-billion-token schedules. Direct comparisons with full-scale checkpoints are therefore **illustrative context, not scale-matched comparisons**. If the team wants a true apples-to-apples baseline, we can run **`0.5B`-token recreations** of the prior `SFT run3` and `Marianna v2` mixes at `LR 2e-5` (Section 5.6).
> 2. **Single-seed runs and noisy generative evaluations (`avg@8`/`pass@8` caveat):** Under our compute and timeline constraints, each pilot is a **single training run (`1` seed)**, and we have not had the budget to calibrate seed-to-seed training variance or evaluation sampling noise across all benchmarks. We should generally be **skeptical of minor differences on the more generative evaluations and treat them as indicative only** — especially hard reasoning benchmarks like **`AIME25` (`30` problems, `3.3 pp`/item)** and **`GPQA Diamond` (`198` items)**, which standard evaluations often run at **`avg@8` or `pass@8`** (beyond what we can run quickly across every pilot), as well as `OELLM-Hallucination` Known Recall (`80` known items across 10 languages, `1.25 pp`/item), `HumanEval+` (`164` problems), and `SimpleQA` EU-8 (where `~0.5 pp` is ~8 items). Small `1–4 pp` differences between pilots should be treated cautiously as noisy signals; we weight our mix discussions primarily on **large, consistent shifts** and verifiable structural/license findings.
> 3. **Pending Long-Context & LR ablations:** Four paired `65k` Long-Context pilots (`Exp 4A–4D`) and a learning-rate sweep (`Exp 5B` `4e-5` / `Exp 5A` `1e-5`) are still training. Their results (`RULER 4k→131k` + Canary) may change our long-context allocation, the role of long-document `FinePDFs EU34`, and the recommended peak LR.

### Main Directional Signals from the 12 `0.5B` Pilots

Within those caveats, the 12 matched-budget pilots point to a few clear, large-effect signals that help narrow our data-mix choices:

1. **No single dataset covers every target capability — complementary components appear necessary:**
   - **Cleaning 33L `EuroMultiSynth` (`Exp 1B` vs. `Exp 1A`):** Removing Georgian/Irish anomalies and script-corrupted rows reduced `EUROPA` repetition (`10.2% → 7.0%`) and improved Irish `gle_Latn` bpb (`−0.076`) without hurting other metrics.
   - **Relaxing `Rep24 >= 3` on `Silo-EN` (`Exp 2C` vs. `Exp 2A`):** Dropping the strict `Rep24 >= 3` filter recovered `+5.4 pp` on `EUROPA` (`82.3% → 87.7%`), `+3.0 pp` on `HumanEval+`, and `+3.0 pp` on `GPQA` while actually showing slightly *lower* output repetition (`13.8%` vs. `16.1%`), suggesting the `>= 3` rule was filtering out valid structured STEM/code traces.
   - **Blending `Silo-EN (no-Rep24)` + `Dolci-Think-SFT EN` (`Exp 2E` vs. `2B/2C`):** Pure `Silo-EN` (`2C`) scored higher on `EUROPA` (`87.7%`) and `BFCL` (`84.1%`) but lower on `AIME25` (`12.1%`), whereas pure `Dolci-Think` (`2B`) reached `34.2%` `AIME25` and `29.3%` `GPQA` with lower `EUROPA` (`77.8%`). Blending them 50/50 (`Exp 2E`) retained strong `AIME25` (`33.3%`) and `EUROPA` (`86.0% / 84.1%`) with the lowest thinking repetition (`9.6%`) among the reasoning pilots (though `BFCL` and `GPQA` dipped on this single-seed run and warrant checking at `2.0B`).
   - **`Silo-SFT-v1 EU Bridge` (`Exp 3C`) — Strongest signal on `/think`-mode language drift:** Separating `/no_think` from `/think` language compliance (`Section 2.4`) revealed a large effect: pure English `<think>` (`Exp 2B`) dropped to **`10.2%` `LangOK` (`0%` on 8 of 9 non-EN EU languages)** in `/think` mode even with `25%` `/no_think` `EuroMultiSynth` in the mix, and raising `/no_think` `EuroMS` to `40%` (`Exp 3A`) still sat at `70.6%`. Adding `6%` `Silo EU Bridge` (`[EU → EN <think> → EU]`, `Exp 3C`) raised `/think` `LangOK` to **`89.0%` (`84–94%` across all 10 EU languages)**, lowered `/think` Fabrication to **`11.8%`**, and yielded the highest `WMT24++ en→xx` score (`54.99`) among the 12 pilots.
   - **`FinePDFs EU34` Native Replay (`Exp 3B`) — Mixed trade-off worth unpacking at scale:** Exact contamination checks confirmed **`0` hits** against `FLORES+` and `Bouquet`, and `Exp 3B` improved `FLORES+` bpb (`0.842 / 0.876`) with a `+0.29 chrF++` lift on `WMT24++ en→xx` (`54.95`). However, most of the bpb gain likely reflects re-anchoring non-assistant prose perplexity, and short PDF continuations did not fix `/think` language drift (`78.0%`), increased `EUROPA /think` repetition (`13.8% → 23.8%`), and dipped `BFCL` (`−4.3 pp`) and `SimpleQA` (`−0.69 pp`). Crucially, **`FinePDFs` is the only clean EU pool with massive coverage across all 34 non-EN release languages (`~1.17T` tokens total; even our smallest standalone language, Irish `gle_Latn`, has `~260M` Prelude-256k tokens — Section 4.2)**, so even if native prose is imperfect for assistant SFT, evaluating `FinePDFs` (`0%` vs. `5–8%` long-doc) at `10B` and `20B` scale is a key decision point.
   - **Apache-2.0 `SmolTalk2 MT-IF` (`Exp 3D`):** Adding `+7%` prefix-split multi-turn IF data produced one of our largest single-variable jumps: **`Multi-IF EN Turn-3` rose `+15.7 pp` (`30.8% → 46.5%`)**, alongside `88.6%` `EUROPA /think` and `83.6%` `BFCL` (though `EUROPA /think` repetition also ticked up to `27.3%`, which we should watch at `2.0B`).
   - **Why `Propella-Excellent-SFT` (`Exp 1C`) is not selected for the clean candidates:** In our `0.5B` control (`Exp 1C`), `Propella` showed strong `AIME25` (`36.7%`) and `HumanEval+` (`78.0%`) — consistent with why earlier runs used it — but also exhibited elevated `EUROPA` repetition (`24.1%` vs. `7.0%` in `Exp 1B`), lower `SimpleQA` (`2.50%`), lower `Multi-IF T3` (`14.2%`), lower `BFCL` (`71.4%`), very sparse coverage outside 5 languages, and `29.95%` subsources with unresolved licensing.
2. **Historical Forgetting Context:** Across earlier `LR 8e-5` checkpoints, `FLORES+` bpb and `OELLM-Hallucination` Known EU Recall degraded sharply within the first `5–10B` tokens, whereas `Marianna SFT v2` (`37.7B` tokens at `LR 2e-5`) stayed much closer to Base on `FLORES+` (`0.862`) and `WMT24++` (`57.80`) while still declining on `Known EU Recall` (`53.8%`) with `0%` EU SFT. Testing our clean candidate mixes at `2.0B` (and tracking intermediate checkpoints when scaling further) is necessary to verify whether low LR + EU coverage sustains retention at larger token budgets.

---

## 2. Empirical Pilot Findings (12 Completed `0.5B` Pilots)

### 2.1 Core Multilingual, Knowledge, Instruction-Following & Code Scorecard

![Prelude 9B Clean Post-Training Core Ablation Scorecard](../figures/clean-ablation-scorecard.png)

### 2.2 Reasoning (`AIME25`, `GPQA`, `EUROPA /think`), Repetition (`Rep24`), Tool-Use (`BFCL`), Hallucination & `/think` Language Drift Deep-Dive

![Prelude 9B Clean Post-Training Reasoning, Repetition, Tool-Use, Hallucination & Language-Drift Deep-Dive](../figures/clean-ablation-reasoning-hygiene.png)

### 2.3 Complete 12-Pilot Comparison Table (Single-Seed Runs; Full-Scale References Shown for Context Only)

*Note: All `Exp 1A–3D` entries are single-seed `0.5B`-token runs. Small `1–4 pp` differences on `AIME25` (`n=30`), `GPQA` (`n=198`), `HumanEval+` (`n=164`), `SimpleQA`, and `Halu Known` (`n=80`) may fall within eval/seed noise. `Marianna v2` and `Prelude DPO-AD` are full-scale (`37.7B–50B`) reference checkpoints and are **not** scale-matched.*

| Arm | Scale & Mix (`LR 2e-5` unless noted) | `FLORES+` 35L / Tier-C ↓ | `WMT24++` chrF++ ↑ | `SimpleQA` EU-8 ↑ (Abst ↓) | `Halu 10L` (`/no_think`) Fab↓ / Kwn↑ / Lng↑ | `EUROPA` Def / Thk (`Rep24`) | `IFBench` / `MIF-T3` ↑ | `HumanEval+` / `AIME25` ↑ | `BFCL` ↑ | `GPQA` ↑ |
|---|---|---:|---:|---:|---|---|---|---|---:|---:|
| **`Base 256k`** | Pretrained anchor (`0` SFT tok) | `0.829 / 0.886` | `58.99` | `4.44% (0.1%)` | — | — | — | `56.1 / —` | — | — |
| *`Marianna v2`* *(ref)* | *`37.7B` tok (`LR 2e-5`, NOT scale-matched)* | *`0.862 / 0.921`* | *`57.80`* | *`4.19% (0.1%)`* | *`97.7 / 53.8 / 97.0`* | *`75.4 / 70.9 (31.9%)`* | *`18.3 / 27.8`* | *`75.0 / 42.9`* | — | — |
| *`Prelude DPO-AD`* *(ref)* | *`50B` SFT (`LR 8e-5`) + DPO (NOT scale-matched)* | *`1.397 / 1.563`* | *`49.40`* | *`0.56% (35.3%)`* | *`8.2 / 18.8 / 96.2`* | *`90.5 / 88.7 (5.6%)`* | *`20.0 / 41.1`* | *`65.2* / 31.7`* | — | — |
| **`Exp 1A`** | `0.5B` · `r03-raw` (`/no_think`) | `0.865 / 0.915` | `57.98` | `4.19% (1.4%)` | `97.7 / 76.2 / 98.4` | `77.0 / — (10.2%)` | `19.0 / 26.8` | `71.3 / 2.1` | `82.4%` | — |
| **`Exp 1B`** | `0.5B` · `r03-clean` 33L (`/no_think`) | `0.863 / 0.907` | `58.09` | `3.94% (0.9%)` | `95.9 / 73.8 / 98.4` | `76.9 / — (7.0%)` | `21.3 / 29.4` | `68.9 / 4.2` | `81.4%` | — |
| **`Exp 1C`** | `0.5B` · `Propella-raw` *(reference mix)* | `0.837 / 0.867` | `57.33` | `2.50% (7.2%)` | `86.4 / 73.8 / 97.2` | `82.0 / — (24.1%)` | `18.0 / 14.2` | `78.0 / 36.7` | `71.4%` | — |
| **`Exp 2A`** | `0.5B` · `Silo-EN clean` (`Rep24<3`) | `0.863 / 0.908` | `57.73` | `3.31% (9.5%)` | `71.4 / 73.8 / 97.8` | `82.3 / 82.9 (16.1%)` | `15.3 / 30.8` | `73.2 / 11.7` | `83.2%` | `19.7%` |
| **`Exp 2B`** | `0.5B` · `Dolci-Think EN` clean | `0.861 / 0.906` | `57.50` | `3.69% (4.1%)` | `88.6 / 77.5 / 97.4` | `77.8 / 77.0 (11.8%)` | `15.7 / 35.4` | `68.9 / 34.2` | `79.6%` | `29.3%` |
| **`Exp 2C`** | `0.5B` · `Silo-EN` (no-Rep24) | `0.861 / 0.905` | `57.73` | `3.88% (3.1%)` | `85.9 / 73.8 / 98.0` | `87.7 / 86.8 (13.8%)` | `15.7 / 30.8` | `76.2 / 12.1` | `84.1%` | `22.7%` |
| **`Exp 2D`** | `0.5B` · `50% Silo-2A + 50% Dolci-MT` | `0.860 / 0.903` | `57.61` | `3.88% (9.6%)` | `84.5 / 75.0 / 99.2` | `83.9 / 84.1 (12.6%)` | `14.3 / 29.7` | `78.7 / 19.2` | `83.3%` | `18.2%` |
| **`Exp 2E`** | `0.5B` · `50% Silo-2C + 50% Dolci-MT` | `0.863 / 0.909` | `57.53` | `4.38% (4.9%)` | `89.5 / 78.8 / 97.6` | `86.0 / 84.1 (9.6%)` | `14.0 / 31.1` | `74.4 / 33.3` | `77.3%` | `12.6%` |
| **`Exp 3A`** | `0.5B` · `Exp 2C` @ `40% EU` EuroMS | `0.865 / 0.911` | `57.57` | `3.69% (8.9%)` | `81.8 / 78.8 / 98.0` | `83.5 / 86.7 (18.7%)` | `14.0 / 21.4` | `78.0 / 6.7` | `82.4%` | — |
| **`Exp 3B`** | `0.5B` · `Exp 2C + 5% FinePDFs EU34` | `0.842 / 0.876` | `58.01` | `3.19% (8.6%)` | `80.5 / 75.0 / 98.6` | `85.1 / 88.5 (23.8%)` | `13.7 / 29.2` | `77.4 / 16.7` | `79.8%` | — |
| **`Exp 3C`** | `0.5B` · `Exp 2C + 6% Silo EU Bridge` | `0.861 / 0.907` | `57.96` | `3.88% (9.3%)` | `66.8 / 72.5 / 97.8` | `86.7 / 86.3 (19.4%)` | `14.3 / 27.3` | `70.7 / 6.7` | `79.4%` | — |
| **`Exp 3D`** | `0.5B` · `Exp 2C + 7% SmolTalk2 MT-IF` | `0.860 / 0.905` | `57.63` | `3.44% (3.8%)` | `84.5 / 76.2 / 98.0` | `86.3 / 88.6 (27.3%)` | `16.3 / 46.5` | `76.2 / 13.3` | `83.6%` | — |

### 2.4 `/think`-Mode Language Drift Analysis (`OELLM-Hallucination` & Directional `WMT24++ en→xx`)

Separating `/no_think` vs. `/think` target-language compliance (`language_ok` across 10 EU languages, 50 prompts/lang = `500` prompts total) alongside directional generative translation **into** European languages (`WMT24++ en→xx`) highlighted a large, systematic effect well above measurement noise:

| Arm | `WMT24++` **`en→xx`** ↑ *(into EU)* | `Halu` `/no_think` `LangOK` | `Halu` **`/think` `LangOK`** *(Language Drift)* | `/think` Non-EN Per-Lang `LangOK` (`de/es/fi/fr/it/nl/pl/pt/sv`) | `Halu` **`/think` Fab ↓ / Known ↑** | `EUROPA /think` `Rep24` ↓ |
|---|---:|---:|---:|---|---|---:|
| **`Exp 1A / 1B`** (`/no_think` only) | `54.73 / 54.77` | `98.4%` | N/A | N/A | N/A | `10.2% / 7.0%` *(def)* |
| **`Exp 2B` (`Dolci-Think EN`, 100% EN `<think>`)** | `54.43` | `97.4%` | **`10.2%`** *(89.8% drift to EN)* | **`de:0 es:0 fi:2 fr:0 it:0 nl:0 pl:0 pt:0 sv:0`** | `60.9% / 70.0%` | `11.8%` |
| **`Exp 2A` (`Silo-EN clean`)** | `54.65` | `97.8%` | `81.4%` | `70–86%` (`nl:74`) | `35.5% / 76.2%` | `16.1%` |
| **`Exp 2C` (`Silo-EN no-Rep24`)** | `54.66` | `98.0%` | `79.8%` | `66–88%` (`nl:66`) | `36.8% / 72.5%` | `13.8%` |
| **`Exp 2D / 2E` (`50% Silo + 50% Dolci-MT`)** | `54.42 / 54.37` | `99.2% / 97.6%` | `81.0% / 80.8%` | `66–92%` (`it:66`, `nl:78`) | `46.4% / 36.4%` · `73.8%` | `12.6% / 9.6%` |
| **`Exp 3A` (`40%` EuroMS `/no_think`)** | `54.48` | `98.0%` | `70.6%` | `54–78%` (`nl:54`, `pl:58`) | `20.0% / 75.0%` | `18.7%` |
| **`Exp 3B` (`+5% FinePDFs EU34`)** | `54.95` (`+0.29`) | `98.6%` | `78.0%` | `68–84%` (`fi:68`, `pt:68`) | `26.8% / 68.8%` | `23.8%` *(+10 pp)* |
| **`Exp 3D` (`+7% SmolTalk2 MT-IF`, EN `<think>`)** | `54.35` | `98.0%` | `76.2%` | `56–84%` (`nl:56`, `pl:72`) | `33.2% / 76.2%` | `27.3%` |
| **`Exp 3C` (`+6% Silo EU Bridge`: `[EU→EN <think>→EU]`)** | **`54.99`** | `97.8%` | **`89.0%`** *(`+9.2 pp` vs `2C`, `+78.8 pp` vs `2B`)* | **`es:94 fr:90 sv:90 de:88 it:88 nl:88 pt:86 fi:84 pl:84`** | **`11.8%` / `68.8%`** | `19.4%` |

**Mix Design Takeaways:**
1. **`/no_think` EU data alone did not prevent `/think` language drift:** Training on pure `EN <think> → EN answer` (`Exp 2B`) left post-`</think>` output stuck in English (`0%` non-EN compliance in 8/9 EU languages) despite `25%` `/no_think` `EuroMultiSynth` in the same mix; increasing `/no_think` `EuroMS` to `40%` (`Exp 3A`) actually sat lower (`70.6%`).
2. **`Silo EU Bridge` (`[EU prompt → EN <think> → EU answer]`) directly improved `/think` compliance:** `Exp 3C` lifted `/think` `LangOK` to **`89.0%`** (`84–94%` across every EU language tested), reduced `/think` Fabrication to **`11.8%`**, and reached the highest `WMT24++ en→xx` score (`54.99`) across all 12 pilots.
3. **`FinePDFs` trade-off:** Most of `Exp 3B`'s `FLORES+` bpb improvement reflects plain-text prose re-anchoring, while short `400–2,800`-token PDFs coincided with `+10.0 pp` higher `EUROPA /think` repetition and dips on `BFCL`/`SimpleQA`. Keeping `FinePDFs` light (`~3%`) with **longer native EU documents (`4k–32k+` tok)** may add multilingual long-context support alongside EN-only `synth-long-context` with less short-turn disruption — and `Mix C` tests **`0%` `FinePDFs`** directly.
4. **All-English SFT + RL Language Steering (Open Alternative):** We have not yet tested an almost-all-English SFT at `LR 2e-5` (the prior `-euromultisynth` regression occurred at `LR 8e-5`). Given `Exp 2B`'s `10.2%` `/think` `LangOK`, an English-only SFT would likely rely heavily on downstream RL/DPO language-compliance rewards to restore EU steering — an interesting alternative worth noting alongside SFT-native EU Bridge steering.

### 2.5 Historical Forgetting Context & Stage-2 DPO Complementarity

![Prelude 9B SFT Forgetting Onset Trajectory](../figures/dataset-audit-forgetting-curve.png)

- Across the earlier `LR 8e-5` SFT checkpoints, `FLORES+` bpb and `OELLM-Hallucination` Known EU Recall dropped rapidly in early Epoch 1 (`5–10B` tokens), and omitting `EuroMultiSynth` further degraded Tier-C bpb (`+0.579`) and `WMT24++` (`−4.05 chrF++`).
- In the same historical trajectory, **Stage-2 DPO (`no AD`) reduced fabrication `−59.6 pp` (`72.3% → 12.7%`) without reducing Known EU Recall (`16.2% → 17.5%`).** This suggests SFT can focus on capability, multilingual fluency, recall, IF, and tool-use, leaving final abstention/refusal tuning to Stage-2 DPO.

### 2.6 Pending Ablations Currently In Flight (`Exp 4A–4D` Long-Context & `Exp 5A/5B` LR)

> [!NOTE]
> **How Pending Long-Context Results May Shift the Mix:**
> Four paired `65,536`-token long-context pilots (`Exp 4A–4D`) and a learning-rate sweep (`Exp 5B` `4e-5` / `Exp 5A` `1e-5`) are actively running. Once `Exp 4A–4D` (`RULER 4k→131k` + Canary) complete, **both the `synth-long-context` share/filtering and the role of long-document `FinePDFs EU34` (`4k–32k+` tok) may need adjustment** before finalizing the scaled mix.

- **`Exp 4A–4D` (`95% Exp 2C + 5% synth-long-context` at `65,536` pack):** Compares Clean (`4A`), +Flag #1 RULER-overlap tasks (`4B`, `11.7%` of LC), +Flag #2 `asst > 8k` verbatim doc echoes (`4C`, `23.8%` of LC), and +`idk` 1-letter MCQ rows (`4D`, `18.0%` of LC) on Canary + `RULER 4k→131k`.
- **`Exp 5B` (`LR 4e-5`) & `Exp 5A` (`LR 1e-5`):** Checks whether `4e-5` helps reasoning closure (`GPQA`/`AIME25`) without re-introducing early forgetting.

---

## 3. Data Hygiene, `Rep24` Filter Audit & Contamination Checks

### 3.1 `Rep24 >= 3` Filter Audit Across Candidate Datasets

Our initial filter (`has_rep24`) removed rows where an exact **24-word n-gram** repeated **`>= 3` times**:

| Dataset | `Rep24 >= 3` Applied? | Scope | Rows Dropped | % of Raw | Takeaway for Scaled Mixes |
|---|---|---|---:|---:|---|
| **`Silo-SFT-v1 EN`** | Yes | `<think>` + answer | `192,506` | `4.61%` | **Too aggressive (`Exp 2C` vs. `2A`):** dropped valid STEM/code traces and hurt `EUROPA` (`−5.4 pp`), `HumanEval+`, and `GPQA` without reducing output repetition. **Disable `Rep24 >= 3`** (keep `SYNTHETIC-2` drop + malformed `<think>` scrub). |
| **`Dolci-Think-SFT EN`** | Yes | `<think>` + answer | `8,712` | `3.02%` | **Relax to `>= 6` repeats in `<think>` only** (main drops are CJK `<think>` leaks, `>48k`-char runaways, `SYNTHETIC-2`, and `Aya`). |
| **`SmolTalk2 MT-IF`** | Yes | `<think>` only | `884` | `~1.0%` | **Keep as-is** (answers exempt; `Exp 3D` hit `46.5%` `Multi-IF T3`). |
| **`Silo-SFT-v1 EU Bridge`** | Yes | `<think>` + answer | `2,309` | `0.78%` | **Negligible** (`<1%`; main drops are non-EN `<think>` and answers slipped to EN). |
| **`Dolci-Think MT`** | Yes | `<think>` + answer | `252` | `1.53%` | **Negligible** (`252` rows). |
| **`EuroMultiSynth 33L` / `FinePDFs` / `synth-long-context`** | No | — | `0` | `0.00%` | Cleaned via dedicated script/length/domain filters. |

### 3.2 `FLORES+` & `Bouquet` Contamination Verification

Scanning all **`7,000` `FLORES+` sentences + `4,864` `Bouquet` sentences** across 35 languages (`127,205` unique 8-grams, `78,420` 13-grams):
- **`finepdfs_eu35_replay_30m.parquet` (`23,928` rows):** **`0` exact, `0` 13-gram, `0` 8-gram hits** on both `FLORES+` and `Bouquet`.
- **`propella_raw_500m.parquet` (`106,014` rows):** **`0` exact, `0` 13-gram**, `1` 8-gram hit in `FLORES+` / `1` in `Bouquet` (`0.0009%`, noise).
- **Zero-shot generalization check:** `Exp 3B` (`+5% FinePDFs`) improved Meta's 2025 **`Bouquet` 35L** (`0.9714 → 0.9476`, `−0.0238` bpb) and improved **held-out Estonian (`0` rows in the FinePDFs slice)** on both `FLORES+` (`1.0617 → 1.0436`) and `Bouquet` (`1.1614 → 1.1387`). This points to plain-text distribution re-anchoring rather than benchmark leakage.

---

## 4. High-Quality Data Options (Clean Dataset Inventory)

The table below summarizes the clean, license-vetted datasets currently available for Prelude SFT, their unique token capacity (Prelude 256k tokenizer), language/mode coverage, and what our `0.5B` pilots indicate about their role.

### 4.1 Vetted Clean Datasets

| # | Dataset (Clean Variant) | License | Clean Unique Pool (`1.0×`, Prelude 256k tok) | Languages | Supervision Mode | Primary Domain(s) | Observed Pilot Role & Caveats |
|---:|---|---|---:|---|---|---|---|
| **1** | **`Silo-SFT-v1 EN`** *(no-Rep24, `SYNTHETIC-2` dropped)* | Permissive *(clean subsources)* | **`12.60B` tok** | English (`en`) | **EN `<think>`** *(single-turn)* | STEM, code, math, structured IF | Strong `EUROPA` (`87.7% / 86.8%`), `BFCL` (`84.1%`), `Belebele 12L` (`82.0%`), and `HumanEval+` (`76.2%`) in `Exp 2C`; lower `AIME25` (`12.1%`) alone. Core reasoning & general chat backbone. |
| **2** | **`Dolci-Think-SFT EN`** *(all 156 shards, clean ODC-BY; `Rep24 >= 6` think-only)* | ODC-BY *(clean; `SYNTHETIC-2` & `Aya` dropped)* | **`6.00B` tok** *(incl. `128M` clean MT)* | English (`en`) | **EN `<think>`** *(single- & multi-turn)* | Competition math, science, multi-turn reasoning | High `AIME25` (`34.2%` in `2B`, `33.3%` blended in `2E`) and `GPQA` (`29.3%` in `2B`); pure `2B` showed severe `/think` language drift (`10.2%` `LangOK`) and lower `EUROPA` (`77.8%`), so best paired with `Silo-EN` + `Silo EU Bridge`. |
| **3** | **`Dolci-Instruct-SFT EN`** *(`r03` strict-EN + `dolci_tool_use`)* | ODC-BY | **`1.01B` tok** *(r03)* / `~1.5B` *(full HF)* | English (`en`) | **EN `/no_think`** | General instruct, verifiable IF, function calling | Supports strong `BFCL` (`81.4–84.1%`, `0` truncations) and `/no_think` `IFBench` (`21.3%` in `Exp 1B`); `dolci_tool_use` restores `127k` tool-use dialogues. |
| **4** | **`EuroMultiSynth-Instruct` (Clean 33L)** *(`ka`/`ga`/alien-script scrubbed)* | Permissive *(clean OpenEuroLLM)* | **`328.1M` tok** (`8.5–10.8M`/lang) | **33 Non-EN EU** | **EU `/no_think`** | General multilingual instruction following | Broad 33-language `/no_think` coverage; cleaning reduced `EUROPA Rep24` (`10.2% → 7.0%`) and improved Irish bpb (`−0.076`). *(Binding ceiling #1; `40%` share in `Exp 3A` dipped `Multi-IF T3` and `/think` `LangOK`, so moderate `11–16.5%` shares look safer.)* |
| **5** | **`Silo-SFT-v1 EU Bridge`** *(clean `[EU → EN <think> → EU]`)* | Permissive *(clean subsources)* | **`499.4M` tok** *(all 34L, unbalanced)* / `250M` *(balanced 12L)* | **34 Non-EN EU** *(`87.2%` Big-5: fr/es/pt/de/it)* | **`EU → EN <think> → EU`** | Cross-lingual reasoning & target-language switching | Largest observed lift on `/think` `LangOK` (`89.0%` vs. `10.2%` `2B` / `79.8%` `2C`), low `/think` Fabrication (`11.8%`), and highest `WMT24++ en→xx` (`54.99`) in `Exp 3C`. Using the full `499.4M` pool (rather than balancing down to `250M`) doubles available volume (`~1.00B` @ `2.0×`). |
| **6** | **`SmolTalk2 MT-IF`** *(Apache-2.0, prefix-split)* | Apache-2.0 | **`125.0M` tok** (`~80k` prefix rows) | English (`en`) | **EN `<think>`** *(multi-turn IF)* | Multi-turn verifiable constraint following | Largest single-variable jump on `Multi-IF EN Turn-3` (`+15.7 pp` to `46.5%` in `Exp 3D`) with `88.6%` `EUROPA /think` and `83.6%` `BFCL`. *(Binding ceiling #2; watch `EUROPA /think` `Rep24` at `2.0B`.)* |
| **7** | **`LumiOpen/synth-long-context-SFT`** *(clean `<=65k`, winning `4A–4D` variant)* | Permissive *(LumiOpen)* | **`~2.00B+` tok** (`112` shards) | English (`en`) | **EN `/no_think`** *(long-context)* | `4k–65k` retrieval, multi-doc QA, summarization | **Provisional:** `Exp 4A–4D` + `RULER 4k→131k` will determine the final filter rules and share. |
| **8** | **`FinePDFs EU34` (Long-Doc Native EU Replay, `2k–16k+` tok)** | ODC-BY / Permissive | **`~1.17T` tok** *(all 34 non-EN langs; smallest lang `ga` `~260M` tok)* | **All 34 Non-EN EU** *(incl. `ekk_Latn` Estonian)* | **Native EU Prose** *(non-chat)* | Long-form native EU web/PDF documents | Zero contamination; only clean EU source unbounded at `10B–20B+` scale (see Section 4.2 for full 35-language audit). Short docs added `+10 pp` `Rep24` and dipped `BFCL`/`SimpleQA` in `Exp 3B`, so we test `0%` vs. `5–8%` long-doc (`2k–16k+`) directly. |
| **9** | **`openeurollm-model-identity` (Clean 36L)** | OpenEuroLLM | **`0.78M` tok** (`5,329` rows) | **35 EU + EN** | **36L `/no_think`** | OpenEuroLLM brand/cutoff/capability identity | Scrubbed of ChatGPT denials, foreign-script injections, and factual/translation glitches (`~0.01–0.02%` of mix). |
| — | **Total Finite Curated Clean Pool** *(Items 1–7 + 9, excl. `FinePDFs`)* | **License-Vetted** | **`~22.57B` tok** (`21.74B` EN + `0.83B` EU full) | **`96.3%` EN / `3.7%` EU** | `85.5%` `<think>` / `14.5%` `/no_think` *(raw pool)* | Full STEM, IF, Tool, EU, LC coverage | *(Plus `~1.17T` non-EN native EU tokens in `FinePDFs EU34`.)* |

### 4.2 Deep-Dive on EU Language Coverage & Volume: `FinePDFs` vs. Curated EU Pools

A central tension in scaling Prelude SFT is **how thinly our curated EU assistant data covers the 34 non-English release languages** compared to **`HuggingFaceFW/finepdfs`**. Specifically:
- **`EuroMultiSynth 33L` (`328.1M` unique):** Nearly uniform (`8.5–10.8M` tok/lang across 33 non-EN languages; missing Irish `ga`, which was scrubbed for gibberish), capped at **`656M` at `2.0×`**.
- **`Silo-SFT-v1 EU Bridge` (`499.4M` unique):** Heavily concentrated in 5 major languages — **`fr` (`179.1M`, `35.9%`), `es` (`116.0M`, `23.2%`), `pt` (`71.2M`, `14.2%`), `de` (`43.4M`, `8.7%`), and `it` (`25.8M`, `5.2%`) make up `87.2%` (`435.4M`)** of the pool; the next 7 languages (`tr 19.5M`, `pl 9.7M`, `uk 6.7M`, `hu 5.7M`, `el 5.3M`, `nl 3.3M`, `ro 3.0M`) add `10.7%`; and **the remaining 22 EU languages combined total only `10.8M` (`2.2%`)**, down to `0.11M` (`et`/`gl`), `0.09M` (`sq`), `0.02M` (`is`/`mk`), and `0.00M` (`mt`, 3 rows).
- **`HuggingFaceFW/finepdfs` (`~1.17T` Llama-3.2 tokens across all 34 non-EN release languages):** **Every single one of Prelude's 35 release languages is present** (note: Estonian is indexed under Standard Estonian **`ekk_Latn`** with `552.8k` docs / `3.63B` tokens — our earlier pilot script missed `et` by querying `est_Latn`, an easy fix for scaled builds).

![Clean Non-English European Token Capacity Across All 34 Release Languages: FinePDFs vs. Curated EU Pools](../figures/clean-sft-eu-corpus-coverage.png)

#### Smallest & Representative Prelude Languages in `HuggingFaceFW/finepdfs`

*Official `FinePDFs` document counts and Llama-3.2 token counts from the HF dataset card for configs `>= 3.6B`; for the 8 smallest configs below `3.6B`, tokens are calibrated directly from exact uncompressed byte counts (`median 0.315` Llama-3.2 tok/byte Latin, `0.227` Cyrillic; Prelude's 256k multilingual tokenizer uses `~20–25%` fewer tokens than Llama-3.2 on EU text).*

| Language (ISO / `FinePDFs` Config) | `FinePDFs` Docs | `FinePDFs` Disk (Uncomp.) | `FinePDFs` Tokens (Llama-3.2) | Est. Prelude-256k Tokens | Compare: `Silo EU Bridge` | Compare: `EuroMS 33L` |
|---|---:|---:|---:|---:|---:|---:|
| **Serbian Latin** (`sr` / `srp_Latn`)* | `12,544` | `0.59 GB` | `~186M` *(+`12.33B` Cyrl)* | `~141M` *(+`~9.4B` Cyrl)* | `0.50M` *(both)* | `~10.0M` *(Latn)* |
| **Irish** (`ga` / `gle_Latn`) — **Smallest standalone** | **`33,067`** | **`1.09 GB`** | **`~343M`** | **`~260M`** | `0.20M` | `0M` *(scrubbed)* |
| **Norwegian Nynorsk** (`nn` / `nno_Latn`)* | `92,815` | `1.24 GB` | `~391M` *(+`11.82B` `nob`)* | `~295M` *(+`~8.9B` `nob`)* | `0.55M` *(both)* | `~9.9M` |
| **Maltese** (`mt` / `mlt_Latn`) — **2nd smallest** | **`153,263`** | **`2.45 GB`** | **`~773M`** | **`~584M`** | **`0.00M`** *(3 rows)* | `~9.5M` |
| **Albanian** (`sq` / `als_Latn`) | `199,421` | `6.62 GB` | `~2.09B` | `~1.58B` | `0.09M` | `~9.8M` |
| **Galician** (`gl` / `glg_Latn`) | `291,740` | `6.71 GB` | `~2.12B` | `~1.60B` | `0.11M` | `~9.9M` |
| **Macedonian** (`mk` / `mkd_Cyrl`) | `165,876` | `8.90 GB` | `~2.02B` | `~1.78B` | `0.02M` | `~9.8M` |
| **Basque** (`eu` / `eus_Latn`) | `340,053` | `9.36 GB` | `~2.95B` | `~2.23B` | `0.38M` | `~9.9M` |
| **Estonian** (`et` / `ekk_Latn`) | `552,807` | `9.78 GB` | **`3.63B`** | `~2.33B` | `0.11M` | `~9.8M` |
| **Icelandic** (`is` / `isl_Latn`) | `362,886` | `10.73 GB` | **`4.19B`** | `~2.56B` | `0.02M` | `~9.7M` |
| **Latvian** (`lv` / `lvs_Latn`) | `542,194` | `11.00 GB` | **`4.40B`** | `~2.62B` | `0.13M` | `~9.9M` |
| **Bosnian / Lithuanian / Slovenian** (`bs/lt/sl`) | `675k–931k` | `19–24 GB` | **`7.0B–8.7B`** each | `~4.6B–5.8B` each | `0.12M–0.79M` | `~9.9M` each |
| **Mid-tier EU** (`bg/no/ca/sr-Cyrl/sk/hr/da/tr/fi/el`) | `945k–2.4M` | `36–72 GB` | **`10.1B–16.8B`** each | `~8B–14B` each | `0.24M–19.5M` | `~9.9M` each |
| **Large EU** (`ro/sv/uk/cs/hu/nl/pl`) | `2.7M–9.7M` | `72–160 GB` | **`22.6B–54.6B`** each | `~17B–38B` each | `1.4M–9.7M` | `~10.0M` each |
| **Big-5 EU** (`pt/it/fr/de/es`) | `12.0M–36.1M` | `330–803 GB` | **`94.8B–217.1B`** each | `~78B–191B` each | `25.8M–179.1M` | `~10.2M` each |
| **All 34 Non-EN EU Combined (36 configs)** | **`177.8M` docs** | **`4.08 TB`** | **`~1,173B` (`1.17T`)** | **`~880B+` tok** | **`499.4M` tok** | **`328.1M` tok** |
| **English (`en` / `eng_Latn`)** *(not needed in EU slice)* | `206.9M` docs | `5.20 TB` | `1,190.7B` | `~1.05T` | — | — |

*\*Serbian (`srp_Latn` + `srp_Cyrl`) and Norwegian (`nno_Latn` + `nob_Latn`) have two script/standard configs each; combined totals are `12.5B` (Serbian) and `12.2B` (Norwegian).*

**Key takeaway from this audit:** Even in our **very smallest standalone language — Irish (`gle_Latn`, `~260M` Prelude-256k tokens)** — `FinePDFs` has **`26×` more tokens** than a language's entire `EuroMultiSynth` budget (`~10M`) and **`1,300×` more** than Irish in `Silo EU Bridge` (`0.20M`). Even if a **`20B` SFT mix** allocates **`8%` (`1.60B` tokens)** of `FinePDFs` **uniformly** across all 34 non-EN EU languages (`47M` tok/lang), Irish is still at only **`0.18×` epochs** overall (and even when restricted to longer `2k–16k`-token documents, where `~25%` of docs qualify, Irish still has `~60–75M` tokens — `<= 1.0×`! — while every language from Maltese up has `>= 150M` long-doc tokens).

### 4.3 Sources Deferred / Not Selected for Clean SFT Candidates (`0%`)

| Source | Primary Reasons Not Selected Here | Notes / Context |
|---|---|---|
| **`Propella-Excellent-SFT`** | `29.95%` subsources with unresolved licensing; minimal coverage outside 5 languages (`0.0033%` across 29 EU langs); in `Exp 1C`, higher `EUROPA Rep24` (`24.1%`) and lower `SimpleQA` (`2.50%`), `Multi-IF T3` (`14.2%`), `BFCL` (`71.4%`) | Still showed strong `AIME25` (`36.7%`) and `HumanEval+` (`78.0%`), which we aim to recover cleanly via `Dolci-Think` + `Silo-EN (no-Rep24)`. |
| **`SYNTHETIC-2` / `smol_magpie_ultra` / `Aya`** | Unresolved or non-commercial (`CC-BY-NC`) licensing | Filtered out cleanly from `Silo-EN` and `Dolci-Think`. |
| **Raw `Dolci-Think-SFT-translated` (`filter_pass=False`)** | High share of looping/truncated rows (`35.2%`), translator disclaimers, and mid-word script corruption in Greek/Czech | Replaced in clean candidates by `Silo-SFT-v1 EU Bridge` (`Exp 3C`) + clean 33L `EuroMultiSynth` (`Exp 1B`). |
| **`EuroMultiSynth` Georgian (`ka`) & Irish (`ga`) raw** | Non-release byte-fallback (`ka`, `12.14%` of raw EU tokens) and low-quality synthetic text (`ga`) | Removed in the clean 33L variant (`Exp 1B`). |

---

## 5. High-Reasoning-Volume Candidate Mixes (`10B` & `20B` @ `<= 2.0×`) & The EU-Representation Decision Point

### 5.1 Context: Why Reasoning Volume Matters & The Core Structural Constraint

Earlier consortium reasoning SFT runs trained on **`37.7B–58.4B` tokens** (`Marianna SFT v2`: `37.7B` @ `1×`, `0%` EU SFT; `Prelude SFT run3`: `50.0B` @ `2×`, repeating `EuroMS` `~12×`; `Prelude v0.2`: `58.4B` @ `2×`), whereas the prior `/no_think`-only `r03` ran `2.82B` (`2×`). Strong reasoning capabilities (`AIME25`, `GPQA`, `PolyMath`, `LiveCodeBench`) generally benefit from **high reasoning token volume — the more clean reasoning data we represent, the better**.

That creates a **clear structural tradeoff** under a strict **`<= 2.0×` max-epoch ceiling** (which avoids overfitting and repetition loops from repeating small datasets `5×–12×`):

1. **We have `18.6B` unique clean EN reasoning tokens (`12.60B` `Silo-2C` + `6.00B` `Dolci-Think`), plus `~2.0B+` `synth-long-context` and `1.01B–1.50B` `Dolci-Instruct`**, but only **`0.83B` unique clean EU assistant tokens** (`499.4M` full unbalanced `Silo EU Bridge` + `328.1M` `EuroMS 33L` → **`1.65B` max at `2.0×`**) and **`125M` `SmolTalk2 MT-IF`** (`250M` max at `2.0×`).
2. **Don't artificially shrink pools for balance:** Downsampling `Silo EU Bridge` from `499.4M` to `250M` to force 12-language parity throws away half our clean `[EU → EN <think> → EU]` pool. Using the **full unbalanced `499.4M` pool** doubles EU Bridge capacity (`~1.00B` @ `2.0×`), and we can test empirically whether Big-5-heavy Bridge transfers `/think` language switching to smaller EU languages.
3. **Why `4.0B` is too small for final reasoning volume — and what happens at `10B` and `20B`:**
   - Holding `25–27%` EU assistant share under `<= 2.0×` mathematically caps total volume at **`4.0B`** (leaving `85–93%` of our clean EN reasoning corpus unused).
   - Scaling to **`10B`** (using `6.4B` EN `<think>`) naturally moves curated EU dialogue to **`14.5%`** (`8.0%` Bridge + `6.5%` `EuroMS`) and `SmolTalk2` to **`2.5%`**; scaling to **`20B`** (using **`14.5B–16.1B`** of our `18.6B` EN `<think>` corpus) moves curated EU dialogue to **`7.75%`** (`4.75%` Bridge + `3.0%` `EuroMS`) and `SmolTalk2` to **`1.25%`**.
4. **The `FinePDFs` Supplement Decision Point:** At `10B–20B`, **`FinePDFs EU34` (`~1.17T` tokens across all 34 non-EN languages; Section 4.2)** is the only clean source that can supplement EU representation — especially for Tier-B/C languages like Irish, Maltese, Estonian, Albanian, and Icelandic — without repeating anything `> 1.0×`. Even though non-assistant prose is not ideal for SFT (`Exp 3B` showed `+10 pp` `Rep24` and slight `BFCL`/`SimpleQA` dips with short PDFs), using **longer documents (`2k–16k+` tok)** at `5–8%` may still be worth it to prevent multilingual/Tier-C drift at `10B–20B` scale. We therefore define paired **With-`FinePDFs`** and **`0%`-`FinePDFs`** options at both **`10B`** and **`20B`**, and subsample them directly to **`0.5B`** (and **`2.0B`**) to measure the tradeoff before committing to full scale.

> [!NOTE]
> **Hard Rules & Provisional Caveat:**
> - **Strictly `<= 2.0×` epochs everywhere:** Every `10B` and `20B` mix below obeys `<= 2.00×` on every single dataset. Subsampling directly to **`0.5B`** (for fast pre-scale pilots) and **`2.0B`** (for full-suite comparison) preserves the exact full-scale proportions without mid-way rebalancing.
> - **Provisional Long-Context Allocation:** The `5.0%` `synth-long-context` slices and long-doc `FinePDFs` ranges may be refined once **`Exp 4A–4D` (`65k` + `RULER 4k→131k`)** finish.

---

### 5.2 Option 1: `10.0B` High-Reasoning Mix (`<= 2.0×`, With `5%` `FinePDFs` vs. `0%` `FinePDFs`)

**Design philosophy:** Strong middle ground — `2.5×` larger than `4.0B` (`6.4B–6.9B` clean EN reasoning tokens), while keeping curated EU dialogue relatively high (**`14.5%`** = `8.0%` full unbalanced `Silo EU Bridge` + `6.5%` `EuroMS 33L`), `Dolci-EN` at `9.0%`, and `SmolTalk2 MT-IF` at `2.5%` — all strictly `<= 2.00×`.

| Dataset | Language / Mode | Unique Pool (`1.0×`) | **`10B-FP5`** *(+5% FinePDFs)* | **`10B` Tok (Epochs)** | **`0.5B` Pilot** | **`10B-FP0`** *(0% FinePDFs)* | **`10B` Tok (Epochs)** |
|---|---|---:|---:|---:|---:|---:|---:|
| **`Silo-SFT-v1 EN` (no-Rep24)** | EN · `<think>` | `12.60B` | `36.0%` | `3.60B` (`0.29×`) | `180.0M` | **`39.0%`** | `3.90B` (`0.31×`) |
| **`Dolci-Think-SFT EN` (MT-enr.)** | EN · `<think>` | `6.00B` | `28.0%` | `2.80B` (`0.47×`) | `140.0M` | **`30.0%`** | `3.00B` (`0.50×`) |
| **`Dolci-Instruct EN` (`tool_use`)** | EN · `/no_think` | `1.01B` *(r03)* | `9.0%` | `0.90B` (`0.89×`) | `45.0M` | `9.0%` | `0.90B` (`0.89×`) |
| **`Silo EU Bridge` (Full 34L)** | 34 EU · `EU→EN<think>→EU` | `499.4M` | `8.0%` | `0.80B` (`1.60×`) | `40.0M` | `8.0%` | `0.80B` (`1.60×`) |
| **`EuroMultiSynth 33L`** *(binding)* | 33 EU · `/no_think` | `328.1M` | `6.5%` | `0.65B` (**`1.98×`**) | `32.5M` | `6.5%` | `0.65B` (**`1.98×`**) |
| **`FinePDFs EU34` (`2k–16k+`, incl. `et`)** | 34 EU · Long Prose | `~880B+` | **`5.0%`** | `0.50B` (`1.00×`, `14.7M`/L) | `25.0M` | **`0.0%`** | `0.00B` |
| **`synth-long-context` (`<=65k`)** | EN · `/no_think` LC | `2.00B+` | `5.0%` | `0.50B` (`0.25×`) | `25.0M` | `5.0%` | `0.50B` (`0.25×`) |
| **`SmolTalk2 MT-IF`** *(binding)* | EN · `<think>` MT-IF | `125.0M` | `2.5%` | `0.25B` (**`2.00×`**) | `12.5M` | `2.5%` | `0.25B` (**`2.00×`**) |
| **`model-identity` (36L)** | 36L · `/no_think` | `0.78M` | `~0.016%` | `1.56M` (`2.00×`) | `0.78M` | `~0.016%` | `1.56M` (`2.00×`) |
| **TOTAL** | **All 35 Languages** | **`~22.6B + FinePDFs`** | **`100.0%`** | **`10.00B`** *(max `2.00×`)* | **`0.50B`** | **`100.0%`** | **`10.00B`** *(max `2.00×`)* |

- **`10B-FP5` Rollup:** **`80.5%` EN / `19.5%` Non-EN EU** (`14.5%` curated EU dialogue + `5.0%` `FinePDFs` EU34) · **`74.5%` `<think>`** (`64.0%` EN STEM + `2.5%` MT-IF + `8.0%` EU Bridge) / `20.5%` `/no_think` / `5.0%` EU prose.
- **`10B-FP0` Rollup:** **`85.5%` EN / `14.5%` Non-EN EU** (`100%` dialogue, `0%` prose) · **`79.5%` `<think>`** (`69.0%` EN STEM + `2.5%` MT-IF + `8.0%` EU Bridge) / `20.5%` `/no_think`.

---

### 5.3 Option 2: `20.0B` Max-Reasoning-Volume Mix (`<= 2.0×`, With `8%` `FinePDFs` vs. `0%` `FinePDFs`)

**Design philosophy:** Represents **`78–87%` of our entire `18.6B` clean EN reasoning pool** (`14.5B–16.1B` EN `<think>` tokens) plus `1.0B` long-context in a single stage with nothing repeated `> 2.00×`. Because curated EU dialogue + `SmolTalk2` hit their `~1.83–2.00×` caps at `7.75%` + `1.25%`, this directly tests whether high reasoning volume + low LR (`2e-5`) can maintain strong EU, IF, and tool-use performance — and whether **`8%` (`1.60B`) `FinePDFs EU34`** is needed to anchor Tier-B/C European languages at `20B` scale.

| Dataset | Language / Mode | Unique Pool (`1.0×`) | **`20B-FP8`** *(+8% FinePDFs)* | **`20B` Tok (Epochs)** | **`0.5B` Pilot** | **`20B-FP0`** *(0% FinePDFs)* | **`20B` Tok (Epochs)** |
|---|---|---:|---:|---:|---:|---:|---:|
| **`Silo-SFT-v1 EN` (no-Rep24)** | EN · `<think>` | `12.60B` | `46.5%` | `9.30B` (`0.74×`) | `232.5M` | **`52.5%`** | `10.50B` (`0.83×`) |
| **`Dolci-Think-SFT EN` (MT-enr.)** | EN · `<think>` | `6.00B` | `26.0%` | `5.20B` (`0.87×`) | `130.0M` | **`28.0%`** | `5.60B` (`0.93×`) |
| **`FinePDFs EU34` (`2k–16k+`, incl. `et`)** | 34 EU · Long Prose | `~880B+` | **`8.0%`** | `1.60B` (`1.00×`, `47M`/L) | `40.0M` | **`0.0%`** | `0.00B` |
| **`Dolci-Instruct EN` (`tool_use`)** | EN · `/no_think` | `1.01B` *(r03)* / `1.5B` | `5.5%` | `1.10B` (`1.09×` / `0.73×`) | `27.5M` | `5.5%` | `1.10B` (`1.09×` / `0.73×`) |
| **`synth-long-context` (`<=65k`)** | EN · `/no_think` LC | `2.00B+` | `5.0%` | `1.00B` (`0.50×`) | `25.0M` | `5.0%` | `1.00B` (`0.50×`) |
| **`Silo EU Bridge` (Full 34L)** *(binding)* | 34 EU · `EU→EN<think>→EU` | `499.4M` | `4.75%` | `0.95B` (**`1.90×`**) | `23.75M` | `4.75%` | `0.95B` (**`1.90×`**) |
| **`EuroMultiSynth 33L`** *(binding)* | 33 EU · `/no_think` | `328.1M` | `3.0%` | `0.60B` (**`1.83×`**) | `15.0M` | `3.0%` | `0.60B` (**`1.83×`**) |
| **`SmolTalk2 MT-IF`** *(binding)* | EN · `<think>` MT-IF | `125.0M` | `1.25%` | `0.25B` (**`2.00×`**) | `6.25M` | `1.25%` | `0.25B` (**`2.00×`**) |
| **`model-identity` (36L)** | 36L · `/no_think` | `0.78M` | `~0.008%` | `1.56M` (`2.00×`) | `0.78M` | `~0.008%` | `1.56M` (`2.00×`) |
| **TOTAL** | **All 35 Languages** | **`~22.6B + FinePDFs`** | **`100.0%`** | **`20.00B`** *(max `2.00×`)* | **`0.50B`** | **`100.0%`** | **`20.00B`** *(max `2.00×`)* |

- **`20B-FP8` Rollup:** **`84.25%` EN / `15.75%` Non-EN EU** (`7.75%` curated EU dialogue + `8.0%` `FinePDFs` EU34 = `3.15B` EU tok) · **`78.5%` `<think>`** (`72.5%` EN STEM + `1.25%` MT-IF + `4.75%` EU Bridge) / `13.5%` `/no_think` / `8.0%` EU prose.
- **`20B-FP0` Rollup:** **`92.25%` EN / `7.75%` Non-EN EU** (`100%` dialogue, `0%` prose) · **`86.5%` `<think>`** (`80.5%` EN STEM = `16.1B` + `1.25%` MT-IF + `4.75%` EU Bridge) / `13.5%` `/no_think`.

*(Note: Our already-staged `0.5B` pre-scale pilots **`Exp 6A`** [`4.0B` high-EU anchor: `27%` EU, `55.5%` `<think>`, `3%` `FinePDFs`], **`Exp 6B`** [`24.0B` max-scale anchor: `15.5%` EU, `77%` `<think>`, `10%` `FinePDFs`], and **`Exp 6C`** [`4.0B` `0%`-`FinePDFs`: `25%` EU, `66%` `<think>`] bracket these `10B` and `20B` options from both ends.)*

---

### 5.4 Option 3: Two-Stage SFT (`18B` Stage-1 → `2B–4B` Stage-2 Anneal) & Pool-Expansion Alternatives

If our `0.5B` / `2.0B` ablations show that **`20B`'s diluted EU/IF shares (`3.0%` `EuroMS`, `4.75%` Bridge, `1.25%` `SmolTalk2`, `5.5%` `Dolci-EN`) degrade `/think` `LangOK`, `Multi-IF T3`, or `BFCL`**, two clean architectural escapes deliver **`20B+` total reasoning tokens without violating `<= 2.0×`**:

1. **Two-Stage SFT (`18B` Stage-1 → `2B–4B` Stage-2 Anneal, strictly `<= 1.0×–2.0×`):**
   - **Stage 1 (`18.0B`, `LR 2e-5 → 5e-6`, `<= 1.0×`):** Consumes virtually the entire large pool (`~55%` `Silo-2C` + `~28%` `Dolci-Think` + `~10%` `FinePDFs` EU34 + `~7%` `synth-long-context` — `0×` repetition on small EU/IF sets).
   - **Stage 2 (`2.0B–4.0B` anneal, `LR 5e-6 → 5e-7`, `1.0×–2.0×`):** Finishes on the high-EU / high-IF / high-tool balanced mix (`~15–16.5%` `EuroMS`, `8–10%` EU Bridge, `6%` `SmolTalk2`, `14–20%` `Dolci-EN`, `42–50%` EN `<think>`).
   - **Tradeoff:** Gives **`20B–22B` total tokens** AND strong final-stage EU/IF/tool representation with zero over-repetition, at the cost of a two-stage LR schedule and checking that Stage-2 does not partially erode Stage-1 STEM gains.
2. **Expanding the Curated Clean EU Dialogue Pool (`0.83B → 2B+`):**
   - **Salvage `Dolci-Think-SFT-translated` (`filter_pass=True`):** After dropping `filter_pass=False` (`35.2%`), stripping Gemma-4 translator disclaimers, and scrubbing Greek/Czech mid-word script corruption, `~1.0–1.5B` clean native-`<think>` EU tokens could be recovered across 12 EU languages — raising the `2.0×` curated EU ceiling from `1.65B` to `~3.5–4.5B`.
   - **Permissive Multilingual Instruct Additions:** Clean subsets such as `SmolTalk2` `multilingual8_no_think` and multilingual `Multi-IF` can further expand non-EN `/no_think` and multi-turn IF capacity.
3. **Near-All-English SFT + Downstream RL/DPO Language Steering:**
   - Uses `~95–100%` of the SFT budget for EN reasoning/IF/tools/LC (reaching `20B+` at `1×`), relying on Stage-2 DPO/RL language-compliance rewards to steer EU outputs. Risk: `Exp 2B` showed `10.2%` `/think` `LangOK` (`0%` in 8/9 EU langs), so RL/DPO would need to recover a very large gap.

---

### 5.5 Side-by-Side Comparison of Full-Scale Mix Options (All Strictly `<= 2.0×`)

| Option | Full Scale (`<= 2.0×`) | EN `<think>` Vol (`%` / Tok) | Total `<think>` | Curated EU Dialogue (`Bridge + EuroMS`) | `FinePDFs EU34` (Long Prose) | Total Non-EN EU | `SmolTalk2` / `Dolci-EN` | Primary Tradeoff |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`4B` Anchor (`Exp 6A`)** *(ref)* | `4.0B` | `42.0%` (`1.68B`) | `55.5%` | **`24.0%`** (`7.5% + 16.5%`) | `3.0%` (`0.12B`) | **`27.0%`** | `6.0% / 20.0%` | Strongest EU/IF/tool share, but **low total reasoning volume (`1.68B`)** |
| **`10B-FP5`** *(Option 1A)* | **`10.0B`** | `64.0%` (`6.40B`) | `74.5%` | `14.5%` (`8.0% + 6.5%`) | `5.0%` (`0.50B`) | **`19.5%`** | `2.5% / 9.0%` | Balanced volume/EU compromise; uses `34%` of EN `<think>` pool |
| **`10B-FP0`** *(Option 1B)* | **`10.0B`** | `69.0%` (`6.90B`) | `79.5%` | `14.5%` (`8.0% + 6.5%`) | **`0.0%`** | `14.5%` | `2.5% / 9.0%` | Pure assistant SFT (`0%` prose); relies on `EuroMS`+`Bridge` for EU |
| **`20B-FP8`** *(Option 2A)* | **`20.0B`** | **`72.5%`** (`14.50B`) | `78.5%` | `7.75%` (`4.75% + 3.0%`) | **`8.0%`** (`1.60B`) | `15.75%` | `1.25% / 5.5%` | **Uses `78%` of EN `<think>` pool**; tests `FinePDFs` EU anchoring at scale |
| **`20B-FP0`** *(Option 2B)* | **`20.0B`** | **`80.5%`** (`16.10B`) | **`86.5%`** | `7.75%` (`4.75% + 3.0%`) | **`0.0%`** | `7.75%` | `1.25% / 5.5%` | **Max clean reasoning (`16.1B`, `87%` of pool)**; lowest EU share (`7.75%`) |
| **`24B` Anchor (`Exp 6B`)** *(ref)* | `24.0B` | `73.0%` (`17.52B`) | `77.0%` | `5.5%` (`3.0% + 2.5%`) | `10.0%` (`2.40B`) | `15.5%` | `1.0% / 6.0%` | Uses `94%` of EN `<think>`; heaviest `FinePDFs`, lowest EU dialogue |
| **Two-Stage `18B → 2–4B`** *(Opt. 3)* | **`20–22B`** | `~15.0B` *(Stg 1+2)* | `~80% → 56%` | `0% → 24%` *(anneal)* | `10% → 0–3%` | `10% → 27%` | `0% → 6% / 20%` | Full `18B` reasoning + high final EU/IF; needs 2-stage schedule check |

---

## 6. Proposed Experiments to Resolve These Decision Points

Rather than guessing how much EU representation, per-language balance, or `FinePDFs` prose actually matters at `10B–20B` scale, we can answer each question systematically with targeted, low-cost pilots before launching a full `10B–20B` run:

### 6.1 Immediate `0.5B` Subsampled Mix Pilots (Answers Ratio & `FinePDFs` Interactions Fast)

| Experiment | What It Tests | Key Metrics to Watch |
|---|---|---|
| **Already running/queued (`Exp 6A / 6B / 6C` + `Exp 1D / 1E`)** | `4B` high-EU (`27%` EU, `3%` FP) vs. `24B` max-scale (`15.5%` EU, `10%` FP) vs. `4B` `0%` FP (`25%` EU), plus matched `0.5B` `Prelude SFT run3` & `Marianna v2` controls | Do `Exp 6B`'s diluted shares (`1%` SmolTalk2, `2.5%` EuroMS, `3%` Bridge, `10%` FP) drop `Multi-IF T3`, `BFCL`, or `/think` `LangOK`, or spike `Rep24`? |
| **Proposed `Exp 6D` (`10B-FP5` @ `0.5B`) & `Exp 6E` (`20B-FP0` @ `0.5B`)** | Subsampled **`10B-FP5`** (`19.5%` EU, `5%` FP) and **`20B-FP0`** (`7.75%` EU, `0%` FP, `80.5%` EN `<think>`), plus **`10B-FP0`** if `5%` FP shows `Rep24` drag | Maps the exact **EU representation curve (`27% → 19.5% → 15.5% → 7.75%`)** and isolates **`FinePDFs` `0%` vs. `5–8%` long-doc** at high-reasoning ratios |
| **Proposed `Exp 7A`: Unbalanced (`499M` 34L) vs. Balanced (`250M` 12L) `Silo EU Bridge`** | Identical `10B` mix swapping balanced 12L Bridge vs. full unbalanced (`87%` Big-5) Bridge | **Directly tests whether per-language balance matters:** does Big-5-heavy `[EU → EN <think> → EU]` transfer `/think` `LangOK` to `nl/pl/fi/sv` and Tier-C languages? |
| **Proposed `Exp 7B`: `FinePDFs` Tail-Only (Tier-B/C 22–29L) vs. Uniform 34L vs. `0%`** | Restricts `FinePDFs` strictly to the smaller EU languages that have `< 3M` tokens in `Silo EU Bridge` (avoiding wasting `FinePDFs` tokens on Big-5 langs that already have `435M` Bridge) | Tests if **tail-targeted `FinePDFs`** captures the Tier-C `FLORES+`/`Bouquet` & `WMT24++` benefits at `~2–3%` share with minimal `Rep24`/`BFCL` drag |
| **Proposed `Exp 7C`: `0%` EU SFT Anchor (`LR 2e-5`)** | Pure EN version of `20B-FP0` (`0%` `EuroMS`, `0%` Bridge, `0%` `FinePDFs`) | Quantifies the true zero-EU baseline at `LR 2e-5` (testing how much EU forgetting is prevented by low LR alone vs. EU SFT data) |

### 6.2 Scaling Up (`2.0B` Full-Suite Comparison → `10B–20B` With Intermediate Checkpoints)

1. **Harvest Pending `Exp 4A–4D` (Long-Context + `RULER 4k→131k`), `Exp 5A/5B` (LR), `Exp 6A–6C`, and `Exp 1D/1E`:** Lock LC filtering, peak LR, and initial `4B` vs. `24B`-ratio signals.
2. **Run `0.5B` Decision Pilots (`Exp 6D/6E`, `Exp 7A/7B/7C`):** Resolve `10B` vs. `20B` ratios, `FinePDFs` (`0%` vs. `5–8%` uniform vs. tail-only), and balanced vs. unbalanced EU Bridge in ~`3` hours each.
3. **Run `2.0B` Top-2 Comparison on the Full Prelude Eval Suite:** Compare the leading `10B`-ratio vs. `20B`-ratio candidate (or single-stage vs. two-stage `1.5B + 0.5B` mini-anneal) across the complete suite (`FLORES+`/`Bouquet` 35L, `WMT24++` 15L, `OELLM-Hallucination` 10L def+think, `SimpleQA` 9L, `EUROPA` 36L def+think, `Belebele` 29L, `MultiBLiMP` 28L, `Global-MMLU` 16L, `MMLU-ProX-Lite`, `PolyMath`, `IFBench`, `Multi-IF` 5L, `BFCL`, `HumanEval+`, `LiveCodeBench v6`, `AIME25`, `GPQA Diamond`, `MMLU-Pro`, `RULER 4k→131k`, `HELMET`).
4. **Scale to `10B` or `20B` (Strictly `<= 2.0×`, Saving Checkpoints Every `2B` Tokens):** Because reasoning gains (`AIME25`, `GPQA`, `LiveCodeBench`, `PolyMath`) and subtle multilingual forgetting only separate cleanly at multi-billion-token scale, saving intermediate checkpoints (`2B / 4B / 6B / 10B / 14B / 20B`) directly measures the volume-vs.-retention curve — and leaves the door open to either stop at `10B`, complete `20B`, or apply a `2B` Stage-2 anneal + clean low-beta Stage-2 DPO.
