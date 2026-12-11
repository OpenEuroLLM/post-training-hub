# Prelude 9B Clean SFT — Pilot Findings, Data Options & Candidate Mixes

*Date: 2026-12-11 · Scope: Working synthesis of 12 `0.5B`-token SFT pilots (`Exp 1A–1C`, `Exp 2A–2E`, `Exp 3A–3D`), prior-checkpoint forgetting analysis, license & contamination checks, vetted clean dataset inventory, and candidate mixes (`Mix A`, `Mix B`, `Mix C`) for team discussion · Companion Ledger: [`prelude_clean_ablation_results.md`](./prelude-clean-ablation-results.md)*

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
   - **`FinePDFs EU34` Native Replay (`Exp 3B`) — Mixed trade-off worth testing directly:** Exact contamination checks confirmed **`0` hits** against `FLORES+` and `Bouquet`, and `Exp 3B` improved `FLORES+` bpb (`0.842 / 0.876`) with a modest `+0.29 chrF++` lift on `WMT24++ en→xx` (`54.95`). However, most of the bpb gain likely reflects re-anchoring raw non-assistant prose perplexity rather than assistant quality; short PDF continuations did not fix `/think` language drift (`78.0%`), increased `EUROPA /think` repetition (`13.8% → 23.8%`), and dipped `BFCL` (`−4.3 pp`) and `SimpleQA` (`−0.69 pp`). One promising middle ground is keeping `FinePDFs` light (`~3%`) and biased to **longer native EU documents (`4k–32k+` tok)** so it also supports multilingual long-context — alongside a **`0%` `FinePDFs` candidate (`Mix C`)** to test dropping it completely.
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
| **5** | **`Silo-SFT-v1 EU Bridge`** *(clean `[EU → EN <think> → EU]`)* | Permissive *(clean subsources)* | **`250M` tok** *(balanced 12L)* / **`499M`** *(all 34L)* | **12–34 Non-EN EU** *(Big-5 heavy raw)* | **`EU → EN <think> → EU`** | Cross-lingual reasoning & target-language switching | Largest observed lift on `/think` `LangOK` (`89.0%` vs. `10.2%` `2B` / `79.8%` `2C`), low `/think` Fabrication (`11.8%`), and highest `WMT24++ en→xx` (`54.99`) in `Exp 3C`. |
| **6** | **`SmolTalk2 MT-IF`** *(Apache-2.0, prefix-split)* | Apache-2.0 | **`125.0M` tok** (`~80k` prefix rows) | English (`en`) | **EN `<think>`** *(multi-turn IF)* | Multi-turn verifiable constraint following | Largest single-variable jump on `Multi-IF EN Turn-3` (`+15.7 pp` to `46.5%` in `Exp 3D`) with `88.6%` `EUROPA /think` and `83.6%` `BFCL`. *(Binding ceiling #2; watch `EUROPA /think` `Rep24` at `2.0B`.)* |
| **7** | **`LumiOpen/synth-long-context-SFT`** *(clean `<=65k`, winning `4A–4D` variant)* | Permissive *(LumiOpen)* | **`~2.00B+` tok** (`112` shards) | English (`en`) | **EN `/no_think`** *(long-context)* | `4k–65k` retrieval, multi-doc QA, summarization | **Provisional:** `Exp 4A–4D` + `RULER 4k→131k` will determine the final filter rules and share. |
| **8** | **`FinePDFs EU34` (Long-Doc Native EU Replay, `4k–32k+` tok)** | ODC-BY / Permissive | **Unbounded (`10B+` tok)** | **34 Non-EN EU** | **Native EU Prose** *(non-chat)* | Long-form native EU web/PDF documents | Zero contamination; improved `FLORES+`/`Bouquet` bpb and nudged `WMT24++ en→xx` (`+0.29`), but short docs added `+10 pp` `Rep24` and dipped `BFCL`/`SimpleQA`. Optional at `0–3%` (biased to `4k–32k+` EU docs for multilingual long-context). |
| **9** | **`openeurollm-model-identity` (Clean 36L)** | OpenEuroLLM | **`0.78M` tok** (`5,329` rows) | **35 EU + EN** | **36L `/no_think`** | OpenEuroLLM brand/cutoff/capability identity | Scrubbed of ChatGPT denials, foreign-script injections, and factual/translation glitches (`~0.04%` of mix). |
| — | **Total Finite Curated Clean Pool** *(Items 1–7 + 9, excl. `FinePDFs`)* | **License-Vetted** | **`~22.31B` tok** (`21.74B` EN + `0.58B` EU) | **`97.4%` EN / `2.6%` EU** | `84.8%` `<think>` / `15.2%` `/no_think` *(raw pool)* | Full STEM, IF, Tool, EU, LC coverage | *(Plus `10B+` unbounded native EU prose from `FinePDFs EU34`.)* |

### 4.2 Sources Deferred / Not Selected for Clean SFT Candidates (`0%`)

| Source | Primary Reasons Not Selected Here | Notes / Context |
|---|---|---|
| **`Propella-Excellent-SFT`** | `29.95%` subsources with unresolved licensing; minimal coverage outside 5 languages (`0.0033%` across 29 EU langs); in `Exp 1C`, higher `EUROPA Rep24` (`24.1%`) and lower `SimpleQA` (`2.50%`), `Multi-IF T3` (`14.2%`), `BFCL` (`71.4%`) | Still showed strong `AIME25` (`36.7%`) and `HumanEval+` (`78.0%`), which we aim to recover cleanly via `Dolci-Think` + `Silo-EN (no-Rep24)`. |
| **`SYNTHETIC-2` / `smol_magpie_ultra` / `Aya`** | Unresolved or non-commercial (`CC-BY-NC`) licensing | Filtered out cleanly from `Silo-EN` and `Dolci-Think`. |
| **Raw `Dolci-Think-SFT-translated` (`filter_pass=False`)** | High share of looping/truncated rows (`35.2%`), translator disclaimers, and mid-word script corruption in Greek/Czech | Replaced in clean candidates by `Silo-SFT-v1 EU Bridge` (`Exp 3C`) + clean 33L `EuroMultiSynth` (`Exp 1B`). |
| **`EuroMultiSynth` Georgian (`ka`) & Irish (`ga`) raw** | Non-release byte-fallback (`ka`, `12.14%` of raw EU tokens) and low-quality synthetic text (`ga`) | Removed in the clean 33L variant (`Exp 1B`). |

---

## 5. Candidate Data Mixes (`2.0B` Scale & Maximum Maintainable Volumes)

### 5.1 High-Quality Datasets Used Across the Candidate Mixes

All three candidate mixes below draw solely from the 9 vetted datasets in Section 4.1:
- **EN Reasoning (`<think>`):** `Silo-SFT-v1 EN (no-Rep24)` [`12.60B`] · `Dolci-Think-SFT EN` [`6.00B`, incl. `128M` MT] · `SmolTalk2 MT-IF` [`125M`, binding #2]
- **EN `/no_think` & Long-Context:** `Dolci-Instruct-SFT EN (dolci_tool_use)` [`1.01B` r03 / `~1.5B` HF] · `LumiOpen/synth-long-context` [`~2.0B+`, pending `Exp 4A–4D`]
- **Non-EN EU (34 Languages):** `EuroMultiSynth 33L` [`328M`, `/no_think`, binding #1] · `Silo-SFT-v1 EU Bridge` [`250M` bal. / `499M` all, `EU → EN <think> → EU`] · `FinePDFs EU34` [`10B+`, `4k–32k+` long native EU prose] · `model-identity 36L` [`0.78M`]

> [!NOTE]
> **Hard Repetition Cap (`<= 2.0×` Max Epochs) & Design Principle:**
> - **No dataset exceeds `2.0×` epochs at full scale:** Repeating post-training data more than `2×` risks overfitting and repetition. Rather than rebalancing mid-way, **each candidate mix below is defined directly by its full-scale proportions under a strict `<= 2.0×` ceiling** (`4.0B` for `Mix A`, `24.0B` for `Mix B`, `4.0B` for `Mix C`), showing the real corpus-size tradeoffs transparently — and then **scaled down proportionally to `2.0B`** (and `0.5B` for rapid pre-scale ablations) using those exact same ratios.
> - **Provisional Long-Context Note:** The `4.5–5.0%` `synth-long-context` slices and `0–10%` long-doc `FinePDFs EU34` slices below may shift once **`Exp 4A–4D` (`65k` packing + `RULER 4k→131k`)** finish.

---

### 5.2 Mix A — Balanced Anchor (`4.0B` Full Scale @ `<= 2.0×` → Scaled Down to `2.0B`)

**Design philosophy:** Prioritizes balanced multilingual, multi-turn IF, tool-use, and reasoning quality. Holding these balanced proportions under the `<= 2.0×` cap sets the natural full-scale volume at **`4.0B` tokens** (leaving most of `Silo-2C` and `Dolci-Think` unused, which is the core tradeoff vs. `Mix B`).

| Dataset | Language / Domain | Supervision Mode | Share *(Fixed)* | Unique Pool (`1.0×`) | **`4.0B` Full Scale** *(hard `<=2.0×`)* | **`2.0B` Scaled Down** *(strict `<=1.0×`)* | **`0.5B` Pre-Scale Pilot** |
|---|---|---|---:|---:|---:|---:|---:|
| **`Silo-SFT-v1 EN` (no-Rep24)** | EN · STEM/Code/IF | EN `<think>` | `21.0%` | `12.60B` | `840M` (`0.07×`) | `420M` (`0.03×`) | `105M` |
| **`Dolci-Think-SFT EN` (MT-enr.)** | EN · Math/Sci/MT | EN `<think>` | `21.0%` | `6.00B` | `840M` (`0.14×`) | `420M` (`0.07×`) | `105M` |
| **`Dolci-Instruct EN` (`tool_use`)** | EN · Instruct/Tools | EN `/no_think` | `20.0%` | `1.01B` | `800M` (`0.79×`) | `400M` (`0.40×`) | `100M` |
| **`EuroMultiSynth 33L`** *(binding #1)* | 33 EU · Instruct | EU `/no_think` | `16.5%` | `328.1M` | `660M` (**`2.00×`**) | `330M` (`1.00×`) | `82.5M` |
| **`Silo EU Bridge`** | 12–34 EU · Reasoning | **`EU→EN <think>→EU`** | `7.5%` | `250M` bal. / `499M` all | `300M` (`0.60×` all) | `150M` (`0.60×` bal.) | `37.5M` |
| **`SmolTalk2 MT-IF`** *(binding #2)* | EN · Multi-Turn IF | EN `<think>` (MT-IF) | `6.0%` | `125.0M` | `240M` (**`1.92×`**) | `120M` (`0.96×`) | `30M` |
| **`synth-long-context` (`<=65k`)** | EN · Long Context | EN `/no_think` (LC) | `5.0%` | `2.00B+` | `200M` (`0.10×`) | `100M` (`0.05×`) | `25M` |
| **`FinePDFs EU34` (`4k–32k+`)** | 34 EU · Long Prose | Native EU Prose | `3.0%` | Unbounded | `120M` (`1.00×`) | `60M` (`1.00×`) | `15M` |
| **`model-identity` (36L)** | 36L · Identity | 36L `/no_think` | `~0.04%` | `0.78M` | `1.6M` (`2.00×`) | `0.8M` (`1.00×`) | `0.8M` |
| **TOTAL MIX** | **All 35 Languages** | **All Modes** | **`100.0%`** | **`~22.3B + FinePDFs`** | **`4.00B`** *(max `2.00×`)* | **`2.00B`** *(max `1.00×`)* | **`0.50B`** |

**Mix A Summary Rollup (Identical Ratios at `4.0B`, `2.0B`, and `0.5B`):**
- **Language representation:** **`73.0%` EN / `27.0%` Non-EN EU (34L)** (`1.08B` EU at `4.0B`, `0.54B` EU at `2.0B` = `~15.9M` tok/EU lang; `19.5%` uniform 33–34L + `7.5%` 12–34L Bridge).
- **Supervision & reasoning breakdown:**
  - **Total `<think>`: `55.5%`** = `42.0%` EN STEM/Code/Math `<think>` (`21%` Silo + `21%` Dolci-Think) + `6.0%` EN MT-IF `<think>` + **`7.5%` `EU → EN <think> → EU` Bridge**.
  - **Total `/no_think`: `41.5%`** = `20.0%` EN Instruct/Tool-Use + `5.0%` EN Long-Context + `16.5%` EU 33L Instruct.
  - **Native EU Long-Doc Prose: `3.0%`**.
- **Core full-scale tradeoff:** Strongest EU/IF/tool balance with zero source above `2.0×`, but total training volume is capped at **`4.0B`** (consuming only `7%` of `Silo-2C` and `14%` of `Dolci-Think`).

---

### 5.3 Mix B — Full-Corpus Max Scale (`24.0B` Full Scale @ `<= 2.0×` → Scaled Down to `2.0B`)

**Design philosophy:** Uses virtually our entire clean reasoning corpus (`92%` of `Silo-2C`, `98%` of `Dolci-Think`, `1.08B` LC) in a single **`24.0B`** stage without exceeding **`2.0×` epochs** on any dataset. Because our curated non-EN EU pool is only `~0.58B` balanced (`0.83B` raw) and `SmolTalk2 MT-IF` is `125M`, respecting `<= 2.0×` at `24.0B` forces their shares down (`2.5%` `EuroMS`, `3.0%` `Silo EU Bridge`, `1.0%` `SmolTalk2`) and leans on `10%` `FinePDFs` for EU volume. Scaling these exact proportions down to **`2.0B`** (and **`0.5B`**) lets us test that full-scale tradeoff directly before committing to `24.0B`.

| Dataset | Language / Domain | Supervision Mode | Share *(Fixed)* | Unique Pool (`1.0×`) | **`24.0B` Full Scale** *(hard `<=1.92×`)* | **`2.0B` Scaled Down** *(1/12th sample)* | **`0.5B` Pre-Scale Pilot** |
|---|---|---|---:|---:|---:|---:|---:|
| **`Silo-SFT-v1 EN` (no-Rep24)** | EN · STEM/Code/IF | EN `<think>` | **`48.5%`** | `12.60B` | `11.64B` (`0.92×`) | `970M` (`0.08×`) | `242.5M` |
| **`Dolci-Think-SFT EN` (MT-enr.)** | EN · Math/Sci/MT | EN `<think>` | **`24.5%`** | `6.00B` | `5.88B` (`0.98×`) | `490M` (`0.08×`) | `122.5M` |
| **`FinePDFs EU34` (`4k–32k+`)** | 34 EU · Long Prose | Native EU Prose | **`10.0%`** | Unbounded | `2.40B` (`1.00×`) | `200M` (`1.00×`) | `50M` |
| **`Dolci-Instruct EN` (`tool_use`)** | EN · Instruct/Tools | EN `/no_think` | `6.0%` | `1.01B` *(r03)* / `1.5B` | `1.44B` (`1.43×` r03 / `0.96×` HF) | `120M` (`0.12×`) | `30M` |
| **`synth-long-context` (`<=65k`)** | EN · Long Context | EN `/no_think` (LC) | `4.5%` | `2.00B+` | `1.08B` (`0.54×`) | `90M` (`0.05×`) | `22.5M` |
| **`Silo EU Bridge`** | 12–34 EU · Reasoning | **`EU→EN <think>→EU`** | `3.0%` | `499M` all | `720M` (`1.44×` all) | `60M` (`0.24×` bal.) | `15M` |
| **`EuroMultiSynth 33L`** *(binding #2)* | 33 EU · Instruct | EU `/no_think` | `2.5%` | `328.1M` | `600M` (**`1.83×`**) | `50M` (`0.15×`) | `12.5M` |
| **`SmolTalk2 MT-IF`** *(binding #1)* | EN · Multi-Turn IF | EN `<think>` (MT-IF) | `1.0%` | `125.0M` | `240M` (**`1.92×`**) | `20M` (`0.16×`) | `5M` |
| **`model-identity` (36L)** | 36L · Identity | 36L `/no_think` | `~0.01%` | `0.78M` | `1.6M` (`2.00×`) | `0.8M` (`1.00×`) | `0.8M` |
| **TOTAL MIX** | **All 35 Languages** | **All Modes** | **`100.0%`** | **`~22.3B + FinePDFs`** | **`24.00B`** *(max `1.92×`)* | **`2.00B`** *(max `0.16×`)* | **`0.50B`** |

**Mix B Summary Rollup (Identical Ratios at `24.0B`, `2.0B`, and `0.5B`):**
- **Language representation:** **`84.5%` EN / `15.5%` Non-EN EU (34L)** (`3.72B` EU at `24.0B`, `0.31B` EU at `2.0B` = `~9.1M` tok/EU lang). Nearly two-thirds of the EU volume (`10.0%` of `15.5%`) is native long-doc prose rather than assistant dialogue (`5.5%` dialogue).
- **Supervision & reasoning breakdown:**
  - **Total `<think>`: `77.0%`** = `73.0%` EN STEM/Code/Math `<think>` (`48.5%` Silo + `24.5%` Dolci-Think) + `1.0%` EN MT-IF `<think>` + **`3.0%` `EU → EN <think> → EU` Bridge**.
  - **Total `/no_think`: `13.0%`** = `6.0%` EN Instruct/Tool-Use + `4.5%` EN Long-Context + `2.5%` EU 33L Instruct.
  - **Native EU Long-Doc Prose: `10.0%`**.
- **Core full-scale tradeoff:** Unlocks `17.5B` clean EN reasoning tokens with nothing above `1.92×`, **but** exposes the bottleneck of our `0.58B` curated EU pool — low `EuroMS` (`2.5%`), `Silo EU Bridge` (`3.0%`), `Dolci-EN` (`6.0%`), and `SmolTalk2` (`1.0%`) may dilute `BFCL`, `Multi-IF`, and `/think` `LangOK`, while `10%` `FinePDFs` may raise repetition.

---

### 5.4 Mix C — Zero-`FinePDFs` High-Reasoning Anti-Drift (`4.0B` Full Scale @ `<= 2.0×` → Scaled Down to `2.0B`)

**Why consider a 3rd mix?** Both `Mix A` (`3%`) and `Mix B` (`10%`) include native prose replay (`FinePDFs`). **Mix C** tests a pure assistant-only SFT (`0%` `FinePDFs`) at the same `4.0B` (`<= 2.0×`) full-scale ceiling as `Mix A`, raising **`Silo EU Bridge` to `10%`** (targeting `90%+` `/think` `LangOK`) and tilting EN `<think>` heavier toward **`Dolci-Think` (`28%` vs. `22%` `Silo-2C`)**.

| Dataset | Language / Domain | Supervision Mode | Share *(Fixed)* | Unique Pool (`1.0×`) | **`4.0B` Full Scale** *(hard `<=1.92×`)* | **`2.0B` Scaled Down** *(strict `<=0.96×`)* | **`0.5B` Pre-Scale Pilot** |
|---|---|---|---:|---:|---:|---:|---:|
| **`Dolci-Think-SFT EN` (MT-enr.)** | EN · Math/Sci/MT | EN `<think>` | **`28.0%`** | `6.00B` | `1.12B` (`0.19×`) | `560M` (`0.09×`) | `140M` |
| **`Silo-SFT-v1 EN` (no-Rep24)** | EN · STEM/Code/IF | EN `<think>` | **`22.0%`** | `12.60B` | `880M` (`0.07×`) | `440M` (`0.03×`) | `110M` |
| **`EuroMultiSynth 33L`** *(binding #2)* | 33 EU · Instruct | EU `/no_think` | `15.0%` | `328.1M` | `600M` (**`1.83×`**) | `300M` (`0.91×`) | `75M` |
| **`Dolci-Instruct EN` (`tool_use`)** | EN · Instruct/Tools | EN `/no_think` | `14.0%` | `1.01B` | `560M` (`0.56×`) | `280M` (`0.28×`) | `70M` |
| **`Silo EU Bridge`** | 12–34 EU · Reasoning | **`EU→EN <think>→EU`** | **`10.0%`** | `250M` bal. / `499M` all | `400M` (`0.80×` all) | `200M` (`0.80×` bal.) | `50M` |
| **`SmolTalk2 MT-IF`** *(binding #1)* | EN · Multi-Turn IF | EN `<think>` (MT-IF) | `6.0%` | `125.0M` | `240M` (**`1.92×`**) | `120M` (`0.96×`) | `30M` |
| **`synth-long-context` (`<=65k`)** | EN · Long Context | EN `/no_think` (LC) | `5.0%` | `2.00B+` | `200M` (`0.10×`) | `100M` (`0.05×`) | `25M` |
| **`FinePDFs EU34`** | — | **Excluded (`0%`)** | **`0.0%`** | — | `0M` | `0M` | `0M` |
| **`model-identity` (36L)** | 36L · Identity | 36L `/no_think` | `~0.04%` | `0.78M` | `1.6M` (`2.00×`) | `0.8M` (`1.00×`) | `0.8M` |
| **TOTAL MIX** | **All 35 Languages** | **All Modes** | **`100.0%`** | **`~22.3B`** | **`4.00B`** *(max `1.92×`)* | **`2.00B`** *(max `0.96×`)* | **`0.50B`** |

**Mix C Summary Rollup (Identical Ratios at `4.0B`, `2.0B`, and `0.5B`):**
- **Language representation:** **`75.0%` EN / `25.0%` Non-EN EU (34L)** (`1.00B` EU at `4.0B`, `0.50B` EU at `2.0B`; `100%` assistant dialogues, `0%` raw prose).
- **Supervision & reasoning breakdown:**
  - **Total `<think>`: `66.0%`** = `50.0%` EN STEM/Code/Math `<think>` (`28%` `Dolci-Think` + `22%` `Silo-2C`) + `6.0%` EN MT-IF `<think>` + **`10.0%` `EU → EN <think> → EU` Bridge**.
  - **Total `/no_think`: `34.0%`** = `14.0%` EN Instruct/Tool-Use + `5.0%` EN Long-Context + `15.0%` EU 33L Instruct.
  - **Native EU Prose: `0.0%`**.
- **Core full-scale tradeoff:** Eliminates `FinePDFs` repetition/BFCL drag and leans harder into `Dolci-Think` + `/think` EU compliance, **but** shares `Mix A`'s `4.0B` ceiling and provides `0%` non-EN long-document prose.

---

### 5.5 Side-by-Side Summary: Full-Scale Tradeoffs (All Strictly `<= 2.0×`) Scaled Down to `2.0B`

| Dimension | **Mix A: Balanced Anchor** | **Mix B: Full-Corpus Max Scale** | **Mix C: Zero-`FinePDFs` High-Reasoning Anti-Drift** |
|---|---|---|---|
| **Full-Scale Volume (`<= 2.0×` Cap)** | **`4.0B`** *(max `2.00×` on `EuroMS`)* | **`24.0B`** *(max `1.92×` on `SmolTalk2`)* | **`4.0B`** *(max `1.92×` on `SmolTalk2`)* |
| **Scaled-Down Evaluation Size** | **`2.0B`** *(max `1.00×`)* · `0.5B` pilot | **`2.0B`** *(1/12th sample)* · `0.5B` pilot | **`2.0B`** *(max `0.96×`)* · `0.5B` pilot |
| **Language Split (`EN / Non-EN EU`)** | **`73.0% / 27.0%`** | **`84.5% / 15.5%`** | **`75.0% / 25.0%`** |
| **Total `<think>` Share** | **`55.5%`** | **`77.0%`** | **`66.0%`** |
| ↳ EN STEM/Code/Math `<think>` (`Silo / Dolci`) | `42.0%` (`21.0% / 21.0%`) | **`73.0%`** (`48.5% / 24.5%`) | `50.0%` (`22.0% / 28.0%`) |
| ↳ EN Multi-Turn IF `<think>` (`SmolTalk2`) | **`6.0%`** | `1.0%` | **`6.0%`** |
| ↳ **`EU → EN <think> → EU` Bridge (`Silo EU`)** | `7.5%` | `3.0%` | **`10.0%`** |
| **Total `/no_think` Share** | **`41.5%`** | `13.0%` | `34.0%` |
| ↳ EN Instruct/Tool-Use (`Dolci-EN`) | **`20.0%`** | `6.0%` | `14.0%` |
| ↳ Non-EN EU 33L Instruct (`EuroMS`) | **`16.5%`** | `2.5%` | `15.0%` |
| ↳ EN Long-Context (`synth-long-context`) | `5.0%` | `4.5%` | `5.0%` |
| **Native EU Long-Doc Prose (`FinePDFs 4k–32k+`)** | **`3.0%`** *(light LC+EU prose)* | **`10.0%`** *(heavy prose anchor)* | **`0.0%`** *(pure assistant SFT)* |
| **Primary Advantage** | Strongest EU/IF/tool balance at `<=2×` | Consumes `92–98%` of full clean reasoning corpus (`17.5B` EN `<think>`) | Pure assistant SFT (`0%` prose); strongest `Dolci-Think` + `10%` EU Bridge |
| **Core Tradeoff / Risk** | Caps at `4.0B` (`7–14%` of EN `<think>` pool used) | Curated EU dialogue drops to `5.5%` and `SmolTalk2` to `1.0%`; `10%` `FinePDFs` may raise `Rep24` | Caps at `4.0B`; no native EU long-doc prose |

### 5.6 Scaling Architecture & Pre-Scale `0.5B` Pilots / Matched-Scale Controls

- **Pre-Scale `0.5B` Pilots of Final Mixes (`Exp 6A / 6B / 6C`) Before `2.0B`:** Running `Mix A`, `Mix B`, and `Mix C` at `0.5B` tokens (`LR 2e-5`) first gives a fast sanity check on how all ingredients interact together (especially `EUROPA /think` repetition, `/think` `LangOK`, `Multi-IF T3`, and `BFCL`) before investing full `2.0B` + full-suite eval budgets.
- **Matched `0.5B` Legacy Reference Mix Recreations (`Exp 1D / 1E`, `LR 2e-5`):** Recreating `Prelude SFT run3` (`80% Propella + 10% Dolci-Think-trans + 10% EuroMS`) and `Marianna SFT v2` (`75.6% INTELLECT-3 + 19.3% AgentTrove + 2.8% SWE-rebench + 2.4% Nemotron-IF`) at exact `0.5B` tokens provides a genuinely scale-matched baseline alongside our clean pilots.
- **Two-Stage SFT Scaling Path (`18B` Stage-1 → `2.0B` Stage-2, Strictly `<= 1.0×`):** If the team wants to utilize the full `18B+` clean reasoning corpus without repeating small EU/IF datasets at all, Stage-1 can train on the large reasoning/LC/prose pool (`52% Silo-2C + 26% Dolci-Think + 15% FinePDFs + 7% LC`, `<= 1.0×` everywhere, `LR 2e-5 → 5e-6`), followed by a `2.0B` Stage-2 anneal (`LR 5e-6 → 5e-7`) on whichever `2.0B` balanced mix (`Mix A` or `Mix C`, `1.0×`) performs best.
- **Near-All-English SFT + RL Steering Control (`0%` EU SFT @ `LR 2e-5`):** Optional experiment testing whether keeping SFT almost purely English and relying on downstream RL/DPO for European language steering is competitive with including EU instruct/bridge data during SFT.

---

## 6. Suggested Next Steps for Team Discussion

1. **Harvest Pending Wave 3/4 Ablations (`Exp 4A–4D` LC + `Exp 5A/5B` LR):** Finalize LC filter rules, long-doc `FinePDFs` role, and peak LR.
2. **Run `0.5B` Pre-Scale Final Mix Pilots (`Mix A / B / C`) + Matched `0.5B` Reference Controls (`Prelude SFT run3`, `Marianna SFT v2`):** Validate combined-mix interactions and establish apples-to-apples reference baselines before `2.0B` runs.
3. **Run `2.0B` Mix Comparison on the Full Prelude Eval Suite:** Evaluate the leading `2.0B` candidates across the entire evaluation suite (`FLORES+`/`Bouquet` 35L, `WMT24++` 15L, `OELLM-Hallucination` 10L def+think, `SimpleQA` 9L, `EUROPA` 36L def+think, `Belebele` 29L, `MultiBLiMP` 28L, `Global-MMLU` 16L, `MMLU-ProX-Lite`, `PolyMath`, `IFBench`, `Multi-IF` 5L, `BFCL` nonlive+live, `HumanEval+`, `LiveCodeBench v6`, `AIME25`, `GPQA Diamond`, `MMLU-Pro`, `RULER 4k→131k`, `HELMET`).
4. **Scale the Chosen Mix (`<= 2.0×` Cap) with Intermediate Checkpoints & Clean Stage-2 DPO:** Scale to `4B–6B` (single-stage) or `18B → 2B` (two-stage), saving intermediate checkpoints (`2B / 4B / 6B / ...`) to track retention directly as token count grows, followed by clean low-beta Stage-2 DPO.
