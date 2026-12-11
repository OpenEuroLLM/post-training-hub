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
> **Provisional Long-Context Note:** The `4–5%` `synth-long-context` slices and `0–8%` long-doc `FinePDFs EU34` slices below may be adjusted once **`Exp 4A–4D` (`65k` packing + `RULER 4k→131k`)** finish and show how strongly synthetic EN long-context transfers and whether long native EU prose helps or adds repetition.

---

### 5.2 Mix A — Balanced Anchor Mix (Option A Ratios, `2.0B` → Max Maintainable Volume)

**Design philosophy:** Balanced allocation across English reasoning (`42%`), English `/no_think` instruct & tool-use (`20%`), 33L European instruction (`16.5%`), cross-lingual `EU → EN <think> → EU` steering (`7.5%`), multi-turn IF (`6%`), long-context (`5%`), and light long-doc native EU prose (`3%`).

| Dataset | Language / Domain | Supervision Mode | Share | Unique Pool (`1.0×`) | Max Mix @ `1.0×` | **`2.0B`** *(strict `1.0×`)* | **`4.0B`** *(`<=2.0×`)* | **`5.0B`** *(`<=2.5×`)* | **`6.0B` Rebalanced** *(`<=2.4×`)* |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`Silo-SFT-v1 EN` (no-Rep24)** | EN · STEM/Code/IF | EN `<think>` | `21.0%` | `12.60B` | `60.0B` | `420M` (`0.03×`) | `840M` (`0.07×`) | `1.05B` (`0.08×`) | `24.0%` (`1.44B`, `0.11×`) |
| **`Dolci-Think-SFT EN` (MT-enr.)** | EN · Math/Sci/MT | EN `<think>` | `21.0%` | `6.00B` | `28.6B` | `420M` (`0.07×`) | `840M` (`0.14×`) | `1.05B` (`0.18×`) | `24.0%` (`1.44B`, `0.24×`) |
| **`Dolci-Instruct EN` (`tool_use`)** | EN · Instruct/Tools | EN `/no_think` | `20.0%` | `1.01B` | `5.03B` | `400M` (`0.40×`) | `800M` (`0.80×`) | `1.00B` (`1.00×`) | `17.0%` (`1.02B`, `1.01×`) |
| **`EuroMultiSynth 33L`** *(bind #1)* | 33 EU · Instruct | EU `/no_think` | `16.5%` | `328.1M` | **`1.99B`** | `330M` (`1.00×`) | `660M` (`2.01×`) | `825M` (`2.51×`) | `11.0%` (`660M`, `2.01×`) |
| **`Silo EU Bridge`** *(bind #3)* | 12–34 EU · Reasoning | **`EU→EN <think>→EU`** | **`7.5%`** | `250M` bal. / `499M` all | **`3.33B` / `6.66B`** | `150M` (`0.60×` bal.) | `300M` (`0.60×` all) | `375M` (`0.75×` all) | `7.0%` (`420M`, `0.84×` all) |
| **`SmolTalk2 MT-IF`** *(bind #2)* | EN · Multi-Turn IF | EN `<think>` (MT-IF) | `6.0%` | `125.0M` | **`2.08B`** | `120M` (`0.96×`) | `240M` (`1.92×`) | `300M` (`2.40×`) | `5.0%` (`300M`, `2.40×`) |
| **`synth-long-context` (`<=65k`)** | EN · Long Context | EN `/no_think` (LC) | `5.0%` | `2.00B+` | `40.0B` | `100M` (`0.05×`) | `200M` (`0.10×`) | `250M` (`0.13×`) | `7.0%` (`420M`, `0.21×`) |
| **`FinePDFs EU34` (`4k–32k+`)** | 34 EU · Long Prose | Native EU Prose | **`3.0%`** | Unbounded | Unbounded | `60M` (`1.0×`) | `120M` (`1.0×`) | `150M` (`1.0×`) | `5.0%` (`300M`, `1.0×`) |
| **`model-identity` (36L)** | 36L · Identity | 36L `/no_think` | `~0.04%` | `0.78M` | — | `0.8M` (`1×`) | `1.6M` (`2×`) | `2.3M` (`3×`) | `2.3M` (`3×`) |
| **TOTAL MIX** | **All 35 Languages** | **All Modes** | **`100.0%`** | **`~22.3B + FinePDFs`** | **`1.99B` (`1×`)** | **`2.00B`** | **`4.00B`** | **`5.00B`** | **`6.00B`** |

**Mix A Summary Rollup:**
- **Maximum maintainable token volume:** **`1.99B` at strict `1.0×` zero-repeat**; **`4.0B` at `<= 2.0×`**; **`5.0B` at `<= 2.5×`** (reaching `1.0×` on `r03` `Dolci-EN`); and **`6.0B`** via a mild rebalance keeping every source **`<= 2.4×`** while supplying `2.88B` `<think>` tokens.
- **Language representation:** **`73.0%` EN / `27.0%` Non-EN EU (34L)** (`1.46B` EN / `0.54B` EU at `2.0B`, averaging `~15.9M` tok per EU language; `19.5%` uniform 33–34L + `7.5%` 12–34L Bridge). At `6.0B` rebalanced: **`77.0%` EN / `23.0%` Non-EN EU** (`1.38B` EU, `~40.6M`/EU lang).
- **Supervision & reasoning breakdown:**
  - **Total `<think>`: `55.5%`** = `42.0%` EN STEM/Code/Math `<think>` + `6.0%` EN MT-IF `<think>` + **`7.5%` `EU → EN <think> → EU` Bridge** *(at `6.0B`: `60.0%` total `<think>` = `48%` EN STEM/Code/Math + `5%` MT-IF + `7%` EU Bridge)*.
  - **Total `/no_think`: `41.5%`** = `20.0%` EN Instruct/Tool-Use + `5.0%` EN Long-Context + `16.5%` EU 33L Instruct *(at `6.0B`: `35.0%` = `17%` + `7%` + `11%`)*.
  - **Native EU Long-Doc Prose: `3.0%`** *(at `6.0B`: `5.0%`)*.

---

### 5.3 Mix B — Full Corpus-Proportional Mix (`2.0B` 1/12th Sample & `24.0B` Full Scale)

**Design philosophy:** Reflects the natural proportions of our full vetted corpus (`2:1` `Silo-2C : Dolci-Think` reasoning share, `72%` EN `<think>`), allowing a **`2.0B`** 1/12th-scale test before deciding whether to scale all the way to **`24.0B`** tokens.

| Dataset | Language / Domain | Supervision Mode | Share | Unique Pool (`1.0×`) | Max Mix @ `1.0×` | **`2.0B` Sample** *(1/12th scale)* | **`6.25B`** *(strict `1.0×`)* | **`24.0B` Full-Corpus** *(`<=3.84×` max)* |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **`Silo-SFT-v1 EN` (no-Rep24)** | EN · STEM/Code/IF | EN `<think>` | **`48.0%`** | `12.60B` | `26.25B` | `960M` (`0.08×`) | `3.00B` (`0.24×`) | `11.52B` (`0.91×`) |
| **`Dolci-Think-SFT EN` (MT-enr.)** | EN · Math/Sci/MT | EN `<think>` | **`24.0%`** | `6.00B` | `25.00B` | `480M` (`0.08×`) | `1.50B` (`0.25×`) | `5.76B` (`0.96×`) |
| **`FinePDFs EU34` (`4k–32k+`)** | 34 EU · Long Prose | Native EU Prose | **`8.0%`** | Unbounded | Unbounded | `160M` (`1.0×`) | `500M` (`1.0×`) | `1.92B` (`1.0×`) |
| **`Dolci-Instruct EN` (`tool_use`)** | EN · Instruct/Tools | EN `/no_think` | `6.0%` | `1.01B` *(r03)* / `1.5B` | `16.8B` | `120M` (`0.12×`) | `375M` (`0.37×`) | `1.44B` (`1.43×` r03 / `0.96×` HF) |
| **`EuroMultiSynth 33L`** *(bind #2)* | 33 EU · Instruct | EU `/no_think` | `4.0%` | `328.1M` | `8.20B` | `80M` (`0.24×`) | `250M` (`0.76×`) | `960M` (`2.93×`) |
| **`Silo EU Bridge`** | 12–34 EU · Reasoning | **`EU→EN <think>→EU`** | `4.0%` | `499M` all | `12.48B` | `80M` (`0.32×` bal.) | `250M` (`0.50×` all) | `960M` (`1.92×` all) |
| **`synth-long-context` (`<=65k`)** | EN · Long Context | EN `/no_think` (LC) | `4.0%` | `2.00B+` | `50.0B` | `80M` (`0.04×`) | `250M` (`0.13×`) | `960M` (`0.48×`) |
| **`SmolTalk2 MT-IF`** *(bind #1)* | EN · Multi-Turn IF | EN `<think>` (MT-IF) | `2.0%` | `125.0M` | **`6.25B`** | `40M` (`0.32×`) | `125M` (`1.00×`) | `480M` (`3.84×`) |
| **`model-identity` (36L)** | 36L · Identity | 36L `/no_think` | `~0.02%` | `0.78M` | — | `0.8M` (`1×`) | `1.6M` (`2×`) | `4.7M` (`6×`) |
| **TOTAL MIX** | **All 35 Languages** | **All Modes** | **`100.0%`** | **`~22.3B + FinePDFs`** | **`6.25B` (`1×`)** | **`2.00B`** | **`6.25B`** | **`24.00B`** |

**Mix B Summary Rollup:**
- **Maximum maintainable token volume:** **`6.25B` at strict `1.0×` zero-repeat**; scales to **`24.0B` full-corpus** (`91%` of `Silo-2C` + `96%` of `Dolci-Think` @ `<= 1.0×`, `2.93×` `EuroMS`, `3.84×` `SmolTalk2`).
- **Language representation:** **`84.0%` EN / `16.0%` Non-EN EU (34L)** (`1.68B` EN / `0.32B` EU at `2.0B`, `~9.4M`/EU lang; `20.16B` EN / `3.84B` EU at `24.0B`, `~113M`/EU lang). Half of the EU share (`8.0%`) is native long-doc prose rather than assistant dialogue.
- **Supervision & reasoning breakdown:**
  - **Total `<think>`: `78.0%`** = `72.0%` EN STEM/Code/Math `<think>` + `2.0%` EN MT-IF `<think>` + **`4.0%` `EU → EN <think> → EU` Bridge**.
  - **Total `/no_think`: `14.0%`** = `6.0%` EN Instruct/Tool-Use + `4.0%` EN Long-Context + `4.0%` EU 33L Instruct.
  - **Native EU Long-Doc Prose: `8.0%`**.
- **What `2.0B` tests:** Whether heavy EN `<think>` (`72%`) translates into materially stronger `AIME25`/`GPQA`/`LiveCodeBench` — or whether reducing `Dolci-EN` (`6%`), `EuroMS` (`4%`), `Silo EU Bridge` (`4%`), and `SmolTalk2` (`2%`) hurts `BFCL`, `Multi-IF T3`, `/think` `LangOK`, or `EUROPA` repetition.

---

### 5.4 Mix C — Third `2.0B` Candidate to Consider: Zero-`FinePDFs` High-Reasoning Anti-Drift Mix

**Why consider a 3rd mix at `2.0B`?** Mix A (`3%` `FinePDFs`, `42%` EN `<think>`, `7.5%` EU Bridge) and Mix B (`8%` `FinePDFs`, `72%` EN `<think>`, `4%` EU Bridge) both include native prose replay. **Mix C** directly tests two open questions in one clean point:
1. Does **`0%` `FinePDFs`** (pure assistant-distribution SFT) avoid repetition/BFCL trade-offs without hurting generative European quality (`WMT24++`, `EUROPA`, `Global-MMLU`)?
2. Does raising **`Silo EU Bridge` to `10%`** (`200M` tok) while tilting EN `<think>` slightly toward **`Dolci-Think` (`28%` vs. `22%` `Silo-2C`)** lift `AIME25`/`GPQA` while pushing `/think` `LangOK` above `90%` directly in SFT?

| Dataset | Language / Domain | Supervision Mode | Share | Unique Pool (`1.0×`) | Max Mix @ `1.0×` | **`2.0B`** *(strict `1.0×`)* | **`4.17B`** *(`<=2.0×`)* |
|---|---|---|---:|---:|---:|---:|---:|
| **`Dolci-Think-SFT EN` (MT-enr.)** | EN · Math/Sci/MT | EN `<think>` | **`28.0%`** | `6.00B` | `21.4B` | `560M` (`0.09×`) | `1.17B` (`0.19×`) |
| **`Silo-SFT-v1 EN` (no-Rep24)** | EN · STEM/Code/IF | EN `<think>` | **`22.0%`** | `12.60B` | `57.3B` | `440M` (`0.03×`) | `917M` (`0.07×`) |
| **`EuroMultiSynth 33L`** *(bind #2)* | 33 EU · Instruct | EU `/no_think` | `15.0%` | `328.1M` | `2.19B` | `300M` (`0.91×`) | `625M` (`1.91×`) |
| **`Dolci-Instruct EN` (`tool_use`)** | EN · Instruct/Tools | EN `/no_think` | `14.0%` | `1.01B` | `7.18B` | `280M` (`0.28×`) | `583M` (`0.58×`) |
| **`Silo EU Bridge`** *(bind #3)* | 12–34 EU · Reasoning | **`EU→EN <think>→EU`** | **`10.0%`** | `250M` bal. / `499M` all | **`2.50B` / `4.99B`** | `200M` (`0.80×` bal.) | `417M` (`0.84×` all) |
| **`SmolTalk2 MT-IF`** *(bind #1)* | EN · Multi-Turn IF | EN `<think>` (MT-IF) | `6.0%` | `125.0M` | **`2.08B`** | `120M` (`0.96×`) | `250M` (`2.00×`) |
| **`synth-long-context` (`<=65k`)** | EN · Long Context | EN `/no_think` (LC) | `5.0%` | `2.00B+` | `40.0B` | `100M` (`0.05×`) | `208M` (`0.10×`) |
| **`FinePDFs EU34`** | — | **Excluded (`0%`)** | **`0.0%`** | — | — | `0M` | `0M` |
| **`model-identity` (36L)** | 36L · Identity | 36L `/no_think` | `~0.04%` | `0.78M` | — | `0.8M` (`1×`) | `1.6M` (`2×`) |
| **TOTAL MIX** | **All 35 Languages** | **All Modes** | **`100.0%`** | **`~22.3B`** | **`2.08B` (`1×`)** | **`2.00B`** | **`4.17B`** |

**Mix C Summary Rollup:**
- **Maximum maintainable token volume:** **`2.08B` at strict `1.0×` zero-repeat**; **`4.17B` at `<= 2.0×`** (`<= 0.84×` on full `Silo EU Bridge` and `0.58×` on `Dolci-EN`).
- **Language representation:** **`75.0%` EN / `25.0%` Non-EN EU (34L)** (`1.50B` EN / `0.50B` EU at `2.0B`, `100%` assistant dialogues, `0%` raw prose).
- **Supervision & reasoning breakdown:**
  - **Total `<think>`: `66.0%`** = `50.0%` EN STEM/Code/Math `<think>` (`28%` `Dolci-Think` + `22%` `Silo-2C`) + `6.0%` EN MT-IF `<think>` + **`10.0%` `EU → EN <think> → EU` Bridge**.
  - **Total `/no_think`: `34.0%`** = `14.0%` EN Instruct/Tool-Use + `5.0%` EN Long-Context + `15.0%` EU 33L Instruct.
  - **Native EU Prose: `0.0%`**.

---

### 5.5 Side-by-Side Comparison of Candidate Mixes

| Dimension | **Mix A: Balanced Anchor** | **Mix B: Full Corpus-Proportional** | **Mix C: Zero-`FinePDFs` High-Reasoning Anti-Drift** |
|---|---|---|---|
| **Strict `1.0×` Max Volume** | **`1.99B`** (`4.0B` @ `<=2.0×`, `5.0B` @ `<=2.5×`, `6.0B` rebalanced `<=2.4×`) | **`6.25B`** (`24.0B` full-corpus @ `<=3.84×` max) | **`2.08B`** (`4.17B` @ `<=2.0×`) |
| **Language Split (`EN / Non-EN EU`)** | **`73.0% / 27.0%`** *(at `6B`: `77% / 23%`)* | **`84.0% / 16.0%`** | **`75.0% / 25.0%`** |
| **Total `<think>` Share** | **`55.5%`** | **`78.0%`** | **`66.0%`** |
| ↳ EN STEM/Code/Math `<think>` (`Silo / Dolci`) | `42.0%` (`21% / 21%`) | **`72.0%`** (`48% / 24%`) | `50.0%` (`22% / 28%`) |
| ↳ EN Multi-Turn IF `<think>` (`SmolTalk2`) | **`6.0%`** | `2.0%` | **`6.0%`** |
| ↳ **`EU → EN <think> → EU` Bridge (`Silo EU`)** | `7.5%` | `4.0%` | **`10.0%`** |
| **Total `/no_think` Share** | **`41.5%`** | `14.0%` | `34.0%` |
| ↳ EN Instruct/Tool-Use (`Dolci-EN`) | **`20.0%`** | `6.0%` | `14.0%` |
| ↳ Non-EN EU 33L Instruct (`EuroMS`) | **`16.5%`** | `4.0%` | `15.0%` |
| ↳ EN Long-Context (`synth-long-context`) | `5.0%` | `4.0%` | `5.0%` |
| **Native EU Long-Doc Prose (`FinePDFs 4k–32k+`)** | **`3.0%`** *(light LC+EU prose)* | **`8.0%`** *(heavier prose anchor)* | **`0.0%`** *(pure assistant SFT)* |
| **Primary Hypothesis** | Balanced all-round profile (`BFCL`, `Multi-IF`, EU 33L, `/think` compliance, light long-doc EU prose) | Maximum STEM/code/math reasoning scale; tests full-corpus ratios at 1/12th cost | Avoids `FinePDFs` repetition/BFCL risk while leaning into `Dolci-Think` reasoning + `10%` EU Bridge |
| **Main Risk / Trade-Off** | `42%` EN `<think>` may leave some `AIME25`/`GPQA` upside on the table vs. `Mix B`/`C` | Low `Dolci-EN`/`EuroMS`/`SmolTalk2` may dilute `BFCL`, `Multi-IF`, EU tone, `/think` `LangOK`; `8%` `FinePDFs` may raise `Rep24` | `0%` native EU prose may keep `FLORES+` bpb `~0.02` higher than `Mix A`/`B` and adds no non-EN long documents |

### 5.6 Scaling Architecture & Optional Matched-Scale Controls

- **Two-Stage SFT Scaling Path (`18B` Stage-1 → `2.0B` Stage-2):** If the team wants to utilize the full `18B+` clean reasoning corpus without diluting `EuroMS`, `Dolci-EN`, `Silo EU Bridge`, or `SmolTalk2`, Stage-1 can train on the large reasoning/LC/prose pool (`52% Silo-2C + 26% Dolci-Think + 15% FinePDFs + 7% LC`, `LR 2e-5 → 5e-6`), followed by a `2.0B` Stage-2 anneal (`LR 5e-6 → 5e-7`) on whichever `2.0B` balanced mix (`Mix A` or `Mix C`) performs best.
- **Optional Matched-Scale Controls (to sharpen team comparisons):**
  1. **Matched `0.5B` Legacy SFT Mix Recreations (`LR 2e-5`):** Recreating `Prelude SFT run3` (`80% Propella + 10% Dolci-Think-trans + 10% EuroMS`) and `Marianna SFT v2` (`75.6% INTELLECT-3 + 19.3% AgentTrove + 2.8% SWE-rebench + 2.4% Nemotron-IF`) at exact `0.5B` tokens would give a genuinely scale-matched comparison against prior consortium mixes.
  2. **Near-All-English SFT + RL Steering Control (`0%` EU SFT @ `LR 2e-5`):** Optional experiment testing whether keeping SFT almost purely English and relying on downstream RL/DPO for European language steering is competitive with including EU instruct/bridge data during SFT.

---

## 6. Suggested Next Steps for Team Discussion

1. **Harvest Pending Wave 3/4 Ablations:** Finish `Exp 4A–4D` (`65k` Long-Context + `RULER 4k→131k`) and `Exp 5B`/`5A` (`LR 4e-5` / `1e-5`), then revisit the LC slice and long-doc `FinePDFs` balance if needed.
2. **Decide on Optional Matched `0.5B` Controls:** Decide whether to run `0.5B` matched-scale recreations of the prior `SFT run3` and/or `Marianna v2` mixes at `LR 2e-5` so we have apples-to-apples baselines alongside our clean pilots.
3. **Run `2.0B` Mix Comparison (`Mix A` vs. `Mix B` vs. `Mix C`) on the Full Prelude Eval Suite:** Evaluate the `2.0B` candidates across the complete suite (`FLORES+`/`Bouquet` 35L, `WMT24++` 15L, `OELLM-Hallucination` 10L def+think, `SimpleQA` 9L, `EUROPA` 36L def+think, `Belebele` 29L, `MultiBLiMP` 28L, `Global-MMLU` 16L, `MMLU-ProX-Lite`, `PolyMath`, `IFBench`, `Multi-IF` 5L, `BFCL` nonlive+live, `HumanEval+`, `LiveCodeBench v6`, `AIME25`, `GPQA Diamond`, `MMLU-Pro`, `RULER 4k→131k`, `HELMET`) to reduce reliance on small Canary-only signals.
4. **Scale the Chosen Mix with Intermediate Checkpoints & Clean Stage-2 DPO:** Scale to `4B–6B` (single-stage) or `18B → 2B` (two-stage), saving intermediate checkpoints (`2B / 4B / 6B / ...`) to monitor retention directly as token count grows, followed by clean low-beta Stage-2 DPO.
