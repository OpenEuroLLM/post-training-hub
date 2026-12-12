# Prelude 9B Clean Post-Training — Ablation Results & Experiment Ledger

*Last Updated: 2026-12-12 · Scope: `0.5B`-token controlled SFT ablations on `prelude-base (256k)` (**`30/30` pilots complete, incl. `Exp 6I` exact Stage-1 Final Mix**), dataset cleaning & pipeline verification, `RULER 4k→131k` long-context generalization, and visual per-language evaluation heatmaps · Companion Reports: **Live Stage-1 Training Curves & Checkpoint Trajectory** ([`docs/weekend-training-plan.md#4-live-full-scale-stage-1-training--checkpoint-evaluation-trajectory`](weekend-training-plan.md#4-live-full-scale-stage-1-training--checkpoint-evaluation-trajectory)), **Comprehensive Evaluation Report** (`prelude-9b-eval-report.pdf`), & **Clean SFT Mix Decision Proposal** (`prelude-clean-sft-mix-decision.pdf`).*

---

## 1. Executive Summary & Methodological Framing

> [!IMPORTANT]
> **How to Read These Results (Scale & Eval Noise Caveats):**
> 1. **Small-scale diagnostic pilots (`0.5B` tokens @ `LR 2e-5`):** These pilots train on `75×–100×` fewer tokens than earlier full-scale consortium runs (`Marianna SFT v2` at `37.7B`, `Prelude SFT run3 / DPO-AD` at `50.0B`). Comparisons against full-scale checkpoints are shown for orientation only; matched `0.5B` recreations of `Prelude SFT run3` (`Exp 1D`) and `Marianna SFT v2` (`Exp 1E`) provide apples-to-apples controls (see **§4.3 Full-Mix Breakout**).
> 2. **Single-seed runs & generative eval variance:** Each pilot is a single run (`1` seed). Minor `1–4 pp` differences on hard or small-N generative benchmarks — especially **`AIME25` (`n=30`)**, **`GPQA Diamond` (`n=198`, single pass rather than `avg@8`)**, `HumanEval+` (`n=164`), `OELLM-Hallucination` Known Recall (`n=80`), and `SimpleQA` EU-8 — should be treated as indicative only. We focus on large, systematic shifts and reproducible dataset/pipeline findings.

### Key Pipeline & Cleaning Fixes Validated Before Pilot Training
1. **Tool-use template fix (`dolci_tool_use`):** Caught a `transform: null` bug in the prior `r03` YAML where `6.55%` of rows (`~127k` tool-use dialogues) silently collapsed to 7-token empty targets (`<think>\n\n</think>\n\n<|im_end|>`). Restoring `transform: dolci_tool_use` verified `1,465/1,466` tool rows clean and lifted `BFCL` to **`81.4–84.1%`** across clean pilots.
2. **Stale EOS stop-token cleanup (`151645` `' Уточ'`):** Audited 27 `openeurollm/*prelude*` repositories and confirmed stale Qwen3 token IDs (`151643`/`151645`) entered during the 256k context-extension export. Opened upstream fixes on [`openeurollm/prelude-base` (PR #9)](https://huggingface.co/openeurollm/prelude-base/discussions/9) and [`openeurollm/prelude-long` (PR #1)](https://huggingface.co/openeurollm/prelude-long/discussions/1), and enforced clean metadata (`bos=1`, `eos=[4]`, `BF16`, `use_cache=true`) on every pilot checkpoint.
3. **Reproducible CPU dataset cleaning:** Scrubbed `47,762` defective rows from `EuroMultiSynth` (Georgian byte-fallback `ka`, garbled Irish `ga`, alien-script injections), `281,716` rows from `Silo-SFT-v1 EN` (CJK/Cyrillic leaks, malformed `<think>`, `SYNTHETIC-2`), `136,174` rows from `Dolci-Think-SFT EN` (`SYNTHETIC-2`, `Olmo Identity`, `52k` CJK `<think>` leaks, `Aya`), and `179` defective rows from `openeurollm-model-identity`. Also flagged `8.64%` verbatim RULER-template overlap and `17.45%` `asst > 8k` verbatim document echoes in `LumiOpen/synth-long-context-SFT` for controlled ablation (`Exp 4A–4D`). *(Policy note: Llama-derived datasets are strictly excluded due to the viral Llama license; `CC-BY-SA` and proprietary-teacher slices remain open consortium policy questions and are evaluated primarily on EU coverage and data quality.)*

---

## 2. Research Questions We Set Out to Answer & What the Evidence Shows

*With 20+ controlled `0.5B`-token pilots across 7 experiment families, the table below maps each core post-training question to the exact ablation pair that tested it and what the evidence suggests so far. All conclusions are scoped to this `0.5B`-token, single-seed pilot setting on `prelude-base (256k)` and should be re-verified when scaling to `10B–47B` tokens.*

| # | Question We Sought to Answer | Controlled Comparison | Status | What Our Results Suggest |
|---:|---|---|---|---|
| **Q1** | **Learning Rate:** What LR preserves `prelude-base` EU priors without underfitting instruction following? | `Exp 5A` (`1e-5`) vs. `Exp 2C` (`2e-5`) vs. `Exp 5B` (`4e-5`) + historical `8e-5` curve | **Supported (`0.5B`)** | **`LR 2e-5` is the best trade-off in this setting** *(re-check at larger token budgets)*. `1e-5` collapses `Multi-IF T3` (`30.8% → 13.2%`) and triples `SimpleQA` abstention (`11.5%`); `4e-5` erodes EU priors (`FLORES+ +0.017`, `Tier-C +0.023`, `EUROPA −4.5 pp`); historical `8e-5` caused `58–67%` of 2-epoch forgetting and `100%` of EU recall collapse before `0.42 ep`. |
| **Q2** | **Data Cleaning & Template Fixes:** Does scrubbing dataset defects (`ka/ga`, alien scripts, `SYNTHETIC-2`, CJK `<think>`) and fixing `dolci_tool_use` pay off? | `Exp 1B` (`clean`) vs. `Exp 1A` (`raw`); clean pilots vs. `Exp 1D` (`Prelude run3 @ 0.5B`) & `Exp 1E` (`Marianna v2 @ 0.5B`) | **Supported (`0.5B`)** | **Yes — consistent gains in this setting.** Cleaning `EuroMultiSynth` (`1B` vs. `1A`) cut `EUROPA Rep24` (`10.2% → 7.0%`), fixed the Irish `gle_Latn` bpb spike (`−0.076`), lifted Greek `Global-MMLU` (`+0.65 pp`), and raised `IFBench` (`21.3%`). Fixing `dolci_tool_use` unlocked `81.4–84.1%` `BFCL`. Against matched `0.5B` legacy controls, `Exp 2C` beats `Exp 1D` (`run3`) by `2×` `Multi-IF T3` (`30.8%` vs. `15.6%`) & `4.4×` lower `SimpleQA` abstention (`3.1%` vs. `13.8%`), and beats `Exp 1E` (`Marianna v2`) by `+31.0 pp` `EUROPA /no_think` (`87.7%` vs. `56.7%`), `+1.21 chrF++` `WMT24++`, `+9.1 pp` `HE+`, and `9.3×` lower `SimpleQA` abstention (`3.1%` vs. `28.9%`). |
| **Q3** | **Reasoning Backbone & `Rep24` Filtering:** Which open-teacher `<think>` backbone works best, and should we drop `Rep24 >= 3` rows? | `Exp 2A` (`Silo Rep24<3`) vs. `Exp 2B` (`Dolci-Think`) vs. `Exp 2C` (`Silo no-Rep24`) vs. `Exp 2D/2E` (`50/50` blend) | **Supported (`0.5B`)** | **Blending `Silo-EN (no-Rep24)` + `Dolci-Think MT` works best in this setting, without clipping `Rep24 >= 3` in SFT.** Relaxing `Rep24` (`2C` vs. `2A`) gained `+5.4 pp` `EUROPA` (`87.7%`), `+3.0 pp` `HE+` & `GPQA`, and `#1 BFCL` (`84.1%`). Pure `Dolci-Think` (`2B`) boosts `AIME25` (`34.2%`) & `GPQA` (`29.3%`) but collapses `/think` `LangOK` to `10.2%`. Blending (`2E`) keeps `33.3%` `AIME25`, `#1 SimpleQA` (`4.38%`), `78.8%` Known Recall, and `9.6%` `Rep24`. |
| **Q4** | **Why did `Propella` (`Exp 1C`) score `0.837` on `FLORES+` bpb despite having `0` rows in 7 EU languages?** | `Exp 1C` (`Propella @ 2e-5`) vs. `Exp 1C-strip` (`<think>`-stripped) + gradient telemetry | **Supported (`0.5B`)** | **Confirmed `<think>` starvation of chat/IF + low-drift MT/prose distribution.** Stripping `<think>` (`Exp 1C-strip`) recovered `+8.5 pp` `Multi-IF T3` (`14.2% → 22.7%`), `+3.1 pp` `EUROPA` (`85.1%`), `+0.45` `WMT` (`57.78`), and `+0.81 pp` `SimpleQA` (`3.31%/1.6% Abst`) while barely moving `FLORES+` (`0.840`), **but** collapsed STEM (`AIME25 36.7% → 6.7%`, `HE+ 78.0% → 69.5%`). Confirms our dual-mode clean SFT mix (`<think>` + `/no_think`) gets both worlds. |
| **Q5** | **`/think` Language Drift:** Can a small EU reasoning bridge prevent `/think` from collapsing into English answers on EU queries? | `Exp 3C` (`+6% Silo EU Bridge`) vs. `Exp 2B` (`10.2%`) & `Exp 2C` (`79.8%`); combined `Exp 6B` | **Supported (`0.5B`)** | **Yes — strong effect in this setting.** Adding `6%` clean `[EU → EN <think> → EU]` bridge (`3C`) lifted `/think` `LangOK` to **`89.0%`** (`84–94%` across all 10 EU languages), cut `/think` fabrication to `11.8%`, and raised `WMT en→xx` (`54.99`). In the combined `Exp 6B` mix, `/think` `LangOK` reached **`92.6%`** (`19.5%` Fab / `75.0%` Known). |
| **Q6** | **Multi-Turn Instruction Following (`Multi-IF`):** Can `SmolTalk2` multi-turn IF lift `Multi-IF` without hurting EU retention? | `Exp 3D` (`+7% SmolTalk2 MT-IF`) vs. `Exp 2C`; combined `Exp 6B` | **Supported (`0.5B`)** | **Yes — largest single capability jump (`+15.7 pp`) in this setting, with a repetition trade-off.** `Exp 3D` jumped `Multi-IF T3` from `30.8% → 46.5%` and hit `#1 EUROPA /think` (`88.6%`) while keeping `BFCL 83.6%` & `FLORES+ 0.860`, but raised `Rep24` (`13.8% → 27.3%`). Capping its share in `Exp 6B` held `Rep24` at `14.0%` with `MIF-T3 36.2%`. |
| **Q7** | **EU Chat Share (`25%` vs. `40%`):** Does increasing `/no_think` `EuroMultiSynth` from `25%` to `40%` improve EU retention? | `Exp 3A` (`40% EuroMS`) vs. `Exp 2C` (`25% EuroMS`) | **Supported (`0.5B`)** | **Not in this `0.5B` setting — diminishing returns above `~25–30%`.** `Exp 3A` did not improve `FLORES+` (`0.865` vs. `0.861`) or `WMT` (`57.57` vs. `57.73`), while dropping `Multi-IF T3` (`30.8% → 21.4%`) and `/think` `LangOK` (`79.8% → 70.6%`). |
| **Q8** | **Native EU Prose Replay (`FinePDFs EU34`):** Does mixing `5–10%` native EU prose preserve EU quality without eval contamination or chat/length regressions? | `Exp 3B` (`+5%`), `Exp 6B` (`+10%`), paired `Exp 6D–6H` (`0%` vs. `5–10%`), and `Exp 7D/7E` (`15%` FR vs. MT stress) | **Supported (`0.5B`, Complete)** | **In this `0.5B` setting, `5–7%` `FinePDFs` (`6D`, `6G`) beats `0%` (`6H`, `6F`) across both pairs** on `FLORES+` (`−15` to `−25 mbpb`), `Bouquet` (`−21` to `−22 mbpb`), `WMT` (`+0.12` to `+0.26`), `SimpleQA` (`+0.81` to `+0.87 pp`), and `IFBench` (`+0.6` to `+3.7 pp`), while holding **`Multi-IF T3` equal (`6D 40.0%` vs `6H 40.1%`; `6G 37.2%` vs `6F 35.9%`)** with zero `Rep24` penalty (`9.8%` on `6G` vs. `16.2%` on `6F`) and `0` eval contamination. Both `15%` single-language stress tests (`7D` FR: `EUROPA 84.1/95.5`, `MIF 35.5%`, `HE+ 81.7%`; `7E` MT: `FLORES+ 0.845/0.877`, `WMT 57.82`, `EUROPA 75.3/90.9`, `MIF 36.0%`, `AIME25 35.8%`) show no collapse. **Length nuance:** adds a modest open-ended `Hallucination` truncation tail (`3.3–5.3%` vs. `2.3–3.3%` at `0%` FP), motivating **`~5.2%` `FinePDFs` in Stage-1 + `0%` in Stage-2 cooldown**. |
| **Q9** | **`65k` Long-Context SFT (`synth-long-context`):** Does `5%` LC at `65k` preserve `131k` retrieval, and do RULER overlap (`Flag #1`), verbatim echoes (`Flag #2`), or `idk` MCQ help or hurt? | `Exp 4A` (`clean`), `4B` (`+Flag #1`), `4C` (`+Flag #2`), `4D` (`+idk`) vs. `Exp 2C` (`0% LC`) + `RULER 4k→131k` | **Complete (`5/5` RULER Done)** | **Textbook causal validation of cleaning:** `Exp 4A` (clean, zero RULER overlap) beats `Exp 2C` (`0%` LC) at every length (`65k: 76.2%` vs. `72.9%` `+3.3 pp`; `131k: 67.1%` vs. `65.4%` `+1.7 pp`, `+7.5 pp` above Base `59.6%`) with big real QA gains (`HotpotQA +8.0/+6.0 pp`, `SQuAD +11.2/+5.3 pp`). **`Exp 4D` (`+idk`)** matches `4A` on macro (`65k 75.6%`, `131k 67.3%`) with higher `SQuAD` (`41.2%/41.0%`) & `BFCL` (`83.9%`) but lower `HotpotQA` (`−3 pp`) & `IFBench` (`12.7%` vs. `18.7%`). **`Exp 4B` (`+Flag #1`)** inflates synthetic NIAH/CWE (`131k 71.6%`) while hurting real `65k` QA (`−3.0/−2.7 pp`), `IFBench` (`−6.0 pp`), & `BFCL` (`−2.1 pp`). **`Exp 4C` (`+Flag #2`)** trails `4A` at `65k` (`75.7%`) while costing `−3.1 pp` `BFCL` & killing `EUROPA /think`. `4A` is locked in Stage-1. |
| **Q10** | **Full-Scale Mix Proportions (`<= 2.0×` Epoch Cap):** Which scale-matched ratio (`10B`, `23–25B Max 1×`, `43.5–47B Max 2×`) wins before committing multi-node compute? | `Exp 6B` (`25B FP10`) + `Exp 6D–6H` (`10B FP5/FP0`, `23B FP0`, `43.5B FP0`, `47B FP7`) | **Complete (`6/6`)** | **`6D` (`10B FP5`), `6H` (`10B FP0`), `6E` (`23B FP0`), and `6G` (`47B FP7`) all clear core gates** (`6D`: `FLORES+ 0.838`, `WMT 58.09`, `SQA 3.19%/5.4%`, `MIF-T3 40.0%`; `6H`: `EUROPA 84.1/96.3`, `MIF-T3 40.1%`, `AIME25 33.8%`; `6G`: `FLORES+ 0.835`, `EUROPA /think 96.5%`, `Rep24 9.8%`, `IFB 19.7%`; `6E`: `MIF-T3 39.6%`, `AIME25 34.2%`). Guides our 3 orthogonal weekend full-scale options (`docs/weekend-training-plan.md`), with Option 1 (`23.07B` Stage-1 `FP5` + `0%`-FP Stage-2) currently materializing. |

---

## 3. Experiment Campaign Matrix (`0.5B`-Token Pilots)

*All pilots train from `prelude-base (256k)` for `500M` tokens (`LR 2e-5` cosine → `2e-6`, `32k` pack unless `65k` LC/Mix noted).*

| Wave | Arm | Composition / Experimental Variable | Status | Headline Signal |
|---|---|---|---|---|
| **W1** | **`Exp 1A` (`r03-raw`)** | `71.4%` Dolci-EN + `28.6%` raw EuroMS (`ka/ga`/script glitches) + `dolci_tool_use` | **Complete** | Validates `LR 2e-5` retention (`76.2%` Known EU Recall, `57.98` WMT, `82.4%` BFCL) |
| **W1** | **`Exp 1B` (`r03-clean`)** | `75.0%` Dolci-EN + `25.0%` cleaned 33L EuroMS (`3.79M`/lang) + `dolci_tool_use` | **Complete** | Beats `1A`: `EUROPA Rep24` `10.2% → 7.0%`, Irish `gle_Latn` bpb `−0.076`, `IFBench` `21.3%` |
| **W1** | **`Exp 1C` (`Propella @ 2e-5`)** | `100%` stratified `Propella-Excellent-SFT` *(legacy diagnostic control)* | **Complete** | Strong `AIME25` (`36.7%`) & `HE+` (`78.0%`), but `Rep24 24.1%`, `SQA 2.50%`, `MIF-T3 14.2%`, `BFCL 71.4%` |
| **W1** | **`Exp 1C-strip` (`Propella no-think`)** | `100%` `Propella-Excellent-SFT` with `<think>` stripped *(tests Q4 low-drift theory)* | **Complete** | `FLORES+ 0.840`, `WMT 57.78`, `SQA 3.31%/1.6%`, `EUROPA 85.1%`, `MIF-T3 22.7%` (`+8.5 pp` vs `1C`), `AIME25 6.7%` |
| **W1** | **`Exp 1D` (`ref-prelude-run3`)** | **Matched `0.5B` control:** `80%` Propella + `10%` raw Dolci-Think-trans + `10%` raw EuroMS | **Complete** | `FLORES+ 0.853`, `HE+ 77.4%`, **but** `MIF-T3 15.6%` (`0.5×` `2C`), `SQA Abst 13.8%` (`4.4×` `2C`), `EUROPA 80.4% (17.6% Rep24)` |
| **W1** | **`Exp 1E` (`ref-marianna-v2`)** | **Matched `0.5B` control:** `75.6%` INTELLECT-3 + `19.3%` AgentTrove + `2.8%` SWE + `2.4%` Nemotron-IF | **Complete** | Low-drift `FLORES+` (`0.834`), **but** worst `WMT` (`56.52`, FAIL), `EUROPA /no_think` collapses to `56.7%` (`24.7% Rep24`), `SQA Abst 28.9%` (`9.3×` `2C`), `HE+ 67.1%` |
| **W2** | **`Exp 2A` (`Silo-EN clean`)** | `40%` clean `Silo-EN` (`Rep24<3`) + `35%` Dolci-EN + `25%` clean EuroMS | **Complete** | Strong `BFCL` (`83.2%`) & lower `Fab` (`71.4%`), but `Rep24<3` clipped STEM traces |
| **W2** | **`Exp 2B` (`Dolci-Think EN`)** | `40%` clean `Dolci-Think EN` + `35%` Dolci-EN + `25%` clean EuroMS | **Complete** | High `AIME25` (`34.2%`), `GPQA` (`29.3%`), `MIF-T3` (`35.4%`), but **`10.2%` `/think` `LangOK`** (drift) |
| **W2** | **`Exp 2C` (`Silo-EN no-Rep24`)** | Same as `2A`, relaxing `Rep24 >= 3` (`SYNTHETIC-2` still removed) | **Complete** | Beats `2A`: `+5.4 pp` `EUROPA` (`87.7%`), `+3.0 pp` `HE+` & `GPQA`, `#1` `BFCL` (`84.1%`) & `Belebele` (`82.0%`) |
| **W2** | **`Exp 2D` (`Silo-2A + Dolci-MT`)** | `20%` `Silo-2A` + `20%` multi-turn-enriched `Dolci-Think` + `35%` Dolci-EN + `25%` EuroMS | **Complete** | Strong blend (`78.7%` `HE+`, `83.3%` `BFCL`, `99.2%` `/no_think` LangOK) |
| **W2+** | **`Exp 2E` (`Silo-2C + Dolci-MT`)** | `20%` `Silo-2C (no-Rep24)` + `20%` `Dolci-Think MT` + `35%` Dolci-EN + `25%` EuroMS | **Complete** | Retains `33.3%` `AIME25`, `4.38%` `SQA`, `78.8%` Known, lowest thinking `Rep24` (`9.6%`) |
| **W3** | **`Exp 3A` (`40% EU share`)** | `Exp 2C` shifted to `35% <think> / 25% Dolci-EN / 40% clean EuroMS` | **Complete** | High Known (`78.8%`), but dipped `Multi-IF T3` (`21.4%`) and `/think` `LangOK` (`70.6%`) |
| **W3** | **`Exp 3B` (`+5% FinePDFs EU34`)** | `Exp 2C` + `5%` short/med native `FinePDFs` EU34 prose (`29.2M` tok) | **Complete** | Best `FLORES+` (`0.842/0.876`) & `WMT` (`58.01`), `0` contamination; `+10 pp` `Rep24` (`23.8%`), `BFCL −4.3 pp` |
| **W3** | **`Exp 3C` (`+6% Silo EU Bridge`)** | `Exp 2C` + `6%` `[EU → EN <think> → EU]` bridge across 12 EU languages | **Complete** | **#1 `/think` `LangOK` (`89.0%`, `84–94%` all 10L)**, lowest `/think` `Fab` (`11.8%`), `#1` `WMT en→xx` (`54.99`) |
| **W3** | **`Exp 3D` (`+7% SmolTalk2 MT-IF`)** | `Exp 2C` + `7%` prefix-split Apache-2.0 `SmolTalk2` multi-turn IF (`<think>`) | **Complete** | **#1 `Multi-IF T3` (`46.5%`, `+15.7 pp`!)**, `88.6%` `EUROPA /think`, `83.6%` `BFCL`; watch `Rep24` (`27.3%`) |
| **W3** | **`Exp 4A–4D` (`65k` Long-Context)** | `95% Exp 2C + 5% synth-long-context` (`65k` pack): Clean (`4A`), +RULER overlap (`4B`), +`asst>8k` echoes (`4C`), +`idk` MCQ (`4D`) | **Canary + BFCL Done** | All preserve `FLORES+`/`WMT`; `4D` leads `BFCL` (`83.9%`) & `LangOK` (`99.6%`); `4B` bloats length; `4C` suppresses EUROPA `<think>`; **`RULER 4k→131k` running** |
| **W4** | **`Exp 5A / 5B` (`LR` Sweep)** | `Exp 2C` mix at `LR 1e-5` (`5A`) and `LR 4e-5` (`5B`) vs. `2e-5` baseline | **Complete** | **`LR 2e-5` best in this `0.5B` setting:** `1e-5` collapses `MIF-T3` (`13.2%`), `4e-5` degrades EU bpb (`+0.023` Tier-C) & `EUROPA` (`−4.5 pp`) |
| **W6** | **`Exp 6B` (`25B-ratio +10% FP`)** | Pre-scale `0.5B` test (`65k`, `<=2×`): `25B` max-1× mix w/ `10%` `FinePDFs` EU34 | **Complete** | **`#1 FLORES+` (`0.834/0.864`)**, **`#1 /think LangOK` (`92.6%`)**, `MIF-T3 36.2%`, `Rep24 14.0%`, **but** `SQA 2.25% (13.2%)`, `EUROPA 81.9%`, `<think>` `2.4×` |
| **W6** | **`Exp 6D–6G` (`10B FP5`, `23B FP0`, `43.5B FP0`, `47B FP7`)** | Pre-scale `0.5B` tests (`65k`, `<=2×` cap) | **Complete** | `6D` hits `MIF-T3 40.0%`, `WMT 58.09`, `SQA 3.19%/5.4%`; `6G` hits `EUROPA /think 96.5%`, `Rep24 9.8%`, `IFB 19.7%`; `6E` hits `AIME25 34.2%`, `MIF-T3 39.6%` |
| **W6** | **`Exp 6H` (`10B · 0% FP`)** | Paired `0%`-`FinePDFs` control for `6D` (`10B` ratio — Option 2 partner mix) | **Complete** | `FLORES+ 0.854`, `EUROPA 84.1/96.3 (14.5%)`, `MIF-T3 40.1%`, `HE+ 79.3%`, `AIME25 33.8%` |
| **W6** | **`Exp 6I` (`Stage-1 Final Mix`)** | **Exact `0.5B` pilot of live `23.1B` Stage-1 mix** (`<= 0.96×` EN, `1.8×` EU/IF, `5.2%` `FinePDFs` EU34 incl. `ekk_Latn`, `4.34%` `4A` `65k` LC) | **Running (`g47`, `66291`)** | Apples-to-apples `0.5B` check of the exact Option 1 full-scale Stage-1 mix (ETA ~22:30 EET) |
| **W7** | **`Exp 7D` (`15%` French `FinePDFs`)** | High-resource single-lang `FinePDFs` stress test | **Complete** | `FLORES+ 0.844`, `EUROPA 84.1/95.5 (11.8%)`, `MIF-T3 35.5%`, `HE+ 81.7%`; FR `Halu` mean `2,163 ch` (`6.7%` trunc) |
| **W7** | **`Exp 7E` (`15%` Maltese `FinePDFs`)** | Low-resource Tier-C single-lang `FinePDFs` stress test | **Complete** | `FLORES+ 0.845/0.877`, `WMT 57.82`, `EUROPA 75.3/90.9 (15.2%)`, `MIF-T3 36.0%`, `AIME25 35.8%`, `trunc 4.7%` |

---

## 4. Core Scorecard Across All 29 Completed `0.5B` Pilots

### 4.1 Visual Overview: Multilingual Retention, Knowledge, IF, Code, Reasoning, Repetition & Language Drift

![Prelude 9B Clean Post-Training Core Ablation Scorecard](../figures/clean-ablation-scorecard.png)

![Prelude 9B Clean Post-Training Reasoning, Repetition, Tool-Use & Hallucination Deep-Dive](../figures/clean-ablation-reasoning-hygiene.png)

### 4.2 Reference Anchors (Full-Scale Runs Shown for Context Only — Not Scale-Matched)

| Reference Checkpoint | `FLORES+` 35L / Tier-C ↓ | `WMT24++` chrF++ ↑ | `SimpleQA` EU-8 ↑ (Abst ↓) | `Halu 10L` Fab ↓ / Known ↑ / Lang ↑ | `EUROPA` Def / Thk (`Rep24`) | `IFBench` / `Multi-IF` T3 | `HumanEval+` / `AIME25` |
|---|---:|---:|---:|---|---|---|---|
| **`Prelude Base (256k)`** *(5-shot)* | `0.829 / 0.886` | `58.99` | `4.44% (0.1%)` | N/A | N/A | N/A | `56.1` / N/A |
| **`Marianna SFT v2`** *(`37.7B`, `LR 2e-5`)* | `0.862 / 0.921` | `57.80` | `4.19% (0.1%)` | `97.7 / 53.8 / 97.0` | `75.4 / 70.9 (31.9%)` | `18.3 / 27.8` | `75.0 / 42.9` |
| **`SFT run3`** *(`50B`, `LR 8e-5`)* | `1.304 / 1.476` | `55.98` | `2.56% (3.3%)` | `72.3 / 16.2 / 95.4` | — | — | — |
| **`Prelude DPO-AD`** *(`50B` SFT + DPO)* | `1.397 / 1.563` | `49.40` | `0.56% (35.3%)` | `8.2 / 18.8 / 96.2` | `90.5 / 88.7 (5.6%)` | `20.0 / 41.1` | `65.2* / 31.7` |
| **`Gemma-4-12B-it`** *(external peer)* | — | `61.30` | `6.19% (14.2%)` | `19.1 / 60.0 / 99.6` | `99.1 / 98.8 (16.1%)` | `63.3 / 76.1` | `96.3 / 72.5` |

### 4.3 Full-Mix Breakout: Base, Prior Consortium Mixes & Our Three Proposed Weekend Options (`0.5B` Apples-to-Apples)

*Focused side-by-side comparison isolating `Prelude Base (256k)`, the **three prior consortium full mixes** recreated at `0.5B` tokens (`Exp 1A` Legacy `r03`, `Exp 1D` `Prelude SFT run3`, `Exp 1E` `Marianna SFT v2`), and our **three proposed full-scale weekend options** (`Option 1 / Exp 6I` exact Stage-1 Final Mix, `Option 2 / Exp 6H` exact `mix-10b-fp0.yaml`, and `Option 3 / Exp 6G` exact `mix-47b-max2x-fp7.yaml`). Exploratory intermediate mix ablations (`Exp 1B`, `6B`, `6D`, `6E`, `6F`) remain in §4.4 and §4.5.*

![Full-Mix Apples-to-Apples Breakout: Core Retention, Translation, IF & STEM](../figures/clean-ablation-fullmix-core.png)

![Full-Mix Apples-to-Apples Breakout: EU Chat, Repetition, Language Compliance & Calibration](../figures/clean-ablation-fullmix-hygiene.png)

| Group / Full-Mix Arm (`0.5B` @ `LR 2e-5`) | `FLORES+` 35L / Tier-C ↓ | `WMT24++` chrF++ ↑ (`en→xx`) | `SimpleQA` EU-8 ↑ (Abst ↓) | `Halu 10L` (`/no_think`) Fab↓ / Kwn↑ / Lng↑ | `Halu 10L` **`/think` LngOK ↑** | `EUROPA 35L` Def / Thk (`Rep24`) | `IFBench` / `MIF-T3` ↑ | `HE+` / `AIME25` ↑ | `BFCL` ↑ |
|---|---:|---:|---:|---|---:|---|---|---|---:|
| *— Pretraining Anchor —* | | | | | | | | | |
| **`Prelude Base (256k)`** *(5-shot)* | `0.829 / 0.886` | `58.99` (`55.66`) | `4.44% (0.1%)` | N/A | N/A | N/A | N/A | `56.1` / N/A | N/A |
| *— Prior Consortium Full-Mix Sets (`0.5B` controls) —* | | | | | | | | | |
| **`Exp 1A` (`Legacy r03 raw` · prior ratio study)** | `0.865 / 0.915` | **`57.98`** (`54.73`) | **`4.19%`** `(1.4%)` | `97.7 /` **`76.2`** `/ 98.4` | N/A | `78.8 / — (10.2%)` | `19.0 / 26.8` | `71.3 / 2.1` | `82.4%` |
| **`Exp 1D` (`Prelude SFT run3 ref` · prior `50B`)** | `0.853 / 0.897` | `57.78` (`54.66`) | `3.06% (13.8%)` | **`53.6`** `/ 70.0 / 97.6` | `92.8%` | `82.4 / 91.0 (17.6%)` | `11.3 / 15.6` | `77.4 / 26.3` | `63.7%` |
| **`Exp 1E` (`Marianna SFT v2 ref` · prior `37.7B`)** | **`0.834 / 0.864`** | `56.52` (`53.39`) | `2.12% (28.9%)` | `55.9 / 71.2 /` **`99.4`** | **`96.2%`** | `58.3 / 88.7 (24.7%)` | `16.0 / 30.2` | `67.1 / 33.3` | `71.2%` |
| *— Our Three Proposed Weekend Full-Mix Options (`0.5B` @ `65k` pack, `<= 2×` cap) —* | | | | | | | | | |
| **`Option 1 (Exp 6I)`: Stage-1 Final (`23.1B · 5.2% FP EU34 · 4.3% LC`)** | `0.836 / 0.867` | `57.86` (**`54.94`**) | **`3.62% (4.4%)`** | `79.5 / 73.8 / 97.0` | `89.4%` | `83.9 / 85.0 (12.5%)` | `14.3 / 36.5` | `78.0 / 32.5` | `81.6%` |
| **`Option 2 (Exp 6H)`: EU-Dense `10B` (`0% FP · 14.5% EU · 5.0% LC`)** | `0.854 / 0.894` | `57.83` (`54.68`) | `2.38% (7.7%)` | `79.5 / 73.8 / 97.6` | `94.2%` | **`86.5`** `/ 98.2 (14.5%)` | `17.7 /` **`40.1`** | **`79.3 / 33.8`** | `75.9%` |
| **`Option 3 (Exp 6G)`: Max-`2×` `47B` (`7.5% FP · 2× EN · 4.3% LC`)** | `0.835 / 0.865` | `57.92` (`54.61`) | `3.06% (11.8%)` | `55.0 / 73.8 / 97.8` | `95.0%` | `77.3 /` **`98.6`** `(`**`9.8%`**`)` | **`19.7`** `/ 37.2` | `78.0 / 32.9` | **`82.5%`** |

*\*Note: `EUROPA 35L` reports the macro mean over Prelude's 35 official target languages (excluding out-of-vocabulary Georgian `kat`). All `AIME25` (`8`-epoch avg, `n=240`) and `BFCL non-live` (`n=1,390`) cells are now 100% populated across all 6 full-mix pilots.*

**Key Takeaway (in this `0.5B` setting):** All three proposed options (`Option 1 / Exp 6I`, `Option 2 / Exp 6H`, and `Option 3 / Exp 6G`) decisively beat `Prelude run3` (`Exp 1D`) by **`+20.9 to +24.5 pp` on `Multi-IF T3`**, **`+6.2 to +7.5 pp` on `AIME25`**, **`+12.2 to +18.8 pp` on `BFCL`**, and **`+3.0 to +8.4 pp` on `IFBench`** with lower `Rep24` (`9.8–14.5%` vs. `17.6%`), and beat `Marianna v2` (`Exp 1E`) by **`+1.3 to +1.4 chrF++` on `WMT24++`**, **`+19.0 to +28.2 pp` on `EUROPA 35L /no_think`**, **`+10.9 to +12.2 pp` on `HumanEval+`**, **`+4.7 to +11.3 pp` on `BFCL`**, **`2.4×–6.6×` lower `SimpleQA` abstention**, and **`1.7×–2.5×` lower `EUROPA Rep24`** while matching `AIME25` (`32.5–33.8%` vs. `33.3%`). **`Option 1 (Exp 6I)`** — our exact Stage-1 Final Mix running at `23.1B` right now — delivers the **strongest `SimpleQA` accuracy (`3.62%`, lowest `4.4%` abstention) and highest `WMT24++ en→xx` (`54.94`)** of all three proposed options, with `81.6%` `BFCL`, `78.0%` `HE+`, and `32.5%` `AIME25`.

### 4.4 Complete 30-Pilot Summary Table (`0.5B` Tokens, `LR 2e-5` Unless Noted, `EUROPA 35L` Excl. `kat`)

| Pilot Arm | `FLORES+` 35L / Tier-C ↓ | `WMT24++` chrF++ ↑ (`en→xx`) | `SimpleQA` EU-8 ↑ (Abst ↓) | `Halu 10L` (`/no_think`) Fab↓ / Kwn↑ / Lng↑ | `Halu 10L` **`/think` LngOK ↑** | `EUROPA 35L` Def / Thk (`Rep24`) | `IFBench` / `MIF-T3` ↑ | `HE+` / `AIME25` ↑ | `BFCL` ↑ | `GPQA` ↑ |
|---|---:|---:|---:|---|---:|---|---|---|---:|---:|
| **`Exp 1A` (`r03-raw`)** | `0.865 / 0.915` | `57.98` (`54.73`) | `4.19% (1.4%)` | `97.7 / 76.2 / 98.4` | N/A | `78.8 / — (10.2%)` | `19.0 / 26.8` | `71.3 / 2.1` | `82.4%` | — |
| **`Exp 1B` (`r03-clean`)** | `0.863 / 0.907` | **`58.09`** (`54.77`) | `3.94% (0.9%)` | `95.9 / 73.8 / 98.4` | N/A | `78.6 / — (7.0%)` | **`21.3`** `/ 29.4` | `68.9 / 4.2` | `81.4%` | — |
| **`Exp 1C` (`Propella`)** | `0.837 / 0.867` | `57.33` (`54.45`) | `2.50% (7.2%)` | `86.4 / 73.8 / 97.2` | N/A | `84.4 / — (24.1%)` | `18.0 / 14.2` | `78.0 / 36.7` | `71.4%` | — |
| **`Exp 1C-strip` (`no-thk`)** | `0.840 / 0.872` | `57.78` (`54.68`) | `3.31% (1.6%)` | `95.5 / 68.8 / 97.4` | `97.4%` | `87.4 / 83.1 (19.9%)` | `17.0 / 22.7` | `69.5 / 6.7` | — | — |
| **`Exp 1D` (`run3 ref`)** | `0.853 / 0.897` | `57.78` (`54.66`) | `3.06% (13.8%)` | **`53.6`** `/ 70.0 / 97.6` | `92.8%` | `82.4 /` **`91.0`** `(17.6%)` | `11.3 / 15.6` | `77.4 / 26.3` | `63.7%` | — |
| **`Exp 1E` (`Marianna ref`)** | **`0.834 / 0.864`** | `56.52` (`53.39`) | `2.12% (28.9%)` | `55.9 / 71.2 / 99.4` | **`96.2%`** | `58.3 / 88.7 (24.7%)` | `16.0 / 30.2` | `67.1 / 33.3` | `71.2%` | — |
| **`Exp 2A` (`Silo-EN clean`)** | `0.863 / 0.908` | `57.73` (`54.65`) | `3.31% (9.5%)` | `71.4 / 73.8 / 97.8` | `81.4%` | `84.7 / 84.7 (16.1%)` | `15.3 / 30.8` | `73.2 / 11.7` | `83.2%` | `19.7%` |
| **`Exp 2B` (`Dolci-Think EN`)** | `0.861 / 0.906` | `57.50` (`54.43`) | `3.69% (4.1%)` | `88.6 / 77.5 / 97.4` | **`10.2%`** | `79.7 / 78.8 (11.8%)` | `15.7 / 35.4` | `68.9 /` **`34.2`** | `79.6%` | **`29.3%`** |
| **`Exp 2C` (`Silo no-Rep24`)** | `0.861 / 0.905` | `57.73` (`54.66`) | `3.88% (3.1%)` | `85.9 / 73.8 / 98.0` | `79.8%` | **`89.3`** `/ 88.4 (13.8%)` | `15.7 / 30.8` | `76.2 / 12.1` | **`84.1%`** | `22.7%` |
| **`Exp 2D` (`Silo-2A / MT`)** | `0.860 / 0.903` | `57.61` (`54.42`) | `3.88% (9.6%)` | `84.5 / 75.0 / 99.2` | `81.0%` | `85.6 / 85.6 (12.6%)` | `14.3 / 29.7` | **`78.7`** `/ 19.2` | `83.3%` | `18.2%` |
| **`Exp 2E` (`Silo-2C / MT`)** | `0.863 / 0.909` | `57.53` (`54.37`) | **`4.38%`** `(4.9%)` | `89.5 / 78.8 / 97.6` | `80.8%` | `88.1 / 85.7 (`**`9.6%`**`)` | `14.0 / 31.1` | `74.4 /` **`33.3`** | `77.3%` | `12.6%` |
| **`Exp 3A` (`40% EuroMS`)** | `0.865 / 0.911` | `57.57` (`54.48`) | `3.69% (8.9%)` | `81.8 / 78.8 / 98.0` | `70.6%` | `85.4 / 89.0 (18.7%)` | `14.0 / 21.4` | `78.0 / 6.7` | `82.4%` | — |
| **`Exp 3B` (`+5% FinePDFs`)** | **`0.842 / 0.876`** | `58.01` (`54.95`) | `3.19% (8.6%)` | `80.5 / 75.0 / 98.6` | `78.0%` | `86.9 / 90.8 (23.8%)` | `13.7 / 29.2` | `77.4 / 16.7` | `79.8%` | — |
| **`Exp 3C` (`+6% EU Bridge`)** | `0.861 / 0.907` | `57.96` (**`54.99`**) | `3.88% (9.3%)` | **`66.8`** `/ 72.5 / 97.8` | **`89.0%`** | `88.3 / 88.3 (19.4%)` | `14.3 / 27.3` | `70.7 / 6.7` | `79.4%` | — |
| **`Exp 3D` (`+7% SmolTalk2`)** | `0.860 / 0.905` | `57.63` (`54.35`) | `3.44% (3.8%)` | `84.5 / 76.2 / 98.0` | `76.2%` | `88.4 /` **`91.0`** `(27.3%)` | `16.3 /` **`46.5`** | `76.2 / 13.3` | `83.6%` | — |
| **`Exp 4A` (`65k` LC clean)** | `0.861 / 0.906` | `57.88` (`54.83`) | `2.50% (9.3%)` | `70.9 / 76.2 / 97.0` | `66.8%` | `87.4 / 85.1 (19.2%)` | `18.7 / 27.6` | **`78.7`** `/ —` | `82.5%` | — |
| **`Exp 4B` (`+Flag #1` RULER)** | `0.861 / 0.906` | `57.66` (`54.53`) | `3.06% (12.3%)` | `67.7 / 75.0 / 98.6` | `72.8%` | `85.3 / 85.0 (`**`9.4%`**`)` | `12.7 / 30.0` | `76.8 / —` | `80.4%` | — |
| **`Exp 4C` (`+Flag #2` echoes)** | `0.862 / 0.907` | `58.07` (**`55.05`**) | `3.25% (5.8%)` | `83.6 / 76.2 / 98.0` | `71.6%` | `86.3 / 83.7 (10.7%)` | `14.7 / 32.6` | `75.6 / —` | `79.4%` | — |
| **`Exp 4D` (`+idk` MCQ)** | `0.863 / 0.908` | `57.86` (`54.83`) | `3.06% (8.6%)` | `69.5 / 72.5 /` **`99.6`** | `74.0%` | `87.1 / 85.7 (10.9%)` | `12.7 / 27.9` | `75.0 / —` | `83.9%` | — |
| **`Exp 5A` (`LR 1e-5`)** | `0.850 / 0.890` | `57.72` (`54.73`) | `3.25% (11.5%)` | `67.3 / 76.2 / 98.2` | `70.2%` | `86.6 / 84.8 (9.9%)` | `12.3 / 13.2` | `76.2 / —` | — | — |
| **`Exp 5B` (`LR 4e-5`)** | `0.878 / 0.928` | `57.70` (`54.64`) | `4.31% (3.5%)` | `80.0 / 72.5 / 97.0` | `85.6%` | `85.8 / 84.2 (9.9%)` | `15.0 / 30.2` | `75.6 / —` | — | — |
| **`Exp 6B` (`25B FP10`)** | **`0.834 / 0.864`** | `57.87` (`54.69`) | `2.25% (13.2%)` | `67.3 / 73.8 / 98.0` | `92.6%` | `84.2 / 82.8 (14.0%)` | `12.7 / 36.2` | `77.4 / 33.3` | — | — |
| **`Exp 6D` (`10B FP5`)** | `0.838 / 0.869` | **`58.09`** (`54.99`) | `3.19% (5.4%)` | `77.3 / 73.8 / 97.8` | `90.8%` | `84.4 / 94.1 (14.5%)` | `18.3 / 40.0` | `78.0 / 30.8` | — | — |
| **`Exp 6E` (`23B FP0`)** | `0.852 / 0.889` | `57.58` (`54.34`) | `2.75% (11.5%)` | **`46.4`** `/ 70.0 / 97.2` | `95.8%` | `84.2 / 82.9 (14.3%)` | `18.7 / 39.6` | `78.0 / 34.2` | — | — |
| **`Exp 6F` (`43.5B FP0`)** | `0.850 / 0.887` | `57.80` (`54.56`) | `2.19% (12.3%)` | `61.8 / 77.5 / 97.2` | **`97.0%`** | `69.0 / 77.0 (16.2%)` | `16.0 / 35.9` | **`82.3`** `/ 34.2` | — | — |
| **`Exp 6G` (`47B FP7`)** | `0.835 / 0.865` | `57.92` (`54.61`) | `3.06% (11.8%)` | `55.0 / 73.8 / 97.8` | `95.0%` | `77.3 /` **`98.6`** `(9.8%)` | `19.7 / 37.2` | `78.0 / 32.9` | `82.5%` | — |
| **`Exp 6H` (`10B FP0`)** | `0.854 / 0.894` | `57.83` (`54.68`) | `2.38% (7.7%)` | `79.5 / 73.8 / 97.6` | `94.2%` | `86.5 / 98.2 (14.5%)` | `17.7 / 40.1` | `79.3 / 33.8` | `75.9%` | — |
| **`Exp 6I` (`Stage-1 Final`)** | `0.836 / 0.867` | `57.86` (**`54.94`**) | **`3.62% (4.4%)`** | `79.5 / 73.8 / 97.0` | `89.4%` | `83.9 / 85.0 (12.5%)` | `14.3 / 36.5` | `78.0 / 32.5` | `81.6%` | — |
| **`Exp 7D` (`15% FR FP`)** | `0.844 / 0.880` | `57.62` (`54.48`) | `2.75% (9.7%)` | `66.4 / 71.2 / 98.2` | `88.4%` | `86.3 / 97.9 (11.8%)` | `17.0 / 35.5` | `81.7 / 30.4` | — | — |
| **`Exp 7E` (`15% MT FP`)** | `0.845 / 0.877` | `57.82` (`54.73`) | `2.94% (7.7%)` | `65.5 / 75.0 / 96.4` | `91.2%` | `77.1 / 93.1 (15.2%)` | `17.0 / 36.0` | `72.6 / 35.8` | — | — |

**Additional Extended Findings (`Exp 4A–4D` Length Audit & `Exp 5A/5B` LR Curve):**
- **3-Point LR Sweep (`1e-5` / `2e-5` / `4e-5` on identical `Exp 2C` mix):** **`LR 2e-5` is the best trade-off in this `0.5B` setting** *(re-verify at larger token budgets)*. Lowering to `1e-5` (`Exp 5A`) saves `−0.011` `FLORES+` bpb (`0.850/0.890`) but severely under-trains multi-turn instruction following (`Multi-IF T3` collapses `30.8% → 13.2%`, `SimpleQA` abstention rises `3.1% → 11.5%`). Raising to `4e-5` (`Exp 5B`) sharpens `/think` hallucination (`Fab 36.8% → 20.0%`, `LangOK 79.8% → 85.6%`) and `SimpleQA` (`4.31%`), but visibly erodes EU priors across every tier (`FLORES+ +0.017`, `Tier C +0.023`, `Bouquet +0.016`, `EUROPA −3.8/−4.5 pp`).
- **`Exp 4A–4D` (`65k` Long-Context) Telemetry:** Adding `5%` `synth-long-context` preserves `FLORES+` (`0.861–0.863`) and `WMT24++` (`57.66–58.07`), with `Exp 4D` (`+idk`) leading `BFCL` (`83.9%`), `/no_think` `LangOK` (`99.6%`), and `/think` `EUROPA` (`83.9%`, `Rep24 10.9%`) while keeping `Hallucination` answers shortest (`1,284 ch`). Conversely, `Exp 4B` (`+Flag #1` RULER) bloats `Hallucination` answers (`1,101 → 1,774 ch`, `5.7%` truncation) and `EUROPA <think>` (`1,202 → 2,297 ch`), while `Exp 4C` (`+Flag #2` echoes) suppresses `EUROPA /think` reasoning emission completely (`0.0%` vs. `44.0%` on `4A`) and drops `BFCL` to `79.4%`. `RULER 4k → 131k` (all 9 tasks, `Exp 2C` + `4A–4D`) is actively running to settle `131k` generalization.

- **`Exp 1C` (`Propella` @ `LR 2e-5`) low-drift diagnostic:** Although unmodified `Propella-Excellent-SFT` achieves the lowest `FLORES+` bpb (`0.837`, `+8 mbpb` above Base) even on languages with `0` rows (`mlt +9.4`, `isl +8.8`, `ekk +7.4 mbpb`), training telemetry confirms this reflects **low effective weight drift** rather than EU learning: its long `4,717`-token `<think>` essays produce `3×–15×` smaller early gradients (`step-10 loss 0.532`, `grad_norm 0.71` vs. `2.39` on `Exp 2C` and `10.79` on `Exp 1B`). On actual generative EU/chat tasks, `Exp 1C` ranks near the bottom (`WMT24++ 57.33`, `SimpleQA 2.50%`, `BFCL 71.4%`, `Multi-IF T3 14.2%`, `EUROPA Rep24 24.1%`), while shining only on EN STEM (`AIME25 36.7%`, `HE+ 78.0%`) driven by its open-teacher `OpenThoughts3`/`Nemotron` core.
- **Additional Extended Evaluations:**
- **`Global-MMLU` (12 EU langs):** `Exp 1B` (`61.79%`) vs. `Exp 1A` (`61.73%`), with Greek (`el`) improving `+0.65 pp` (`59.51% → 60.16%`) after removing alien-script rows.
- **`Belebele` (12 EU langs):** `Exp 2C` leads at `82.0%` (ahead of `2A` `81.8%`, `1C`/`2B` `81.3%`, `2D` `81.2%`); `Exp 1B` outperformed raw `Exp 1A` across `8/12` EU languages.
- **Exact Contamination Audit (`FLORES+` 7,000 + `Bouquet` 4,864 sentences across 35 languages):** `FinePDFs` replay showed **`0` exact, `0` 13-gram, and `0` 8-gram hits** on both benchmarks, and `Exp 3B` improved zero-shot `Bouquet 35L` (`0.9714 → 0.9476`) including held-out Estonian (`0` rows in the pilot slice).

### 4.5 Paired `FinePDFs` Replay Results & Length Audit (`Exp 6B, 6D–6H` + `Exp 7D/7E`, `EUROPA 35L`)

| Pilot Arm (`0.5B` @ `65k`) | `FLORES+` 35L / TC ↓ | `Bouquet` 35L ↓ | `WMT24++` ↑ | `SimpleQA` EU-8 ↑ (Abst ↓) | `Halu /no_think` F/K/L | `Halu /think` F/K/L | `EUROPA 35L` Def / Thk (`Rep24`) | `IFB` / `MIF-T3` ↑ | `HE+` / `AIME25` ↑ | `Halu` Mean / `p50` (`Trunc`) | `EUROPA` `<think>` Mean |
|---|---:|---:|---:|---|---|---|---|---|---|---|---:|
| **`6D` (`10B · 5% FP`)** | **`0.838 / 0.869`** | **`0.944`** | **`58.09`** | **`3.19% (5.4%)`** | `77.3 / 73.8 / 97.8` | `20.9 / 70.0 / 90.8` | `84.4 / 94.1 (14.5%)` | `18.3` / **`40.0`** | `78.0 / 30.8` | `1,530 / 399 ch (5.3%)` | `2,513 ch` |
| **`6H` (`10B · 0% FP`)** | `0.854 / 0.894` | `0.965` | `57.83` | `2.38% (7.7%)` | `79.5 / 73.8 / 97.6` | `16.8 / 71.2 / 94.2` | `86.5 / 98.2 (14.5%)` | `17.7` / **`40.1`** | `79.3 / 33.8` | `1,177 / 365 ch (3.3%)` | `2,758 ch` |
| **`6E` (`23B · 0% FP`)** | `0.852 / 0.889` | `0.963` | `57.58` | `2.75% (11.5%)` | **`46.4`** `/ 70.0 / 97.2` | `27.3 / 70.0 / 95.8` | `84.2 / 82.9 (14.3%)` | `18.7 / 39.6` | `78.0 /` **`34.2`** | `1,090 / 348 ch (3.0%)` | `4,195 ch` |
| **`6B` (`25B · 10% FP`)** | **`0.834 / 0.864`** | **`0.940`** | `57.87` | `2.25% (13.2%)` | `67.3 / 73.8 / 98.0` | `19.5 / 75.0 / 92.6` | `84.2 / 82.8 (14.0%)` | `12.7 / 36.2` | `77.4 / —` | `1,362 / 401 ch (4.4%)` | `2,906 ch` |
| **`6F` (`43.5B · 0% FP`)** | `0.850 / 0.887` | `0.962` | `57.80` | `2.19% (12.3%)` | `61.8 / 77.5 / 97.2` | `26.8 / 68.8 / 97.0` | `69.0 / 77.0 (16.2%)` | `16.0 / 35.9` | **`82.3 / 34.2`** | `947 / 313 ch (2.3%)` | `2,079 ch` |
| **`6G` (`47B · 7% FP`)** | **`0.835 / 0.865`** | **`0.940`** | **`57.92`** | **`3.06% (11.8%)`** | `55.0 / 73.8 / 97.8` | `20.5 / 75.0 / 95.0` | `77.3 /` **`98.6`** `(`**`9.8%`**`)` | **`19.7`** `/ 37.2` | `78.0 / 32.9` | `1,116 / 350 ch (3.3%)` | `3,163 ch` |
| **`7D` (`15% FR FP`)** | `0.844 / 0.880` | `0.952` | `57.62` | `2.75% (9.7%)` | `66.4 / 71.2 / 98.2` | `25.5 / 68.8 / 88.4` | `86.3 / 97.9 (11.8%)` | `17.0 / 35.5` | `81.7 / 30.4` | `1,805 / 365 ch (6.7%)` *(FR 2,163)* | `3,458 ch` |
| **`7E` (`15% MT FP`)** | `0.845 / 0.877` | `0.950` | `57.82` | `2.94% (7.7%)` | `65.5 / 75.0 / 96.4` | `31.8 / 76.2 / 91.2` | `77.1 / 93.1 (15.2%)` | `17.0 / 36.0` | `72.6 / 35.8` | `1,411 / 297 ch (4.7%)` | `2,291 ch` |

### 4.6 `RULER 4k → 131k` Long-Context Generalization (`5/5` Orthogonal LC Ablations Complete)

![RULER 4k to 131k Long-Context Generalization Breakout](../figures/clean-ablation-ruler-breakout.png)

| Checkpoint (`apply_chat_template=false`, `n=100`/len) | `4k` | `8k` | `16k` | `32k` | `65k` | **`131k`** | `HotpotQA 65k/131k` | `SQuAD 65k/131k` | Notes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`Prelude Base (256k)`** *(anchor)* | `73.9%` | — | `68.3%` | `69.1%` | `67.7%` | `59.6%` | `25.0% / 24.0%` | `8.0% / 18.0%` | Pretraining anchor (`100%` `NIAH-S1` @ `131k`; low zero-shot QA) |
| **`Marianna SFT v2`** *(`37.7B`, `64k+2×YaRN`)* | `86.4%` | — | `75.9%` | `71.1%` | `50.1%` | `32.9%` | `15.0% / 9.0%` | `18.0% / 12.3%` | Legacy SFT degrades `−26.7 pp` vs. Base at `131k` (`MK-3 1%`) |
| **`Prelude DPO-AD`** *(`50B`, legacy)* | `85.0%` | — | `74.0%` | `55.1%` | `33.5%` | `0.0%` | `32.0% / 0.0%` | `29.8% / 0.0%` | Strong at `4k–16k`, total `131k` collapse (`−59.6 pp` vs. Base) |
| `Exp 2C` (`0%` LC, `32k` pack, `0.5B`) | `89.7%` | `85.7%` | `80.8%` | `78.0%` | `72.9%` | `65.4%` | `31.0% / 29.0%` | `25.3% / 32.7%` | Low-LR clean SFT alone already beats Base `+5.8 pp` |
| **`Exp 4A` (`5%` clean `65k` LC, `0.5B`)** | **`90.7%`** | **`88.0%`** | **`83.4%`** | **`79.8%`** | **`76.2%`** | **`67.1%`** | **`39.0%`** `/ 35.0%` | **`36.5%`** `/ 38.0%` | **Clean uncontaminated winner:** beats `2C` at all 6 lengths & leads real `65k` QA (`+8/+11 pp`) |
| `Exp 4B` (`+Flag #1` RULER overlap, `0.5B`) | `91.4%` | `88.3%` | `88.2%` | `84.6%` | `80.7%` | `71.6%*` | `36.0% / 36.0%` | `33.8% / 43.7%` | *\*Template-overlap inflation on synthetic NIAH/CWE; **hurts real `65k` HotpotQA (`−3.0 pp`), `65k` SQuAD (`−2.7 pp`), `IFBench` (`−6.0 pp`), & `BFCL` (`−2.1 pp`)*** |
| `Exp 4C` (`+Flag #2` `>8k` doc echoes, `0.5B`) | `91.2%` | `87.5%` | `85.1%` | `82.5%` | `75.7%` | `68.6%` | `42.0% / 35.0%` | `41.9% / 39.7%` | Trails clean `4A` at `65k` (`−0.5 pp`), `+1.5 pp` at `131k`, **but drops `BFCL −3.1 pp` (`79.4%`) & kills `EUROPA /think` emission (`0.0%`)** |
| `Exp 4D` (`+idk` MCQ rows, `0.5B`) | `90.6%` | **`88.5%`** | `85.2%` | `82.6%` | `75.6%` | `67.3%` | `36.0% / 32.0%` | `41.2% / 41.0%` | Ties `4A` at `131k` (`+0.2 pp`) & boosts `SQuAD` + `BFCL` (`83.9%`), but `-3.0 pp` `HotpotQA` & `-6.0 pp` `IFBench` vs. `4A` |
| **`Stage-1 step-1000`** *(`4.14B` LIVE, `4.3%` `4A` LC)* | **`91.7%`** | **`89.8%`** | **`87.0%`** | **`83.5%`** | **`77.8%`** | **`65.1%`** | `38.0% / 31.0%` | `31.6%` / **`43.6%`** | **Full-scale Stage-1 checkpoint:** #1 across `4k–65k`, `+5.5 pp` over Base at `131k`, `100%` `NIAH-S1`, `#1` clean `131k SQuAD` (`43.6%`) |

*(All 5 orthogonal `RULER 4k → 131k` ablation arms + full-scale Stage-1 `step-1000` are complete. Stage-1 `step-2000` RULER is queued on Model Factory now.)*

- **Key mechanistic finding on `FinePDFs` replay (in this `0.5B` setting):**
  1. **`FinePDFs` did NOT cause `EUROPA <think>` bloat:** Paired `0%`-FP controls (`6H` `2,758 ch`, `6E` `4,195 ch`) actually produced longer `<think>` traces than their `5–10%` `FinePDFs` siblings (`6D` `2,513 ch`, `6B` `2,906 ch`).
  2. **It DOES add a measurable long-tail continuation/truncation tail on open-ended answers:** While median (`p50`) `Hallucination` length stays flat (`350–401 ch`), mean length and `max_tokens` truncation rise consistently with `FinePDFs` share (`0% FP: 2.3–3.3%` → `5–10% FP: 3.3–5.3%` → `15% FR FP: 6.7%`, with French specifically doubling from `~1,130 ch` to `2,163 ch`).
  3. **Actionable mix implication:** `5–7%` `FinePDFs` (`6D`, `6G`) clearly outperforms `0%` (`6H`, `6F`) on EU perplexity, zero-shot `Bouquet`, `WMT`, `SimpleQA`, and `IFBench` without hurting `Rep24`, whereas `10%` (`6B`) dipped `IFBench` (`12.7%`). Using **`~5%` `FinePDFs` in Stage-1 (`1.8×`) and `0%` `FinePDFs` in Stage-2 (`0.2×` chat/IF cooldown)** captures the EU retention win while shutting off the plain-text continuation tail *(pending final `Multi-IF` + `7E` Maltese confirmation)*.

---

## 5. Per-Language Evaluation Heatmaps (All 29 Completed Pilots)

*Compact visual replacements for the raw per-language tables across `FLORES+` (35L), `WMT24++` (15L), `OELLM-Hallucination` (10L), and `EUROPA` (35 Prelude target languages, excluding `kat`). Full per-language numeric JSON archives are preserved in `results/canary/per_lang/`.*

### 5.1 `FLORES+` (35 Languages, `Δ bpb`) & `WMT24++` (15 EU Languages, `Δ chrF++`)

![Per-Language FLORES+ 35L and WMT24++ 15L Retention Heatmaps](../figures/clean-ablation-per-lang-flores-wmt.png)

- **`FLORES+` (left):** Scrubbing `EuroMultiSynth` (`Exp 1B` vs. `1A`) immediately eliminates the bright-red Irish anomaly (`gle_Latn`: `+0.109 → +0.033`). Tier-C languages (`mlt`, `eus`, `isl`, `ekk`) show the highest perplexity sensitivity across all pilots, and `Exp 3B` (`+5% FinePDFs`) uniformly lowers `Δ bpb` across every language (reflecting plain-text distribution re-anchoring).
- **`WMT24++` (right):** `Exp 1C` (`Propella`) drops hardest on `fi` (`−2.91`), `pt` (`−2.79`), `pl` (`−2.36`), and `hu` (`−2.06`), whereas `Exp 1B`, `Exp 3B` (`+5% FinePDFs`), and `Exp 3C` (`+6% EU Bridge`) keep translation closest to Base (`de`/`nl` matching or beating Base; `hu`/`et` recovering `+1.0–1.2 chrF++` in `Exp 3C`).

### 5.2 `OELLM-Hallucination` (10 EU Languages: `LangOK` & `Fabrication`) & `EUROPA` (35 Prelude Languages)

![Per-Language OELLM-Hallucination and EUROPA Heatmaps](../figures/clean-ablation-per-lang-halu-europa.png)

- **`/think` Language Drift (top-left):** The most striking visual signal in the campaign — pure English `<think>` (`Exp 2B`) collapses to **`0%` target-language compliance across 8 of 9 non-English EU languages** (`2%` Finnish) even with `25%` `/no_think` `EuroMultiSynth` in the mix. Adding `6%` `Silo EU Bridge` (`[EU → EN <think> → EU]`, `Exp 3C`) turns the entire 10-language column green (**`84–94%` across every language**) while also slashing `/think` fabrication to **`0–18%` in 8 of 10 languages** (bottom-left).
- **`EUROPA` 35L (bottom):** Relaxing `Rep24 >= 3` (`Exp 2C`) and adding `Silo EU Bridge` (`3C`) or `SmolTalk2` (`3D`) pushes almost all 35 Prelude target languages into the `85–100%` band (and `Exp 6G`/`6H` reach `98.2–98.6%` macro across all 35 target languages).

---

## 6. Clean Dataset Registry & Historical Forgetting Context

### 6.1 Reproducible Clean Dataset Artifacts (`scripts/posttrain_clean/`)

| Clean Artifact | Preparation Script | Rows Kept | Exact Tokens (Prelude 256k) | Key Hygiene Rules Applied | SHA-256 (Prefix) |
|---|---|---:|---:|---|---|
| **`r03-euromultisynth-clean-v0.1`** | `clean_r03_euromultisynth.py` | `1,857,849` | `1.312B` (`328.1M` EU 33L) | Dropped `13,830` `ka`, `13,830` `ga`, `20,096` alien-script rows (`el 25.1%`, `lt 11.6%`, `mt 10.5%`), `<unused>`; balanced 33 EU langs | `6ad547af` |
| **`silo-sft-v1-en-clean-v0.1`** | `clean_silo_sft_en.py` | `3,894,504` | `11.96B` (`12.60B` no-Rep24) | Dropped `100%` `SYNTHETIC-2` (`22,211`), `62,106` CJK/Cyrillic, `4,091` wrappers, `1,365` malformed `<think>`; `Exp 2C` confirmed relaxing `Rep24 >= 3` | `262b6335` |
| **`dolci-think-en-clean-v0.1`** | `clean_dolci_think_en.py` | `~6.00B` full pool | `500.0M` slice (`6.00B` full) | Dropped `100%` `SYNTHETIC-2`, `Olmo Identity`, `52k` CJK `<think>`, `42k` `>48k` traces, `12k` `Aya` | `dd4edeab` |
| **`silo-sft-v1-eu-bridge-clean-v0.1`** | `audit_and_clean_silo_sft_eu.py` | `230,144` (34 EU langs) | `499.36M` | Clean `[EU → EN <think> → EU]` (`93.2%` EN think); dropped non-EN think, EN answer slips, alien scripts, `SYNTHETIC-2` | `deefd1e7` |
| **`openeurollm-model-identity-clean-v0.1`** | `clean_model_identity.py` | `5,329` train / `913` val | `0.78M` | Removed `73` unprompted ChatGPT denials, `87` alien-script rows, `13` factual inversions, `15` garbled translations | in manifest |
| **`synth-long-context-clean-v0.1`** (`4A–4D`) | `prepare_synth_long_context_clean.py` | `2,634–2,812` / arm | `50.0M` × 4 | Paired 4-arm ablation isolating RULER overlap (`11.7%`), `asst > 8k` echoes (`23.8%`), and `idk` MCQ (`18.0%`) at `<= 65k` | `c5c6472d` |
| **`finepdfs_eu34_longdoc`** | `prepare_finepdfs_eu35_replay.py` | `20,964` (`2k–16k` tok) | `66.05M` | Native EU long-document prose (`0` `FLORES+`/`Bouquet` contamination; note: add `ekk_Latn` Estonian for full 34/34 coverage) | `282f053e` |

### 6.2 Historical Forgetting Context (`LR 8e-5` Early-Epoch Shock vs. Low-LR Retention & DPO)

Across all 24 intermediate checkpoints of the earlier `LR 8e-5` SFT ablation tracks, **`58–67%` of total 2-epoch `FLORES+` forgetting and `100%` of European entity recall collapse occurred in early Epoch 1 (`0 → 0.42 ep`)**, while omitting `EuroMultiSynth` drove Tier-C bpb up `+0.820` by `0.25 ep`. Conversely, our low-LR (`2e-5`) pilots preserved `73.8–78.8%` Known EU Recall (vs. `16.2%` after `LR 8e-5` SFT), and historical Stage-2 DPO (`no AD`) slashed fabrication `−59.6 pp` (`72.3% → 12.7%`) with zero loss in Known Recall (`16.2% → 17.5%`).

![Prelude 9B SFT Forgetting Onset Trajectory](../figures/dataset-audit-forgetting-curve.png)

*(For full 9-model baseline evaluations, see **Comprehensive Evaluation Report** [`prelude-9b-eval-report.pdf`]. For candidate `10B`/`23–25B`/`43.5–47B` mixes, the 35-language `FinePDFs` inventory, and Stage-1/Stage-2 hold-out policy, see **Clean SFT Mix Decision Proposal** [`prelude-clean-sft-mix-decision.pdf`].)*
