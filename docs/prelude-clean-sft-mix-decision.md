# Prelude 9B Clean SFT — Highest-Quality Datasets, Mix Constraints & Candidate Mixes

*Date: 2026-12-11 · Companion to [`prelude_clean_ablation_results.md`](prelude-clean-ablation-results.md) (which contains the full 12-pilot scorecards, per-language heatmaps, dataset hygiene registry, and historical forgetting trajectory).*

---

## 1. Purpose & Methodological Framing

Based on the empirical evidence and license/quality audits in the companion **Ablation Results** report, this memo lays out: (1) which vetted datasets we believe are the highest quality for clean Prelude SFT, (2) each dataset's strengths, weaknesses, and how they complement one another, (3) the hard volume and language-representation constraints we face when scaling beyond `4B` tokens without over-repeating data, and (4) concrete **`10B` and `20B` candidate mixes** plus targeted experiments to resolve the remaining open decisions.

> [!IMPORTANT]
> **Methodological Caveats (Scale, Eval Variance & In-Flight Runs):**
> 1. **Scale gap (`0.5B` pilots vs. `37.7B–58.4B` prior runs):** The supporting pilot numbers below come from `0.5B`-token runs at `LR 2e-5` (`75×–100×` smaller than `Marianna SFT v2` and `Prelude SFT run3`). Matched `0.5B` recreations of `Prelude SFT run3` (`Exp 1D`) and `Marianna SFT v2` (`Exp 1E`) are running now for apples-to-apples controls.
> 2. **Single-seed runs & generative eval noise:** Each pilot is a single seed (`1` run). We treat small `1–4 pp` deltas on noisy or small-N generative benchmarks — especially **`AIME25` (`n=30`)** and **`GPQA Diamond` (`n=198`, single pass rather than `avg@8`/`pass@8`)** — as indicative only, weighting mix design on large, consistent shifts and verifiable corpus constraints.
> 3. **Pending Long-Context & LR ablations:** `Exp 4A–4D` (`65k` `synth-long-context` + `RULER 4k→131k`) and `Exp 5A/5B` (`LR 1e-5 / 4e-5`) are actively training and may refine the long-context share, long-doc `FinePDFs` role, and peak LR.

---

## 2. Highest-Quality Vetted Datasets: Strengths, Weaknesses & How They Combine

### 2.1 Candidate Datasets (`~22.57B` Finite Curated Clean Pool + `FinePDFs EU34`)

| # | Dataset (Clean Variant) | License | Unique Pool (`1.0×`, Prelude 256k) | Languages & Mode | Observed Strengths *(Supporting Pilot Data)* | Observed Weaknesses / Watch-Outs |
|---:|---|---|---:|---|---|---|
| **1** | **`Silo-SFT-v1 EN`** *(no-`Rep24`, `SYNTHETIC-2` dropped)* | Permissive | **`12.60B` tok** | EN · `<think>` *(single-turn)* | Largest clean reasoning backbone; `#1` `EUROPA` (`87.7% / 86.8%`), `#1` `BFCL` (`84.1%`), `#1` `Belebele 12L` (`82.0%`), strong `HumanEval+` (`76.2%`) in `Exp 2C` (relaxing `Rep24 >= 3` gained `+5.4 pp` `EUROPA` & `+3.0 pp` `HE+`/`GPQA` with *lower* `Rep24` `13.8%` vs. `16.1%`). | Lower hard-math reasoning alone (`AIME25` `12.1%` in `2C`), `0%` multi-turn, English-only (`79.8%` `/think` `LangOK`). |
| **2** | **`Dolci-Think-SFT EN`** *(all 156 shards; `SYNTHETIC-2`/`Aya`/CJK dropped)* | ODC-BY | **`6.00B` tok** *(incl. `128M` MT)* | EN · `<think>` *(single- & multi-turn)* | Strongest competition math & science (`AIME25` `34.2%`, `GPQA` `29.3%`, `Multi-IF T3` `35.4%`, `77.5%` Known Recall in `Exp 2B`); `128M` clean multi-turn `<think>` rows. | Severe `/think` language drift alone (**`10.2%` `LangOK`**, `0%` on 8/9 non-EN EU langs in `Exp 2B`); lower `EUROPA` (`77.8%`) and `HumanEval+` (`68.9%`) alone. |
| **3** | **`Dolci-Instruct-SFT EN`** *(`r03` strict-EN + `dolci_tool_use`)* | ODC-BY | **`1.01B`** *(r03)* / `~1.5B` *(HF)* | EN · `/no_think` | Strong `/no_think` general instruct, verifiable IF (`IFBench` `21.3%` in `Exp 1B`), and clean function calling (`BFCL` `81.4–84.1%`, `0` truncations after restoring `dolci_tool_use`). | English-only and `/no_think`-only (no reasoning traces). |
| **4** | **`Silo-SFT-v1 EU Bridge`** *(clean `[EU → EN <think> → EU]`)* | Permissive | **`499.4M` tok** *(full 34L)* | **34 Non-EN EU** · **`EU→EN<think>→EU`** | **Highest-leverage multilingual `<think>` steering:** adding `6%` (`Exp 3C`) lifted `/think` `LangOK` to **`89.0%`** (`84–94%` across all 10 EU langs vs. `10.2%` `2B` / `79.8%` `2C`), cut `/think` Fabrication to **`11.8%`**, and hit `#1` `WMT24++ en→xx` (`54.99`). | **Heavily skewed toward 5 languages:** `fr/es/pt/de/it` are `87.2%` (`435M`), while the smallest 22 EU langs total only `10.8M` (`2.2%`, down to `3` Maltese rows). |
| **5** | **`EuroMultiSynth-Instruct` (Clean 33L)** | Permissive | **`328.1M` tok** (`~10M`/lang) | **33 Non-EN EU** · `/no_think` | Uniform 33-language `/no_think` coverage; scrubbing `ka`/`ga`/alien-script rows (`Exp 1B` vs. `1A`) cut `EUROPA Rep24` `10.2% → 7.0%` and improved Irish `gle_Latn` bpb `−0.076`. Historically prevented Tier-C bpb collapse (`−0.579` bpb saved). | **Small finite ceiling (`656M` @ `2.0×`)**; missing Irish (`ga`); `/no_think` alone does not prevent `/think` language drift (`40%` share in `Exp 3A` dropped `/think` `LangOK` to `70.6%` and `Multi-IF T3` to `21.4%`). |
| **6** | **`SmolTalk2 MT-IF`** *(Apache-2.0, prefix-split)* | Apache-2.0 | **`125.0M` tok** | EN · `<think>` *(multi-turn IF)* | Largest single-variable IF jump: `+7%` (`Exp 3D`) boosted **`Multi-IF EN Turn-3` `+15.7 pp` (`30.8% → 46.5%`)**, alongside `88.6%` `EUROPA /think` and `83.6%` `BFCL`. | **Tightest finite ceiling (`250M` @ `2.0×`)**; English-only; `EUROPA /think` `Rep24` rose to `27.3%` in `Exp 3D` (needs monitoring at scale). |
| **7** | **`LumiOpen/synth-long-context-SFT`** *(clean `<=65k`)* | Permissive | **`~2.00B+` tok** | EN · `/no_think` *(LC)* | Large permissive `4k–65k` retrieval, multi-doc QA, and summarization pool to preserve `prelude-base (256k)`'s `131k` `RULER` capability (`59.6%` @ `131k`). | English-only; raw pool contains `8.6%` RULER-template overlap and `17.5%` `asst > 8k` doc echoes — final filter rules pending `Exp 4A–4D`. |
| **8** | **`FinePDFs EU34` (Long-Doc Native Prose, `2k–16k+` tok)** | ODC-BY / Perm. | **`~880B+` tok** *(`~1.17T` Llama3)* | **All 34 Non-EN EU** · Native Prose | **`0/0/0` contamination** on `FLORES+`/`Bouquet`; **only clean EU source with massive volume in every single release language** (smallest lang Irish `ga` has `~260M` tok, §3.2); improved `FLORES+` (`0.842/0.876`), zero-shot `Bouquet` (`−0.024`), and `WMT en→xx` (`+0.29`). | **Non-assistant prose, not chat:** short PDFs (`Exp 3B`) did not fix `/think` drift (`78.0%`), raised `EUROPA Rep24` `+10 pp` (`23.8%`), and dipped `BFCL` (`−4.3 pp`) & `SimpleQA` (`−0.69 pp`). Needs testing at `0%` vs. `5–8%` long-doc (`2k–16k+`). |
| **9** | **`openeurollm-model-identity` (Clean 36L)** | OpenEuroLLM | **`0.78M` tok** | 35 EU + EN · `/no_think` | Clean brand, cutoff, and capability identity across all 36 languages after scrubbing ChatGPT denials, foreign scripts, and factual inversions. | Tiny fixed slice (`~0.01%`, capped at `1.56M` @ `2.0×`). |

### 2.2 How These Datasets Combine

No single dataset covers every capability, but their strengths are **strongly complementary**:
- **Reasoning backbone (`Silo-2C` + `Dolci-Think` = `18.60B` unique EN `<think>`):** Blending them 50/50 (`Exp 2E`) kept `Dolci-Think`'s hard-math lift (`33.3%` `AIME25`) and `Silo-2C`'s general chat/code fluency (`86.0%` `EUROPA`, `4.38%` `SimpleQA`, `78.8%` Known Recall) while achieving the **lowest thinking repetition (`9.6%`)** among all reasoning pilots.
- **Multilingual coverage + anti-drift (`Silo EU Bridge` + `EuroMultiSynth 33L` + optional `FinePDFs EU34`):** `EuroMS 33L` provides uniform `/no_think` coverage across 33 languages, **`Silo EU Bridge`** fixes `/think`-mode English drift (`10.2% → 89.0%` `LangOK`) and slashes `/think` fabrication (`11.8%`), and long-doc **`FinePDFs EU34`** is the only clean way to supplement all 34 EU languages (especially Irish, Maltese, and other Tier-C languages) at `10B–20B` volume.
- **Multi-turn IF, tool-use & long-context (`SmolTalk2 MT-IF` + `Dolci-Instruct` + `synth-long-context`):** `SmolTalk2` closes the Turn-3 IF drop (`+15.7 pp`), `Dolci-Instruct` maintains `81–84%` `BFCL` and `/no_think` `IFBench`, and `synth-long-context` bridges `4k–65k` retrieval. Meanwhile, historical checkpoints show Stage-2 DPO cuts fabrication `−59.6 pp` without losing Known Recall, so SFT can prioritize capability, fluency, and recall.

*(Sources deferred at `0%`: `Propella-Excellent-SFT` [`29.95%` unresolved-license subsources, `24.1%` `Rep24`, `71.4%` `BFCL`, sparse EU], `SYNTHETIC-2`/`smol_magpie_ultra`/`Aya` [licensing], raw `Dolci-Think-translated` [`35.2%` `filter_pass=False` + script glitches — salvage option in §4.4], raw `EuroMS` `ka`/`ga`.)*

---

## 3. Mix Constraints & The EU-Representation Decision Point

### 3.1 Three Constraints Governing Our Mix Architecture

1. **High reasoning volume matters:** Earlier consortium reasoning SFT runs trained on **`37.7B–58.4B` tokens** (`Marianna SFT v2`: `37.7B` @ `1×`, `0%` EU SFT; `Prelude SFT run3`: `50.0B` @ `2×`, repeating `EuroMS` `~12×`; `Prelude v0.2`: `58.4B` @ `2×`). Hard reasoning capabilities (`AIME25`, `GPQA`, `PolyMath`, `LiveCodeBench`) benefit from exposing as much of our **`18.60B` clean EN `<think>` pool** as possible; capping total volume at `4.0B` leaves `85–93%` of that reasoning corpus unused.
2. **Hard `<= 2.0×` max-epoch ceiling:** Repeating any post-training dataset more than `2×` risks memorization and repetition loops. Rather than over-repeating small datasets or rebalancing mid-training, **we define each candidate mix directly at full scale (`10B` or `20B`) under `<= 2.00×` everywhere** and subsample those exact proportions down to `0.5B` (fast pilots) and `2.0B` (full-suite evaluation).
3. **Finite curated EU pool (`0.83B` unique) — don't artificially shrink it for balance:**
   - Our finite curated EU assistant data totals only **`0.83B` unique (`499.4M` full `Silo EU Bridge` + `328.1M` `EuroMS 33L` → `1.65B` max @ `2.0×`)**, alongside **`125M` `SmolTalk2` (`250M` max @ `2.0×`)**.
   - Downsampling `Silo EU Bridge` from `499.4M` to `250M` just to enforce 12-language balance cuts available volume in half. Keeping the **full unbalanced `499.4M` pool** doubles EU Bridge capacity, and we can test directly whether Big-5-heavy `[EU→EN<think>→EU]` transfers `/think` language switching to smaller EU languages (§5.1).
   - At **`10B`** (`<= 2.0×`), curated EU dialogue naturally caps at **`14.5%`** (`8.0%` Bridge + `6.5%` `EuroMS`) and `SmolTalk2` at **`2.5%`**; at **`20B`**, curated EU dialogue caps at **`7.75%`** (`4.75%` Bridge + `3.0%` `EuroMS`) and `SmolTalk2` at **`1.25%`**.

### 3.2 `FinePDFs` 34-Language Audit: Can Native EU Prose Supplement EU Volume at `10B–20B`?

Because curated EU dialogue caps at `7.75–14.5%` at `10B–20B`, **`HuggingFaceFW/finepdfs`** is the key decision point: even though raw prose is not ideal for assistant SFT, it is the **only clean EU corpus with abundant volume across all 34 non-English release languages** (note: Estonian is indexed as Standard Estonian **`ekk_Latn`** with `552.8k` docs / `3.63B` Llama-3.2 tokens — our earlier pilot script missed `et` by querying `est_Latn`, an easy fix for scaled builds).

![Clean Non-English European Token Capacity Across All 34 Release Languages: FinePDFs vs. Curated EU Pools](../figures/clean-sft-eu-corpus-coverage.png)

| Language (ISO / `FinePDFs` Config) | `FinePDFs` Docs | `FinePDFs` Uncomp. | `FinePDFs` Tokens (Llama-3.2) | Est. Prelude-256k Tokens | `Silo EU Bridge` | `EuroMS 33L` |
|---|---:|---:|---:|---:|---:|---:|
| **Serbian Latin** (`sr` / `srp_Latn`)* | `12,544` | `0.59 GB` | `~186M` *(+`12.3B` Cyrl)* | `~141M` *(+`~9.4B` Cyrl)* | `0.50M` | `~10.0M` |
| **Irish** (`ga` / `gle_Latn`) — **Smallest standalone** | **`33,067`** | **`1.09 GB`** | **`~343M`** | **`~260M`** | `0.20M` | `0M` *(scrubbed)* |
| **Norwegian Nynorsk** (`nn` / `nno_Latn`)* | `92,815` | `1.24 GB` | `~391M` *(+`11.8B` `nob`)* | `~295M` *(+`~8.9B` `nob`)* | `0.55M` | `~9.9M` |
| **Maltese** (`mt` / `mlt_Latn`) — **2nd smallest** | **`153,263`** | **`2.45 GB`** | **`~773M`** | **`~584M`** | **`0.00M`** *(3 rows)* | `~9.5M` |
| **Albanian / Galician / Macedonian** (`als/glg/mkd`) | `166k–292k` | `6.6–8.9 GB` | `~2.0B–2.1B` each | `~1.6B–1.8B` each | `0.02M–0.11M` | `~9.8M` each |
| **Basque / Estonian / Icelandic / Latvian** (`eus/ekk/isl/lvs`) | `340k–553k` | `9.4–11.0 GB` | **`3.0B–4.4B`** each | `~2.2B–2.6B` each | `0.02M–0.38M` | `~9.8M` each |
| **Mid-tier EU** (`bs/lt/sl/bg/no/ca/sr-Cyrl/sk/hr/da/tr/fi/el`) | `675k–2.4M` | `19–72 GB` | **`7.0B–16.8B`** each | `~4.6B–14B` each | `0.12M–19.5M` | `~9.9M` each |
| **Large & Big-5 EU** (`ro/sv/uk/cs/hu/nl/pl` & `pt/it/fr/de/es`) | `2.7M–36.1M` | `72–803 GB` | **`22.6B–217.1B`** each | `~17B–191B` each | `1.4M–179.1M` | `~10.1M` each |
| **All 34 Non-EN EU Combined (36 configs)** | **`177.8M` docs** | **`4.08 TB`** | **`~1.17T`** | **`~880B+` tok** | **`499.4M` tok** | **`328.1M` tok** |

*\*Serbian (`srp_Latn` + `srp_Cyrl`) and Norwegian (`nno_Latn` + `nob_Latn`) each have two script/standard configs (`12.5B` & `12.2B` combined).*

**Key takeaway:** Even our **very smallest standalone language — Irish (`gle_Latn`, `~260M` Prelude-256k tokens)** — has `26×` more volume in `FinePDFs` than a language's entire `EuroMS` budget and `1,300×` more than Irish in `Silo EU Bridge`. An `8%` (`1.60B`) uniform `FinePDFs` slice in a `20B` mix draws only `47M`/lang (`0.18×` of Irish; still `<= 1.0×` even restricted to longer `2k–16k` documents).

---

## 4. Candidate Mixes (`10B` & `20B` @ `<= 2.0×`) & Scaling Alternatives

![Prelude 9B Clean SFT Scaling Tradeoff: Reasoning Volume vs. EU Representation](../figures/clean-sft-mix-options.png)

### 4.1 Option 1: `10.0B` High-Reasoning Mix (`<= 2.0×`, With `5%` `FinePDFs` vs. `0%` `FinePDFs`)

Strong volume/EU middle ground: **`6.4B–6.9B` EN `<think>` tokens** while keeping curated EU dialogue at **`14.5%`** (`8.0%` full Bridge + `6.5%` `EuroMS`), `Dolci-EN` at `9.0%`, and `SmolTalk2` at `2.5%`.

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

### 4.2 Option 2: `20.0B` Max-Reasoning-Volume Mix (`<= 2.0×`, With `8%` `FinePDFs` vs. `0%` `FinePDFs`)

Represents **`78–87%` of our entire `18.6B` clean EN reasoning corpus** (`14.5B–16.1B` EN `<think>` tokens) plus `1.0B` LC in a single stage with nothing above `2.00×`. Tests whether `7.75%` curated EU dialogue (`+ 8%` vs. `0%` `FinePDFs`) and `1.25%` `SmolTalk2` hold EU, IF, and tool-use quality at `LR 2e-5`.

| Dataset | Language / Mode | Unique Pool (`1.0×`) | **`20B-FP8`** *(+8% FinePDFs)* | **`20B` Tok (Epochs)** | **`0.5B` Pilot** | **`20B-FP0`** *(0% FinePDFs)* | **`20B` Tok (Epochs)** |
|---|---|---:|---:|---:|---:|---:|---:|
| **`Silo-SFT-v1 EN` (no-Rep24)** | EN · `<think>` | `12.60B` | `46.5%` | `9.30B` (`0.74×`) | `232.5M` | **`52.5%`** | `10.50B` (`0.83×`) |
| **`Dolci-Think-SFT EN` (MT-enr.)** | EN · `<think>` | `6.00B` | `26.0%` | `5.20B` (`0.87×`) | `130.0M` | **`28.0%`** | `5.60B` (`0.93×`) |
| **`FinePDFs EU34` (`2k–16k+`, incl. `et`)** | 34 EU · Long Prose | `~880B+` | **`8.0%`** | `1.60B` (`1.00×`, `47M`/L) | `40.0M` | **`0.0%`** | `0.00B` |
| **`Dolci-Instruct EN` (`tool_use`)** | EN · `/no_think` | `1.01B` / `1.5B` | `5.5%` | `1.10B` (`1.09×` / `0.73×`) | `27.5M` | `5.5%` | `1.10B` (`1.09×` / `0.73×`) |
| **`synth-long-context` (`<=65k`)** | EN · `/no_think` LC | `2.00B+` | `5.0%` | `1.00B` (`0.50×`) | `25.0M` | `5.0%` | `1.00B` (`0.50×`) |
| **`Silo EU Bridge` (Full 34L)** *(binding)* | 34 EU · `EU→EN<think>→EU` | `499.4M` | `4.75%` | `0.95B` (**`1.90×`**) | `23.75M` | `4.75%` | `0.95B` (**`1.90×`**) |
| **`EuroMultiSynth 33L`** *(binding)* | 33 EU · `/no_think` | `328.1M` | `3.0%` | `0.60B` (**`1.83×`**) | `15.0M` | `3.0%` | `0.60B` (**`1.83×`**) |
| **`SmolTalk2 MT-IF`** *(binding)* | EN · `<think>` MT-IF | `125.0M` | `1.25%` | `0.25B` (**`2.00×`**) | `6.25M` | `1.25%` | `0.25B` (**`2.00×`**) |
| **`model-identity` (36L)** | 36L · `/no_think` | `0.78M` | `~0.008%` | `1.56M` (`2.00×`) | `0.78M` | `~0.008%` | `1.56M` (`2.00×`) |
| **TOTAL** | **All 35 Languages** | **`~22.6B + FinePDFs`** | **`100.0%`** | **`20.00B`** *(max `2.00×`)* | **`0.50B`** | **`100.0%`** | **`20.00B`** *(max `2.00×`)* |

### 4.3 Option 3: Architectural & Pool-Expansion Alternatives

If subsampled pilots show that `20B`'s diluted EU/IF shares (`3.0%` `EuroMS`, `4.75%` Bridge, `1.25%` `SmolTalk2`) erode `/think` `LangOK`, `Multi-IF T3`, or `BFCL`:
1. **Two-Stage SFT (`18B` Stage-1 → `2B–4B` Stage-2 Anneal, strictly `<= 1.0×–2.0×`):** Stage 1 (`LR 2e-5 → 5e-6`, `<= 1.0×`) trains on the full `~18B` reasoning + LC + optional `FinePDFs` pool; Stage 2 (`LR 5e-6 → 5e-7`) anneals for `2B–4B` on high-EU / high-IF / high-tool proportions (`~24%` curated EU dialogue, `6%` `SmolTalk2`, `14–20%` `Dolci-EN`). Unlocks **`20–22B` total tokens** without repeating small datasets `> 2×`.
2. **Expand the Clean EU Dialogue Pool (`0.83B → 2B+`):** Salvaging `filter_pass=True` rows from `Dolci-Think-SFT-translated` (stripping Gemma-4 disclaimers & `el`/`cs` script glitches → `~1.0–1.5B` clean EU `<think>`) and/or adding permissive multilingual sets (`SmolTalk2` `multilingual8_no_think`, multilingual `Multi-IF`) lifts the `2.0×` curated EU ceiling to `~3.5–4.5B`.
3. **Near-All-English SFT + Downstream RL/DPO Steering:** Allocates `~95–100%` of SFT to EN reasoning/IF/tools/LC and relies on RL/DPO language-compliance rewards to steer EU output (higher risk given `Exp 2B`'s `10.2%` `/think` `LangOK`).

### 4.4 Side-by-Side Comparison of Full-Scale Options (All Strictly `<= 2.0×`)

| Option | Full Scale (`<= 2.0×`) | EN `<think>` Vol (`%` / Tok) | Curated EU Dialogue (`Bridge + EuroMS`) | `FinePDFs EU34` (Long Prose) | Total Non-EN EU | `SmolTalk2` / `Dolci-EN` | Primary Tradeoff |
|---|---:|---:|---:|---:|---:|---:|---|
| **`4B` Anchor (`Exp 6A`)** *(ref)* | `4.0B` | `42.0%` (`1.68B`) | **`24.0%`** (`7.5% + 16.5%`) | `3.0%` (`0.12B`) | **`27.0%`** | `6.0% / 20.0%` | Strongest EU/IF/tool balance, but low reasoning volume |
| **`10B-FP5`** *(Option 1A)* | **`10.0B`** | `64.0%` (`6.40B`) | `14.5%` (`8.0% + 6.5%`) | `5.0%` (`0.50B`) | **`19.5%`** | `2.5% / 9.0%` | Balanced volume/EU compromise (`34%` of EN `<think>` pool) |
| **`10B-FP0`** *(Option 1B)* | **`10.0B`** | `69.0%` (`6.90B`) | `14.5%` (`8.0% + 6.5%`) | **`0.0%`** | `14.5%` | `2.5% / 9.0%` | Pure assistant SFT (`0%` prose); relies on `EuroMS`+`Bridge` |
| **`20B-FP8`** *(Option 2A)* | **`20.0B`** | **`72.5%`** (`14.50B`) | `7.75%` (`4.75% + 3.0%`) | **`8.0%`** (`1.60B`) | `15.75%` | `1.25% / 5.5%` | **Uses `78%` of EN `<think>` pool**; tests `FinePDFs` anchoring |
| **`20B-FP0`** *(Option 2B)* | **`20.0B`** | **`80.5%`** (`16.10B`) | `7.75%` (`4.75% + 3.0%`) | **`0.0%`** | `7.75%` | `1.25% / 5.5%` | **Max clean reasoning (`16.1B`, `87%` of pool)**; lowest EU share |
| **Two-Stage `18B → 2–4B`** *(Opt. 3)* | **`20–22B`** | `~15.0B` *(Stg 1+2)* | `0% → 24%` *(anneal)* | `10% → 0–3%` | `10% → 27%` | `0% → 6% / 20%` | Full reasoning volume + high final EU/IF; needs 2-stage check |

---

## 5. Proposed Experiments to Resolve Open Mix Decisions

| Experiment | What It Directly Tests | Decision Metric(s) |
|---|---|---|
| **In Flight (`Exp 6A / 6B / 6C` + `Exp 1D / 1E`)** | `4B` high-EU (`27%` EU, `3%` FP) vs. `24B` max-scale (`15.5%` EU, `10%` FP) vs. `4B` `0%` FP, plus matched `0.5B` `SFT run3` & `Marianna v2` controls | Do diluted shares (`1%` SmolTalk2, `2.5%` EuroMS, `3%` Bridge, `10%` FP) hurt `Multi-IF T3`, `BFCL`, `/think` `LangOK`, or `Rep24`? |
| **Proposed `Exp 6D` (`10B-FP5` @ `0.5B`) & `Exp 6E` (`20B-FP0` @ `0.5B`)** | Subsampled **`10B-FP5`** (`19.5%` EU, `5%` FP) and **`20B-FP0`** (`7.75%` EU, `0%` FP, `80.5%` EN `<think>`), plus **`10B-FP0`** if `5%` FP shows `Rep24` drag | Maps the **EU representation curve (`27% → 19.5% → 15.5% → 7.75%`)** and isolates **`FinePDFs` `0%` vs. `5–8%` long-doc** at high-reasoning ratios |
| **Proposed `Exp 7A`: Unbalanced (`499M` 34L) vs. Balanced (`250M` 12L) `Silo EU Bridge`** | Identical `10B` mix comparing balanced 12L Bridge vs. full unbalanced (`87%` Big-5) Bridge | **Tests whether per-language balance matters:** does Big-5-heavy `[EU→EN<think>→EU]` transfer `/think` `LangOK` to `nl/pl/fi/sv` and Tier-C languages? |
| **Proposed `Exp 7B`: Tail-Only `FinePDFs` (22–29 smaller EU langs) vs. Uniform 34L vs. `0%`** | Targets `FinePDFs` strictly to the smaller EU languages with `< 3M` tokens in `Silo EU Bridge` (avoiding prose spend on Big-5) | Tests whether **tail-only `FinePDFs`** captures Tier-C retention at `~2–3%` share with minimal `Rep24`/`BFCL` drag |
| **Proposed `Exp 7C`: `0%` EU SFT Control (`LR 2e-5`)** | Pure-EN version of `20B-FP0` (`0%` `EuroMS`, `0%` Bridge, `0%` `FinePDFs`) | Quantifies how much EU retention comes from low LR (`2e-5`) alone vs. EU SFT data |

**Scaling Sequence:** Harvest active `Exp 4A–4D` / `5A–5B` / `6A–6C` / `1D–1E` → run `0.5B` decision pilots (`6D/6E`, `7A–7C`) → compare the **top 2 candidates at `2.0B` on the Full Prelude Eval Suite** → scale the winner to **`10B` or `20B` (`<= 2.0×`) saving intermediate checkpoints every `2B` tokens** (enabling direct tracking of the reasoning-lift vs. retention curve, optional `2B` Stage-2 anneal, and clean low-beta Stage-2 DPO).
