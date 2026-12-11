# Prelude 9B Clean SFT — Highest-Quality Datasets, Mix Constraints & Candidate Mixes

*Date: 2026-12-11 · Companion to **Clean Post-Training Ablation Results** (`prelude-clean-ablation-results.pdf`, covering all 18 completed `0.5B` pilots, per-language heatmaps, and dataset hygiene registry) and **Comprehensive Evaluation Report** (`prelude-9b-eval-report.pdf`).*

---

## 1. Purpose & Methodological Framing

Based on the empirical evidence and license/quality audits in the companion **Ablation Results** report, this memo lays out: (1) which vetted datasets we believe are the highest quality for clean Prelude SFT, (2) each dataset's strengths, weaknesses, and how they complement one another, (3) the hard volume, language-representation, and sequence-length (`max_seq_len`) constraints we face without over-repeating data, and (4) concrete **`10B` (Mid-Scale), `23–25B` (All-In `1×` Reasoning), and `43.5–47B` (All-In `2×` Full Scale)** candidate mixes plus targeted experiments to resolve open choices.

> [!IMPORTANT]
> **Methodological Caveats (Scale, Eval Variance & In-Flight Runs):**
> 1. **Scale gap (`0.5B` pilots vs. `37.7B–58.4B` prior runs):** The supporting pilot numbers below come from `0.5B`-token runs at `LR 2e-5` (`75×–100×` smaller than `Marianna SFT v2` and `Prelude SFT run3`). Matched `0.5B` recreations of `Prelude SFT run3` (`Exp 1D`) and `Marianna SFT v2` (`Exp 1E`) are running now for apples-to-apples controls.
> 2. **Single-seed runs & generative eval noise:** Each pilot is a single seed (`1` run). We treat small `1–4 pp` deltas on noisy or small-N generative benchmarks — especially **`AIME25` (`n=30`)** and **`GPQA Diamond` (`n=198`, single pass rather than `avg@8`/`pass@8`)** — as indicative only, weighting mix design on large, consistent shifts and verifiable corpus constraints.
> 3. **Latest completed & in-flight ablations:** The **3-point LR sweep (`Exp 5A/2C/5B`: `1e-5 / 2e-5 / 4e-5`) is now complete and decisively confirms `LR 2e-5`** (`1e-5` collapses `Multi-IF T3` `30.8% → 13.2%`; `4e-5` degrades EU bpb across all tiers `+0.017–0.023` and drops `EUROPA −4.5 pp`). All 4 Canary + `BFCL` + response-length audits for **`Exp 4A–4D` (`65k` Long-Context)** are also complete, while **`RULER 4k → 131k`** (`Exp 2C` + `4A–4D`), the paired **`FinePDFs` vs. `0% FinePDFs`** scale-ratio pilots (`Exp 6B, 6D–6H`), and branched **`15%` single-language `FinePDFs`** stress tests (`Exp 7D` French / `Exp 7E` Maltese) are actively running.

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
| **7** | **`LumiOpen/synth-long-context-SFT`** *(clean `<=65k`)* | Permissive | **`~2.00B+` tok** | EN · `/no_think` *(LC)* | Large permissive `4k–65k` retrieval, multi-doc QA, and summarization pool to preserve `prelude-base (256k)`'s `131k` `RULER` capability (`59.6%` @ `131k`). In `Exp 4A–4D`, all 4 arms preserved `FLORES+`/`WMT24++`, with `4D` (`+idk`) leading `BFCL` (`83.9%`) & `LangOK` (`99.6%`). | English-only; `Exp 4B` (`+RULER` overlap) inflated response length (`+673 ch`, `5.7%` trunc) and `Exp 4C` (`+asst>8k` echoes) suppressed `EUROPA` `<think>` (`0%`) and dipped `BFCL` (`79.4%`). Final `131k` retention verdict awaits `RULER 4k→131k`. |
| **8** | **`FinePDFs EU34` (Long-Doc Native Prose, `2k–16k+` tok)** | ODC-BY / Perm. | **`~880B+` tok** *(`~1.17T` Llama3)* | **All 34 Non-EN EU** · Native Prose | **`0/0/0` contamination** on `FLORES+`/`Bouquet`; **only clean EU source with massive volume in every single release language** (smallest lang Irish `ga` has `~260M` tok, §3.2); improved `FLORES+` (`0.842/0.876`), zero-shot `Bouquet` (`−0.024`), and `WMT en→xx` (`+0.29`). | **Non-assistant prose — watch verbosity & `<think>` bloat:** in `Exp 3B`, visible answer length stayed flat (`642→643 ch`) while `EUROPA` `<think>` traces doubled (`mean 1,202→2,480 ch`, `p90 1,510→5,691 ch`, `Rep24 13.8→23.8%`), and `BFCL` dipped `−4.3 pp`. Directly tested via paired `FP` vs. `FP0` runs (`Exp 6B, 6D–6H`) and single-language `15%` stress tests (`Exp 7D/7E`). |
| **9** | **`openeurollm-model-identity` (Clean 36L)** | OpenEuroLLM | **`0.78M` tok** | 35 EU + EN · `/no_think` | Clean brand, cutoff, and capability identity across all 36 languages after scrubbing ChatGPT denials, foreign scripts, and factual inversions. | Tiny fixed slice (`~0.01%`, capped at `1.56M` @ `2.0×`). |

### 2.2 How These Datasets Combine

No single dataset covers every capability, but their strengths are **strongly complementary**:
- **Reasoning backbone (`Silo-2C` + `Dolci-Think` = `18.60B` unique EN `<think>`):** Blending them 50/50 (`Exp 2E`) kept `Dolci-Think`'s hard-math lift (`33.3%` `AIME25`) and `Silo-2C`'s general chat/code fluency (`86.0%` `EUROPA`, `4.38%` `SimpleQA`, `78.8%` Known Recall) while achieving the **lowest thinking repetition (`9.6%`)** among all reasoning pilots.
- **Multilingual coverage + anti-drift (`Silo EU Bridge` + `EuroMultiSynth 33L` + optional `FinePDFs EU34`):** `EuroMS 33L` provides uniform `/no_think` coverage across 33 languages, **`Silo EU Bridge`** fixes `/think`-mode English drift (`10.2% → 89.0%` `LangOK`) and slashes `/think` fabrication (`11.8%`), and long-doc **`FinePDFs EU34`** is the only clean way to supplement all 34 EU languages (especially Irish, Maltese, and other Tier-C languages) at `10B–20B` volume.
- **Multi-turn IF, tool-use & long-context (`SmolTalk2 MT-IF` + `Dolci-Instruct` + `synth-long-context`):** `SmolTalk2` closes the Turn-3 IF drop (`+15.7 pp`), `Dolci-Instruct` maintains `81–84%` `BFCL` and `/no_think` `IFBench`, and `synth-long-context` bridges `4k–65k` retrieval. Meanwhile, historical checkpoints show Stage-2 DPO cuts fabrication `−59.6 pp` without losing Known Recall, so SFT can prioritize capability, fluency, and recall.

*(Licensing & source-selection note: **Llama-derived datasets** [e.g. `smol_magpie_ultra`, `smoltalk_multilingual8*`, `everyday_convs`] are strictly excluded due to the viral Llama license. Other upstream edge cases — such as `CC-BY-SA-4.0` subsets or proprietary-teacher English slices — remain open consortium policy questions; **`Propella-Excellent-SFT`** is deferred on EU-coverage and quality grounds [`0.0033%` across 29 EU langs, `16.2%` corrupted Japanese, `24.1%` `Rep24`, `71.4%` `BFCL`, `57.33` `WMT`], while its open-teacher `OpenThoughts3` / `Nemotron-Post-Training` EN STEM core remains cleanly accessible from upstream if extra math/code volume is needed. Raw `Dolci-Think-translated` [`35.2%` `filter_pass=False`] is held pending salvage [§4.4], and defective `EuroMS` `ka`/`ga` rows are scrubbed.)*

---

## 3. Mix Constraints & The EU-Representation Decision Point

### 3.1 Three Constraints Governing Our Mix Architecture

1. **High reasoning volume matters:** Earlier consortium reasoning SFT runs trained on **`37.7B–58.4B` tokens** (`Marianna SFT v2`: `37.7B` @ `1×`, `0%` EU SFT; `Prelude SFT run3`: `50.0B` @ `2×`, repeating `EuroMS` `~12×`; `Prelude v0.2`: `58.4B` @ `2×`). Hard reasoning capabilities (`AIME25`, `GPQA`, `PolyMath`, `LiveCodeBench`) benefit from exposing as much of our **`18.60B` clean EN `<think>` pool** (`37.20B` at `2×`) as possible. At `10B` we discard `66%` (`12.2B`) of our unique clean EN reasoning pool; throwing in **100% of our clean pool** yields **`23–25B` at `1×` reasoning** and **`43.5–47B` at `2×` reasoning** — directly matching prior full-scale volumes while staying strictly `<= 2.0×`.
2. **Hard `<= 2.0×` max-epoch ceiling:** Repeating any post-training dataset more than `2×` risks memorization and repetition loops. Rather than over-repeating small datasets or rebalancing mid-training, **we define each candidate mix directly at full scale (`10B`, `23–25B`, or `43.5–47B`) under `<= 2.00×` everywhere** and subsample those exact proportions down to `0.5B` (fast pilots) and `2.0B` (full-suite evaluation).
3. **Finite curated EU pool (`0.83B` unique) — don't artificially shrink it for balance:**
   - Our finite curated EU assistant data totals **`0.83B` unique (`499.4M` full `Silo EU Bridge` + `328.1M` `EuroMS 33L` → `1.65B` max @ `2.0×`)**, alongside **`125M` `SmolTalk2` (`250M` max @ `2.0×`)**.
   - Downsampling `Silo EU Bridge` from `499.4M` to `250M` just to enforce 12-language balance cuts available volume in half. Keeping the **full unbalanced `499.4M` pool** doubles EU Bridge capacity, and we can test directly whether Big-5-heavy `[EU→EN<think>→EU]` transfers `/think` language switching to smaller EU languages (§5).
   - Under `<= 2.0×`, curated EU dialogue naturally accounts for **`14.5%` at `10B`**, **`6.6–7.2%` at `23–25B` (`Max 1×`)**, and **`3.5–3.8%` at `43.5–47B` (`Max 2×`)** (with `SmolTalk2` moving `2.5% → 1.0–1.1% → 0.5–0.6%`).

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

**Key takeaway:** Even our **very smallest standalone language — Irish (`gle_Latn`, `~260M` Prelude-256k tokens)** — has `26×` more volume in `FinePDFs` than a language's entire `EuroMS` budget and `1,300×` more than Irish in `Silo EU Bridge`. Even at `3.50B` uniform `FinePDFs` in a `47B` mix (`103M`/lang), Irish is still only at `0.40×` epochs (and `0.23×` at `2.0B` in a `25B` mix).

### 3.3 Sequence Length (`max_seq_len`), Packing & Gradient-Balance Constraints

Across `LumiOpen/synth-long-context-SFT`, user prompts have `median = 30k tok`, `p90 = 141k tok`, and `max = 250k tok`, while **assistant answers have `median = 14 tokens`** (`idk` is literally **1 token** on a `112k`-token prompt). Because SFT masks prompt tokens and computes loss only on assistant tokens, packing extreme `131k–256k` sequences into the main SFT creates both **assistant-token gradient imbalance** (if averaged per sequence/rank rather than globally per valid token) and **$O(L^2)$ attention straggler stalls + Context Parallelism (`CP`) overhead**:

| `max_seq_len` Cutoff | Chat / Reasoning Covered | `synth-long-context` Retained | Throughput & Systems Cost (8× MI325X) | Practical Recommendation |
|---|---:|---:|---|---|
| **`32k`** (`32,768`) | `>99%` | `~50%` (`mh`, `sum`, short `mrcr`/`knots`) | `55–70k tok/s` *(measured)*, no CP | Baseline speed, but zero SFT supervision `>32k` |
| **`65k`** (`65,536`) *(recommended main SFT)* | **`~100%`** | **`~65–70%`** (all `graph-*` to `50k`, `mh`, `sum`, `knots-reco`, >50% `mrcr`/`perm`) + `2k–32k` `FinePDFs` | **`49–50k tok/s`** *(measured live in `Exp 4A–4D`; `0` OOM, only ~`10%` slower than `32k`, no CP!)* | **Best main-SFT operating point:** uses `varlen` FlashAttention-2 doc masking, global token-mean loss, `4–5%` LC share, and drops `1`-token `idk` rows |
| **`131k`** (`131,072`) | `~100%` | `~88–90%` (adds `65k–131k` tail) | Needs `CP=2–4`, `~25–35%` throughput drop | **Avoid in main `23–47B` SFT;** reserve for an optional `0.5B–1.0B` length-bucketed Stage-2 LC extension *only if* `Exp 4A–4D` `RULER @ 131k` degrades |
| **`256k`** (`262,144`) | `~100%` | `100%` (`<10%` of LC sits `>131k` = `<0.5%` of total mix) | Needs `CP=4–8`, heavy comms & straggler stalls | Not justified across `23–47B` tokens for `<0.5%` of data |

**Standing Stage-1 / Stage-2 Data Reserve Policy (`<= 1.80×` Stage 1 + `0.20×` Reserve = `<= 2.00×` Total):**
- **Plan a Stage 2 for every scaled run (with or without `131k` LC):** Rather than spending the full `2.00×` epoch budget in Stage 1, our standing approach for scaled mixes (`10B`, `23–25B`, `43.5–47B`) is to **cap Stage-1 epochs at `<= 1.80×` and hold back a `0.20×` reserve** across EU, `SmolTalk2`, and reasoning pools. This guarantees a clean, strictly `<= 2.00×` Stage-2 anneal/extension (`0.5B–2.0B` tokens at decayed LR) — either incorporating the naturally held-out **`65k–131k` tail of `synth-long-context` (`~600M–1.0B+` tok)** if `Exp 4A–4D` `RULER @ 131k` requires it, or focusing Stage 2 purely on short/medium EU & multi-turn IF annealing if `65k` Stage 1 already generalizes cleanly to `131k`.
- **Optional Heavy Two-Stage Anneal (`1.0×` Stage 1 → `1.0×` Stage 2):** If subsampled `23–47B` pilots show EU/IF dilution, we can also split curated EU (`EuroMS` + `Silo EU Bridge`) and `SmolTalk2` `1.0×` in Stage 1 and `1.0×` in a dedicated `2B–3B` Stage-2 anneal (`LR 5e-6 → 5e-7`), staying strictly `<= 2.00×` total.
- **Reproducible Materialization & Validation Pipeline:** Every candidate mix (`configs/mixes/*.yaml`) is now materialized deterministically and verified prior to training (`materialize_mix.py` + `validate_mix.py`: hard `<= 2.00×` cap, exact share tolerances, deduplication, empty-assistant removal, `<think>` closure, and leak scans).

---

## 4. Candidate Mix Ladder (`10B` → `23–25B Max 1×` → `43.5–47B Max 2×`, All `<= 2.0×`)

![Prelude 9B Clean SFT Candidate Ladder: 10B to 47B](../figures/clean-sft-mix-options.png)

### 4.1 Option 1: `10.0B` Mid-Scale Balanced Mix (`<= 2.0×`, With `5%` `FinePDFs` vs. `0%` `FinePDFs`)

Keeps curated EU dialogue relatively high (**`14.5%`**) and `SmolTalk2` at `2.5%`, at the cost of using only `34–37%` (`6.4B–6.9B`) of our `18.6B` unique clean EN reasoning pool.

| Dataset | Language / Mode | Unique Pool (`1.0×`) | **`10B-FP5`** *(+5% FP)* | **`10B` Tok (Epochs)** | **`0.5B` Pilot** | **`10B-FP0`** *(0% FP)* | **`10B` Tok (Epochs)** |
|---|---|---:|---:|---:|---:|---:|---:|
| **`Silo-SFT-v1 EN` (no-Rep24)** | EN · `<think>` | `12.60B` | `36.0%` | `3.60B` (`0.29×`) | `180.0M` | **`39.0%`** | `3.90B` (`0.31×`) |
| **`Dolci-Think-SFT EN` (MT-enr.)** | EN · `<think>` | `6.00B` | `28.0%` | `2.80B` (`0.47×`) | `140.0M` | **`30.0%`** | `3.00B` (`0.50×`) |
| **`Dolci-Instruct EN` (`tool_use`)** | EN · `/no_think` | `1.01B` / `1.5B` | `9.0%` | `0.90B` (`0.60×` HF) | `45.0M` | `9.0%` | `0.90B` (`0.60×` HF) |
| **`Silo EU Bridge` (Full 34L)** | 34 EU · `EU→EN<think>→EU` | `499.4M` | `8.0%` | `0.80B` (`1.60×`) | `40.0M` | `8.0%` | `0.80B` (`1.60×`) |
| **`EuroMultiSynth 33L`** *(binding)* | 33 EU · `/no_think` | `328.1M` | `6.5%` | `0.65B` (**`1.98×`**) | `32.5M` | `6.5%` | `0.65B` (**`1.98×`**) |
| **`FinePDFs EU34` (`2k–16k+`, incl. `et`)** | 34 EU · Long Prose | `~880B+` | **`5.0%`** | `0.50B` (`1.00×`, `14.7M`/L) | `25.0M` | **`0.0%`** | `0.00B` |
| **`synth-long-context` (`<=65k`)** | EN · `/no_think` LC | `2.00B+` | `5.0%` | `0.50B` (`0.25×`) | `25.0M` | `5.0%` | `0.50B` (`0.25×`) |
| **`SmolTalk2 MT-IF`** *(binding)* | EN · `<think>` MT-IF | `125.0M` | `2.5%` | `0.25B` (**`2.00×`**) | `12.5M` | `2.5%` | `0.25B` (**`2.00×`**) |
| **`model-identity` (36L)** | 36L · `/no_think` | `0.78M` | `~0.016%` | `1.56M` (`2.00×`) | `0.78M` | `~0.016%` | `1.56M` (`2.00×`) |
| **TOTAL** | **All 35 Languages** | **`~22.6B + FinePDFs`** | **`100.0%`** | **`10.00B`** *(max `2.00×`)* | **`0.50B`** | **`100.0%`** | **`10.00B`** *(max `2.00×`)* |

### 4.2 Option 2: `23–25B` All-In `1×` Reasoning Mix (`<= 2.0×`, Zero Reasoning Data Discarded)

Throws in **100% of our clean EN reasoning & instruct pools at `1.00×`** (`18.60B` EN `<think>` + `1.50B` `Dolci-Instruct` + `1.00B` `LC`) with **EU & `SmolTalk2` upsampled to `2.00×`** (`1.65B` curated EU dialogue + `0.25B` MT-IF) and optional `8%` (`2.00B`) `FinePDFs EU34`. Zero clean reasoning data is left on the table, while curated EU dialogue stays at `6.6–7.2%` (`14.6%` total EU with `FinePDFs`).

| Dataset | Language / Mode | Unique Pool (`1.0×`) | **`23B-FP0`** *(0% FP)* | **`23B` Tok (Epochs)** | **`0.5B` Pilot** | **`25B-FP8`** *(+8% FP)* | **`25B` Tok (Epochs)** |
|---|---|---:|---:|---:|---:|---:|---:|
| **`Silo-SFT-v1 EN` (no-Rep24)** | EN · `<think>` | `12.60B` | **`54.8%`** | `12.60B` (`1.00×`) | `274.0M` | `50.4%` | `12.60B` (`1.00×`) |
| **`Dolci-Think-SFT EN` (MT-enr.)** | EN · `<think>` | `6.00B` | **`26.1%`** | `6.00B` (`1.00×`) | `130.5M` | `24.0%` | `6.00B` (`1.00×`) |
| **`Dolci-Instruct EN` (`tool_use`)** | EN · `/no_think` | `1.50B` *(HF)* | `6.5%` | `1.50B` (`1.00×`) | `32.5M` | `6.0%` | `1.50B` (`1.00×`) |
| **`synth-long-context` (`<=65k`)** | EN · `/no_think` LC | `2.00B+` | `4.3%` | `1.00B` (`0.50×`) | `21.5M` | `4.0%` | `1.00B` (`0.50×`) |
| **`Silo EU Bridge` (Full 34L)** *(binding)* | 34 EU · `EU→EN<think>→EU` | `499.4M` | `4.3%` | `1.00B` (**`2.00×`**) | `21.7M` | `4.0%` | `1.00B` (**`2.00×`**) |
| **`EuroMultiSynth 33L`** *(binding)* | 33 EU · `/no_think` | `328.1M` | `2.8%` | `0.65B` (**`1.98×`**) | `14.1M` | `2.6%` | `0.65B` (**`1.98×`**) |
| **`SmolTalk2 MT-IF`** *(binding)* | EN · `<think>` MT-IF | `125.0M` | `1.1%` | `0.25B` (**`2.00×`**) | `5.4M` | `1.0%` | `0.25B` (**`2.00×`**) |
| **`FinePDFs EU34` (`2k–16k+`, incl. `et`)** | 34 EU · Long Prose | `~880B+` | **`0.0%`** | `0.00B` | `0.0M` | **`8.0%`** | `2.00B` (`1.00×`, `59M`/L) |
| **`model-identity` (36L)** | 36L · `/no_think` | `0.78M` | `~0.007%` | `1.56M` (`2.00×`) | `0.78M` | `~0.006%` | `1.56M` (`2.00×`) |
| **TOTAL** | **All 35 Languages** | **`~22.6B + FinePDFs`** | **`100.0%`** | **`23.00B`** *(max `2.00×`)* | **`0.50B`** | **`100.0%`** | **`25.00B`** *(max `2.00×`)* |

### 4.3 Option 3: `43.5–47B` All-In `2×` Full-Scale Mix (`<= 2.0×`, Matching Prior Consortium Volume)

Runs **`2.00×` epochs across the entire clean reasoning corpus (`37.2B` EN `<think>` tokens)** — matching `Marianna SFT v2` (`37.7B`) and `Prelude SFT run3` (`50B`) scale without exceeding `2.00×` on any dataset. Exposes the sharpest EU/IF dilution tradeoff (`3.5–3.8%` curated EU dialogue, `0.5–0.6%` `SmolTalk2`), making optional `7.4%` (`3.50B`) `FinePDFs EU34` (still `0.40×` on Irish) or a Stage-2 anneal especially relevant.

| Dataset | Language / Mode | Unique Pool (`1.0×`) | **`43.5B-FP0`** *(0% FP)* | **`43.5B` Tok (Epochs)** | **`0.5B` Pilot** | **`47B-FP7`** *(+7.4% FP)* | **`47B` Tok (Epochs)** |
|---|---|---:|---:|---:|---:|---:|---:|
| **`Silo-SFT-v1 EN` (no-Rep24)** | EN · `<think>` | `12.60B` | **`57.9%`** | `25.20B` (**`2.00×`**) | `289.7M` | `53.6%` | `25.20B` (**`2.00×`**) |
| **`Dolci-Think-SFT EN` (MT-enr.)** | EN · `<think>` | `6.00B` | **`27.6%`** | `12.00B` (**`2.00×`**) | `137.9M` | `25.5%` | `12.00B` (**`2.00×`**) |
| **`Dolci-Instruct EN` (`tool_use`)** | EN · `/no_think` | `1.50B` *(HF)* | `5.5%` | `2.40B` (`1.60×`) | `27.6M` | `5.1%` | `2.40B` (`1.60×`) |
| **`synth-long-context` (`<=65k`)** | EN · `/no_think` LC | `2.00B+` | `4.6%` | `2.00B` (`1.00×`) | `23.0M` | `4.3%` | `2.00B` (`1.00×`) |
| **`Silo EU Bridge` (Full 34L)** *(binding)* | 34 EU · `EU→EN<think>→EU` | `499.4M` | `2.3%` | `1.00B` (**`2.00×`**) | `11.5M` | `2.1%` | `1.00B` (**`2.00×`**) |
| **`EuroMultiSynth 33L`** *(binding)* | 33 EU · `/no_think` | `328.1M` | `1.5%` | `0.65B` (**`1.98×`**) | `7.5M` | `1.4%` | `0.65B` (**`1.98×`**) |
| **`SmolTalk2 MT-IF`** *(binding)* | EN · `<think>` MT-IF | `125.0M` | `0.6%` | `0.25B` (**`2.00×`**) | `2.9M` | `0.5%` | `0.25B` (**`2.00×`**) |
| **`FinePDFs EU34` (`2k–16k+`, incl. `et`)** | 34 EU · Long Prose | `~880B+` | **`0.0%`** | `0.00B` | `0.0M` | **`7.4%`** | `3.50B` (`1.00×`, `103M`/L) |
| **`model-identity` (36L)** | 36L · `/no_think` | `0.78M` | `~0.004%` | `1.56M` (`2.00×`) | `0.78M` | `~0.003%` | `1.56M` (`2.00×`) |
| **TOTAL** | **All 35 Languages** | **`~22.6B + FinePDFs`** | **`100.0%`** | **`43.50B`** *(max `2.00×`)* | **`0.50B`** | **`100.0%`** | **`47.00B`** *(max `2.00×`)* |

### 4.4 Architectural & Pool-Expansion Alternatives

If subsampled pilots show that `23–25B` or `43.5–47B`'s diluted EU/IF shares erode `/think` `LangOK`, `Multi-IF T3`, or `BFCL`:
1. **Two-Stage SFT (`21B` Stage-1 → `3B` Stage-2 Anneal, strictly `<= 2.0×`):** Stage 1 (`LR 2e-5 → 5e-6`) trains on `1×` of the large reasoning/LC pool plus `1×` of EU/MT-IF as a drift anchor; Stage 2 (`LR 5e-6 → 5e-7`) anneals for `3B` tokens using the held-out second `1×` epoch of `EuroMS`, `Silo EU Bridge`, and `SmolTalk2` (`~25%` curated EU dialogue, `~8%` MT-IF).
2. **Expand Clean EU & Unique Reasoning Pools:** (a) Salvaging `filter_pass=True` rows from `Dolci-Think-SFT-translated` (stripping Gemma-4 disclaimers & `el`/`cs` script glitches → `~1.0–1.5B` clean EU `<think>`) plus permissive `SmolTalk2` `multilingual8_no_think` raises the `2.0×` curated EU ceiling to `~3.5–4.5B`; (b) vetting an additional large reasoning pool (e.g., auditing clean subsets of `INTELLECT-3-SFT` once `Exp 1E` lands) would enable `35–45B` of *unique* `1×` reasoning rather than `2×` over `18.6B`.
3. **Near-All-English SFT + Downstream RL/DPO Steering:** Allocates `~95–100%` of SFT to EN reasoning/IF/tools/LC and relies on RL/DPO language-compliance rewards to steer EU output (higher risk given `Exp 2B`'s `10.2%` `/think` `LangOK`).

### 4.5 Side-by-Side Comparison of Candidate Mixes (All Strictly `<= 2.0×`, `65k` Main SFT)

| Option | Full Scale (`<= 2.0×`) | EN `<think>` Vol (`%` / Tok) | Curated EU Dialogue (`Bridge + EuroMS`) | `FinePDFs EU34` (Long Prose) | Total Non-EN EU | `SmolTalk2` / `Dolci-EN` | Primary Tradeoff |
|---|---:|---:|---:|---:|---:|---:|---|
| **`10B-FP5`** *(Option 1A)* | **`10.0B`** | `64.0%` (`6.40B`, `0.34×`) | **`14.5%`** (`8.0% + 6.5%`) | `5.0%` (`0.50B`) | **`19.5%`** | `2.5% / 9.0%` | Highest EU dialogue & IF share, but discards `66%` of clean EN `<think>` |
| **`10B-FP0`** *(Option 1B)* | **`10.0B`** | `69.0%` (`6.90B`, `0.37×`) | **`14.5%`** (`8.0% + 6.5%`) | **`0.0%`** | `14.5%` | `2.5% / 9.0%` | Pure assistant SFT (`0%` prose); still leaves `63%` of EN `<think>` unused |
| **`23B-FP0`** *(Option 2A)* | **`23.0B`** | **`80.9%`** (`18.60B`, **`1.00×`**) | `7.2%` (`4.3% + 2.8%`) | **`0.0%`** | `7.2%` | `1.1% / 6.5%` | **100% of clean reasoning at `1×`**, pure assistant SFT; lower EU share |
| **`25B-FP8`** *(Option 2B)* | **`25.0B`** | `74.4%` (`18.60B`, **`1.00×`**) | `6.6%` (`4.0% + 2.6%`) | **`8.0%`** (`2.00B`) | `14.6%` | `1.0% / 6.0%` | **100% of clean reasoning at `1×`** + `2.0B` 34L EU prose supplement |
| **`43.5B-FP0`** *(Option 3A)* | **`43.5B`** | **`85.5%`** (`37.20B`, **`2.00×`**) | `3.8%` (`2.3% + 1.5%`) | **`0.0%`** | `3.8%` | `0.6% / 5.5%` | **Matches prior full-scale volume (`37.2B` `<think>`)**, sharpest EU/IF dilution |
| **`47B-FP7`** *(Option 3B)* | **`47.0B`** | `79.1%` (`37.20B`, **`2.00×`**) | `3.5%` (`2.1% + 1.4%`) | **`7.4%`** (`3.50B`) | `11.0%` | `0.5% / 5.1%` | **Full `2×` reasoning scale** + `3.5B` `FinePDFs` EU anchoring (`0.40×` Irish) |
| **Two-Stage `21B → 3B`** *(Alt.)* | **`24.0B`** | `18.6B` (`1.00×` Stg 1+2) | `~4% → ~25%` *(anneal)* | `8% → 0–3%` | `12% → 25%` | `~0.6% → 8%` | Full `1×` reasoning + strong final EU/IF; needs 2-stage schedule check |

---

## 5. Proposed Experiments to Resolve Open Mix Decisions

| Experiment | What It Directly Tests | Decision Metric(s) |
|---|---|---|
| **Completed (`Exp 5A/5B` + `Exp 4A–4D` Canary/BFCL)** | 3-point LR sweep (`1e-5 / 2e-5 / 4e-5`) and `65k` LC orthogonal filter ablation (`4A` clean, `4B` +RULER, `4C` +echoes, `4D` +`idk`) | **`LR 2e-5` locked in;** `4D` leads `BFCL` (`83.9%`) & `LangOK` (`99.6%`); `RULER 4k→131k` actively running on `Exp 2C` + `4A–4D` to decide `131k` Stage-2 need |
| **In Flight (`Exp 1D/1E` + `Exp 6B, 6D–6H` Paired `FinePDFs` Ladder)** | Matched `0.5B` `SFT run3` & `Marianna v2` controls (`1D/1E`) + **all 3 paired `FinePDFs` vs. `0% FinePDFs` scale-ratio pilots** (`10B FP5/FP0`, `23–25B FP0/FP10`, `43.5–47B FP0/FP7`), built via `materialize_mix.py` | Measures `FinePDFs` vs. `0% FinePDFs` impact (quality + visible/`<think>` response length) across every dilution regime (`14.5% → 6.6% → 3.5%` curated EU) |
| **In Flight (`Exp 7D` FR / `Exp 7E` MT `15%` Single-Language `FinePDFs` Stress Tests)** | Branched extreme-signal test replacing broad EU prose with `15%` `FinePDFs` in **1 high-resource language (`7D`: French)** vs. **1 bottom-5 pretraining low-resource language (`7E`: Maltese)** | Directly tests whether `FinePDFs` induces rambling/verbosity or hurts high-resource languages (`fr` vs. untouched sister langs `es/it/de/nl`) while benefiting low-resource languages (`mt`) |
| **Next Proposed (`Exp 7A / 7B / 7C`: EU Bridge Balance, Tail-Only `FinePDFs`, `0%` EU Control)** | `7A`: Balanced 12L vs. full unbalanced 34L `Silo EU Bridge`; `7B`: Tail-only `FinePDFs` (smaller EU langs only); `7C`: Pure-EN `LR 2e-5` control | Resolves whether Big-5-heavy Bridge transfers `/think` `LangOK` to Tier-C languages and whether tail-only prose captures Tier-C retention without verbosity drag |

**Scaling Sequence:** Harvest active **`RULER 4k → 131k`** (`Exp 2C`, `4A–4D`), matched controls (`Exp 1D/1E`), paired **`FinePDFs` vs. `0% FinePDFs`** scale-ratio pilots (`Exp 6B, 6D–6H`), and branched **`FR`/`MT` `15%` `FinePDFs` verbosity stress tests** (`Exp 7D/7E`) → compare the **top 2 candidates at `2.0B` on the Full Prelude Eval Suite** → scale the winner to **`23–25B` (`Max 1×`) or `43.5–47B` (`Max 2×`) at `65k` (`LR 2e-5`, Stage-1 cap `<= 1.80×` with `0.20×` Stage-2 reserve), saving intermediate checkpoints every `2–4B` tokens**, followed by a planned Stage-2 anneal/LC extension (`<= 2.00×` combined) and clean low-beta DPO.
