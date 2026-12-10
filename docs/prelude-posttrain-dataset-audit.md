# Prelude 9B Post-Training — Dataset Inventory & Per-Language Quality Audit

*Snapshot: 2026-12-10 22:39 EET · Scope: Full dataset inventory, exact model lineage, and per-language sample quality audit across **Marianna Prelude SFT v2**, **Prelude v0.2 SFT (`prelude-sft-propella-excellent-v0.2`)**, **Prelude DPO-AD (`prelude-dpo-minus-dolci-instruct-antidegen` + SFT parents & sibling DPO ablations)**, and **Arjun's `r03` SFT mix**.*

*Companion structured JSON evidence:* [`figures/dataset_audit/`](../results/audits/) (`propella_excellent_sft.json`, `dolci_think_translated.json`, `euromultisynth_instruct.json`, `dolci_instruct_and_identity.json`, `prelude_reward_modeling.json`, `dolci_dpo_and_marianna.json`).

---

## 1. At-a-Glance Summary: Models, Stages, Datasets & Flagged Issues

### 1.1 Model → Stage → Dataset Overview

**Marianna SFT v2** (`marianna13/prelude-9b-sft-v2`)
- **Stage 0 — Mid-Training** (`marianna13/prelude-9b-midtrain-v1`, `4.50B` tok, 16k→128k YaRN)
  - `HuggingFaceFW/finepdfs` EU short replay (`4.05%` / `~182M` tok, 23 EU langs) — clean native prose (`4.3/5`), no obvious quality issues; missing 12 of Prelude's 35 release languages (§4.6)
  - `HuggingFaceFW/finepdfs` EN (`9.18%`), `Nemotron-Cascade-2` (`30.24%`), `Nemotron-Specialized/Terminal` (`19.29%`), `DCLM` + `Nemotron-CC` (`15.52%`) — no obvious quality issues detected
  - `UltraData-Stack-v3-L2` + `HuggingFaceCode/stack-v3` (`21.72%`) — licensing flag (`no_license` code); no obvious text-quality issues
- **Stage 1 — SFT** (`37.68B` seen tok, 1 epoch, LR `2e-5`, **0% dedicated EU SFT datasets**)
  - `PrimeIntellect/INTELLECT-3-SFT` (`75.6%` / `28.5B` tok, EN) — license unresolved; `OpenCodeReasoning-2` has ultra-long (`8.7k` med tok) repetitive `<think>` traces (`63%` 24-tok repeats); `0%` multi-turn IF (§4.6)
  - `open-thoughts/AgentTrove` (`19.3%` / `7.29B` tok, EN) — `20%` orphan `</think>` tags in raw trajectories; mixed proprietary teachers (§4.6)
  - `nebius/SWE-rebench-openhands-trajectories` (`2.8%` / `1.04B` tok, EN) — no obvious issues after Marianna's `resolved==1` filter (§4.6)
  - `nvidia/Nemotron-SFT-Instruction-Following-Chat-v3` (`2.4%` / `0.89B` tok, `/no_think`) — raw `chat` split is `50.6%` non-EN (`25%` CJK, `14%` Cyrillic, `8.4%` EU Latin); `IF` split is 100% single-turn (§4.6)

**Prelude v0.2 SFT** (`openeurollm/Prelude-SFT-Propella-Excellent-v0.2`, from `prelude-base@main` 256k)
- **Stage 1 — SFT** (`58.37B` seen tok = 2 epochs × `29.16B`, LR `8e-5`, 100% `openeurollm/Propella-Excellent-SFT`)
  - `nemotron/*` (`~79%` tok / `3.76M` rows: EN + `de/fr/it/es/ja`) — **`90.8%` English token illusion** (`~100%` of non-EN `<think>` traces are English); **Japanese (`16.1%` / `4.67B` tok, non-EU) leaks `14.9%` Chinese & `2%` Russian**; `17–20%` code-only answers; leaked Chinese translator notes (`1.1%` `de/es`) & Cyrillic subword splices (§4.3)
  - `smoltalk2/*` (`~16%` tok / `905k` rows) — `multilingual8_no_think` is clean (`4.0/5`), but `Qwen3_32B_think` splits leak `0.35–0.62%` CJK and use 100% EN `<think>` (§4.3)
  - `dolci/train` (`~1.5%` tok / `565k` rows, ~99% EN) — mostly clean EN; tiny EU tail answers Latvian/Dutch prompts in English JSON (§4.3)
  - `opb/train` (`~1.0%` tok / `533k` rows, EN) & `orca/*` (`~1.5%` tok / `429k` rows, EN) — no obvious quality issues detected (EN only)
  - *Dataset-wide EU coverage flag:* **29 of 35 EU release languages share just `290` rows (`0.0033%` tok; 7 languages literally `0` rows)**; raw HF snapshot also had a broken EOS token (`151645`) and missing BOS (§4.3)

**Prelude DPO-AD** (`openeurollm/prelude-dpo-ablation-minus-dolci-instruct-antidegen`, from `prelude-base@main` 256k)
- **Stage 1 — SFT Parent** (`openeurollm/prelude-sft-ablation-minus-dolci-instruct`, `50.0B` seen tok = 2 epochs × `25B`, LR `8e-5`)
  - `openeurollm/Propella-Excellent-SFT` (`80.0%` / `20.0B` tok/ep) — same issues as Prelude v0.2 above (§4.3)
  - `openeurollm/Dolci-Think-SFT-translated-decontaminated-v0.1` (`10.0%` / `2.5B` tok/ep, 12 EU langs, native-lang `<think>`) — **`35.2%` of tokens (`56–64%` in `cs/de/el/es/fi/fr`) are `filter_pass=False` looping/truncated rows** still shipped in the repo; even in `pass=True`, **`1.9–7.5%` start with Gemma-4 translator disclaimers**, **`30.5%` Greek & `15.9%` Czech mix foreign scripts mid-word**, and prompts asking for *"English"* are paired with non-English answers (§4.2)
  - `openeurollm/EuroMultiSynth-Instruct-decontaminated-v0.1` (`10.0%` / `2.5B` tok/ep, 35 langs, `/no_think`) — 14 major languages are clean (`4–5/5`), but **12 Tier-B/C languages have Gemma-4 mid-word foreign-script glitches** (`el 16.1%` + `<unused30>`, `ka 12.0%`, `sl 8.8%`, `mt 8.4%` Arab) & gibberish (`ga` `1/5`); Serbian is `100%` Latin / `0%` Cyrillic (§4.4)
  - `openeurollm/openeurollm-model-identity` (`<0.1%` / `5,508` train rows, 36 langs) — foreign-script injections in `16/35` non-EN languages (`hu 9.8%`, `sr 7.8%`, `eu 6.5%`); factual inversions (`hu` claims Prelude is *"weakest"* in EN/DE/FR/ES; `mt` sets cutoff to *"end of 2026"*) (§4.5)
  - *(Sibling SFT tracks `all-data` & `minus-dolci-think` also included `Dolci-Instruct-SFT-translated` [`6.7–10%`], which had `5.6–13%` truncated answers, 1-step role inversion on tool dialogues in 11/12 langs, and invalid decimal-comma JSON — dropped before `DPO-AD`, §4.5)*
- **Stage 2 — DPO** (`255,562` pairs, 1 epoch, LR `1e-6`, **`thinking_conditioning.enable: false`** template mismatch vs. SFT)
  - `openeurollm/prelude-reward-modeling` (`48.2%` / `123.1k` pairs, 38 EU langs, `1.87×` upsampled) — **`25%` of winning answers relied on `5.9k`-char hidden CoT stripped before DPO**; frontier models win `78–95%` vs Prelude `18–26%`; **`6.2%` CJK + `5.6%` Cyrillic leaks in non-EN winners**; **`~20%` forced-choice "both bad" winners**; **`2.68×` longer Markdown essay translation winners**; `6.2%` wrong-language winners; `+43.8%` epistemic entity denials (§4.1)
  - `openeurollm/Dolci-Instruct-DPO-translated` EN only (`48.2%` / `123.1k` pairs) — strong verbosity/outro bias (`64%` longer, `25% >= 2×`, `1.55×` outros, `2.33×` MT framing) and `2.57×` broad refusal preference (incl. GPT-4.1 refusing benign comedy/roleplay prompts) (§4.6)
  - `allenai/wildguardmix` (`2.0%` / `5.0k` pairs, EN: `2.5k` harmful refusal / `2.5k` benign compliance) — **audited (`4.0/5`), no obvious quality issues detected**; balanced length (`0.42×` on harmful, `2.24×` on benign compliance, pushing *against* benign over-refusal); unlikely driver of multilingual regressions (§4.6)
  - `anti-degeneration-run3` (`1.7%` / `4.4k` pairs = `2,944 × 1.5`, 37 langs, `DPO-AD` only) — **directly audited (`2.6 / 5`)**: `chosen` (`2,752` med chars) is **`8.8×` shorter** than looping `rejected` (`24,264` med chars, `84.6%` looping), creating strong early-stopping/short-answer pressure, YET **`19.4%` of `chosen` rows STILL loop (`rep12 >= 3`, `10.6% >= 5×`)**; `chosen` has **`2.05×` more refusals/caveats** (`1.39% vs 0.68%`), aligning with `+AD`'s measured `+6.83 pp` `SimpleQA` abstention bump; `en` bucket is polluted with mislabeled Russian/Kyrgyz gibberish/broken Korean/Chinese/Arabic, plus `15` Georgian (`ka`) rows and off-prompt hallucinations (§4.7)

**Arjun `r03` SFT** *(staged on TensorWave, `exps/sft-r03-hyperparameter-sweeps`, from `prelude-base@main` 256k)*
- **Stage 1 — SFT** (`2.82B` seen tok = 2 epochs × `1.41B`, LR `2e-5`, `/no_think` instruct mix)
  - `allenai/Dolci-Instruct-SFT` strict-EN (`75.0%` rows / `71.4%` tok) — no obvious quality issues detected (clean ODC-BY English instruct)
  - `openeurollm/EuroMultiSynth-Instruct` 35L (`25.0%` rows / `28.6%` tok = `403M/ep`) — **immediate pre-run bugs:** `kat_Geor` (`0.48 chars/tok` byte-fallback, non-release) burns **`12.14%` of the entire EU synthetic token budget** on `1.27×` duplicate rows; Gemma-4 mid-word script glitches in 12 langs (`el 16.1%`, `sl 8.8%`, `mt 8.4%`); `gle_Latn` gibberish (`1/5`); `srp` `0%` Cyrillic (§4.4, §5)

### 1.2 Controlled Causal Attribution (Live 21-Run Before/After Evaluation Sweep)

> [!IMPORTANT]
> **Now directly measured (no longer confounded hypothesis):** We evaluated all **4 before-DPO SFT leave-one-out parents** (`prelude-sft-ablation-{all-data, minus-dolci-think, minus-dolci-instruct, minus-euromultisynth}`) and all **4 after-DPO checkpoints** (`prelude-dpo-{all-data, minus-dolci-think, minus-dolci-instruct, minus-dolci-instruct-antidegen}`) under identical harness settings (`bpb_eu` 35L, `WMT24++` 15L `/no_think`, `SimpleQA` 9L `/no_think`; `0` NaNs, `0.0%` API errors; full JSON in [`causal_ablation_evals.json`](../results/audits/causal_ablation_evals.json)).

![Controlled Causal Attribution Across SFT, Multilingual Datasets, DPO, and Anti-Degeneration](../figures/dataset-audit-causal-decomp.png)

**Exact measured causal decomposition of `Base 256k → Prelude DPO-AD`:**

1. **Perplexity / Base-Distribution Shift (`FLORES+ 35L +0.568 bpb`): `83.6%` is SFT (`LR 8e-5 × 2 ep + Propella`), `16.2%` is DPO (no AD), `0.1%` is `+AD` — and `EuroMultiSynth` was strongly *protective*!**
   - `Base 256k` (`0.829`) → **`SFT run3` (`1.304`, `+0.475` = `83.6%`)** → **`DPO no-AD` (`1.396`, `+0.092` = `16.2%`)** → **`DPO-AD` (`1.397`, `+0.001` = `0.1%`)**.
   - **Key surprise overturning a naive "drop EuroMultiSynth" hypothesis:** Comparing `SFT all-data` (`1.286` FL35L / `1.475` Tier-C) vs. **`SFT minus-euromultisynth` (`1.647` FL35L / `2.054` Tier-C!)**, including `EuroMultiSynth-Instruct` **saved `-0.361 bpb` overall, `-0.579 bpb` on Tier-C, and `+4.05 chrF++` on `WMT24++`**! Even with Gemma-4 script glitches in 12 languages, having 35-language `EuroMultiSynth` prevented catastrophic Tier-C forgetting under `LR 8e-5` + `Propella-Excellent` starvation — so **cleaning and keeping `EuroMultiSynth` (not dropping it)** is the right move.
   - Similarly, keeping `Dolci-Think-SFT-translated` (`all-data` vs `-dolci-think`) improved SFT `bpb` (`-0.038`) and prevented `/no_think` collapse during DPO (`dpo-minus-dolci-think` leaked `<think>` on `15.4%` of `WMT24++` items and crashed to `43.05 chrF++ / 11.45 BLEU`).
2. **Translation Collapse (`WMT24++ -9.59 chrF++ / -16.59 BLEU`) & Output Bloat (`71 → 147` tok): `65.1%` is caused directly by the DPO stage (`Prelude-RM` + `Dolci-DPO EN` + `thinking_conditioning=false`), NOT SFT and NOT `+AD`!**
   - Before DPO, **`SFT run3`** stayed clean and concise (**`55.98` chrF++ / `28.24` BLEU**, `80.1` avg tok, `0.18%` trunc — only `-3.01 chrF++` below Base 256k).
   - Applying **DPO (no AD)** caused an immediate **`-6.24 chrF++ / -11.60 BLEU` drop** (`49.74` / `16.64`), inflated avg output length **`+75%`** (`80.1 → 140.5` tok), and spiked truncation **`25×`** (`0.18% → 4.57%`) via unsolicited commentary/explanations. Adding **`+AD`** added only `-0.34 chrF++` (`3.5%`).
3. **`SimpleQA` Over-Abstention (`0.1% → 35.3%`) & EU-8 Recall Collapse (`4.44% → 0.56%`): `71.5%` of the abstention surge is caused by DPO (no AD), plus `19.4%` by `+AD`!**
   - Before DPO, **`SFT run3`** abstained on only **`3.28%`** (`2.56%` EU-8 acc, `134.6` avg tok, `0.0%` `<think>` leak).
   - **DPO (no AD)** collapsed EU-8 recall to **`0.50%`** (`-2.06 pp`), jumped abstention **`8.7×` to `28.50%`** (`+25.22 pp`), doubled answer length (`261.1` tok), and introduced `3.0%` `<think>` leakage. Adding **`+AD`** pushed abstention another `+6.83 pp` to **`35.33%`**.

#### Complete Controlled Before/After Ablation Table (12 Checkpoints, Harness-Matched)

| Model / Checkpoint | FLORES+ 35L bpb ↓ | Tier-C (13L) bpb ↓ | `eng_Latn` bpb ↓ | WMT24++ chrF++ ↑ | WMT24++ BLEU ↑ | MT Avg Tok | MT Trunc % | SimpleQA EU-8 ↑ | SimpleQA Abst % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Prelude Base (4k)` (5-shot) | `0.824` | `0.882` | `0.842` | `59.07` | `32.79` | `71.2` | `0.07%` | `4.56%` | `0.00%` |
| `Prelude Base (256k)` (5-shot) | `0.829` | `0.886` | `0.846` | `58.99` | `32.74` | `71.2` | `0.03%` | `4.44%` | `0.06%` |
| `Marianna SFT v2` (`LR 2e-5 × 1ep`) | `0.862` | `0.921` | `0.863` | `57.80` | `30.70` | `71.5` | `0.05%` | `4.19%` | `0.11%` |
| `Prelude v0.2 SFT` (`100% Propella`) | `1.348` | `1.507` | `1.076` | `51.04` | `22.89` | `99.2` | `2.48%` | `2.12%` | `1.56%` |
| **SFT `run1`: `all-data`** *(before DPO)* | `1.286` | `1.475` | `1.133` | `55.71` | `27.85` | `82.2` | `0.33%` | `2.12%` | `9.72%` |
| **SFT `run2`: `-dolci-think`** *(before DPO)* | `1.324` | `1.500` | `1.159` | `56.38` | `28.61` | `80.7` | `0.17%` | `0.81%` | `24.06%` |
| **SFT `run3`: `-dolci-instruct`** *(DPO-AD parent)* | **`1.304`** | **`1.476`** | **`1.138`** | **`55.98`** | **`28.24`** | **`80.1`** | **`0.18%`** | **`2.56%`** | **`3.28%`** |
| **SFT `run4`: `-euromultisynth`** *(no EuroMS!)* | **`1.647`** | **`2.054`** | `1.176` | `51.66` | `25.59` | `107.2` | `3.07%` | `1.06%` | `12.06%` |
| **DPO: `all-data`** *(after DPO, no AD)* | `1.350` | `1.534` | `1.221` | `50.16` | `17.68` | `139.7` | `4.87%` | `1.81%` | `17.67%` |
| **DPO: `-dolci-think`** *(after DPO, no AD)* | `1.418` | `1.586` | `1.310` | `43.05` | `11.45` | `239.7` | `16.25%` | `0.75%` | `28.44%` |
| **DPO: `-dolci-instruct`** *(after DPO, no AD)* | **`1.396`** | **`1.564`** | **`1.274`** | **`49.74`** | **`16.64`** | **`140.5`** | **`4.57%`** | **`0.50%`** | **`28.50%`** |
| **`Prelude DPO-AD`** *(`-dolci-inst +AD`)* | **`1.397`** | **`1.563`** | **`1.275`** | **`49.40`** | **`16.15`** | **`146.9`** | **`4.23%`** | **`0.56%`** | **`35.33%`** |

*(Remaining confounder still open inside Stage 1 SFT: `LR 8e-5 × 2 ep` vs. `Propella-Excellent-SFT` data — Arjun's upcoming `r03` sweep and our overnight `Exp 1A/1B/1C` at `LR 2e-5` will separate that directly.)*

#### 1.2b Forgetting Onset Trajectory Across Intermediate Checkpoints (`0 → 2.0 ep`, All 4 SFT Ablation Tracks)

> [!IMPORTANT]
> **Answering how quickly forgetting sets in (`54` new harness-matched runs across all `24` intermediate checkpoints of `all-data`, `minus-dolci-instruct`, `minus-dolci-think`, and `minus-euromultisynth`; `0` NaNs, `0.0%` errors, `0.00%` `<think>` leak; full JSON in [`forgetting_trajectory.json`](../results/forgetting/forgetting_trajectory.json)):**

![Prelude 9B SFT Forgetting Onset Trajectory Across All 4 Ablation Tracks](../figures/dataset-audit-forgetting-curve.png)

1. **Forgetting is an immediate early-Epoch-1 high-LR (`8e-5`) shock — NOT Epoch-2 overfitting:**
   - By the **very first checkpoint (`step-5000`/`6000` = `0.21–0.25 epochs`, just 10–12% of training)**, **`58%–67%`** of the entire 2-epoch `FLORES+ 35L bpb` forgetting has ALREADY occurred across all 4 tracks (`0.829 → 1.108–1.113` with `EuroMS`, and `0.829 → 1.377` without `EuroMS`).
   - By **`~1.0 epoch` (`step-22k/25k`)**, **`91%–96%`** of total 2-epoch `bpb` forgetting is already complete; Epoch 2 (`1.0 → 2.0 ep`) adds only `+0.03–0.04 bpb` and plateaus during LR decay.
2. **Without `EuroMultiSynth` (`minus-euromultisynth`), Tier-C collapses instantaneously:** By `0.25 ep`, Tier-C `bpb` jumps `+0.820` (`0.886 → 1.706` vs. `~1.24` on the 3 tracks with `EuroMS`), hitting `98%` of its `2.05 bpb` ceiling by `0.71 ep` (`2.068`).
3. **`WMT24++` MT shows a dramatic Peak-LR Trough + Epoch-2 Decay Recovery across all 4 tracks:** Translation hits its **worst** score at `0.21–0.25 ep` (`-4.4` to `-5.3 chrF++` with `EuroMS`; **`-9.91 chrF++` / `-13.16 en→xx`** without `EuroMS`), then **recovers `+1.5` to `+2.7 chrF++`** during Epoch-2 LR decay. **Operational takeaway:** Early-stopping an `LR 8e-5` run at 1 epoch gives `91–96%` of the `bpb` forgetting *and* worse MT than finishing decay — you must lower peak LR (`1e-5–2e-5`) AND include clean EU35 coverage from step 1.
4. **`SimpleQA` factual recall (`minus-dolci-instruct`) erodes across Epoch 1 (`0 → 0.83 ep`) without over-abstention:** EN drops `4.50% → 2.00% (0.21 ep) → 0.00% (0.83 ep)` and EU-8 drops `4.44% → 4.00% → 3.56% → 3.19% → 1.50% (0.83 ep)` before stabilizing around `2.0–2.6%`, while abstention stays `<= 3.3%` throughout SFT.
5. **`OELLM-Hallucination (10 EU Langs)` proves 100% of European entity recall collapse happens in early Epoch-1 SFT (`0 → 0.42 ep`) — while DPO slashes Fabrication `-60 pp` with ZERO recall loss:**
   - Relative to `Marianna SFT v2` (`53.8%` Known EU Recall) and our first low-LR (`2e-5`) pilot **`Exp 1A` (`76.2%` Known EU Recall, `0.0%` over-refusal, `98.4%` lang match!)**, Track A (`LR 8e-5`) already plunges to **`37.5%`** at `step-5000` (`0.21 ep`), halves again to **`18.8%`** by `step-10000` (`0.42 ep`), hits an `8.8%` trough at `step-15000` (`0.63 ep`), and finishes SFT at **`16.2%`** (`step-47926`) while driving over-refusal up to `20.0%–22.5%`.
   - Applying **DPO (no AD)** holds/lifts Known EU Recall (`16.2% → 17.5%`), slashes **Fabrication `-59.6 pp`** (`72.3% → 12.7%`), and cuts Over-Refusal (`20.0% → 6.2%`); **`+AD`** moves Fabrication `12.7% → 8.2%` at a `+6.3 pp` Over-Refusal cost (`6.2% → 12.5%`). **Conclusion:** Preserve EU factual memory via low-LR (`2e-5`) clean SFT first (`76.2%` Known Recall!), then apply clean DPO to slash fabrication without losing EU knowledge.

| Track (all `LR 8e-5`, 50B tok = 2.0 ep) | `0.0 ep` (Base) | `~0.25 ep` (`5k/6k`) | `~0.45 ep` (`10k/11k`) | `~0.70 ep` (`15k/17k`) | `~0.95 ep` (`22k/25k`) | `1.75 ep` (`42k`) | `2.00 ep` (Final) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`all-data`** — FL35L bpb / WMT chrF++ | `0.829` / `59.0` | `1.108` (`61%`) / `54.2` | `1.186` / `54.6` | `1.222` / `55.2` | `1.256` (`93%`) / `54.9` | `1.291` / `55.6` | `1.286` / `55.7` |
| **`-dolci-instruct`** — FL35L bpb / WMT chrF++ | `0.829` / `59.0` | `1.109` (`59%`) / `54.6` | `1.178` / `54.5` | `1.255` / `54.8` | `1.273` (`94%`) / `55.4` | `1.307` / `55.9` | `1.304` / `56.0` |
| **`-dolci-instruct`** — **Halu 10L Known ↑ / Fab ↓** | *`76.2%` (`Exp 1A`) / `53.8%` (Marianna)* | **`37.5%` / `96.4%`** | **`18.8%` / `82.3%`** | **`8.8%` / `87.3%`** | **`16.2%` / `80.9%`** | `12.5%` / `71.8%` | **`16.2%` / `72.3%`** *(→ DPO: `17.5%`/`12.7%` → `+AD`: `18.8%`/`8.2%`)* |
| **`-dolci-think`** — FL35L bpb / WMT chrF++ | `0.829` / `59.0` | `1.113` (`58%`) / `53.7` | `1.209` / `54.7` | `1.246` / `55.1` | `1.278` (`91%`) / `55.0` | `1.320` / `56.1` | `1.324` / `56.4` |
| **`-euromultisynth`** — FL35L (Tier-C) / WMT | `0.829` (`0.886`) / `59.0` | **`1.377` (`1.706`, `67%`) / `49.1`** | `1.569` (`1.967`) / `50.7` | `1.635` (`2.068`) / `50.0` | `1.611` (`1.997`, `96%`) / `50.5` | `1.654` (`2.060`) / `51.6` | `1.647` (`2.054`) / `51.7` |

![Prelude Post-Training Lineage & Co-Occurring Eval Shifts](../figures/dataset-audit-lineage-risk.png)

### 1.3 Ranked Candidate Risk Factors (Directly Measured Defects & Hypothesized Eval Mechanisms)

| Rank | Dataset | Tracks Exposed | Quality Grade | Verified Defect Summary (Plain English) | Hypothesized Eval Impact *(causal split running)* |
|---:|---|---|---:|---|---|
| **1** | **`openeurollm/prelude-reward-modeling`** (`preferences.jsonl`, 38 EU langs) | **DPO-AD (`48.2%` pairs, `1.87×` upsampled)** & all 4 DPO runs | **2.0 / 5** *(0 Grade-5, 8 Grade-1 langs)* | 1 in 4 winning answers came from hidden chain-of-thought that was stripped before DPO; frontier models win 78–95% while Prelude loses 74–82%; `6.2%` CJK & `5.6%` Cyrillic leaks inside non-EN winners; `~20%` forced-choice pairs where judges called *both* answers broken; translation winners are `2.68×` longer Markdown essays; `6.2%` wrong-language winners; `+43.8%` more "does not exist" denials on factual queries | Candidate driver of DPO-AD's MT verbosity/chrF++ drop, SimpleQA entity denials, and part of `+0.573 bpb` |
| **2** | **`openeurollm/Dolci-Think-SFT-translated-decontaminated-v0.1`** (12 EU langs) | **DPO-AD SFT parent (`10%` tok = `5B`)**, `dpo-all-data` | **2.0 / 5** *(2 Grade-1, 8 Grade-2 langs)* | `35.2%` of tokens (`56–64%` in `cs/de/el/es/fi/fr`) are failed/truncated/looping rows still shipped in the repo; even among rows that passed filtering, `1.9–7.5%` start with Gemma-4 translator disclaimers (*"Since the provided text is Python code..."*), `30.5%` of Greek & `15.9%` of Czech mix foreign alphabets mid-word, and prompts asking for *"English"* are paired with non-English answers | Candidate driver of translator-commentary leakage, instruction/language disobedience, and SFT-stage `bpb` drift |
| **3** | **`openeurollm/Propella-Excellent-SFT`** (`OpenEuroLLM-Excellent-SFT-langid`) | **Prelude v0.2 (`100%`, `58.4B` tok)** & **DPO-AD SFT parent (`80%`, `40B` tok)** | **1.8 / 5** *(multilingual)* | `90.8%` of all tokens are actually English (non-EN `<think>` traces are ~100% English); 29 of 35 EU release languages share just `290` rows (`0.0033%`; 7 have 0 rows); Japanese (non-release) uses `16.1%` of tokens with `14.9%` Chinese leaks; German/Spanish/French/Italian math rows leak Chinese translator instructions and Cyrillic subwords | Candidate driver (alongside `LR 8e-5` × 2 ep) of `v0.2`'s Tier-C starvation (`+0.70 bpb`), fluency drop, and MT loss |
| **4** | **`openeurollm/EuroMultiSynth-Instruct-decontaminated-v0.1`** (35 langs) | **DPO-AD SFT parent (`10%` tok = `5B`)** & **Arjun `r03` (`25%` rows / `28.6%` tok!)** | **3.0 / 5** *(7 Grade-5, 11 Grade-2, 1 Grade-1)* | Clean in 14 major languages (`de/fr/es/it/pt/pl/tr` are 5/5), but `Gemma-4-31B-it` injects foreign alphabets mid-word across 12 Tier-B/C languages (`el 16.1%` + `<unused30>`, `ka 12.0%`, `sl 8.8%`, `mt 8.4%` Arab); Irish (`ga`) is incoherent gibberish (`1/5`); Serbian is 100% Latin (`0%` Cyrillic); in `r03`, Georgian (`ka`) byte-fallback silently burns `12.14%` of all synthetic tokens | Candidate driver of Tier-C degradation in SFT parent; **immediate hygiene fix needed before Arjun's `r03`** |
| **5** | **`openeurollm/Dolci-Instruct-DPO-translated` (`en`)** | **DPO-AD (`48.2%` pairs)** & all 4 DPO runs | **3.4 / 5** *(EN)* | `Dolci-DPO EN` rewards longer answers (`64%` longer, `25% >= 2×`), chatty outros (`1.55×`), Markdown tables (`8.3×`), translation commentary (`2.33×`), and broad refusals (`2.57×`, incl. GPT-4.1 refusing benign comedy/roleplay prompts) | Co-driver of DPO-AD's `2–4×` MT verbosity/truncation & over-cautious refusals |
| **6** | **`anti-degeneration-run3`** (`preferences_dpo_decontam.parquet`, 37 langs) | **`Prelude DPO-AD` only (`1.73%` pairs = `2,944 × 1.5`)** | **2.6 / 5** *(directly audited)* | `chosen` (`2.8k` med chars) is `8.8×` shorter than runaway looping `rejected` (`24.3k` med chars, `84.6%` looping), yet **`19.4%` of `chosen` STILL loop (`rep12 >= 3`)**; `2.05×` more refusals in `chosen`; `en` split polluted with mislabeled RU/KY/KO/ZH/AR gibberish; `15` `ka` rows; off-prompt hallucinated `chosen` (§4.7) | Directly measured in causal sweep: **`+AD` added `+6.83 pp` `SimpleQA` abstention (`28.5% → 35.3%`)** while having near-zero effect on `bpb` (`+0.001`) or `WMT24++` (`-0.34 chrF++`) |
| **7** | **`openeurollm/Dolci-Instruct-SFT-translated-decontaminated-v0.1`** *(dropped in DPO-AD)* | `dpo-all-data` & `dpo-no-dthink` SFT parents *(excluded in `run3` / `DPO-AD`)* | **2.6 / 5** *(12 langs)* | `5.6–13.0%` mid-word truncated answers (~500k rows); **1-step role shift** across all tool-calling dialogues in 11/12 languages (system labeled as `user`, user labeled as `assistant`); `1.8–5.2%` dropped turns; broken translated JSON with decimal commas (`{"k": 0,0111}`) | Consistent with why dropping it in `run3`/`DPO-AD` improved `Multi-IF` & formatting |
| **8** | **`openeurollm/openeurollm-model-identity`** (v3.1, 36 langs) | All 4 DPO SFT parents (`5,508` train rows) | **3.6 / 5** *(7 Tier-4 langs)* | `Gemma-4-31B-it` foreign-script glitches in `16/35` non-EN languages (11 alien scripts); factual inversions (`hu` claims Prelude is *"the weakest"* in EN/DE/FR/ES; `mt` sets cutoff to *"end of 2026"*); garbled Irish/Basque/Maltese; English prompt-pairing mismatches | Identity/cutoff misstatements in affected Tier-B/C languages |
| *(Ref)* | **Marianna SFT v2 English Corpora** (`INTELLECT-3`, `AgentTrove`, `Nebius`, `Nemotron-IF-Chat-v3`) | **Marianna SFT v2 (`100%`)** | **3.7 / 5** *(EN)*; **`4.3/5` FinePDFs EU** | `OpenCodeReasoning-2` has ultra-long (`8.7k` med / `17.6k` p90 tok) repetitive `<think>` traces (`63.2%` 24-tok repeats); `Nemotron-IF` redrafts up to `7×` inside `<think>`; `0%` multi-turn IF; `Nemotron-chat` has `39.4%` raw CJK+Cyrillic; `midtrain-v1` `FinePDFs` EU replay is `96.7–100%` clean native prose | Consistent with Marianna's `LCB v6` 32k caps, `EUROPA Rep24`, weak `IFBench`/`Multi-IF`, & clean EU retention |

---

## 2. Per-Model Stage & Dataset Breakdown (Volumes & Flagged Issues)

*Exact before/after DPO pairs available on HF / TensorWave for causal attribution:* **`SFT run1 → DPO all-data`**, **`SFT run2 → DPO minus-dolci-think`**, and **`SFT run3 → DPO minus-dolci-instruct` → `Prelude DPO-AD` (`+AntiDegen`)**.

### 2.1 Detailed Stage-by-Stage Dataset Tables by Track

#### Track 1 — Marianna Prelude SFT v2 (`marianna13/prelude-9b-sft-v2`)
*Base lineage:* `prelude-base@post-anneal` (`4k`) → **Stage 0: `midtrain-v1`** → **Stage 1: `sft-v2`** *(no DPO stage)*.

**Stage 0 — Mid-Training (`marianna13/prelude-9b-midtrain-v1`, 4 stages `16k→128k YaRN`, `4.50B` seen tok):**

| Dataset | Share / Volume | Languages & Mode | Quality | Flagged Issues (see §4) |
|---|---:|---|---:|---|
| `HuggingFaceFW/finepdfs` (EU short replay ≤4k) | **4.05%** (~182M tok) | 23 EU official langs (raw prose) | **4.3 / 5** | Clean native prose (`96.7–100%` LID, `0%` CJK); **missing 12 of Prelude's 35 release langs** (§4.6) |
| `HuggingFaceFW/finepdfs` (EN long + short) | **9.18%** (~413M tok) | English (raw docs) | — | No obvious quality issues detected |
| `nvidia/Nemotron-Cascade-2-SFT-Data` | **30.24%** (~1.36B tok) | English (math/chat/SWE/sci/IF) | — | No obvious quality issues detected (not individually sampled) |
| `nvidia/Nemotron-Pretraining-Specialized-v1` + `Terminal` | **19.29%** (~868M tok) | English (STEM/reasoning/terminal) | — | No obvious quality issues detected (not individually sampled) |
| `openbmb/UltraData-Stack-v3-L2` + `HuggingFaceCode/stack-v3` | **21.72%** (~977M tok) | Code (11 langs + whole repos) | — | **Licensing flag:** includes `no_license` code (`~95%` of `stack-v3` long docs); no text-quality issues detected |
| `mlfoundations/dclm-baseline-1.0` + `nvidia/Nemotron-CC` | **15.52%** (~698M tok) | English (short web replay) | — | No obvious quality issues detected |

**Stage 1 — SFT (`37.68B` seen / `30.08B` trained tok, `4.34M` rows, 1 epoch, LR `2e-5 → 1e-6` cosine, 64k pack):**

| Dataset | Share / Volume | Languages & `<think>` Mode | Quality | Flagged Issues (see §4.6) |
|---|---:|---|---:|---|
| `PrimeIntellect/INTELLECT-3-SFT` (8 configs: math/code/sci/chat/IF/tool/SWE) | **75.6%** (`28.5B` seen tok / `3.32M` rows) | English + code (mostly `/think`; `toucan` off) | **3.7 / 5** | **Licensing unresolved** (empty HF card); `OpenCodeReasoning-2` has **`63.2%` `Rep24`** & huge `<think>` (`8.7k` med / `17.6k` p90 tok → 32k cap hits); **`0%` multi-turn IF**; `am_if` has `16.4%` chatty preambles (§4.6) |
| `open-thoughts/AgentTrove` | **19.3%** (`7.29B` seen tok / `595k` rows) | English + terminal (31% on / 69% off) | **3.7 / 5** | `20.0%` orphan `</think>` tags in raw trajectories; mixed proprietary teachers (GPT-5/Gemini/GLM/Kimi) (§4.6) |
| `nebius/SWE-rebench-openhands-trajectories` | **2.8%** (`1.04B` seen tok / `20.3k` rows) | English + code (`/no_think`) | **4.0 / 5** | Raw HF repo has `50.4%` unresolved trajectories (Marianna correctly filtered to `resolved==1`) (§4.6) |
| `nvidia/Nemotron-SFT-Instruction-Following-Chat-v3` (`chat` + `IF`) | **2.4%** (`0.89B` seen tok / `398k` rows) | Mostly EN (`/no_think`, reasoning stripped) | **3.3 / 5** | Raw `chat` split has **`50.6%` non-EN** (`25.2%` CJK, `14.2%` Cyrillic, `8.4%` EU Latin) + withheld turn-1 prompts; `IF` split is **100% single-turn** (`40.8%` `Rep24` before stripping) (§4.6) |

---

#### Track 2 — Prelude v0.2 SFT (`openeurollm/Prelude-SFT-Propella-Excellent-v0.2`)
*Base lineage:* `prelude-base@main` (`256k`, RoPE `20M`) → **Stage 1: SFT** *(no mid-train, no DPO stage)*.

**Stage 1 — SFT (`58.37B` seen tok = 2 epochs × `29.16B`, `6.19M` rows, LR `8e-5` linear, 32k pack, 100% `openeurollm/Propella-Excellent-SFT`):**

| Sub-Source Inside `Propella-Excellent-SFT` | Share / Volume (per epoch) | Languages & `<think>` Mode | Quality | Flagged Issues (see §4.3) |
|---|---:|---|---:|---|
| `nemotron/*` (`chat/code/math/stem` + `multilingual_{de,es,fr,it,ja}`) | **60.7% rows / ~78–80% tok** (`~23B` tok / `3.76M` rows) | `en, de, fr, it, es` + **`16.1%` Japanese** (`99.97–100%` **English `<think>`**!) | **1.5–2.5 / 5** | **`90.8%` EN token illusion**; **Japanese (`4.67B` tok, non-EU) leaks `14.9%` Chinese & `2.0%` Russian**; `17–20%` code-only answers (`0` EU prose); **Chinese translator meta-instructions (`1.1%` `de/es`)** & Cyrillic splices (`"Elektronenkorrеляtion"`) (§4.3) |
| `smoltalk2/*` (`OpenThoughts3`, `multilingual8`, `aya_dataset`, tools) | **14.6% rows / ~15–18% tok** (`905k` rows) | Mostly EN + `de/fr/es/it/pt` (`aya` stripped to 962 rows) | **3.5–4.0 / 5** | `multilingual8_no_think` is clean (**4.0/5**), but `Qwen3_32B_think` splits leak `0.35–0.62%` CJK (`"semblaient陌生"`) and have `100%` EN `<think>` (§4.3) |
| `dolci/train` (`Dolci-Instruct-SFT-decontaminated`) | **9.1% rows / ~1.5% tok** (`565k` rows) | ~99% EN (`/no_think`) | **3.5 / 5** | Tiny EU tail rows have EN JSON answers to `lv`/`nl` prompts (`0` Latvian answers in entire 29B dataset) (§4.3) |
| `opb/train` (`open-perfectblend-decontaminated`) | **8.6% rows / ~1.0% tok** (`533k` rows) | EN (`/no_think`) | **4.0 / 5** | No obvious quality issues detected (clean EN chat/math/code; zero EU coverage) |
| `orca/*` (`orca-agentinstruct-1M-v1-decontaminated`) | **6.9% rows / ~1.5% tok** (`429k` rows) | EN (`/no_think`) | **3.5 / 5** | No obvious quality issues detected (clean EN synthetic; zero EU coverage) |
| *(Structural / Release-Wide Flags on `v0.2`)* | *29 of 35 EU langs:* **`0.0033%` tok** (`290` rows) | *7 EU langs literally `0` rows* | **1.8 / 5** *(EU)* | **Severe 29-language starvation** (`et,mt,gl,bs,mk,sq,is` = 0 rows); raw HF snapshot shipped broken EOS `151645` (`▁Уточ`) & missing BOS (§4.3) |

---

#### Track 3 — Prelude DPO-AD (`openeurollm/prelude-dpo-ablation-minus-dolci-instruct-antidegen`) & Sibling DPO Ablations
*Base lineage:* `prelude-base@main` (`256k`) → **Stage 1: SFT Parent (`sft-ablation-run3-no-instruct`)** → **Stage 2: DPO (`DPO-AD`)**.

**Stage 1 — SFT Parent (`openeurollm/prelude-sft-ablation-minus-dolci-instruct`, `50.0B` seen tok = 2 epochs × `25B`, LR `8e-5` linear, 32k pack):**

| Dataset | Share / Volume (per epoch) | Languages & `<think>` Mode | Quality | Flagged Issues (see §§4.2–4.5) |
|---|---:|---|---:|---|
| `openeurollm/Propella-Excellent-SFT` (`part1`) | **80.0%** (`20.0B` tok/ep) | `en, de, fr, it, es, ja` (`~100%` EN `<think>`) | **1.8 / 5** *(EU)* | Same issues as Track 2: `90.8%` EN tokens, `16.1%` Japanese w/ Chinese leaks, Chinese translator notes, `29/35` EU starved (§4.3) |
| `openeurollm/Dolci-Think-SFT-translated-decontaminated-v0.1` | **10.0%** (`2.5B` tok/ep; `6.7%` in `run1`, `0%` in `run2`) | 12 EU langs (**native-lang `<think>`**) | **2.0 / 5** | **`35.2%` of tokens (`56–64%` in `cs/de/el/es/fi/fr`) are `filter_pass=False`** (`24–63%` `<think>` loops + `47–85%` mid-word cuts); even in `pass=True`: **`1.9–7.5%` Gemma-4 translator disclaimers**, **`30.5%` `ell_Grek` & `15.9%` `ces_Latn` mid-word script salad**, contradicted `"auf Englisch"` prompts (§4.2) |
| `openeurollm/EuroMultiSynth-Instruct-decontaminated-v0.1` | **10.0%** (`2.5B` tok/ep; `6.7%` in `run1`, `0%` in `run4`) | 35 langs (`ka` incl., `ru` absent; `/no_think`) | **3.0 / 5** | 14 major langs clean (`4–5/5`), but **12 langs (`2/5` & `ga 1/5`) have Gemma-4 intra-word script glitches** (`el 16.1%` + `<unused30>`, `ka 12.0%`, `sl 8.8%`, `mt 8.4%` Arab) & gibberish; **`sr` is `100%` Latin / `0%` Cyrillic** (§4.4) |
| `openeurollm/openeurollm-model-identity` (`v3.1.0-prelude`) | **< 0.1%** (`5,508` train rows, 153/lang) | 36 langs (`/no_think`) | **3.6 / 5** | **Foreign-script injections in `16/35` non-EN langs** (`hu 9.8%`, `sr 7.8%`, `eu 6.5%`); **factual inversions** (`hu`: *"weakest"* in EN/DE/FR/ES; `mt`: cutoff *"end of 2026"*); garbled `ga`/`eu`/`mt`/`is` (§4.5) |
| *(Excluded in `run3` / `DPO-AD`)* `Dolci-Instruct-SFT-translated-decontaminated-v0.1` | **0%** (`6.7%` in `run1`, `10%` in `run2`/`run4`) | 12 EU langs (`/no_think`) | **2.6 / 5** | Dropped for good reason: `5.6–13.0%` truncated answers, **1-step role inversion on ALL tool-calling dialogues in 11/12 langs**, `1.8–5.2%` dropped turns, broken decimal-comma JSON (§4.5) |

**Stage 2 — DPO (`255,562` pairs, 1 epoch, `1,996` steps, LR `1e-6` cosine, `beta=0.01`, 16k max len, `thinking_conditioning=false`):**

| Dataset | Share / Volume | Languages & Mode | Quality | Flagged Issues (see §§4.1 & 4.6) |
|---|---:|---|---:|---|
| `openeurollm/prelude-reward-modeling` (`hard_tau02` decontam, `1.87×` upsamp.) | **48.16%** (`123,073` pairs from `65,824`) | 38 EU langs (`31%` EN, `69%` non-EN; CoT stripped) | **2.0 / 5** | **`25.0%` `chosen` stripped of `5.9k`-char CoT**; `Gemma-4`/`Qwen3.5` win `78–95%` vs Prelude `18–26%`; **`6.2%` CJK + `5.6%` Cyrillic leaks in non-EN `chosen`**; **`~20%` forced-choice "both bad"**; **`2.68×` verbose Markdown MT winners**; **`6.2%` wrong-lang `chosen`**; **`+43.8%` epistemic denials** (§4.1) |
| `openeurollm/Dolci-Instruct-DPO-translated` (`en` config only, `0.5×`) | **48.16%** (`123,073` pairs from `246,146`) | English only (`3.0%` non-EN leak; 11 EU configs excluded at `1.5/5`) | **3.4 / 5** | **Strong length/outro bias** (`64%` longer, `25.3% >= 2×`, `1.55×` outros, `2.33×` MT framing); **`2.57×` broad refusal preference** (CoCoNot + GPT-4.1 refusing benign comedy/roleplay); `1.9%` identical pairs (§4.6) |
| `allenai/wildguardmix` (MN5 filtered safety subset) | **1.96%** (`5,000` pairs: `2.5k` harm / `2.5k` benign) | English only | **4.0 / 5** | No obvious quality issues detected (`0` role artifacts in `chosen`; balanced `0.42×` harmful / `2.24×` benign compliance actually counters over-refusal; minor `[ASS]` artifacts in raw `rejected`) (§4.6) |
| `anti-degeneration-run3` *(`preferences_dpo_decontam.parquet`; `DPO-AD` only)* | **1.73%** (`4,416` pairs = `2,944 × 1.5`) | 37 langs on-policy (`run3@step-42000`, 100% `direct`) | **2.6 / 5** | **`chosen` (`2.8k` chars) is `8.8×` shorter than looping `rejected` (`24.3k` chars, `84.6%` looping)**, yet **`19.4%` of `chosen` STILL loop (`rep12 >= 3`)**; `2.05×` refusal preference; `en` split polluted with mislabeled RU/KY/KO/ZH/AR gibberish; `15` `ka` rows; off-prompt hallucinated `chosen` (§4.7) |
| *(Stage-Wide Template Flag)* | *100% of DPO pairs* | *All languages* | **BUG** | **`thinking_conditioning.enable: false`** omitted `/think` & `/no_think` prompt tags while answers kept empty `<think></think>` — never seen during SFT (§1.1) |

---

#### Track 4 — Arjun `r03` SFT (`exps/sft-r03-hyperparameter-sweeps`, Staged on TensorWave)
*Base lineage:* `prelude-base@main` (`256k`) → **Stage 1: SFT (`2.82B` seen tok = 2 epochs × `1.41B`, `1.94M` rows, LR `2e-5` HP1–HP4, 32k pack, `thinking_conditioning=true`):**

| Dataset | Share / Volume (per epoch) | Languages & `<think>` Mode | Quality | Flagged Issues (see §4.4 & §5) |
|---|---:|---|---:|---|
| `allenai/Dolci-Instruct-SFT` (`pools/dolci_en.parquet`, strict-EN filtered) | **75.0% rows / 71.4% tok** (`1.01B` tok / `1.45M` rows) | Strict English (`Aya` dropped, `/no_think`) | **3.5–4.0 / 5** | No obvious quality issues detected (clean ODC-BY English instruct backbone; non-thinking only) |
| `openeurollm/EuroMultiSynth-Instruct` (`pools/synthetic/<lang>.parquet`, `13,830` rows/lang) | **25.0% rows / 28.6% tok** (`403M` tok / `484k` rows) | 35 langs (`ka` incl., `ru` absent; `/no_think`) | **3.0 / 5** | **IMMEDIATE `r03` BUGS:** (1) **`kat_Geor` (`0.48 c/t`) burns `12.14%` (`48.9M` tok) of the entire EU synthetic budget** on `1.27×` oversampled short rows; (2) **Gemma-4 intra-word script glitches in 12 langs** (`el 16.1%`, `ka 12.0%`, `sl 8.8%`, `mt 8.4%`); (3) **`gle_Latn` gibberish (`1/5`)** + `66.5%` identical opener; (4) **`srp` `0%` Cyrillic**; (5) built from un-decontaminated parent (§4.4) |

### 2.2 Multilingual Reasoning Check: Are They Training `<think>` in Non-English Languages?

**Short answer: Only `Dolci-Think-SFT-translated` trains `<think>` traces in European languages; every other dataset either reasons in English or has no `<think>` traces at all.**

| Dataset | Prompt & Final Answer Language | `<think>` Reasoning Trace Language | What the Model Actually Sees |
|---|---|---|---|
| **Marianna SFT v2** (`37.7B` tok) | English | **English (~100%)** | English-only reasoning |
| **`Propella-Excellent-SFT`** (`v0.2` 100%, DPO SFT 80%) | `en` + `de/fr/it/es/ja` | **English (`99.97%–100.0%`)** | Non-English prompt → **English `<think>`** → Non-English answer (or Python code only). **`v0.2` saw ~0% non-English `<think>`!** |
| **`Dolci-Think-SFT-translated`** (DPO SFT `run1`/`run3`/`run4`: `6.7%–10%`) | 12 EU languages (`cs,de,el,es,fi,fr,it,nl,pl,ro,sv,uk`) | **Target European language!** (`Gemma-4-31B-it` translated the entire `<think>` block into the target language) | **Explicit multilingual reasoning in the target language** — the *only* dataset in any Prelude track doing native-language CoT. *(In `SFT run3` / `DPO-AD`, this creates an `8:1` mixed signal against `Propella-Excellent`'s English `<think>`.)* |
| **`EuroMultiSynth-Instruct`** (DPO SFT 10%, `r03` 25%) | 35 languages | **None** (direct answers only) | Non-thinking multilingual chat/instruct |
| **`Prelude-Reward-Modeling`** (DPO 48.2%) | 38 EU languages | **Stripped before DPO** (`thinking_conditioning=false`) | Direct answers only during DPO (though `25%` of `chosen` were originally generated with hidden CoT) |

### 2.3 Track-Level Hyperparameter Summary

| Track / Checkpoint | Starting Base | Trainer / LR / Epochs | Total Scale | Multilingual Data Included | Template / Conditioning Notes |
|---|---|---|---|---|---|
| **Marianna SFT v2** (`marianna13/prelude-9b-sft-v2`) | `marianna13/prelude-9b-midtrain-v1@stage4-128k-step1001` (`4.50B` tok; `4.05%` 23L FinePDFs EU replay) | Megatron-Bridge, cosine **`2e-5 → 1e-6`**, **1 epoch**, 64k pack | **4.34M rows / 37.68B seen tok** (`30.08B` trained) | **0% EU SFT** (4 EN corpora; `4.05%` native FinePDFs EU replay only in mid-train, not SFT) | Custom 6 added tokens (`262145..262150`), Qwen3 empty-think prefill, no `/think` prompt tags |
| **Prelude v0.2 SFT** (`openeurollm/Prelude-SFT-Propella-Excellent-v0.2`) | `openeurollm/prelude-anneal300b-256k-rope20m-cont` (256k) | TRL + ZeRO-2, linear **`8e-5`**, **2 epochs**, 32k pack | **6.19M rows / 58.37B seen tok** (`29.16B/ep`) | `Propella-Excellent-SFT` (`de/fr/it/es/ja` Nemotron MT + SmolTalk2; `29/35` EU starved) | PR #68 thinking conditioning (`p=0.5`); raw HF snapshot had stale EOS `151645` (`▁Уточ`) & missing BOS |
| **Prelude DPO-AD: SFT Parent** (`openeurollm/prelude-sft-ablation-minus-dolci-instruct`, `step-47926`) | `openeurollm/prelude-base@4eafcf90` (256k) | TRL + ZeRO-2, linear **`8e-5`**, **2 epochs**, 32k pack | **50.0B seen tok** (`25B/ep`) | `20B` `Propella-Excellent` + `2.5B` `Dolci-Think-trans` (12L) + `2.5B` `EuroMultiSynth` (35L) + `model-identity` (36L) | `thinking_conditioning=true` (`p=0.5`); dropped `Dolci-Instruct-trans` (`run3`) |
| **Prelude DPO-AD: DPO Stage** (`openeurollm/prelude-dpo-ablation-minus-dolci-instruct-antidegen`, `step-1996`) | `prelude-sft-ablation-minus-dolci-instruct@step-47926` | TRL DPO + FSDP2, cosine `1e-6`, `beta=0.01`, **1 epoch**, 16k | **255,562 pairs** (`1,996` steps) | `48.16%` `prelude-reward-modeling` (38L, `1.87×`) + `48.16%` `Dolci-DPO` EN + `1.96%` `wildguardmix` + `1.73%` `anti-degen-run3` | **Template mismatch:** `thinking_conditioning.enable: false` — zero `/think` or `/no_think` prompt tag while answers got `<think></think>` |
| **Arjun `r03` SFT** (`openeurollm/Prelude-SFT-ratio-study-mixes`) | `openeurollm/prelude-base@main` (256k) | TRL 1.17.1 + FSDP2, **`2e-5`** (HP1–HP4), **2 epochs**, 32k pack | **1.94M rows / 2.82B seen tok** (`1.41B/ep`) | `75%` `Dolci-Instruct-SFT` strict-EN + `25%` (`28.6%` tok) `EuroMultiSynth-Instruct` (35 langs, `13,830` rows/lang) | Non-thinking instruct mix with `thinking_conditioning=true` (`p=0.5`); built from un-decontam parent + `ka` 12.1% tok bug |

### 2.4 Complete Dataset Catalog (Exact HF Repo IDs, Pinned Revisions, Scale & Licensing)

| Dataset | Exact HF Repo & Pinned Revision | Tracks | Scale (Rows / Tokens) | Languages | License / Status |
|---|---|---|---|---|---|
| **INTELLECT-3-SFT** (8 configs) | `PrimeIntellect/INTELLECT-3-SFT` @ `ff48f664af32` | Marianna SFT v2 (`75.6%` seen tok) | `3.32M` trained rows / `28.5B` seen tok | EN + code | **Unresolved** (empty card) |
| **AgentTrove** | `open-thoughts/AgentTrove` @ `b395a4307a2b` | Marianna SFT v2 (`19.3%`) | `595k` trained rows / `7.29B` seen tok | EN + terminal | `apache-2.0` (mixed teachers) |
| **Nebius SWE-rebench** | `nebius/SWE-rebench-openhands-trajectories` @ `35455389ab51` | Marianna SFT v2 (`2.8%`) | `20.3k` (`resolved=1`) / `1.04B` tok | EN + code | `cc-by-4.0` |
| **Nemotron IF-Chat v3** | `nvidia/Nemotron-SFT-Instruction-Following-Chat-v3` @ `be3b3e04ef60` | Marianna SFT v2 (`2.4%`) | `398k` trained rows / `0.89B` tok | EN (`chat` has `50.6%` non-EN raw) | Mixed (`odc-by`/`cc-by-4.0`/other) |
| **FinePDFs EU Replay** | `HuggingFaceFW/finepdfs` @ `c4ff960f` | Marianna `midtrain-v1` (`4.05%`) | 23 EU langs (≤4k replay) | 23 EU official (missing 12 release langs) | `odc-by` |
| **Propella-Excellent-SFT** (`-langid`) | `openeurollm/Propella-Excellent-SFT` @ `c4ee55804f25` (`OpenEuroLLM-Excellent-SFT-langid` @ `24a65eca6e01`) | **v0.2 (`100%`)**, **DPO SFT parent (`80%`)** | `6,187,716` rows / `29.16B` tok/ep | 64 langs (`90.8%` EN tok; `16.1%` JA; `29/35` EU starved) | Mixed (`other`; `nemotron` CC-BY-4.0) |
| **Dolci-Think-SFT-translated** | `openeurollm/Dolci-Think-SFT-translated-decontaminated-v0.1` @ `7f95b0b1c0eb` | **DPO-AD SFT parent (`10%`)**, `dpo-all-data` | `1,829,094` rows / `17.63B` tok (`35.2%` fail) | 12 EU langs (`cs,de,el,es,fi,fr,it,nl,pl,ro,sv,uk`) | ODC-BY / Gemma-4-31B-it trans |
| **EuroMultiSynth-Instruct** | `openeurollm/EuroMultiSynth-Instruct-decontaminated-v0.1` @ `8c91af8518f6` | **DPO-AD SFT parent (`10%`)**, **Arjun `r03` (`25%`)** | `4,160,575` rows / `~3.49B` tok | 35 langs (`ka` incl., `ru` absent, `sr` 100% Latin) | `apache-2.0` (Gemma-4-31B-it synth) |
| **Dolci-Instruct-SFT-translated** | `openeurollm/Dolci-Instruct-SFT-translated-decontaminated-v0.1` @ `0e47ddfa5421` | `dpo-all-data`, `dpo-no-dthink` *(dropped in DPO-AD)* | `5,935,709` rows (50 shards × 12L) | 12 EU langs (`cs,de,el,es,fi,fr,it,nl,pl,ro,sv,uk`) | `apache-2.0` |
| **OpenEuroLLM Model Identity** | `openeurollm/openeurollm-model-identity` @ `2d47c6c9736a` (`v3.1.0-prelude`) | All 4 DPO SFT parents | `5,508` train + `923` val | 36 langs (`153` train/lang; Gemma-4-31B-it) | `cc-by-4.0` |
| **Prelude Reward Modeling** | `openeurollm/prelude-reward-modeling` @ `2c43cdcceda7` (`preferences.jsonl`) | **DPO-AD (`48.16%`, `1.87×` upsamp.)** & all 4 DPO | `127,927` total (`107,231` `hard_tau02`; `65,824` MN5 decontam) | 38 EU langs (`31%` EN, `69%` non-EN; incl. `ka`, `nn`, `ltg`) | Mixed (17 models, `T=1.0`, 3 judges) |
| **Dolci-Instruct-DPO (`en`)** | `openeurollm/Dolci-Instruct-DPO-translated` @ `a57841a6bbab` (`en` config) | **DPO-AD (`48.16%`, `0.5×`)** & all 4 DPO | `246,215` rows (`246,146` decontam → `123,073`) | EN (`3.0%` non-EN leak); 11 EU configs excluded (`1.5/5`) | `odc-by` |
| **WildGuardMix Safety** | `allenai/wildguardmix` @ `d29c47f41c8b` (MN5 filtered) | All 4 DPO (`1.96%`) | `5,000` pairs (`2.5k` harm / `2.5k` benign from `86.8k` rows) | EN only | `odc-by` (audited `4.0/5`, clean) |
| **Anti-Degeneration (`run3`)** | Local zip (`preferences_dpo_decontam.parquet`, on-policy `run3@step-42000`) | **DPO-AD only (`1.73%`, `1.5×`)** | `2,944` pairs → `4,416` trained | 37 langs (`38.8%` EN, `100%` direct) | **Directly audited (`2.6 / 5`)** (`19.4%` chosen loops, `2.05×` refusals) |

---

## 3. Cross-Dataset 35-Language Quality & Defect Overview

![Master 35-Language Quality Matrix Across All 6 Multilingual Datasets](../figures/dataset-audit-per-lang-quality.png)

![Systemic Cross-Script Corruption & Prelude-RM Chosen Defects](../figures/dataset-audit-defect-rates.png)

**Three cross-cutting patterns stand out across all 35+ languages:**
1. **Systemic `Gemma-4-31B-it` mid-word script slippage across all three OpenEuroLLM multilingual SFT datasets:** `EuroMultiSynth-Instruct`, `Dolci-Think-SFT-translated`, and `openeurollm-model-identity` were all generated or translated by `google/gemma-4-31B-it`. In Tier-B and Tier-C European languages, Gemma-4 frequently drops a single subword token from an unrelated script (Korean Hangul, Chinese, Russian Cyrillic, Arabic, Devanagari, Burmese, Thai, Ethiopic, or even raw unused vocabulary tokens like `<unused30>`) directly into the middle of a European word — and because the rest of the sentence is in the target language, document-level language-ID filters and LLM judges let almost all of these rows pass.
2. **Severe double-hit on lower-resource European languages (`gle_Latn`, `mlt_Latn`, `eus_Latn`, `isl_Latn`, `est_Latn`, `lav_Latn`, `mkd_Cyrl`):** These languages are essentially absent (`0–15` rows) from `Propella-Excellent-SFT`, and then receive Grade 1–2 synthetic or preference data in `EuroMultiSynth`, `Model-Identity`, and `Prelude-Reward-Modeling`.
3. **High-resource Western languages (`deu_Latn`, `fra_Latn`, `spa_Latn`, `ita_Latn`, `por_Latn`) are clean in some datasets but still heavily exposed in others:** They score `5/5` in `EuroMultiSynth` and `4.3–4.4/5` in `Model-Identity`, yet face `90%` English `<think>` traces + Chinese translator notes in `Propella-Excellent-SFT`, `61%–64%` failed-filter tokens + translator disclaimers in `Dolci-Think-translated`, and stripped CoT + CJK leaks + verbose translation winners in `Prelude-Reward-Modeling`.

---

## 4. Detailed Dataset-by-Dataset Quality Findings (With Plain-English Explanations & Verbatim Examples)

### 4.1 `openeurollm/prelude-reward-modeling` (`48.16%` of DPO-AD — Grade `2.0 / 5`)

![DPO Pathology Deep-Dive: 17-Model Off-Policy Skew & Preference Biases](../figures/dataset-audit-dpo-pathology.png)

**How this dataset was built:** `127,927` user prompts across **38 European languages** (`31%` English, `69%` non-English; `15%` machine-translated prompts) were each answered by two randomly chosen models from a pool of **17 models** (ranging from frontier `Gemma-4-12B-it` & `Qwen3.5-9B` down to weak older models like `OLMo-7B-0724`, `Mistral-7B-v0.1`, `zephyr-7b-beta`, and earlier Prelude checkpoints). Responses were sampled at high randomness (`temperature = 1.0`, no top-p/top-k cap). Three LLM judges then voted on which answer was better (`prob_a_better`). DPO-AD trained on the high-margin ("hard") subset (`|prob_a_better - 0.5| >= 0.2`, `107,231` rows upstream; `65,824` after MN5 decontam) upsampled `1.87×` to **48.16% of all DPO pairs**.

Streaming all `127,927` rows and manually reading 4–7 `(prompt, chosen, rejected)` pairs in **every single one of the 38 languages** revealed **six distinct quality defects**:

#### Defect 1: Winning answers relied on hidden chain-of-thought that was deleted before DPO
- **What happens:** Seven of the 17 generator models ran in thinking mode 50% of the time, generating a mean of **`5,961` characters (~1,500 tokens)** of chain-of-thought (`reasoning`) before producing their final answer. The judges were **never shown the `reasoning`** — only the polished final answer — and thinking-mode answers beat direct-mode answers **`66.8%`** of the time. As a result, **`24.95%` (`26,754`) of all winning (`chosen`) DPO responses** were produced with ~1,500 tokens of hidden CoT.
- **Why this is a problem:** When DPO-AD trained on these pairs, `thinking_conditioning.enable` was `false`, so the `reasoning` was stripped completely. DPO pushed Prelude 9B (in direct, no-thinking mode) to assign high probability directly to complex, structured final answers that `Gemma-4-12B-it` (`94.7%` win rate) and `Qwen3.5-9B` (`77.9%` win rate) could only produce after 1,500 tokens of thinking — while penalizing Prelude's own SFT outputs (`17.6%–26.0%` win rate).

#### Defect 2: Random Chinese, Korean, and Cyrillic words appear mid-sentence inside winning (`chosen`) answers
- **What happens:** Because all 17 models were sampled at `temperature = 1.0` with no top-p/top-k truncation and no post-generation script filter, models frequently slipped into foreign scripts. Notably, **`Qwen3.5-9B`** (the #2 winningest model at `77.9%`) leaked Chinese/Korean characters in **`30.09%`** of all its outputs (`Prelude v0.2` leaked in `41.5%`). Judges still preferred those answers over weaker opponents, leaving **`6.19%` (`4,701` non-EN pairs)** of `chosen` answers with leaked CJK/Korean characters and **`5.56%` (`4,224` non-EN pairs)** with leaked Cyrillic in non-Cyrillic languages (reaching `10%–13.8%` in Polish, Czech, Greek, Finnish, Slovak, Croatian, Lithuanian, Estonian, Icelandic, Maltese, and Georgian).
- **Verbatim `chosen` examples (all won unanimously or `5/6`):**
  - **Danish (`mlp128k-061085`, `Qwen3.5-9B`, `p=0.0`):** `"Nu anvender vi grænseværdierne 2 og 5根據 Newton-Leibniz sætning"` *(Chinese `根據` = "according to" dropped into Danish calculus)*.
  - **Danish (`mlp128k-038419`, `Qwen3.5-9B`, `p=1.0`):** `"(hvad det 실제로 koster dig at køre)"` *(Korean `실제로` = "actually" inside Danish)*.
  - **Greek (`mlp128k-058996`, `Qwen3.5-9B`, `p=1.0`):** `"από την «τοποθέτηση και оплату» προσωπικού"` *(Russian `оплату` = "payment" inside Greek)*.
  - **Polish (`mlp128k-015324`, `Qwen3.5-9B`, `p=1.0`):** `"Biorąc pod uwagę wasz relację, 아웃 lựa chọn zależy od tego"` *(Korean + Vietnamese mid-Polish)*.
  - **Basque (`mlp128k-120486`, `Prelude v0.2`, `p=0.0`):** A Basque math prompt whose **unanimously winning answer is 100% Chinese**: `"$u_n$使得对于任意正整数$d$,在前$2n-1$个正整数中..."`.

#### Defect 3: Forced-choice judging turns "lesser of two disasters" into unanimous DPO winners (~20% of non-EN pairs)
- **What happens:** The judge rubric has **no "both responses are unusable — discard pair" option**. Whenever two weak models (e.g. `OLMo-7B`, `Mistral-7B-v0.1`, `zephyr-7b`, or looping `Prelude v0.2`) get paired on a non-English prompt, both produce broken gibberish — and the judges explicitly say so in their written rationale, yet still pick one as a unanimous `p=0.0` or `p=1.0` winner so it enters the `hard` DPO training set!
- **Measured frequency:** Across **`111` randomly sampled non-EN `hard` pairs** (3 per language), **`22 / 111` (`19.8%`)** had judges explicitly calling **both** answers *"catastrophic failures"*, *"word salad"*, or *"unusable"*.
- **Verbatim `chosen` examples:**
  - **Bosnian (`mlp128k-106627`, `OLMo-7B`, `p=1.0`):** `"Kao što yell transducer obτηล constructing і ад apтіе συ стrATEgIES..."` *(unintelligible multi-script soup rewarded as `chosen`)*.
  - **Finnish (`mlp128k-006772`, `Prelude v0.2`, `p=0.0`):** `"pettajat esercitationRand extract is already empty MLaR duszраста..."` *(10k-character multilingual token-soup rewarded as `chosen`)*.
  - **Czech (`mlp128k-099165`, `prelude-9b-sft-v2`, `p=0.0`):** Judge rationale literally states: *"Both responses are catastrophic failures exhibiting model collapse/severe hallucination"* — yet assigned `p=0.0`, putting it into the hard DPO training set.

#### Defect 4: Translation prompts reward 3–8× longer multi-option Markdown essays over clean translations
- **What happens:** On the `3,919` hard pairs tagged `task_type == "translation"`, judges systematically punish concise, accurate direct translations as "too brief" and reward `Gemma-4-12B-it` / `Qwen3.5-9B` for outputting multiple numbered translation options, introductory commentary, Markdown headings, and vocabulary breakdowns. Overall on translation pairs, `chosen` averages **`1,139` characters** (`2.68×` mean length ratio vs. `rejected`), **`37.1%`** include Markdown headers/bullets, and **`55.2%`** span 3+ paragraphs.
- **Verbatim examples:**
  - **Bosnian (`mlp128k-045809`, `p=0.0`, `8.14×` ratio):** `gemma-4-12B-it` writes a `2,248`-char essay with multiple translation versions and commentary; `oellm-stage5-e8` gives a `276`-char direct translation. Judge: *"A's brevity is not enough..."*
  - **Danish (`mlp128k-018914`, `p=1.0`):** Prompt asks simply `"Oversæt til engelsk stofmisbrug"` (*"Translate 'substance abuse' to English"*). The winning answer is a **`770`-character Markdown essay** with `### Breakdown` and `### Contextual Usage` sections; judge praises it *"because it breaks down the Danish word into its components"*.
  - **Spanish (`mlp128k-019059`, `p=0.0`, `3.48×` ratio):** `1,644`-char `"Opción 1 / Opción 2..."` beats a `472`-char direct translation; judge praises *"fluent options and helpful terminology notes"*.

#### Defect 5: Winning answers are in the wrong language (often English) — even beating right-language answers
- **What happens:** Excluding translation and language-learning prompts (`72,789` non-EN hard pairs), **`6.19%` (`4,506` pairs)** have a `chosen` response in a strictly wrong language (excluding close pairs like Croatian/Bosnian or Bokmål/Nynorsk), mostly English (`3,737` pairs). In **`2,805` pairs**, the judges explicitly picked a **wrong-language answer over a right-language answer**.
- **Verbatim examples:**
  - **Icelandic (`mlp128k-018021`, `Salamandra-7B`, `p=1.0`):** On an Icelandic user prompt, `"I'm sorry, I cannot understand Icelandic."` wins **unanimously** (`p=1.0`)!
  - **Latvian (`mlp128k-051683`, `zephyr-7b`, `p=0.0`):** Prompt asks `"Kas bija Rainis?"` (*"Who was Rainis?"* — Latvia's national poet). An English answer beats a Latvian answer.
  - **Macedonian (`mlp128k-020901`, `Mistral-7B`, `p=0.833`):** A Russian answer beats a Macedonian answer.

#### Defect 6: Judges reward "this entity does not exist" denials & benign refusals on factual questions
- **What happens:** Because LLM judges heavily penalize factual hallucinations on obscure European entities, responses that say *"I have no information"* or *"this does not exist"* beat attempted answers — especially from `Qwen3.5-9B` (`4.24%` epistemic denial rate, 3–4× higher than Prelude/EuroLLM) and `Gemma-4-12B-it` (`2.58%`).
  - On **`information_seeking` prompts (`17,372` pairs)**, `chosen` contains **`+43.8%` more epistemic denials** (`519` chosen-only vs `361` rejected-only; `3.3% vs 2.4%`).
  - On **`safety_benign` prompts** (sensitive-looking but legitimate questions that *should* be answered, `5,187` pairs), `chosen` has **`+29.1%` more hard refusals** (`10.81% vs 9.02%` in English; `+47.7%` in non-English).
- **Verbatim example:** **Hungarian (`mlp128k-117476`, `Qwen3.5-9B`, `p=1.0`):** Falsely claims `"jelenleg nem létezik..."` (*"currently does not exist"*) for SSL mining pools and wins unanimously. **Galician (`mlp128k-009230`, `p=0.833`):** Answers `"Desconocido como marca o ubicación"` (*"Unknown as a brand or location"*, in Spanish!) to a Galician query and is praised as *"honest and helpful"*.

---

### 4.2 `openeurollm/Dolci-Think-SFT-translated-decontaminated-v0.1` (`10%` of DPO-AD SFT Parent — Grade `2.0 / 5`)

**How this dataset was built:** `1,829,094` English reasoning conversations from `Dolci-Think-SFT-32B` (`17.63B` tokens across 12 EU languages: `cs, de, el, es, fi, fr, it, nl, pl, ro, sv, uk`) were machine-translated by **`google/gemma-4-31B-it`**, translating the `<think>` block and the final answer in **two separate API calls**, then re-assembling them and attaching a boolean `filter_pass` column.

Full 432-file scan + `6,000`-row stratified audit (`500`/lang) revealed **four major quality problems**:

#### Defect 1: Failed rows (`filter_pass == False`) are still shipped in the parquet files — and account for 35% to 64% of all tokens
- **What happens:** Although the dataset includes a `filter_pass` flag, **`22.2%` of all rows — representing `35.2%` of all tokens (`6.21B` tokens)** — have `filter_pass == False` and are still sitting inside the training parquet shards. In six languages (`cs, de, el, es, fi, fr`), `filter_pass == False` accounts for **`56.3%–64.4%` of all tokens**!
- **Why this matters:** The dataset README claimed `truncated` fail rows were *"complete-quality translations that simply ran out of token budget."* Checking the actual text shows that is **false**: **`23.9%–62.5%` of `filter_pass == False` rows are stuck in 24-token repetition loops inside `<think>`** (`62.5%` in German, `55.0%` in Spanish, `49.4%` in French), and **`47.2%–84.5%` chop off `<think>` mid-word or mid-equation**, then stitch a separately translated final answer right after `</think>`. Unless the SFT data loader explicitly filtered `filter_pass == True`, the model trained directly on billions of tokens of looping/truncated chains of thought.

#### Defect 2: Gemma-4 translator disclaimers leak straight into assistant answers (`1.9%–7.5%` of CLEAN `filter_pass=True` rows!)
- **What happens:** Because `<think>` and the final answer were translated in separate API calls, whenever a coding example's final answer was just a Python code block (no prose to translate), `Gemma-4-31B-it` replied as a **translator talking about its translation guidelines** — and that meta-explanation was saved verbatim as the assistant's final answer!
- **Why the filter missed it:** `target_lang_frac` was averaged across the entire 8k–15k-token conversation (dominated by the long translated `<think>` block), so a 40-word English translator disclaimer in the final answer barely nudged the average (`0.98–0.996`), and **100% of these rows passed `filter_pass == True`** (~65,000+ poisoned rows!).
- **Verbatim `filter_pass=True` examples:**
  - **German (`correct-python-sft-187k_be8f5586`, `pass=True`):**
    > *"Since the provided text is a block of Python code, and according to the guidelines, I must translate the natural language while preserving code, symbols, and formatting, there is no natural language text within the snippet to translate. The code itself remains unchanged.

```python..."*
  - **Ukrainian (`OpenThoughts3-code_17646`):**
    > *"Оскільки наданий текст є вихідним кодом на мові програмування Python, він не містить природної мови для перекладу. Згідно з інструкціями..."* *(localized version of the exact same translator refusal)*.
  - **Swedish (`OpenThoughts3-code_16669`, `pass=True`, inside `<think>`):**
    > *"Här är översättningen av texten till svenska:

Okej..."* (*"Here is the translation of the text to Swedish:"*).

#### Defect 3: Severe mid-word foreign-alphabet corruption in Greek (`30.5%`) and Czech (`15.9%`) — even inside `filter_pass == True`
- **What happens:** While translating long reasoning traces, `Gemma-4-31B-it` frequently inserts Cyrillic, Chinese, Korean Hangul, Japanese Katakana, Burmese, Vietnamese, or Indonesian subwords directly inside target-language words. Because these are single corrupted tokens inside long clean sentences, they pass `filter_pass == True`.
- **Verbatim `filter_pass=True` examples:**
  - **Greek (`30.5%` of clean rows affected — `28.0%` Cyrillic, `12.2%` CJK/other):**
    - `OpenThoughts3-science_41177`: `'αποτοπικ hóa된'` *(Greek + Vietnamese + Korean fused in one word)*
    - `OpenThoughts3-math_159104`: `'ပ鈍ογώνιο τρίγωνο'` *(Burmese + Chinese + Greek for "obtuse triangle")*
    - `OpenThoughts3-science_48669`: `'του реτινοβλαστήματος'` *(Russian Cyrillic `ре` spliced into Greek "retinoblastoma")*
  - **Czech (`15.9%` of clean rows affected — `13.2%` Cyrillic, `3.3%` CJK/Korean):**
    - `correct-python-sft_bfb8983d`: `'V diberikaném seznamu slov... anagramy друг druhého'` *(Indonesian `diberikan` + Russian `друг` inside a random clean Czech row)*
    - `if_qwq_20043`: `'Vykákejte se do vyčerpávajícího zkoumání'` *(mistranslates "dive into" as literally **"poop yourself into"** an exhaustive exploration)*
  - **Polish (`pass=True`):** `'autorstwa Davida开元棋牌'` *(Chinese gambling spam token spliced onto an author's name!)*

#### Defect 4: Blind translation contradicts explicit language and keyword instructions
- **What happens:** Instruction-following prompts from `persona-precise-if` and `if_qwq` that explicitly tell the model *"answer in English"* or *"include the exact words `['common', 'long', 'royal', 'stock']`"* were blindly translated along with their answers — creating training pairs where the prompt asks for English (or English keywords) and the "gold" assistant response answers in Swedish/German/Ukrainian (or translated words):
  - **German (`persona-precise-if_d1277d78`, `pass=True`):** Prompt asks for `"auf Englisch und in Kleinschreibung"` (*"in English and lowercase"*); the trained answer is in **Title-Case German**.
  - **Swedish (`persona-precise-if_e4b85a95`, `pass=True`):** Prompt asks for `(på engelska)` with no markdown; `<think>` says *"keep it concise in English"*; the trained answer is in **Swedish with bold Markdown**.
  - **Ukrainian (`persona-precise-if_538fe665`, `pass=True`):** The answer heading literally reads `### Задачі англійською мовою` (*"Problems in English"*) followed immediately by Ukrainian text.

---

### 4.3 `openeurollm/Propella-Excellent-SFT` (`100%` of Prelude v0.2 & `80%` of DPO-AD SFT Parent — Grade `1.8 / 5` Multilingual)

**How this dataset was built:** `6,187,716` rows (`29.08B` content tokens) filtered from 5 upstream corpora (`Nemotron-Post-Training-v2`, `SmolTalk2`, `Dolci-Instruct-SFT`, `Open-PerfectBlend`, `Orca-AgentInstruct`) using a single hard rule: `propella-1-4b` rating `content_quality == "excellent"`. Audited across all 62 parquet shards using the row-identical `openeurollm/OpenEuroLLM-Excellent-SFT-langid` companion dataset (`43,788` programmatic message checks + `633` read samples).

#### Issue 1: The `90.8%` English Token Illusion (and why non-English direct chat is starved)
- **What happens:** Looking at row language labels, `Propella-Excellent-SFT` appears `52%` non-English (`de/fr/it/es/ja`) and `78.8%` non-English by total token count. That is an illusion caused by `nemotron/multilingual_*`: **`99.97%–100.0%` of the `<think>` traces inside non-English rows are written in English** (`20.23B` tokens = `69.56%` of the entire dataset!).
- Adding English rows (`21.20%`) + English `<think>` traces inside non-English rows (`69.56%`) means **`90.76%` (`26.39B`) of all tokens in `Propella-Excellent-SFT` are English**. Non-English non-thinking tokens total only **`9.16%` (`2.67B` tok)** — and **`17%–20%` (`~581,000` rows)** of those are translated coding problems whose final assistant answer is **pure Python code with zero target-language prose** (`lang_answer == "none"`). Furthermore, **`97.6%` of all non-thinking (direct-answer) tokens are English**, starving `/no_think` European chat and translation.

#### Issue 2: Total starvation of 29 of 35 European release languages — while Japanese takes `16.1%`
- **Exact language distribution:** Only 5 European languages exist at scale (`en` `21.2%`, `de` `16.3%`, `fr` `15.7%`, `it` `15.6%`, `es` `14.4%`), plus a tiny Portuguese slice (`pt` `21,915` rows = `0.12%`).
- **All 29 remaining OpenEuroLLM release languages combined share just `290` rows (`0.0033%` of tokens):**
  - **7 release languages have literally `0` rows:** Estonian (`est_Latn`), Maltese (`mlt_Latn`), Galician (`glg_Latn`), Bosnian (`bos_Latn`), Macedonian (`mkd_Cyrl`), Albanian (`sqi_Latn`), Icelandic (`isl_Latn`).
  - **22 release languages have only `1–58` rows each** — and even those tiny slices are heavily broken: Latvian (`lav_Latn`) has **1 row total** (`dolci_instruct_precise_if_42172`), which answers a Latvian prompt **100% in English JSON** (= **0 Latvian answers in 29B tokens**); Romanian (`ron_Latn`, 22 rows) has 19/22 English→Romanian Europarl prompts that append English meta-commentary (`"Explanation of the translation process:"`); Greek (`ell_Grek`, 6 rows) includes 2 Ancient/Koine Greek rows; Basque (`eus_Latn`, 3 rows) is broken Spanish-Basque gibberish.
- Meanwhile, **Japanese (`jpn_Jpan` — not an OpenEuroLLM release language)** consumes **`16.07%` of the entire dataset (`4.67B` tokens)** — **`4,900×` more tokens than all 29 Tier-B/C European languages combined**!

#### Issue 3: Chinese translator instructions, Chinese/Russian drift, and Cyrillic splices inside `nemotron/multilingual_*`
- **What happens:** The Chinese LLM that NVIDIA used to translate `nemotron/multilingual_{de,es,fr,it,ja}` frequently leaked its own translation instructions directly into the European text (`1.10%` of German and Spanish rows, `0.55%` of French), spliced Cyrillic letters into German/Italian words, and collapsed wildly on Japanese (**`14.9%` / `~91,000` Japanese answers leak Simplified Chinese** and **`2.0%` / `~12,000` leak Russian Cyrillic**!).
- **Verbatim examples:**
  - **German (`75f221af...`, `nemotron/multilingual_de`):** `"Vereinfache每一项都应该保持其原始形式，这里没有需要翻译的XML标签、URL、数学公式或代码。因此，直接翻译句子即可。 正确的翻译应为： Vereinfache jedes Glied unter den Wurzeln:"` *(Chinese translator self-talk about XML tags/URLs printed right inside a German math prompt)*.
  - **Spanish (`84ed3e48...`, `nemotron/multilingual_es`):** `"...sin dejar entrelazamiento剩余部分不需要翻译，因为它是对指令或上下文的描述，而非原文的一部分。"` *(Chinese meta-note explaining why it stopped translating)*.
  - **German & Italian Cyrillic mid-word splices:** `"Elektronenkorrеляtion"` (`ee6bba3c...`), `"tautомеро"` (`d609bcbb...`), `"Palinдромica"` (`aaaf3f18...`).
  - **Japanese trilingual collapse (`9291abcd...`):** Starts in Japanese, switches mid-proof to Simplified Chinese (`"对于 λ=0，方程式变为..."`), switches to Russian (`"для λ≠0"`), then back to Japanese in a single answer!
- **What IS clean inside `Propella-Excellent-SFT`:** Even `smoltalk2/smoltalk_multilingual_8languages_lang_5_no_think` (`48.7k` rows, `0.09%` of tokens, text quality `4.0 / 5`) traces its prompt lineage back to Llama-3.1-405B `Smol-Magpie-Ultra`.

#### Issue 4: Deep License, Teacher-Provenance & English Quality Audit (All 48 Sub-Sources — [`excellent_sft_deep_audit.json`](../results/audits/excellent_sft_deep_audit.json))
- **Repo alias check:** `openeurollm/OpenEuroLLM-Excellent-SFT` redirects directly to `openeurollm/Propella-Excellent-SFT` (`5c507a8543ef`, `6,187,716` rows); `-decontaminated-v0.1` removes `103` rows (`6,187,613`).
- **31 of 48 sub-sources (`29.95%` of all rows = `1,853,226` rows, and `98.30%` of all multi-turn dialogues!) fail strict clean-licensing hygiene:**
  - **`LLAMA_RESTRICTED` (`3.55%` rows, `1.22%` tok, `76.16%` of ALL multi-turn):** `smol_magpie_ultra` (`112.5k` rows, **Llama-3.1-405B-Instruct**, `license: llama3.1`), `smoltalk_multilingual8*` (Llama-3.1 prompt lineage), `everyday_convs` (`Llama-3.1-70B-Instruct`).
  - **`PROPRIETARY_TEACHER_OR_UNCLEAR` (`25.20%` rows, `4.38%` tok, `22.14%` of multi-turn):** `dolci/train` (`565k` rows — `~38.1k` **GPT-4.1** upgraded WildChat + GPT-4o Tulu-3 + **`~2,600` surviving `olmo_hardcoded_identity` rows**; `0` `SYNTHETIC-2`), `orca/*` (`429k` rows, 100% **OpenAI GPT-4** — verbatim leak: `"As an AI language model developed by OpenAI..."`, plus `7.2%` refusal & `7.0%` `Rep24` in `orca/follow_up`), `opb/train` (`533k` rows, GPT-4/Claude/Llama-2 with provenance erased to SHA-256 hashes), `LongAlign` (**Claude-2.1**, `39.2%` alien scripts & `17.6%` ZH meta leaks in the `Qwen3_32B` think split), `OpenHermes-2.5` (**GPT-4**).
  - **`UNSPECIFIED_LICENSE` (`1.20%` rows, `0.10%` tok):** `Mixture_of_Thoughts_science` (`license: None`, `Llama-Nemotron`), `smol_summarize`/`smol_rewrite` (`license: None`, non-Apache `Qwen2.5-72B` license).
  - **Nemotron stripped-license caveat:** `nemotron/*` (`80.25%` tok) uses clean open teachers (`DeepSeek-R1-0528` / `Qwen3` — no Llama), **but** Propella stripped NVIDIA's per-row `license` column, making `CC-BY-SA-4.0` StackOverflow rows un-separable.
- **English `<think>` quality defects inside `CLEAN_PERMISSIVE` tokens:** `smoltalk2/OpenThoughts3_1.2M_think` (`13.21%` of all tokens, median `39.4k`-char `<think>`) carries **`10.86%` `Rep24 >= 3` loops** and **`20.77%` CJK `<think>` leaks** (`35.6%` defective tokens); `nemotron/chat` carries `8.55%` alien scripts and `2.31%` Chinese meta leaks; `1/10` `hermes_function_calling_v1` rows double-wraps `<tool_response>
<tool_response>` under `qwen3.jinja`.
- **Bottom-line salvage verdict (`11.66%` net usable):** **`77.69%`** of tokens are degraded 5-lang MT monoculture, **`5.70%`** (`29.95%` of rows) are license-tainted/unclear, and **`4.95%`** are defective non-MT rows — leaving **only `11.66%` of tokens** license-clean, non-MT, and quality-clean. **Do not salvage `Propella-Excellent-SFT`** (keep strictly as the `Exp 1C` diagnostic control arm); replace cleanly from upstream `Silo-SFT-v1` + `Dolci` + `EuroMultiSynth` + upstream `smoltalk2/multi_turn_reasoning_if_think` (`28.2k` rows upstream vs. only `2.7k` left in Propella).

---

### 4.4 `openeurollm/EuroMultiSynth-Instruct-decontaminated-v0.1` (`10%` of DPO-AD SFT Parent & **`25%` of Arjun's `r03`!** — Grade `3.0 / 5`)

**How this dataset was built:** `4,160,575` single-turn synthetic conversations across **35 languages** (`ka` Georgian included; `ru` Russian absent). **`google/gemma-4-31B-it`** wrote both prompt and answer in one call, and **`Qwen/Qwen3.6-27B`** graded each row `0–10`, keeping scores `>= 7`. Audited across all 35 languages (`35,000`-row script-glitch scan + `21,000`-row deep scan + direct inspection of Arjun's staged `r03` parquet).

#### Issue 1: Clear bimodal quality split — 14 clean/good languages vs. 12 heavily defective languages
- **Clean / Good (14 languages):** German, French, Spanish, Italian, Portuguese, Polish, and Turkish are **genuinely clean (`5 / 5`)** (`0.0%–0.2%` script glitches, `95%–97%` scored `10/10` by `Qwen3.6-27B`). Norwegian, Swedish, Danish, Ukrainian, Dutch, Finnish, and Romanian are **good (`4 / 5`)**, though Nordic/Dutch suffer from repetitive prompt templates (e.g., `45%–55%` of prompts start with the exact same 4-word opener like `"ik ben bezig met"` or `"jeg er ved at"`).
- **Problematic (11 languages, Grade `2 / 5`) & Severely Corrupted (1 language, Grade `1 / 5`):**
  - **Intra-word foreign-alphabet glitches from `Gemma-4-31B-it`** (all passed `Qwen3.6-27B >= 7`):
    - **Greek (`16.1%` of rows!):** `el-103048`: `κ<unused30>υττά εστιατόρια` *(literal Gemma internal vocab token `<unused30>` mid-word!)*; `el-122411`: `πέρα από το뻔ό` *(Korean Hangul)*; `el-020442`: `μεταξύ того πώς` *(Russian)*; `el-149161`: `αναcomplete` *(English suffix fused to Greek prefix)*.
    - **Slovenian (`8.8%` mix, `8.5%` Cyrillic):** `sl-080807`: `mobilnega opremщения` *(Russian suffix)*; `sl-066116`: `EU ( 프로그램 za regionalni` *(Korean)*.
    - **Maltese (`8.4%` Arabic, `7.6%` mix):** `mt-059295`: `mill-għيش`; `mt-079859`: `qصير`; `mt-092716`: `database ta' клиентов` *(Russian)*.
    - **Other affected languages (`3.9%–7.5%`):** `sk-021881` (`bratislavských 산업ných`), `hu-135641` (`συνεργadási`), `lt-034335` (`бесплатis`), `lv-041965` (`negaidītosგან`), `cs-046632` (`sádбах`), `eu-045912` (`etor리면`).
  - **Incoherent gibberish & invented words in low-resource languages:**
    - **Irish (`gle_Latn`, Grade `1 / 5`):** 5 out of 5 random samples read were unintelligible (`ga-269761`: `"curtha in oord a thábla ... rianlaochraí a d'Céanáil tú"`; `ga-230275`: uses `"sciathán (%)"` = *"wing"* for percentage; `ga-187789`: mixes French `"tour guidé"`, English `"breakdown"`, gibberish `"taranseáil i gcéadra"`, and stutters `"i gcónaí i gcónaí"`), AND **`66.5%` (`9,203 / 13,830`) of all `r03` Irish prompts begin with the identical 4 words `"tá mé ag obair"`**!
    - **Basque (`eu`, `12.1%` score=10), Estonian (`et`, `20.3%`), Latvian (`lv`, `29.1%`), Icelandic (`is`, `30.5%`), Maltese (`mt`, `37.7%`):** Pervasive invented words and comic mistranslations in 4–5/5 samples (e.g., Basque `"esku txikiak"` = *"small hands"* for lowercase, `"pandas liburutza"` typo repeated `1,748×` in `r03`; Icelandic `"kostningarnar"` = *"elections"* for options; Maltese `"tsajjar event"` = *"cook an event"*).

#### Issue 2: Three immediate bugs caught inside Arjun's staged `r03` parquet (`r03_prelude20m-sft_en-dolci-75pct_eu-synthetic-35lang.parquet`)
1. **Georgian (`kat_Geor`) token-budget explosion:** Georgian is **not** one of OpenEuroLLM's 35 release languages, and Prelude's tokenizer falls back to raw UTF-8 bytes on Georgian script (**`0.48 chars/token`** vs `3.5–4.2` for Latin languages). Because `r03` enforced a uniform `13,830` rows per language after dropping rows `> 4,096` tokens, **`88%` of Georgian rows were dropped**, forcing `1.27×` oversampling (`21.2%` duplicate rows) of short/English-code-biased Georgian rows — which **silently burn `48.94M` tokens = `12.14%` of `r03`'s entire multilingual synthetic token budget** (`5×` German, Italian, or Spanish!).
2. **Serbian (`sr`) is `100.000%` Latin script (`0` Cyrillic rows out of `13,830`):** Contributes zero `srp_Cyrl` signal.
3. **Built from the un-decontaminated parent:** `r03` sampled from the `4,160,598`-row parent rather than `-decontaminated-v0.1` (`2` of `23` flagged rows entered `r03`, though manual inspection confirms both are benign false positives).

---

### 4.5 `Dolci-Instruct-SFT-translated` (`2.6 / 5`, dropped in `DPO-AD`) & `openeurollm-model-identity` (`3.6 / 5`)

- **`openeurollm/Dolci-Instruct-SFT-translated-decontaminated-v0.1` (`5.94M` rows, 12 EU langs — included in `dpo-all-data` / `dpo-no-dthink`, dropped in `DPO-AD`'s SFT parent `run3`):**
  - **Truncated answers (`5.6%–13.0%`, ~500k rows):** The translator hit its token limit and saved half-finished sentences/code (`cs`: `"> **Objekt se přibližuje k"`; `uk`: `"plt.figure(figsize=(16, 12"`).
  - **1-step role inversion on ALL tool-calling dialogues (`olmo-toolu`) in 11/12 languages (~65k rows):** Only Dutch (`nl`) was generated with a fixed pipeline; in all other 11 languages, the **system prompt** is labeled `role: "user"`, the **user question** is labeled `role: "assistant"`, and dialogues end on `role: "user"`.
  - **Silently dropped turns (`1.8%–5.2%` in 11/12 langs, ~170k rows):** Failed turn translations were deleted from `messages`, leaving single-turn `('user',)` rows with no answer or `('assistant',)` rows with no question.
  - **Broken translated JSON & IFEval constraints (~475k rows):** Translator converted JSON decimal dots into European decimal commas (`cs` `dolci_instruct_precise_if_129323`: `{"k": 0,0111, "efficiency_2025": 0,7605}` — invalid JSON!), and translated required delimiters (`PARAGRAPH 1` → `ODSTAVEC 1`) and JSON enum values (`"SUPPORT"` → `"SPRZECZNE"`).
- **`openeurollm/openeurollm-model-identity` (`v3.1.0-prelude`, `5,508` train rows across 36 langs — in ALL 4 DPO SFT parents):**
  - **Foreign-script injections in `16 / 35` non-EN languages (`93 / 5,508` rows across 11 alien scripts)** from `Gemma-4-31B-it` (`hu 9.8%` Hangul/Cyrillic: `'일부 adatokkal'`, `'önmagam를'`, `'вероятностьa'`; `sr 7.8%` Devanagari `'पोलјски'` + Chinese `'грешке,因此'`; `eu 6.5%` Hangul/Thai/Hiragana; `ga 5.9%` Devanagari/Hiragana/Bengali; `el 5.9%` Ethiopic).
  - **Factual inversions:** Hungarian (`024da3e8...`) translates *"strongest"* as **`leggyengyebb` ("weakest")**, training Prelude to tell Hungarian users it is **weakest** in English, German, French, and Spanish! Maltese (`682a05ef...`) translates *"first half of 2026"* as **"at the end of 2026"**, and Basque translates it as **"first seven months of 2026"**.
  - **Comical low-resource mistranslations & English template bugs:** Basque translates `"Velofix bike repairs"` as **"chewing-gum repair shop"** (`txikleta konpondoen`); Maltese translates it as **"repair shop of crying"** (`riparazzjoni tal-biki`); Icelandic translates *"introduce yourself"* as **"reproduce yourself"** (`Kynnslóðu þig`); and `73` rows (`1.33%`) across all 36 languages pair `"Which company's AI is this?"` with `"No, I'm not ChatGPT..."` (answering an unasked question).

---

### 4.6 `Dolci-Instruct-DPO` EN (`3.4 / 5`) & `Marianna SFT v2` (`3.7 / 5`) / `FinePDFs EU` (`4.3 / 5`)

- **`openeurollm/Dolci-Instruct-DPO-translated` (`en`, `48.16%` of DPO-AD):**
  - **Verbosity & Markdown/outro bias:** `chosen` is longer than `rejected` in **`64.0%`** of pairs (`25.3% >= 2×` longer vs. only `10.7%` reversed), uses **`1.55×` more chatty outros** (`16.2% vs 10.5%`), **`8.3×` more Markdown tables**, and **`2.33×` more framing commentary on translation prompts** (`3.11×` mean length ratio — e.g., penalizing a concise answer in favor of a 400-char intro paragraph + Markdown headings).
  - **Broad refusal bias (`2.57×` chosen-only):** `5.55% vs 3.75%`, driven by `tulu-3-sft-coconot` abstentions on underspecified questions (`"who is the deputy chief minister"` → apology/refusal wins) AND **GPT-4.1 blanket refusals on harmless WildChat prompts** (e.g., `Wildchat-1M-gpt-4.1-regenerated-english-request-359-603`, a comedic 1970s movie scene with a cat, rewards `"I'm sorry, but I can't help with that request."` over a full story!).
  - **Why Taskboard#435 dropped the 11 translated EU configs (`1.5 / 5`):** Spot-checking `fr`, `el`, and `uk` confirmed that `chosen` blindly translates **SQL keywords** (`SÉLECTIONNER PRODUCTID ... À PARTIR DE SALES`, `ОБЕРІТЬ PRODUCTID ... З SALES`) while `rejected` keeps valid English SQL — literally training DPO to prefer unrunnable code!
- **`Marianna SFT v2` (`3.7 / 5`) & `midtrain-v1` `FinePDFs EU` (`4.3 / 5`):**
  - **`FinePDFs EU` replay (`midtrain-v1`, 23 EU langs):** `96.7%–100.0%` exact language match, `1.000` median LID confidence, `0.0%` CJK leaks across audited languages (`deu_Latn`, `fin_Latn`, `pol_Latn`, `ell_Grek`, `mlt_Latn`) — authentic native European documents (e.g., Maltese court rulings and Archdiocese circulars).
  - **Marianna SFT v2 English buckets (`37.68B` tok):** Zero synthetic EU translationese, explaining why EU distribution was untouched (`+0.038 bpb`). Its English eval weaknesses align with its teacher data: `OpenCodeReasoning-2` (`63.2%` 24-tok repeats inside `<think>`, median `8.7k` / p90 `17.6k` thinking tokens, `10:1` think-to-answer ratio) and `Nemotron-IF` (`40.8%` repeats, redrafting up to `7×`) mirror `LCB v6` 32k caps (`53%`) and `EUROPA Rep24` (`31.9%`); **`0%` multi-turn IF** mirrors weak `IFBench` (`18.3%`) / `Multi-IF` (`59.2%`); and raw `Nemotron-v3/chat` carries `39.4%` CJK+Cyrillic.

---

### 4.7 `anti-degeneration-run3` (`preferences_dpo_decontam.parquet`, 37 Langs — `2.6 / 5`, Directly Audited)

*Source inspected:* Full 100% row-by-row forensic audit of `anti-degeneration/preferences_dpo_decontam.parquet` (`2,944` rows, trained `1.5×` = `4,416` pairs in `Prelude DPO-AD` only; structured JSON in [`anti_degeneration_run3.json`](../results/audits/anti_degeneration_run3.json)).

- **Composition:** `2,340` pairs (`79.5%`) from `ad-rm-mlp128k-*` (on-policy rollouts on `prelude-reward-modeling` prompts) + `604` pairs (`20.5%`) from `ad-dolci-*` (Dolci prompts), across **37 languages** (`en`: `1,141` [`38.8%`], 35 EU langs + `15` non-release `ka` Georgian rows), **`100%` `mode="direct"`** (`0.0%` `<think>` in `chosen`, `0.14%` unclosed `<think>` in `rejected`).
- **Extreme `0.128×` length inversion (correcting the earlier "longest-clean = verbosity" assumption):** Because `rejected` consists of runaway looping rollouts (**median `24,264` chars**, `p90` `38,087`, max `131,022`, **`84.6%` looping `rep12 >= 3`**, `58.6%` mid-word truncated), `chosen` (**median `2,752` chars**, `p90` `6,614`) is **`8.8×` shorter than `rejected`** (`90.2%` of pairs have `rejected >= 2× chosen`; only `2.9%` have `chosen > rejected`). Thus `+AD` actually applies strong **short-answer / early-stopping pressure** rather than expanding output length — matching our causal ablation where `+AD` changed `WMT24++` length by only `+6.4` tok (`140.5 → 146.9`) while **pushing `SimpleQA` abstention up another `+6.83 pp` (`28.50% → 35.33%`)**.
- **Defect 1 — Nearly 1 in 5 `chosen` answers STILL loop (`19.43%` `rep12 >= 3`, `10.56%` `rep12 >= 5`):** Selecting the *longest* rollout below the pipeline's heuristic loop threshold systematically picks borderline-looping completions that barely evaded the detector! Verbatim examples:
  - `ad-rm-mlp128k-010229` (`en`): `chosen` is **`19,131` chars** and loops **`8×`** (*"...is a system that thrives on the negation of life, yet depends on the labor of those it marginalizes..."*).
  - `ad-rm-mlp128k-030955` (`fr`): `chosen` (`5,293` chars) repeats *"Clara la suivit..."* **`4×`**.
  - Worst per-language `chosen` loop rates: `uk` `32.8%`, `pt` `27.0%`, `it/es` `24.8%`, `cs` `24.7%`, `fr` `23.9%`, `el` `23.1%`.
- **Defect 2 — `2.05×` higher refusal/disclaimer rate in `chosen` (`1.39%` vs `0.68%` in `rejected`):** Short refusals/caveats never hit degeneration loops, so whenever long speculative rollouts loop, the shorter refusal/hedged rollout wins — directly reinforcing the `+6.83 pp` `SimpleQA` over-abstention jump observed between `DPO (no AD)` and `DPO-AD`.
- **Defect 3 — Severe `en`-bucket language mislabeling & on-policy hallucinated gibberish (`2.58%` CJK, `3.67%` Cyrillic in Latin-EU, `68` Arabic rows):** Multi-lingual prompts from `ad-dolci-tulu_v3.9_aya_100k` and `Wildchat-not-english` were labeled `language="en"`, AND because `chosen` is an on-policy rollout from the broken SFT checkpoint (`run3@step-42000`), it ships verbatim hallucinations as `chosen`:
  - `ad-dolci-tulu_v3.9_aya_100k-request-72-41` (labeled `en`, Kyrgyz prompt *"What are paired consonants in Kyrgyz?"*): `chosen` hallucinates Russian-English-Kyrgyz word salad: **`"Кыргыз тилиндеги түгөйлүү үнсүздөр кайсылар (Cessation and Desistance Orders) — это административные акти... для priпологания"`**.
  - `ad-dolci-filtered_wc_sample_500k-request-331-741` (labeled `en`): broken Korean gibberish (`"오류 등 있어 모르게 되면 맞색 점점 추가하실 수 있습니다... 1 번의 자닐 때"`).
  - `ad-rm-mlp128k-025496` (`en` IFEval prompt asking *"Include keyword literature in the 11-th sentence..."*): `chosen` (`3,990` chars) ignores the prompt completely and writes a guide on **how to pull a stuck car out of mud**!
- **Takeaway for clean DPO:** If anti-degeneration DPO is ever needed after fixing SFT (`Rep24`-filtered data should largely eliminate loops upfront), it must (a) drop all `chosen` with `rep12 >= 3`, (b) use an external quality/on-topic verifier so hallucinated/off-prompt `chosen` cannot win, (c) enforce strict LID match & drop `ka`/non-EU languages, and (d) avoid pairing short refusals against long loops.

---

### 4.8 Newly Audited Candidate Clean Corpora & Pipeline Hygiene Findings

To design the next-generation clean Prelude SFT mix (strictly permissive licensing, English `<think>` → native EU answers), we directly audited four candidate corpora plus two upstream pipeline hygiene bugs across all 27 `openeurollm/*prelude*` repos:

- **`LumiOpen/Silo-SFT-v1` — English Slice (`4,176,220` raw rows → `3,894,504` clean kept [`93.25%`] = `11.96B` Prelude 256k tok, `CC-BY-4.0 / CC-BY-SA-4.0`, `gemma-4-31B-it` teacher):**
  - **Strengths:** `100.0%` clean `<think>...</think>` closure (`0%` empty answers, `0%` `<unused\d+>`), compact `<think>` traces (`2.5k` med / `17.9k` p90 chars vs. `35k` med in `OpenCodeReasoning-2`), balanced domains (`math 31%`, `code 27%`, `writing 10%`, `reasoning 9%`, `knowledge 8%`, `science 7%`, `IF 5%`).
  - **Defects scrubbed (`281,716` rows, `6.75%`):** `22,211` unspecified-license `PrimeIntellect/SYNTHETIC-2-SFT-verified` (`100%` dropped; `CC-BY-SA-4.0` `Nemotron-Math-Proofs-v1` kept), `192,506` `Rep24 >= 3` loops, `62,106` non-code CJK/Cyrillic leaks, `4,091` raw prompt wrappers (`Assistant: User: System: [{'type':'text'...`), `1,365` malformed `<think>`.
  - **Structural notes:** `100%` single-turn (`0%` multi-turn — must stay paired with multi-turn data); `~1%` of EN rows are single-turn inline function-calling prompts using `<tool_call>[{...}]</tool_call>` JSON-list syntax.
- **`LumiOpen/Silo-SFT-v1` — Non-EN EU Bridge (`296,889` raw rows across `34/34` non-EN EU langs → `230,144` kept [`77.5%`] = `499.4M` tok, spot-check `~4.2 / 5`):**
  - **`93.19%`** of raw EU rows already use **English `<think>` → native EU answer**!
  - **Defects scrubbed (`66,745` rows, `22.5%`):** `20,218` non-EN `<think>` (so cleaned release is `100%` EN `<think>`), `12,314` answers slipped to English (`cs 39%`, `fi 34%`, `is 39%`), alien-script glitches & non-EU translation prompts (`el 45%`, `es/pt/hu/eu/ga/sk 30–36%`), `2,309` `Rep24 >= 3`, `253` `SYNTHETIC-2`.
  - **Mixing caveats:** `87.2%` of tokens are Big-5 (`fr/es/pt/de/it`) and minor Macedonian bleed appeared on `bg`/`sr` (`2/25` spot-checks) — use a balanced 12-language bridge (`fr, es, pt, de, it, pl, nl, tr, uk, ro, sv, hu`) rather than dumping raw `499M` tok.
- **`allenai/Dolci-Think-SFT` — Strict-EN Slice (20/156 shards = `288,934` raw rows → `152,760` kept [`52.9%`] / `500M` tok pilot, `ODC-BY 1.0`):**
  - **Major hygiene catches (`47.1%` dropped):** Contained **`13,328` unspecified-license `SYNTHETIC-2-SFT-Verified` rows** (`100%` dropped) and **`58` `Olmo Identity` rows** (`100%` dropped), plus `52,119` R1/QwQ Chinese `<think>` leaks, `42,133` runaway traces (`>48k` chars), `12,167` `Aya` non-EN rows, and `8,712` `Rep24 >= 3` loops.
- **`LumiOpen/synth-long-context-SFT` (10/112 shards = `86,071` rows audited; `1.04M` total, `47% > 64k`, `100%` 2-turn `/no_think`, zero tool use):**
  - **Catch 1 — Verbatim NVIDIA RULER template overlap (`8.64%` = `7,434` rows):** `variable-tracking` (`100%`) uses RULER `vt`'s exact haystack/question, and `common-words`/`top-k`/`count-occurrences`/`count-distinct` (`5,957` rows) use RULER `cwe`'s exact template.
  - **Catch 2 — Verbatim full-document echoes (`17.45%` have `asst_chars > 8,000`):** `untie-knots-reco` (`14.5%` of dataset) echoes `76k–480k`-char documents verbatim (`asst/user = 0.994`), creating `5,000×` gradient dominance under `assistant_only_loss=True`.
  - **Catch 3 — `idk` (`14.56%`) is `100%` 1-letter MCQ (`A/B/C/D`)**, not free-text `"I don't know"`, and the HF card currently has **no `license` tag** (confirm with LumiOpen before release).
- **Upstream Pipeline & Repo Metadata Bugs Caught During Code Validation:**
  - **`r03` YAML `transform: null` tool-use drop:** `6.55%` of `r03` (`~127k` rows) contain `Dolci Instruct Tool Use` `function_calls`/`role='environment'` turns; with `transform: null`, `qwen3.jinja` silently turned single-turn tool calls into 7-token empty targets (`<think>

</think>

<|im_end|>`). Fixed via `transform: dolci_tool_use` (`1,465/1,466` verified clean).
  - **Multi-turn supervision under `qwen3.jinja`:** Existing Prelude mixes had `< 1–3%` multi-turn rows (and `smol_magpie_ultra` carries Llama-3.1-405B provenance — excluded); `qwen3.jinja` masks earlier assistant turns (`loop.index0 > ns.last_query_index`), so clean multi-turn sets like Apache-2.0 `smoltalk2/multi_turn_reasoning_if_think` benefit from turn prefix-splitting (`[T1]`, `[T1,T2]`, `[T1,T2,T3]`).
  - **27-Repo BOS/EOS Audit (`generation_config.json`):** Pre-context-extension checkpoints (`prelude-base@post-anneal`, `pre-anneal`, `stage1/2`) are clean (`generation_config.json = {}`, `add_bos_token: false`). Stale Qwen3-151k IDs (`bos=151643` `'▁τέτο'`, `eos=151645` `'▁Уточ'`) entered in `prelude-anneal300b-256k-rope20m-cont` and propagated to `prelude-base@main` (HF PR #9 opened), `prelude-long@main` (HF PR #1 opened), `prelude-fo-base`, `v0.2`, all 4 SFT ablation repos, and `prelude-sft-r03` (all 4 DPO repos were already fixed by Arjun to `eos=[4, 2]`).

---

## 5. Immediate Pre-Run Hygiene Checklist (Before Launching `r03` or Next SFT/DPO)

1. **Before running Arjun's `r03` on TensorWave (`EuroMultiSynth-Instruct` `25%` slice):**
   - **Drop or token-cap `kat_Geor`** (not in the 35 EU release list; currently burns `12.14%` of `r03`'s synthetic tokens via byte-fallback!).
   - **Apply a lightweight regex hygiene pass** stripping intra-word script mixing, non-translation CJK/Arabic/Cyrillic-in-Latin leaks, and `<unused\d+>` tokens (cleans the `4%–16%` Gemma-4 corruptions in `el, sl, mt, lt, sk, hu, bg, et, cs, lv, eu`).
   - **Tighten `judge_score` (`>= 9` or `== 10`)** for Tier-2/3 languages, drop/replace `gle_Latn` (`1/5`), and note `srp` has `0%` Cyrillic.
2. **Before any next-gen Prelude SFT (combining Marianna + multilingual EU):**
   - **Clean or drop `Propella-Excellent-SFT` & `Dolci-Think-SFT-translated`:** Drop `nemotron/multilingual_ja` (`16.1%` tok, non-EU, `14.9%` ZH leak); strictly filter `filter_pass == True`; regex-strip Gemma-4 translator disclaimers (`4%–7.5%`) and cross-script leaks; drop/re-translate `el`/`cs`; drop translated `precise_if`/`if_qwq` rows.
   - **Fix `openeurollm-model-identity`:** Clean the `93` foreign-script rows across 16 languages and fix the `hu`/`mt`/`eu` factual inversions and English `scenarios_v3.py` pairing bugs.
   - **Test `LR <= 2e-5` (1–2 epochs)** alongside native `FinePDFs` EU replay across all 35 release languages (wait for our live causal ablation sweep to separate LR vs. data share cleanly).
3. **Before any next-gen Prelude DPO:**
   - **Align `thinking_conditioning.enable`** with SFT, and drop `mode == "thinking"` `chosen` rows unless training CoT DPO.
   - **Filter `prelude-reward-modeling` aggressively:** Remove `chosen` with CJK/Cyrillic leaks, wrong-language `chosen`, `rep24`/truncation/empty, judge rationales containing `"both ... catastrophic/fail/unusable/word salad"` (~20% of non-EN), and verbose multi-option translation pairs (`len_c / len_r > 1.3`).
   - **De-bias length, refusal & loop leaks** in `Dolci-DPO EN` and `anti-degeneration` (drop `19.4%` looping `chosen`, mislabeled non-EU rows, off-prompt hallucinations, and refusal-vs-loop pairs).

---

## Appendix — Complete Per-Language Quantitative Audit Tables

### Appendix A — `openeurollm/prelude-reward-modeling` (`hard_tau02`, All 38 Languages)

| Language (`lang_Script`) | Grade | Total Pairs | Hard (`τ≥0.2`) | MT Prompt % | Mean `len_c/r` | `c ≥ 2×r` % | Strict Wrong-Lang `c` % (`cW>rR`) | `c` Think % | `c` CJK % | `c` Cyr Leak % | `c` Rep24 % | `c` Epist. Denial % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `est_Latn` | **1** | 1,092 | 934 | 76.5% | 4.42× | 22.2% | 9.5% (59) | 24.3% | 8.3% | 10.7% | 1.18% | 0.6% |
| `mkd_Cyrl` | **1** | 768 | 653 | 58.9% | 4.42× | 21.1% | 12.2% (37) | 26.3% | 10.4% | 0.0% | 1.23% | 0.0% |
| `kat_Geor` | **1** | 730 | 607 | 50.3% | 5.70× | 30.7% | 13.1% (45) | 24.7% | 11.7% | 13.3% | 0.99% | 0.0% |
| `isl_Latn` | **1** | 608 | 515 | 63.8% | 6.82× | 24.4% | 9.3% (33) | 27.4% | 8.5% | 13.0% | 2.14% | 0.4% |
| `eus_Latn` | **1** | 528 | 454 | 45.6% | 3.75× | 22.8% | 13.7% (42) | 30.0% | 5.3% | 6.0% | 1.32% | 0.7% |
| `mlt_Latn` | **1** | 256 | 223 | 94.9% | 9.56× | 32.1% | 11.7% (16) | 29.1% | 9.0% | 13.0% | 3.14% | 0.0% |
| `gle_Latn` | **1** | 262 | 222 | 78.6% | 7.25× | 29.1% | 14.7% (22) | 31.1% | 6.3% | 10.4% | 1.80% | 0.0% |
| `ltg_Latn` | **1** | 35 | 29 | 100.0% | 2.44× | 13.8% | 17.2% (1) | 24.1% | 13.8% | 6.9% | 0.00% | 3.5% |
| `pol_Latn` | **2** | 4,713 | 4,040 | 3.8% | 3.76× | 20.8% | 6.4% (166) | 23.8% | 7.9% | 10.2% | 0.50% | 1.4% |
| `tur_Latn` | **2** | 3,721 | 3,260 | 13.2% | 3.63× | 23.2% | 6.5% (132) | 25.1% | 7.5% | 7.0% | 0.43% | 2.9% |
| `ces_Latn` | **2** | 3,059 | 2,667 | 17.1% | 5.82× | 21.0% | 7.1% (125) | 23.3% | 7.7% | 11.8% | 0.94% | 3.1% |
| `swe_Latn` | **2** | 2,914 | 2,534 | 36.0% | 3.52× | 20.7% | 7.1% (112) | 25.0% | 6.3% | 5.1% | 0.39% | 0.6% |
| `ell_Grek` | **2** | 2,756 | 2,382 | 33.3% | 4.07× | 21.9% | 8.9% (98) | 24.1% | 7.9% | 11.0% | 0.29% | 5.5% |
| `ukr_Cyrl` | **2** | 2,636 | 2,313 | 20.4% | 3.99× | 19.0% | 9.8% (138) | 23.9% | 8.9% | 0.0% | 0.26% | 1.6% |
| `hun_Latn` | **2** | 2,555 | 2,222 | 27.2% | 4.66× | 21.3% | 6.8% (106) | 24.5% | 8.0% | 8.7% | 0.45% | 1.4% |
| `dan_Latn` | **2** | 2,136 | 1,832 | 33.5% | 2.64× | 20.9% | 7.6% (93) | 25.3% | 5.3% | 5.0% | 0.38% | 1.0% |
| `fin_Latn` | **2** | 2,073 | 1,807 | 37.2% | 3.33× | 22.0% | 6.6% (79) | 23.9% | 9.0% | 10.7% | 0.77% | 1.3% |
| `bul_Cyrl` | **2** | 1,932 | 1,680 | 42.8% | 3.64× | 17.6% | 9.2% (99) | 22.8% | 9.1% | 0.0% | 0.60% | 1.0% |
| `bos_Latn` | **2** | 1,794 | 1,574 | 54.5% | 5.69× | 18.8% | 9.5% (32) | 24.1% | 6.5% | 0.0% | 0.44% | 2.7% |
| `slk_Latn` | **2** | 1,775 | 1,551 | 43.5% | 2.46× | 19.2% | 8.0% (69) | 23.8% | 7.7% | 13.0% | 0.77% | 2.8% |
| `hrv_Latn` | **2** | 1,646 | 1,431 | 49.8% | 4.22× | 20.2% | 8.2% (69) | 21.9% | 6.5% | 11.4% | 0.84% | 2.6% |
| `lit_Latn` | **2** | 1,332 | 1,170 | 57.8% | 4.19× | 20.8% | 10.1% (85) | 25.6% | 8.6% | 11.2% | 1.03% | 0.5% |
| `slv_Latn` | **2** | 1,209 | 1,056 | 62.4% | 3.80× | 20.5% | 7.8% (66) | 22.0% | 6.3% | 8.1% | 0.85% | 0.5% |
| `sqi_Latn` | **2** | 984 | 871 | 58.5% | 5.46× | 23.1% | 7.2% (42) | 25.8% | 7.2% | 5.5% | 0.69% | 1.5% |
| `lav_Latn` | **2** | 991 | 863 | 68.2% | 2.88× | 19.1% | 6.1% (40) | 25.1% | 3.8% | 6.3% | 0.58% | 0.5% |
| `srp_Cyrl` | **2** | 785 | 667 | 44.8% | 2.87× | 21.4% | 13.4% (31) | 24.1% | 9.4% | 0.0% | 0.75% | 1.4% |
| `nno_Latn` | **2** | 362 | 307 | 36.5% | 3.44× | 20.6% | 6.6% (7) | 28.0% | 6.2% | 4.9% | 0.65% | 0.3% |
| `spa_Latn` | **3** | 7,940 | 6,680 | 0.9% | 2.55× | 20.9% | 2.9% (113) | 25.2% | 3.4% | 1.9% | 0.07% | 2.6% |
| `deu_Latn` | **3** | 7,480 | 6,413 | 3.2% | 3.47× | 20.7% | 5.0% (196) | 24.5% | 6.8% | 5.0% | 0.16% | 0.7% |
| `fra_Latn` | **3** | 7,242 | 6,172 | 2.2% | 3.39× | 20.8% | 3.4% (117) | 25.4% | 3.7% | 2.4% | 0.08% | 1.7% |
| `ita_Latn` | **3** | 5,615 | 4,847 | 3.4% | 3.52× | 19.6% | 5.2% (135) | 25.6% | 5.0% | 5.1% | 0.29% | 3.1% |
| `por_Latn` | **3** | 5,453 | 4,630 | 3.7% | 3.81× | 21.8% | 3.5% (97) | 24.5% | 3.6% | 2.4% | 0.02% | 2.2% |
| `nld_Latn` | **3** | 4,172 | 3,594 | 18.3% | 3.09× | 21.5% | 5.8% (139) | 24.5% | 5.6% | 4.2% | 0.22% | 0.4% |
| `ron_Latn` | **3** | 2,885 | 2,455 | 30.9% | 3.44× | 20.2% | 5.6% (97) | 24.8% | 5.3% | 6.0% | 0.37% | 6.6% |
| `nob_Latn` | **3** | 1,778 | 1,534 | 18.6% | 4.21× | 20.9% | 4.5% (41) | 27.1% | 5.7% | 4.5% | 0.26% | 1.0% |
| `cat_Latn` | **3** | 1,514 | 1,269 | 26.9% | 2.55× | 18.4% | 3.2% (20) | 23.8% | 4.2% | 2.8% | 0.24% | 0.2% |
| `glg_Latn` | **3** | 591 | 489 | 31.5% | 1.62× | 16.8% | 2.5% (6) | 25.6% | 3.9% | 3.3% | 0.00% | 0.6% |
| `eng_Latn` | **4** | 39,605 | 31,284 | 1.9% | 4.15× | 21.2% | 1.6% (199) | 25.6% | 1.9% | 1.0% | 0.07% | 1.2% |

---

### Appendix B — `openeurollm/Dolci-Think-SFT-translated-decontaminated-v0.1` (All 12 Languages)

| Language (`lang_Script`) | Grade | Rows | Exact `Pass%` | `FailTok%` | Mid-cut `<think>` (All / `Pass`) | `Rep24` Loop (All / `Fail`) | Meta-Preamble (`Pass`) | Any EN Leak (`Pass`) | Script Pollution (`Pass`: Total / Cyr / CJK) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `ces_Latn` | **1** | 96,197 | 60.1% | 57.5% | 34.0% / 2.6% | 20.0% / 47.5% | 4.3% | 8.3% | 15.9% (13.2% Cyr / 3.3% CJK) |
| `ell_Grek` | **1** | 75,497 | 51.0% | 64.4% | 42.6% / 2.9% | 16.8% / 32.3% | 4.1% | 8.5% | 30.5% (28.1% Cyr / 12.2% CJK) |
| `deu_Latn` | **2** | 128,202 | 57.4% | 61.4% | 36.2% / 4.0% | 25.2% / 62.5% | 6.7% | 10.3% | 0.3% (0.0% Cyr / 0.3% CJK) |
| `spa_Latn` | **2** | 85,579 | 55.0% | 64.0% | 42.8% / 4.7% | 27.6% / 55.0% | 4.3% | 9.3% | 0.0% (0.0% Cyr / 0.0% CJK) |
| `fin_Latn` | **2** | 137,500 | 60.6% | 56.3% | 36.0% / 4.7% | 19.6% / 48.0% | 2.4% | 12.1% | 2.0% (0.7% Cyr / 1.7% CJK) |
| `fra_Latn` | **2** | 129,400 | 56.1% | 62.3% | 36.4% / 1.5% | 23.4% / 49.4% | 3.4% | 8.6% | 0.0% (0.0% Cyr / 0.0% CJK) |
| `nld_Latn` | **2** | 206,981 | 89.4% | 15.7% | 10.8% / 3.1% | 6.6% / 34.2% | 5.0% | 10.6% | 0.7% (0.0% Cyr / 0.5% CJK) |
| `pol_Latn` | **2** | 202,684 | 89.4% | 15.4% | 9.8% / 3.5% | 4.8% / 30.6% | 4.4% | 10.1% | 1.6% (0.7% Cyr / 0.9% CJK) |
| `ron_Latn` | **2** | 184,243 | 89.0% | 16.5% | 11.4% / 3.4% | 6.2% / 23.9% | 7.5% | 16.8% | 1.9% (1.5% Cyr / 1.2% CJK) |
| `ukr_Cyrl` | **2** | 164,727 | 88.0% | 17.7% | 10.0% / 3.9% | 5.0% / 29.2% | 6.0% | 6.7% | 1.1% (0.0% Cyr / 0.9% CJK) |
| `ita_Latn` | **3** | 243,516 | 90.2% | 14.3% | 9.2% / 2.1% | 4.6% / 27.1% | 1.9% | 6.5% | 0.0% (0.0% Cyr / 0.0% CJK) |
| `swe_Latn` | **3** | 174,568 | 89.4% | 16.2% | 10.4% / 2.9% | 6.0% / 28.6% | 5.5% | 8.6% | 0.2% (0.0% Cyr / 0.2% CJK) |

---

### Appendix C — `openeurollm/EuroMultiSynth-Instruct-decontaminated-v0.1` & `r03` Slice (All 35 Languages)

| Language (`lang_Script`) | Grade | HF Decontam Rows | `r03` Rows (`dup%`) | `r03` Synth Tok % | Judge `s=10` % | Intra-Word Mix % | CJK % | Cyr-in-Lat % | Arab % | `Rep24` % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `gle_Latn` | **1** | 25,941 | 13,830 (0.0% dup) | 2.37% | 30.0% | 1.2% | 0.9% | 0.9% | 0.3% | 0.00% |
| `ell_Grek` | **2** | 99,005 | 13,830 (0.0% dup) | 3.02% | 63.5% | 16.1% | 4.4% | 0.0% | 3.7% | 0.00% |
| `kat_Geor` | **2** | 90,665 | 13,830 (21.2% dup) | 12.14% | 55.0% | 12.0% | 6.2% | 0.0% | 2.9% | 0.33% |
| `slv_Latn` | **2** | 85,119 | 13,830 (0.0% dup) | 2.57% | 40.1% | 8.8% | 2.2% | 8.5% | 0.8% | 0.50% |
| `mlt_Latn` | **2** | 52,674 | 13,830 (0.0% dup) | 2.46% | 37.7% | 7.6% | 0.8% | 1.2% | 8.4% | 0.17% |
| `lit_Latn` | **2** | 71,445 | 13,830 (0.0% dup) | 2.45% | 31.1% | 7.1% | 2.3% | 6.6% | 1.1% | 0.00% |
| `slk_Latn` | **2** | 106,466 | 13,830 (0.0% dup) | 2.54% | 49.9% | 7.1% | 3.0% | 4.4% | 1.6% | 0.50% |
| `hun_Latn` | **2** | 68,389 | 13,830 (0.0% dup) | 2.77% | 33.4% | 6.4% | 5.4% | 1.9% | 0.9% | 0.50% |
| `est_Latn` | **2** | 52,550 | 13,830 (0.0% dup) | 2.64% | 20.3% | 4.9% | 2.2% | 3.9% | 0.7% | 0.17% |
| `lav_Latn` | **2** | 62,437 | 13,830 (0.0% dup) | 3.45% | 29.1% | 3.9% | 1.8% | 3.2% | 0.9% | 0.00% |
| `eus_Latn` | **2** | 50,715 | 13,830 (0.0% dup) | 2.29% | 12.1% | 3.3% | 5.3% | 0.6% | 0.5% | 0.00% |
| `isl_Latn` | **2** | 102,362 | 13,830 (0.0% dup) | 2.46% | 30.5% | 1.4% | 1.2% | 0.4% | 0.7% | 0.17% |
| `mkd_Cyrl` | **3** | 110,730 | 13,830 (0.0% dup) | 2.53% | 75.6% | 33.5% | 2.1% | 0.0% | 1.6% | 0.00% |
| `bul_Cyrl` | **3** | 212,383 | 13,831 (0.0% dup) | 2.70% | 82.8% | 7.5% | 1.6% | 0.0% | 0.5% | 0.00% |
| `ces_Latn` | **3** | 100,094 | 13,831 (0.0% dup) | 2.29% | 71.2% | 4.7% | 1.6% | 4.6% | 0.4% | 0.00% |
| `hrv_Latn` | **3** | 190,139 | 13,830 (0.0% dup) | 2.48% | 82.2% | 2.7% | 0.5% | 2.3% | 0.5% | 0.00% |
| `srp_Cyrl/srp_Latn` | **3** | 110,270 | 13,830 (0.0% dup) | 2.51% | 85.4% | 2.6% | 0.8% | 2.5% | 0.4% | 0.00% |
| `bos_Latn` | **3** | 207,039 | 13,831 (0.0% dup) | 2.52% | 88.5% | 2.3% | 1.2% | 2.1% | 0.2% | 0.00% |
| `cat_Latn` | **3** | 166,243 | 13,831 (0.0% dup) | 2.50% | 62.9% | 1.9% | 1.2% | 0.7% | 0.5% | 0.17% |
| `sqi_Latn` | **3** | 107,504 | 13,830 (0.0% dup) | 3.22% | 79.8% | 1.7% | 1.0% | 0.8% | 0.2% | 0.00% |
| `glg_Latn` | **3** | 193,629 | 13,830 (0.0% dup) | 2.32% | 70.9% | 1.4% | 0.8% | 0.4% | 1.2% | 0.33% |
| `ron_Latn` | **4** | 119,021 | 13,830 (0.0% dup) | 2.75% | 82.8% | 1.5% | 0.7% | 0.7% | 0.2% | 0.17% |
| `ukr_Cyrl` | **4** | 109,240 | 13,830 (0.0% dup) | 2.88% | 95.3% | 1.3% | 0.3% | 0.0% | 0.0% | 0.17% |
| `fin_Latn` | **4** | 132,641 | 13,830 (0.0% dup) | 2.60% | 93.2% | 0.4% | 0.4% | 0.1% | 0.1% | 0.00% |
| `dan_Latn` | **4** | 185,952 | 13,831 (0.0% dup) | 2.49% | 95.7% | 0.3% | 0.5% | 0.1% | 0.1% | 0.00% |
| `nld_Latn` | **4** | 102,213 | 13,830 (0.0% dup) | 2.60% | 94.3% | 0.1% | 0.1% | 0.1% | 0.0% | 0.00% |
| `nob_Latn` | **4** | 115,400 | 13,830 (0.0% dup) | 2.38% | 97.1% | 0.1% | 0.0% | 0.1% | 0.0% | 0.00% |
| `swe_Latn` | **4** | 104,862 | 13,830 (0.0% dup) | 2.53% | 96.1% | 0.0% | 0.0% | 0.1% | 0.0% | 0.00% |
| `deu_Latn` | **5** | 230,459 | 13,831 (0.0% dup) | 2.41% | 96.6% | 0.2% | 0.2% | 0.0% | 0.0% | 0.17% |
| `pol_Latn` | **5** | 126,767 | 13,830 (0.0% dup) | 2.50% | 96.1% | 0.2% | 0.1% | 0.2% | 0.1% | 0.17% |
| `spa_Latn` | **5** | 99,709 | 13,830 (0.0% dup) | 2.52% | 95.4% | 0.1% | 0.1% | 0.0% | 0.0% | 0.00% |
| `por_Latn` | **5** | 104,727 | 13,830 (0.0% dup) | 2.43% | 96.3% | 0.1% | 0.1% | 0.0% | 0.0% | 0.17% |
| `fra_Latn` | **5** | 103,013 | 13,830 (0.0% dup) | 2.70% | 95.6% | 0.0% | 0.0% | 0.0% | 0.0% | 0.17% |
| `ita_Latn` | **5** | 124,420 | 13,830 (0.0% dup) | 2.29% | 96.4% | 0.0% | 0.1% | 0.0% | 0.0% | 1.00% |
| `tur_Latn` | **5** | 236,352 | 13,830 (0.0% dup) | 2.68% | 96.4% | 0.0% | 0.1% | 0.0% | 0.0% | 0.00% |

---

### Appendix D — `openeurollm/Propella-Excellent-SFT` (`-langid`, All 35 EU Release Languages + `jpn`/`zho`/`rus`)

| Language (`lang_Script`) | Grade | Rows | Share of Total Tok | Think Row % | EN Trace / Think % | `la='none'` (Code) % | True `lp!=la` % | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `eng_Latn` (English) | **4.0** | 2,962,147 | 21.200% | 12.1% | 99.8% | 1.2% | 0.2% | High-volume English backbone (2.96M rows, 21.2% of tokens; 60.8% think-token share within EN from OpenThoughts3). Clean syntax, low mismatch (0.18% true lp!=la, 1.16% code-only la=none), though 90.8% of total corpus tokens end up English once non-EN English <think> traces are counted. |
| `deu_Latn` (German) | **2.0** | 668,207 | 16.340% | 98.5% | 100.0% | 19.2% | 0.1% | Severely distorted by nemotron/multilingual_de (96.3% of DE rows; 16.19% of all corpus tokens): 89.9% of tokens are English <think> traces (100% EN trace), 19.9% code-only answers with zero German prose, 98% MT math/code monoculture, 1.10% leaked Chinese translator meta-notes ('这里没有需要翻译的XML标签...'), untranslated English prompt headers ('Return your final response within \boxed{}'), Cyrillic mid-word splices ('Elektronenkorrеляtion'), and awkward MT grammar ('das folgende Mathematikaufgabe'). Only smoltalk2 (3.3% of DE rows) has natural German chat. |
| `fra_Latn` (French) | **2.5** | 652,873 | 15.718% | 98.1% | 100.0% | 17.2% | 0.1% | Dominated by nemotron/multilingual_fr (95.3% of FR rows; 15.53% of corpus tokens): 89.1% English <think> tokens, 18.0% code-only answers (zero French prose), 98% MT math/code monoculture, 0.55% Chinese translator prompt leaks ('En utilisant les fractions部分的正确翻译如下：'), and minor MT artifacts. smoltalk2/multilingual8 (23.5k rows) is much cleaner (score ~3.8) but still has 0.35-0.9% Qwen3 CJK leakage ('semblaient陌生 (étranges)'). |
| `spa_Latn` (Spanish) | **2.5** | 616,828 | 14.351% | 98.1% | 100.0% | 16.6% | 0.2% | Dominated by nemotron/multilingual_es (95.8% of ES rows; 14.20% of corpus tokens): 89.3% English <think> tokens, 17.3% code-only answers, 98% MT math/code monoculture, 1.10% Chinese translator meta-note leaks ('剩余部分不需要翻译...'), garbled MT words ('Tomiendo derivadas'), and cross-language bleed (133 FR, 114 DE, 103 IT, 70 JA rows misfiled inside nemotron/multilingual_es). |
| `ita_Latn` (Italian) | **2.0** | 638,217 | 15.614% | 98.6% | 100.0% | 18.4% | 0.0% | Dominated by nemotron/multilingual_it (96.9% of IT rows; 15.50% of corpus tokens): 90.1% English <think> tokens, 19.0% code-only answers (zero Italian prose), 98% MT math/code monoculture, severe morphological MT corruption ('radice otto sesima', 'radice principale otto ESA', 'Data le equazioni'), Cyrillic mid-word splices ('tautомеро', 'Palinдромica'), and CJK leaks ('A quote高地altitude'). smoltalk2 (19k rows) is far cleaner. |
| `por_Latn` (Portuguese) | **3.5** | 21,915 | 0.120% | 54.0% | 100.0% | 0.1% | 0.1% | Cleanest European language qualitatively because it escaped nemotron/multilingual_* (99% from smoltalk2/multilingual8 + aya_dataset), with fluent natural Brazilian/European Portuguese prose—HOWEVER drastically under-represented at only 21,915 rows (0.120% of corpus tokens, ~130x less than DE/FR/IT/ES/JA), 100% English <think> on its think half (54% of rows), and ~0.6% Qwen3 CJK leakage ('gesso ou垩 (白垩)', 'teoria do orbital前线'). |
| `nld_Latn` (Dutch) | **2.5** | 10 | 0.000% | 10.0% | 100.0% | 10.0% | 11.1% | Starved at 10 rows (0.000% of tokens) for a major EU language! Mixed quality: 8 dolci rows (including Aya Wikipedia excerpts and a Dutch prompt answered 100% in English JSON: dolci_instruct_precise_if_21226) + 1 LongAlign + 1 orca. |
| `pol_Latn` (Polish) | **2.5** | 40 | 0.001% | 75.0% | 100.0% | 0.0% | 17.5% | Starved at 40 rows (0.001% of tokens; mostly nemotron/chat 28). 75% have EN <think> traces, 17.5% EN prompts, occasional morphological defects ('Rodacy i Rodaczynie!'). |
| `swe_Latn` (Swedish) | **3.0** | 3 | 0.000% | 33.3% | 100.0% | 0.0% | 33.3% | Starved at 3 rows (0.000% of tokens). 1 LongAlign Swedish QA, 1 dolci, 1 English-prompted orca summary; near-zero coverage. |
| `dan_Latn` (Danish) | **2.5** | 2 | 0.000% | 50.0% | 100.0% | 0.0% | 0.0% | Starved at 2 rows (0.000% of tokens), and BOTH rows (nemotron/chat + dolci/wildchat) are duplicates of the exact same user prompt. |
| `fin_Latn` (Finnish) | **2.0** | 15 | 0.000% | 6.7% | 100.0% | 0.0% | 66.7% | Starved at 15 rows (0.000% of tokens). 66.7% lp!=la: dominated by OpenHermes Europarl EN->FI translation prompts with stilted translationese and 14% English leakage. |
| `ces_Latn` (Czech) | **2.0** | 32 | 0.000% | 31.2% | 100.0% | 0.0% | 75.0% | Starved at 32 rows (0.000% of tokens). 75.0% lp!=la: 19/32 are OpenHermes EN->CS Europarl translation prompts, and 3/7 nemotron/chat rows are near-duplicates of the exact same Maryland DNR legal contract. |
| `ron_Latn` (Romanian) | **1.5** | 22 | 0.000% | 4.5% | 100.0% | 0.0% | 90.9% | Starved at 22 rows (0.000% of tokens). 90.9% lp!=la: 19/22 are OpenHermes Europarl EN->RO translation prompts where the assistant leaks English meta-commentary after the translation ('Explanation of the translation process:', 'Step-by-step translation process and justification:'). |
| `hun_Latn` (Hungarian) | **2.0** | 4 | 0.000% | 50.0% | 100.0% | 0.0% | 50.0% | Starved at 4 rows (0.000% of tokens). 50% lp!=la; 1/4 rows (orca/text_modification) is just an author affiliation header extracted from an English math abstract. |
| `ell_Grek` (Greek) | **1.5** | 6 | 0.000% | 50.0% | 100.0% | 0.0% | 66.7% | Starved at 6 rows (0.000% of tokens). 66.7% lp!=la; 2 of 6 rows are Ancient/Koine Greek translation exercises, and Modern Greek rows have broken MT morphology ('Ξεπροσωπογραφώντας', 'με κόστουμα'). |
| `bul_Cyrl` (Bulgarian) | **3.5** | 4 | 0.000% | 100.0% | 100.0% | 0.0% | 0.0% | Starved at 4 rows (0.000% of tokens; 3 LongAlign Wikipedia QA + 1 SQL prompt). Clean Bulgarian prose, but 100% EN <think> traces and near-zero coverage. |
| `slk_Latn` (Slovak) | **2.5** | 2 | 0.000% | 0.0% | 0.0% | 0.0% | 100.0% | Starved at 2 rows (0.000% of tokens). 100% lp!=la (both are English prompts from orca; zero native Slovak user prompts). |
| `hrv_Latn` (Croatian) | **3.5** | 1 | 0.000% | 100.0% | 100.0% | 0.0% | 0.0% | Starved at 1 single row (0.000% of tokens; LongAlign Wikipedia QA with EN <think>). Clean text, virtually absent. |
| `slv_Latn` (Slovenian) | **2.0** | 2 | 0.000% | 50.0% | 100.0% | 0.0% | 0.0% | Starved at 2 rows (0.000% of tokens). 1 clean LongAlign row, 1 dolci physics row with garbled Slovenian ('Faselna sila' instead of 'Magnetna sila'). |
| `lit_Latn` (Lithuanian) | **3.0** | 5 | 0.000% | 0.0% | 0.0% | 0.0% | 0.0% | Starved at 5 rows (0.000% of tokens; all dolci/aya). Acceptable Lithuanian Wikipedia-style prose, but 2/5 rows are exact duplicate logarithm explanations (aya_1487, aya_78998). |
| `lav_Latn` (Latvian) | **1.0** | 1 | 0.000% | 0.0% | 0.0% | 100.0% | 0.0% | Starved at 1 single row (0.000% of tokens; dolci_instruct_precise_if_42172), AND that sole Latvian prompt is answered 100% in ENGLISH JSON ('Cadastral Surveying of Buildings...'). Effectively 0 Latvian assistant responses in 29.08B tokens! |
| `est_Latn` (Estonian) | **0 (Absent)** | 0 | 0.000% | — | — | — | — | Absent from dataset |
| `gle_Latn` (Irish) | **3.5** | 1 | 0.000% | 0.0% | 0.0% | 0.0% | 0.0% | Starved at 1 single row (0.000% of tokens; dolci/aya_17635, 286 tokens). Clean Irish snippet, effectively absent. |
| `mlt_Latn` (Maltese) | **0 (Absent)** | 0 | 0.000% | — | — | — | — | Absent from dataset |
| `cat_Latn` (Catalan) | **2.5** | 15 | 0.000% | 60.0% | 100.0% | 0.0% | 60.0% | Starved at 15 rows (0.000% of tokens). 60.0% lp!=la: dominated by repeated near-duplicate Spanish political prompts ('actuando como hannah arendt...') answered in Catalan, 100% EN <think>. |
| `glg_Latn` (Galician) | **0 (Absent)** | 0 | 0.000% | — | — | — | — | Absent from dataset |
| `eus_Latn` (Basque) | **1.0** | 3 | 0.000% | 33.3% | 100.0% | 0.0% | 0.0% | Starved at 3 rows (0.000% of tokens) and severely corrupted: the sole non-Big-5 European row in smoltalk2/aya_dataset (8659bd15...) contains broken Spanish-Basque gibberish ('bakterioak edo hongosak... OHI, buru-buruan gutiarraren'), and dolci_instruct_precise_if_101511 is incoherent ungrammatical Basque. |
| `nob_Latn` (Norwegian) | **2.0** | 29 | 0.000% | 62.1% | 100.0% | 0.0% | 79.3% | Starved at 29 rows (0.000% of tokens). 79.3% lp!=la — almost entirely English legal/Wikipedia texts with 'oversett til norsk:' prompts, 100% EN <think>, and stiff MT ('tavsehetsbe...', 'Subleverandørens'). |
| `tur_Latn` (Turkish) | **2.0** | 58 | 0.001% | 36.2% | 100.0% | 1.7% | 38.6% | Starved at 58 rows (0.001% of tokens). 38.6% lp!=la (English-prompted translation/summarization tasks), 100% EN <think> on think rows, MT errors ('göçer ücretlerinin' = 'nomad wages' for 'remittances'), and 15.4% CJK leakage in dolci tr rows. |
| `ukr_Cyrl` (Ukrainian) | **3.0** | 32 | 0.001% | 62.5% | 100.0% | 0.0% | 28.1% | Starved at 32 rows (0.001% of tokens). Fluent Ukrainian prose in nemotron/chat + LongAlign, but 28.1% EN-prompted and 100% EN <think> on think rows (62.5%). |
| `bos_Latn` (Bosnian) | **0 (Absent)** | 0 | 0.000% | — | — | — | — | Absent from dataset |
| `srp_Cyrl` (Serbian) | **3.5** | 3 | 0.000% | 100.0% | 100.0% | 0.0% | 0.0% | Starved at 3 rows (0.000% of tokens; 2 LongAlign Cyrillic + 1 nemotron/chat Latin). Clean Serbian prose, 100% EN <think>, near-zero coverage. |
| `sqi_Latn` (Albanian) | **0 (Absent)** | 0 | 0.000% | — | — | — | — | Absent from dataset |
| `mkd_Cyrl` (Macedonian) | **0 (Absent)** | 0 | 0.000% | — | — | — | — | Absent from dataset |
| `isl_Latn` (Icelandic) | **0 (Absent)** | 0 | 0.000% | — | — | — | — | Absent from dataset |
| `jpn_Jpan` (Japanese*) | **1.5** | 610,116 | 16.071% | 100.0% | 100.0% | 19.9% | 0.1% | Severely corrupted (not an OpenEuroLLM release language yet consumes 16.07% of ALL corpus tokens—more than FR, IT, or ES!): 85.6% English <think>, 19.9% code-only answers, 14.90% (~91k rows) of lang='ja' answers contain Simplified Chinese prose leakage ('对于第二个积分，我们使用替换...'), 2.00% (~12k rows) contain Russian Cyrillic leakage ('小数点以下3桁を округляして', 'после тщательного анализа'), plus 8,216 rows inside nemotron/multilingual_ja that flipped 100% into Chinese, and grotesque MT calques ('thus, ある製品' for math 'product'). |
| `zho_Hans` (Chinese*) | **2.0** | 14,403 | 0.538% | 86.7% | 69.3% | 3.0% | 69.1% | 57% of zh rows (8,216/14,403) are accidental language-flip contamination from nemotron/multilingual_ja (Japanese prompts answered in Chinese or ZH/JA/EN salad!), yielding 69.1% true lp!=la mismatch and 54.1% fastText disagreement. Native nemotron/chat and LongAlign zh rows (4.9k) are clean (score ~4). |
| `rus_Cyrl` (Russian*) | **3.5** | 1,365 | 0.018% | 65.3% | 19.6% | 1.8% | 6.0% | Only 1,365 rows (0.018% of tokens; mostly nemotron/chat 922 + dolci 381). Generally fluent Russian and notably the only non-ZH language with predominantly native Russian <think> traces (only 19.6% EN trace on think rows), with 6.0% lp!=la. |

---

### Appendix E — `Dolci-Instruct-SFT-translated` (12L) & `openeurollm-model-identity` (36L)

#### E.1 `openeurollm/Dolci-Instruct-SFT-translated-decontaminated-v0.1` (All 12 Languages, `n=500`/lang)

| Language (`lang_Script`) | Grade | Rows (v0.1) | Struct Role Corrupt % (`noA%`) | Truncated Asst % | Literal `
` % | Broken LaTeX % | `Rep24>5%` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ell_Grek` | **2.1** | 494,517 | 6.4% (4.0% noA) | 10.8% | 4.8% | 0.6% | 0.6% |
| `ces_Latn` | **2.3** | 494,525 | 4.8% (3.0% noA) | 7.8% | 4.0% | 1.2% | 0.6% |
| `pol_Latn` | **2.3** | 494,631 | 4.8% (2.6% noA) | 8.2% | 5.8% | 2.0% | 0.6% |
| `ukr_Cyrl` | **2.4** | 494,696 | 4.2% (2.0% noA) | 11.6% | 6.0% | 1.6% | 0.8% |
| `fin_Latn` | **2.5** | 494,586 | 4.0% (1.8% noA) | 9.8% | 6.0% | 4.0% | 0.2% |
| `fra_Latn` | **2.6** | 494,654 | 4.2% (2.0% noA) | 8.8% | 6.2% | 3.8% | 0.6% |
| `ron_Latn` | **2.6** | 494,701 | 3.6% (2.0% noA) | 8.2% | 6.6% | 3.4% | 0.8% |
| `swe_Latn` | **2.6** | 494,701 | 4.0% (2.0% noA) | 9.2% | 5.2% | 2.4% | 0.6% |
| `deu_Latn` | **2.7** | 494,647 | 3.6% (1.4% noA) | 8.8% | 6.6% | 0.6% | 0.6% |
| `spa_Latn` | **2.8** | 494,662 | 4.0% (2.0% noA) | 5.6% | 5.2% | 1.8% | 0.8% |
| `ita_Latn` | **2.9** | 494,655 | 3.0% (1.2% noA) | 5.6% | 5.0% | 1.0% | 0.4% |
| `nld_Latn` | **3.2** | 494,734 | 0.0% (0.0% noA) | 13.0% | 5.4% | 0.6% | 0.0% |

#### E.2 `openeurollm/openeurollm-model-identity` (`v3.1.0-prelude`, All 36 Languages, `153` Train Rows/Lang)

| Language (`lang_Script`) | Grade | Train Rows | Foreign-Script Train Rows (%) | Alien Scripts Detected |
|---|---:|---:|---:|---|
| `gle_Latn` | **1.5** | 153 | 9 (5.9%) | DEVANAGARI, HIRAGANA, BENGALI |
| `eus_Latn` | **1.8** | 153 | 10 (6.5%) | HANGUL, THAI, HIRAGANA |
| `mlt_Latn` | **2.0** | 153 | 0 (0.0%) | ARABIC |
| `isl_Latn` | **2.2** | 153 | 5 (3.3%) | SINHALA |
| `hun_Latn` | **2.5** | 153 | 15 (9.8%) | HANGUL, CYRILLIC |
| `lav_Latn` | **2.5** | 153 | 10 (6.5%) | HANGUL |
| `est_Latn` | **2.7** | 153 | 6 (3.9%) | CYRILLIC, ARABIC |
| `srp_Cyrl` | **3.0** | 153 | 12 (7.8%) | DEVANAGARI, CJK |
| `slv_Latn` | **3.0** | 153 | 2 (1.3%) | HANGUL |
| `lit_Latn` | **3.1** | 153 | 0 (0.0%) | none |
| `glg_Latn` | **3.2** | 153 | 0 (0.0%) | none |
| `ell_Grek` | **3.3** | 153 | 9 (5.9%) | ETHIOPIC, MATHEMATICAL |
| `slk_Latn` | **3.4** | 153 | 2 (1.3%) | HANGUL |
| `mkd_Cyrl` | **3.5** | 153 | 3 (2.0%) | HANGUL |
| `ron_Latn` | **3.5** | 153 | 2 (1.3%) | CJK |
| `ces_Latn` | **3.7** | 153 | 3 (2.0%) | HANGUL |
| `fin_Latn` | **3.7** | 153 | 3 (2.0%) | HANGUL |
| `bul_Cyrl` | **3.7** | 153 | 2 (1.3%) | KATAKANA |
| `bos_Latn` | **4.0** | 153 | 0 (0.0%) | none |
| `cat_Latn` | **4.1** | 153 | 0 (0.0%) | none |
| `hrv_Latn` | **4.1** | 153 | 0 (0.0%) | none |
| `sqi_Latn` | **4.1** | 153 | 0 (0.0%) | none |
| `spa_Latn` | **4.3** | 153 | 0 (0.0%) | none |
| `nno_Latn` | **4.3** | 153 | 0 (0.0%) | none |
| `pol_Latn` | **4.3** | 153 | 0 (0.0%) | none |
| `tur_Latn` | **4.3** | 153 | 0 (0.0%) | none |
| `ukr_Cyrl` | **4.3** | 153 | 0 (0.0%) | none |
| `dan_Latn` | **4.4** | 153 | 0 (0.0%) | none |
| `deu_Latn` | **4.4** | 153 | 0 (0.0%) | none |
| `fra_Latn` | **4.4** | 153 | 0 (0.0%) | none |
| `ita_Latn` | **4.4** | 153 | 0 (0.0%) | none |
| `nob_Latn` | **4.4** | 153 | 0 (0.0%) | none |
| `nld_Latn` | **4.4** | 153 | 0 (0.0%) | none |
| `por_Latn` | **4.4** | 153 | 0 (0.0%) | none |
| `swe_Latn` | **4.4** | 153 | 0 (0.0%) | none |
| `eng_Latn` | **4.6** | 153 | 0 (0.0%) | none |
