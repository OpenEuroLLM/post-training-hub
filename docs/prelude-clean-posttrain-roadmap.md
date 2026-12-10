# Prelude 9B Clean Post-Training — Path Forward & Experiment Plan

*Created: 2026-12-10 · Last Updated: 2026-12-10 21:18 EET · Owner: Jonathan Burdge (WP1) · Companion Evidence: `prelude_9b_decision_document.md` (external WP1 report) · [`prelude_posttrain_dataset_audit.md`](prelude-posttrain-dataset-audit.md) · [`prelude_clean_ablation_results.md`](prelude-clean-ablation-results.md)*

---

## 1. Locked Design Principles & Constraints

1. **Standardize on English `<think>` → Native EU Answers (All 35 Release Languages):**
   - Reasoning traces (`<think>...</think>`) are trained in **English only**; final assistant responses cover all **35 OpenEuroLLM European release languages** (`0` Georgian `kat_Geor`, `0` Russian `rus_Cyrl`).
   - Hybrid mode (`thinking_conditioning.enable: true`, `default_mode_omission_probability: 0.5`) is preserved end-to-end across any future SFT and optional DPO stages.
2. **Strict Licensing Hygiene (Zero Ambiguous / Unlicensed Upstream Data):**
   - **Explicitly excluded:** `PrimeIntellect/INTELLECT-3-SFT` (empty HF license card), `HuggingFaceCode/stack-v3` (`~95%` `no_license` code), `PrimeIntellect/SYNTHETIC-2-SFT-verified` (unspecified license — scrubbed `100%` from both `Silo-SFT-v1` and `Dolci-Think-SFT`), and Llama-derived subsets such as `smol_magpie_ultra` (Llama-3.1-405B).
   - **Confirmed acceptable:** `CC-BY-SA-4.0` is approved (so `nvidia/Nemotron-Math-Proofs-v1` [`4.3%`] inside `LumiOpen/Silo-SFT-v1` is kept).
   - **Action item before final release:** Confirm the license tag on `LumiOpen/synth-long-context-SFT` (currently omitted from its HF card).
3. **Deterministic CPU-First Cleaning (2–10 Min, 0 GPU):**
   - No brute-force manual review and no expensive full-corpus LLM-judge passes. Every major defect discovered in our audit (byte-fallback `kat_Geor`, Gemma-4 intra-word script glitches, `<unused\d+>` tokens, `Rep24` loops, raw stringified prompt wrappers, ultra-long verbatim echoes) is cleaned **deterministically on CPU** with PyArrow/Python + Unicode script whitelists + existing metadata columns, followed by a **50-row human spot-check per modified slice**.
4. **Compute-Light Experimental Ladder Before Scale-Up:**
   - Validate every mix change on **`300M–500M` packed tokens** (`~300–500` steps @ `1.05M` tok/step ≈ **45–90 min on 2–4 MI325X nodes**), gated by a **~30-minute 1-node Canary Eval** (including **Hallucination**, **SimpleQA abstention**, **35L `bpb`**, **WMT24++**, **EUROPA**, **IF/Multi-IF**, and **coding/math**).
5. **TensorWave Slurm Discipline:**
   - Strictly `--account=amd-tw-verification --partition=amd-tw-verification` (or `--partition=amd-tw-backlog --qos=backlog`); **never `hissu`**.

---

## 2. Prioritized Clean Dataset Pool & CPU Cleaning Plan

### 2.1 Keep & CPU-Clean (Ranked by Leverage / Cost)

| Role | Candidate Dataset | Location & License | Quick Pre-Audit Findings | Deterministic CPU Cleaning Recipe (0 GPU) |
|---|---|---|---|---|
| **EN `/no_think` Instruct + Multi-Turn** | **`allenai/Dolci-Instruct-SFT`** *(strict-EN pool from `r03`)* | Already staged on `tw` (`1.45M` rows, `1.01B` tok) · **ODC-BY 1.0** | Audited clean (`3.5–4.0 / 5`); provides essential multi-turn & IF coverage | **Zero cleaning needed** — ready as-is |
| **35L EU `/no_think` Instruct** *(Must-Keep)* | **`openeurollm/EuroMultiSynth-Instruct-decontaminated-v0.1`** | HF + `r03` pool on `tw` (`4.16M` total / `484k` in `r03`) · **OpenEuroLLM / Apache-2.0 teacher** | Causal ablation **proved** dropping it blew Tier-C `bpb` up `+0.579` & cost `-4.05 chrF++`; 14 major langs `4–5/5`, 12 Tier-B/C langs have `4–16%` Gemma-4 alien-script glitches; `ga` is `1/5` gibberish; `ka` burns `12.14%` of `r03` EU tokens | **~3 min CPU:** (1) Drop `kat_Geor` & any `rus_Cyrl`; (2) per-language Unicode script whitelist (outside fenced code blocks) + strip `<unused\d+>`; (3) tighten `judge_score >= 9` on Tier-B/C; (4) quarantine `gle_Latn` until regenerated; (5) optional 1-to-1 deterministic Latin→Cyrillic transliteration on `50%` of `srp` |
| **EN `<think>` Reasoning (Candidate A — Already on `tw`!)** | **`LumiOpen/Silo-SFT-v1` (EN slice only; skip Finnish for now)** | Already on `tw`: `/shared_silo/scratch/elaizosa/silo_sft_v1/train_sft.jsonl` (`4.18M` EN rows of `5.12M`) · **CC-BY-4.0 / CC-BY-SA-4.0** *(approved)* | **Live 5,000-row EN pre-audit (just run):** `100.0%` clean `</think>` closure, `0.0%` empty answers, `0.0%` `<unused>`, compact `<think>` (**`2.5k` med / `17.9k` p90 chars** vs `35k` in `OpenCodeReasoning-2`!), balanced domains (`math 31%`, `code 27%`, `writing 10%`, `reasoning 9%`, `knowledge 8%`, `science 7%`, `IF 5%`). **3 catches:** `0.0%` multi-turn, `21.8%` `rep12 >= 3`, `0.46%` raw prompt wrappers (`Assistant: User: System: [{'type':'text'...`) | **~8 min CPU:** (1) Filter `language == "en"`; (2) drop `0.4%` unspecified-license `SYNTHETIC-2-SFT-verified` (keep `CC-BY-SA` `Nemotron-Math-Proofs`); (3) drop `0.46%` raw prompt wrappers & `0.64%` CJK / `0.68%` Cyrillic non-code leaks; (4) drop `Rep24 >= 3` rows to protect `EUROPA`; (5) always pair with multi-turn `Dolci-Instruct EN` + `EuroMultiSynth` |
| **Cross-Lingual Bridge (`[EU → EN <think> → EU]`)** | **`LumiOpen/Silo-SFT-v1` (non-EN EU slice)** | Already on `tw` → cleaned release `silo-sft-v1-eu-bridge-clean-v0.1` (`230k` rows, `499M` tok across `34/34` EU langs) · **CC-BY-4.0 / CC-BY-SA-4.0** | **Full corpus audit (done, `4.2/5` spot-check):** **`93.2%`** already use **English `<think>` → native EU answer**! Scrubbed `66.7k` rows (`20.2k` non-EN `<think>`, `12.3k` answers slipped to EN, alien scripts, `253` `SYNTHETIC-2`). Caveats: `87.2%` Big-5 skew + minor `bg`/`sr` → `mk` bleed | **Balanced 12-lang bridge (`Exp 3C`, `~30M` tok):** Keep only the 12 cleanest high-volume EU langs (`fr, es, pt, de, it, pl, nl, tr, uk, ro, sv, hu`) capped evenly at `~2.5M` tok/lang to teach `[EU → EN <think> → EU]` switching without tail noise or `bg`/`sr` bleed |
| **Multi-Turn IF (Optional Wave 3 Boost)** | **`HuggingFaceTB/smoltalk2` (`multi_turn_reasoning_if_think`)** + `Dolci` `WildChat` multi-turn | HF (`28.2k` rows, 6 avg turns, `97.6M` tok) · **Apache-2.0** (Qwen3-32B on ODC-BY Tulu-3 prompts; **zero Llama** — `smol_magpie_ultra` excluded) | Current Wave 1/2 mixes have only `2.7–3.1%` multi-turn rows (mostly tool use), and `qwen3.jinja` supervises only the final assistant turn (`loop.index0 > ns.last_query_index`) | If Wave 1/2 `Multi-IF` T3 `< 40%`, prefix-split 3-turn dialogues into `[T1]`, `[T1,T2]`, `[T1,T2,T3]` so every turn gets exact inference-matched supervision |
| **EN `<think>` Reasoning (Candidate B — Pure ODC-BY A/B)** | **`allenai/Dolci-Think-SFT`** *(strict-EN)* | HF → cleaned release `dolci-think-en-clean-v0.1` (`99.2k` rows, `500.0M` tok) · **ODC-BY 1.0** | **20-shard audit (`288.9k` rows, done):** `47.1%` dropped! Scrubbed `13,328` `SYNTHETIC-2` (`100%`), `58` `Olmo Identity` (`100%`), `52,119` R1/QwQ Chinese `<think>` leaks, `42,133` `>48k` traces, `12,167` `Aya`, `8,712` `Rep24 >= 3` | **Done (`3m42s` CPU):** `500.00M` exact tok ready for `Exp 2B` (avg `5,039` tok/row vs `3,072` in `Silo-EN`) |
| **Long-Context SFT (`4k → 256k`)** | **`LumiOpen/synth-long-context-SFT`** | HF (`1,039,377` rows, 112 JSONL shards; `47%` > 64k, `25.5%` 128k–256k) · **License tag missing on HF — confirm first!** | **10-shard audit (`86,071` rows, done):** `100%` 2-turn `/no_think`, `0` `<unused>`. **3 critical catches:** (1) **`17.45%` have `asst_chars > 8k`** (`untie-knots-reco` echoes up to **480k-char** docs at `asst/user=0.999`!); (2) **`8.64%` (`7,434` rows) have verbatim NVIDIA RULER prompt overlap** (`variable-tracking`, `common-words`, `top-k`, `count-occurrences`, `count-distinct`); (3) `idk` (`14.56%`) is `100%` 1-letter MCQ (`A/B/C/D`), not free-text `"I don't know"` | **~5 min CPU on selected `5–10%` slice:** (1) Exclude the 5 RULER-overlapping task types (`8.64%`) so `RULER 4k→131k` stays uncontaminated; (2) cap `asst_chars <= 8,000` (drops `17.45%` verbatim doc/node-list dumps); (3) A/B `idk` excluded vs. included against Hallucination Canary; (4) drop `21` rows `> 256k` tok |
| **Identity (Tiny)** | **`openeurollm/openeurollm-model-identity`** (`v3.1`, `5.5k` rows) | HF · **OpenEuroLLM** | `93` alien-script rows across 16 langs; factual inversions in `hu` (*"weakest"*), `mt` (*"end of 2026"*), `eu` | **~10 sec CPU:** Drop `93` alien-script rows, patch `hu`/`mt`/`eu` inversions & `73` `"No, I'm not ChatGPT"` pairing mismatches |
| **Safety / Optional DPO** | **`allenai/wildguardmix`** (`5k` pairs) | HF (access granted) · **ODC-BY 1.0** | Audited clean (`4.0 / 5`); balanced refusal/compliance (`0.42×` harmful / `2.24×` benign) | Keep in reserve only if Stage-2 DPO is needed |

### 2.2 Drop Outright (Zero Cleaning Effort Spent)

- **Licensing drops:** `PrimeIntellect/INTELLECT-3-SFT`, `HuggingFaceCode/stack-v3`, `PrimeIntellect/SYNTHETIC-2-SFT-verified`.
- **Policy / quality drops:**
  - `openeurollm/Dolci-Think-SFT-translated-decontaminated-v0.1` — dropped by English-`<think>` decision (`35.2%` failed rows shipped, translator disclaimers, `30.5%` Greek script salad).
  - `openeurollm/Propella-Excellent-SFT` multilingual shards (`nemotron/multilingual_*` & `ja`, `77.7%` of tokens) — MT monoculture, `16.1%` Japanese w/ Chinese leaks, starves 29/35 EU langs.
  - `openeurollm/Dolci-Instruct-SFT-translated-decontaminated-v0.1` — `5.6–13%` truncated answers, 1-step tool-role inversion in 11/12 langs.
  - **Defer DPO (`prelude-reward-modeling`, `Dolci-DPO EN`, `anti-degeneration-run3`) until clean SFT is validated:** Our causal ablation proved DPO caused `65%` of `WMT24++` collapse and `91%` of `SimpleQA` over-abstention (including `+6.83 pp` from `anti-degeneration-run3` alone, which direct audit confirmed still has `19.4%` looping `chosen` and `2.05×` refusal bias).

---

## 3. Fast Canary Eval Battery (~30 Min on 1 MI325X Node)

Every pilot checkpoint is evaluated on the exact same **7-benchmark Canary Suite** (plus `RULER 4k→131k` on long-context pilots) **explicitly including both hallucination/factuality benchmarks** so we catch fabrication *and* over-refusal immediately:

| # | Canary Benchmark | Metrics Tracked | Measured Runtime (1 Node) | Base 256k | Marianna SFT v2 | SFT `run3` | Prelude DPO-AD | Gemma-4-12B (Target Zone) | **Clean SFT Go/No-Go Gate** |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| **1** | **`OELLM-Hallucination` (10 EU langs)** | **Fabrication % ↓** / **Known Recall % ↑** / **Lang Match % ↑** *(both `/no_think` & `/think`)* | **~5 min** *(1 GPU: `4m44s`)* | N/A | `97.7` / `53.8` / `97.0` | — | `8.2` / `18.8` / `96.2` *(via over-refusal!)* | `19.1` / `60.0` / `99.6` | Track joint frontier: **Known Recall `>= 45%`**, **Lang Match `>= 95%`**, watch Fabrication ↓ without collapsing Recall |
| **2** | **`SimpleQA Verified EU-8`** (`/no_think`) | **EU-8 Acc % ↑** / **Abstention % ↓** | **~5 min** *(1 GPU)* | `4.44%` / `0.06%` | `4.19%` / `0.11%` | `2.56%` / `3.28%` | `0.56%` / `35.33%` | `6.19%` / `14.2%` | **EU-8 Acc `>= 3.5%`**, **Abstention `<= 10%`** (catches DPO/`idk` over-refusal immediately) |
| **3** | **`FLORES+ 35L bpb`** | **35L Macro ↓** / **Tier-C (13L) ↓** / **`eng_Latn` ↓** | **~1 min** *(1 GPU: `35s`)* | `0.829` / `0.886` | `0.862` / `0.921` | `1.304` / `1.476` | `1.397` / `1.563` | — | **35L Macro `<= 0.95`**, **Tier-C `<= 1.05`** (proves `LR 2e-5` + clean EU avoids `+0.475` shift) |
| **4** | **`WMT24++ EU 15L`** (`/no_think`) | **`chrF++` ↑** / **`BLEU` ↑** / **Avg Tok** / **Trunc % ↓** | **~4 min** *(1 GPU)* | `58.99` / `32.74` / `71t` | `57.80` / `30.70` / `72t` | `55.98` / `28.24` / `80t` | `49.40` / `16.15` / `147t` | `61.3` / `36.1` | **`chrF++ >= 57.0`**, **Avg Tok `<= 85`**, **Trunc `< 0.5%`** |
| **5** | **`EUROPA`** (`/no_think` & `/think`) | **Acc % ↑** / **`Rep24` % ↓** / **Budget Exh % ↓** | **~4 min** *(1 GPU)* | N/A | `75.4` / `70.9` (`31.9%` Rep24) | — | `90.5` / `88.7` (`5.6%` Rep24) | `99.1` / `98.8` (`16.1%`) | **Acc `>= 88%`**, **Budget Exh `< 3%`**, **`Rep24 <= 15%`** |
| **6** | **`IFBench` + `Multi-IF` (EN/FR)** | **IFBench Strict ↑** / **Multi-IF T1→T3 ↑** | **~6 min** *(1 GPU)* | N/A | `18.3` / `64.4→27.8` | — | `20.0` / `69.7→41.1` | `63.3` / `90.5→76.1` | **IFBench `>= 25%`**, **Multi-IF T3 `>= 40%`** (guards against single-turn-only collapse) |
| **7** | **`HumanEval+` + `AIME25`** (`/think`) | **Pass@1 ↑** / **Pass@1 ↑** | **~6 min** *(1–2 GPUs)* | `56.1` / N/A | `75.0` / `42.9` | — | `65.2*` / `31.7` | `96.3` / `72.5` | **HumanEval+ `>= 75%` (`/think`)**, **AIME25 `>= 40%`** (verifies clean EN `<think>` lift) |
| *(+8)* | **`RULER 4k→131k`** *(Long-Context pilots only)* | **4k / 32k / 65k / 131k Acc ↑** | **~30 min** *(Model Factory DP=8)* | **`73.9` / `69.1` / `67.7` / `59.6`** *(100% NIAH-1 @ 131k!)* | `94.7` / `82.1` / `67.1` / `32.9` | — | `85.0` / `55.1` / `33.5` / **`0.01`** | — | **65k `>= 60%`**, **131k `>= 40%`** (preserve Base's native `59.6%` @ 131k) |

> [!TIP]
> **Total wall-clock per pilot eval:** Running benchmarks #1–#7 in parallel across the 8 GPUs of **1 MI325X node** completes the entire Canary Eval in **~10–15 minutes wall-clock** (`~0.5` node-hours)!

---

## 4. Compute-Light Experimental Ladder (`Exp 0` → `Exp 5`)

All pilots start from `/shared_silo/scratch/models/prelude-base` (`256k`, RoPE `20M`), use the staged TensorWave `trl==1.17.1` + FSDP2 + `flash_attention_2` pipeline (`configs/sft-r03-*-tw.yaml`), and run at **`LR 2e-5`**, `max_seq_length=32768` (`65k`/`131k` in `Exp 4`).

### Exp 0 — Pipeline & Throughput Smoke Test *(15 min, 1 node, `amd-tw-verification`)*
- **What:** Run the already-staged `check_container.sbatch` + `smoke_sft_r03_1node.sbatch` (`20k` rows from `r03_smoke_20k.parquet`).
- **Answers:** Verifies ROCm 7.2 / `trl==1.17.1` / FSDP2 / Liger stability and gives exact tokens/sec on MI325X so we know exact wall-clock for `500M`-token pilots.
- *(Queue note: wait until `g55` backlog jobs drain or run during an idle 1-node window.)*

### Exp 1 — `r03-raw` vs. `r03-clean` vs. `Propella-Excellent` Control *(3 × `500M` tok, `LR 2e-5`, ~2–3 node-hrs each)*
- **Arm 1A (`r03-raw-500m`, ready):** `500M` packed tokens from Arjun's unmodified `r03` parquet (`71.4%` EN / `28.6%` raw `EuroMultiSynth` 35L incl. `ka`, `ga` & script glitches), `LR 2e-5`.
- **Arm 1B (`r03-clean-500m`, ready):** Exact token-matched `500M` packed tokens (`75.0%` EN / `25.0%` CPU-cleaned `EuroMultiSynth` balanced at `3.79M` tok across 33 clean EU langs; `ka`, `ga`, `20.1k` alien-script rows & `<unused>` dropped), `LR 2e-5`.
- **Arm 1C (`propella-raw-500m` control):** `500M` packed tokens sampled from `openeurollm/Propella-Excellent-SFT` at **`LR 2e-5`** (same LR and budget as `1A`/`1B`).
- **Questions answered directly:**
  1. **Before-vs.-after cleaning (`1A` vs. `1B`):** Exact quantified lift on Tier-B/C `FLORES+ bpb`, `WMT24++`, `EUROPA`, and `OELLM-Hallucination` from CPU-cleaning `EuroMultiSynth` before Arjun launches full `r03` sweeps.
  2. **Breaking the `LR 8e-5` vs. `Propella` confounder (`1C` vs. `1A`/`1B`):** Directly tests whether `Propella-Excellent-SFT` still degrades EU `bpb` / `WMT24++` / `EUROPA` at `LR 2e-5` — giving the team hard experimental proof rather than dropping it on inspection alone.

### Exp 2 — Adding Clean English `<think>` Reasoning: `Silo-SFT-v1 (EN)` vs. `Dolci-Think-SFT (EN)` *(2 × `500M` tok, hybrid `thinking_conditioning=true`)*
- **Arm 2A (`silo-en-think-500m`):** `40%` CPU-cleaned **`LumiOpen/Silo-SFT-v1` EN** (`<think>`) + `35%` `Dolci-Instruct-SFT` EN (`/no_think`, multi-turn) + `25%` CPU-cleaned `EuroMultiSynth` 35L (`/no_think`) + cleaned `model-identity`.
- **Arm 2B (`dolci-en-think-500m`, queued `66056`):** Same `40% / 35% / 25%` ratio, swapping `Silo-SFT-v1 EN` for CPU-cleaned **`allenai/Dolci-Think-SFT` EN** (pure ODC-BY control).
- **Arm 2C (`silo-en-norep24-500m`, queued `66057`):** Before/after cleaning control (same as `2A` keeping `Rep24 >= 3` & script leaks; `SYNTHETIC-2` still dropped).
- **Arm 2D (`silo50-dolcimt50-500m`, Arjun's proposal):** `20%` cleaned `Silo-SFT-v1 EN` (`<think>`) + `20%` cleaned `Dolci-Think-SFT EN` (`<think>`, **biased toward multi-turn `WildChat`/`OpenAssistant` rows**, prefix-split for `qwen3.jinja`) + `35%` `Dolci-Instruct EN` + `25%` cleaned `EuroMultiSynth` 33L + cleaned `model-identity`. Tests combining `Silo-EN`'s compact STEM/code traces with `Dolci-Think`'s ODC-BY multi-turn reasoning directly!
- **Questions answered directly:**
  1. Which cleanly-licensed English `<think>` corpus gives stronger `HumanEval+` / `AIME25` / `EUROPA` lift with lower `Rep24` and shorter traces?
  2. Does `40%` single-turn `Silo-SFT-v1 EN` preserve `Multi-IF` T3 and `IFBench` when paired with `35%` `Dolci-Instruct EN`?
  3. Does English `<think>` preserve `OELLM-Hallucination` Known Recall & `SimpleQA EU-8` without hurting `FLORES+ 35L bpb` or `WMT24++`?

### Exp 3 — Multilingual Retention, Native Replay & Cross-Lingual `<think>` Bridge *(1–3 × `500M` tok, gated on Exp 2 winner)*
- **Arm 3A (`eu40`):** Shift Exp 2 winner from `25% → 40%` cleaned `EuroMultiSynth` (`35% <think> / 25% Dolci-EN / 40% EU`).
- **Arm 3B (`+5% FinePDFs EU-34L`):** Add `5%` native `FinePDFs` EU prose continuations (`29.2M` tok across 34/35 EU langs incl. native `ga` + 50/50 `sr` Cyrl/Latn) to test Marianna-style base retention.
- **Arm 3C (`+6% Silo EU Bridge` — addresses Arjun's cross-lingual `<think>` catch):** Add `~30M` tok of balanced `[EU prompt → EN <think> → EU answer]` from the 12 cleanest high-volume EU langs in `Silo-SFT-v1` (`fr, es, pt, de, it, pl, nl, tr, uk, ro, sv, hu`) and measure transfer on `EUROPA /think` (36L) and `OELLM-Hallucination /think` (10L).
- **Arm 3D (`+5–8% Multi-Turn IF/Chat Addendum` — conditional if Wave 1/2 `Multi-IF T3 < 40%`):** Mix in prefix-split (`[T1]`, `[T1,T2]`, `[T1,T2,T3]` to match `qwen3.jinja`'s final-turn supervision) **Apache-2.0 `smoltalk2/multi_turn_reasoning_if_think`** (`28.2k` rows, zero Llama) + upsampled **ODC-BY `Dolci` `WildChat` multi-turn** (and optionally EN/EU-filtered `CC-BY-4.0` `Nemotron-IF-Chat-v3/chat`), gated on `Multi-IF` (EN/FR T1→T3) + `MultiChallenge` + full Canary.

### Exp 4 — 4-Arm Orthogonal Long-Context Ablation (`LumiOpen/synth-long-context-SFT`) *(4 × `500M` tok @ 65k pack + Model Factory `RULER 4k→131k` split into non-overlapping `NIAH/QA` vs. `CWE/VT`)*
- **All 4 `50M`-token slices built & verified (`<= 65,536` tok, exact `r03` schema):**
  - **Arm 4A (`lc-clean`, both excluded):** `0%` Flag #1 (RULER overlap), `0%` Flag #2 (`asst > 8k` echoes), `0%` `idk`.
  - **Arm 4B (`lc+flag1-ruler`):** Adds back **Flag #1** (`11.7%` tok of the 5 RULER-overlapping tasks: `variable-tracking`, `common-words`, `top-k`, `count-occurrences`, `count-distinct`) — directly tests whether Flag #1 helps *non-overlapping* long-context measures (`NIAH`, `QA`, `OneRULER EU`) or only inflates `RULER CWE/VT`.
  - **Arm 4C (`lc+flag2-echoes`):** Adds back **Flag #2** (`23.8%` tok of `asst > 8k` verbatim `untie-knots-reco`/`graph-ancestors` echoes, p90 `35.6k` / max `147k` chars) — directly tests whether verbatim echoes damage short-output tasks (`WMT24++`, `EUROPA`, `IFBench`, `SimpleQA`, `FLORES+ bpb`).
  - **Arm 4D (`lc+idk-mcq`):** Keeps `idk` 1-letter MCQ rows (`18.0%` tok of LC slice), both Flag #1 & #2 excluded — tests `OELLM-Hallucination` fabrication vs. `SimpleQA` abstention.

### Exp 5 — Full-Budget Scale-Up & Optional Minimal DPO Check
- **Stage 1 Full SFT:** Scale the winning Exp 2–4 clean mix to **`3B–6B` packed tokens** (1–2 epochs, `LR 2e-5` cosine → `2e-6`, 4 MI325X nodes), then run the **full 25-benchmark evaluation suite** against `Marianna SFT v2`, `Prelude DPO-AD`, `Qwen3.5-9B`, and `Gemma-4-12B-it`.
- **Stage 2 DPO — Strictly Conditional (Do NOT Run by Default):**
  - Only add a lightweight, length-matched, `thinking_conditioning=true` DPO pass (`~20k–40k` pairs: `allenai/wildguardmix` + CPU-cleaned `Dolci-DPO EN` [length-ratio `<= 1.3×`, non-refusal balanced] + strictly filtered `prelude-reward-modeling` [drop stripped-CoT, alien scripts, "both bad", `len_c/r > 1.3`, and epistemic denials]) **if** full-scale SFT still shows high `OELLM-Hallucination` fabrication (`> 50%`), safety gaps, or `EUROPA` looping (`> 20%`).
  - Gate any DPO checkpoint on the exact same Canary Eval: **must keep `WMT24++ >= 56.5`, `SimpleQA Abstention <= 10%`, `Hallucination Known Recall >= 45%`, and `RULER 131k >= 30%`**.

### Compute Budget & Tier 1 (Critical-Path) vs. Tier 2 (Follow-On Before/After Ablations)

Each `500M`-token pilot (`~476` packed 32k steps @ `ebs=32`) costs roughly **~2–3 MI325X node-hours** (exact tok/s measured in Gate 4 smoke) + **~0.25 node-hr** for the 15-minute 1-node Canary Eval:

| Priority Tier | Experiment / Before-After A/B | Est. Cost | Why Now vs. Follow-On |
|---|---|---:|---|
| **Tier 1 (Critical Path)** | **Exp 1A vs. 1B** (`r03-raw` vs. `r03-clean`, `500M` tok) | ~5–6 node-hrs | Directly validates CPU cleaning on Arjun's `r03` mix before full sweeps |
| **Tier 1 (Critical Path)** | **Exp 1C** (`Propella-Excellent` control @ `LR 2e-5`, `500M` tok) | ~2.5–3 node-hrs | Empirically confirms `Propella` vs. `LR 8e-5` — proves to team whether Propella fails even at `LR 2e-5` |
| **Tier 1 (Critical Path)** | **Exp 2A vs. 2B** (`Silo-SFT-v1 EN clean` vs. `Dolci-Think EN clean`) | ~5–6 node-hrs | Picks the best cleanly licensed English `<think>` reasoning backbone |
| **Tier 1 (Critical Path)** | **Exp 4A vs. 4B** (`synth-long-context` clean, no-RULER-overlap, `idk` off vs. on) | ~5–7 node-hrs | Validates `131k` `RULER` preservation + Hallucination/`SimpleQA` effect |
| **Tier 2 (Follow-On)** | **`Silo-EN raw` vs. `Silo-EN clean`** (`Exp 2C`, already queued!) | ~2.5 node-hrs | Proves `Rep24 >= 3` filter impact on `EUROPA` (`SYNTHETIC-2` still dropped) |
| **Tier 2 (Follow-On)** | **`synth-long-context` raw vs. `asst <= 8k` capped** (`Exp 4C`, already prepped!) | ~2.5 node-hrs | Empirically confirms gradient-dominance fix for write-up |

*(Dropped Tier-2 `Propella EN-only` follow-on: deep 48-subsource audit showed only `11.66%` net usable tokens; `Exp 1C` is sufficient.)*

**Total Tier-1 critical-path budget:** **~18–22 MI325X node-hours** (all 7 pilot arms + Canary Evals — less than 12 hours wall-clock on 2 nodes!). **Total Tier-2 follow-on budget:** **~8–9 node-hours**.

---

## 5. Status & Immediate Next Actions

1. **Completed today (0 GPU, reproducible scripts mirrored in [`scripts/posttrain_clean/`](../scripts/clean/)):**
   - `clean_r03_euromultisynth.py` → built `r03_raw_500m.parquet`, `r03_clean_500m.parquet`, and HF-ready `r03-euromultisynth-clean-v0.1` (`47,762` defective rows dropped; 50-row spot-check passed).
   - `clean_silo_sft_en.py` → built `silo_sft_v1_en_clean_500m.parquet` + full `11.96B`-tok clean parquet (`22,211` `SYNTHETIC-2` + `192.5k` `Rep24` + `62.1k` CJK/Cyrillic dropped; `CC-BY-SA-4.0` `Nemotron-Math-Proofs` kept; 50-row spot-check passed).
   - `clean_model_identity.py` → built HF-ready `openeurollm-model-identity-clean-v0.1` (`179` defective train rows dropped with row-level `changelog.jsonl`).
   - `audit_synth_long_context.py` → 10-shard (`86,071`-row) audit caught `8.64%` verbatim RULER overlap and `17.45%` `asst > 8k` dumps.
   - `run_canary_eval.sbatch` + `render_canary_table.py` → 1-node parallel Canary Eval runner dry-run validated.
2. **SFT Code Validation (Gates 1–4): ALL PASSED** on MI325X (`69,050 tok/s/node`, `~2.1h` per `500M` pilot, bit-exact FSDP2 resume, `|ΔL|=2.63e-4` vs `fp32`), catching & fixing **3 upstream bugs**: (a) `transform: null` dropping `6.55%` of `r03` tool rows into 7-token empty targets (fixed via `dolci_tool_use`), (b) stale Qwen3 `151643`/`151645` (`'▁τέτο'`/`'▁Уточ'`) in `prelude-base` & `prelude-long` `generation_config.json` (HF PRs #9 and #1 opened), and (c) `F32` (34 GiB) export & `use_cache: false` (fixed via `finalize_inference_ckpt.py` → `BF16` 17 GiB + optimizer prune).
3. **In Flight Overnight:** Wave 1 (`66042`–`66047`) running (`Exp 1A` past 40% at `71k tok/s`), Wave 2 (`66055`–`66060`) queued behind Wave 1, all Wave 3 slices (`3A/3B/3C`, `4A/4B/4C/4D`) staged. Live scorecard in [`prelude_clean_ablation_results.md`](prelude-clean-ablation-results.md).
