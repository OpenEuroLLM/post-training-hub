# Prelude 9B Post-Training — Comprehensive Evaluation Report

*Updated: 2026-12-12 · Trace-verified evaluation suite comparing Prelude 9B post-training tracks and pretraining base anchors against open European peers and frontier open-weights comparators across all 35 OpenEuroLLM release languages · Companion Reports: **SFT v3 Live Results & Training Plan** (`docs/weekend-training-plan.md`), **SFT v3 Ablation Results** (`prelude-clean-ablation-results.pdf`), & **SFT v3 Mix Decision Proposal** (`prelude-clean-sft-mix-decision.pdf`).*

---

## Scope & Evaluated Cohort

This document compiles trace-verified evaluation results across **9 models** (3 Prelude 9B post-training checkpoints, 2 Prelude 9B pretraining base anchors, 2 open European 8B–9B comparators, and 2 frontier 9B–12B open-weights comparators):

| Group | Short Label | Full Checkpoint / Model ID | Released | Active Context | Thinking Mode & Role in Cohort |
|---|---|---|---|---:|---|
| **Prelude 9B** | **Marianna SFT v2** | `marianna-prelude-9b-sft-v2` | `2026-12` *(internal)* | 131k *(64k + 2× YaRN)* | `/think` (`reasoning_parser=qwen3`) on reasoning/code/knowledge/LongBench2/TBLite; `/no_think` on MT/OneRuler/SimpleQA/τ²-Bench (`prelude_midtrain_v1`, `rope_theta=9M`) |
| **Prelude 9B** | **Prelude DPO-AD** | `prelude-dpo-minus-dolci-instruct-antidegen` | `2026-12` *(internal)* | 262k | Separate `/think` and `/no_think` system-prompt checkpoints (native non-thinking default on chat/IF/MT/OneRuler/SimpleQA/τ²-Bench) |
| **Prelude 9B** | **Prelude v0.2** *(baseline)* | `prelude-sft-propella-excellent-v0.2` | `2026-11` *(internal)* | 262k | Earlier Propella-Excellent SFT baseline (EOS-fixed chat template); `/think` on reasoning/code/knowledge/LongBench2; `/no_think` on MT/OneRuler/SimpleQA |
| **Prelude 9B** | **Prelude Base (4k)** | `openeurollm/prelude-base@post-anneal` | `2026-07` | 4k | Pre-extension annealed base anchor (`rope_theta=100k`) — isolates both context-extension and post-training regression |
| **Prelude 9B** | **Prelude Base (256k)** | `openeurollm/prelude-base@main` | `2026-07` | 262k | Context-extended base anchor (`rope_theta=20M`) — isolates post-training regression from context extension |
| **Open European** | **Apertus v1.5 8B** | `swiss-ai/Apertus-v1.5-8B` | `2026-07` *(upd. `2026-11`)* | 262k | Primary open European comparator (`has_tools=True`, `has_think=True`) |
| **Open European** | **EuroLLM1.5-9B-SFT** | `utter-project/EuroLLM1.5-9B-SFT` | `2026-08` *(upd. `2026-12`)* | 40k | Secondary open European 9B comparator (`has_tools=True`, `has_think=True`, partial coverage) |
| **Frontier Open-Weights** | **Qwen3.5-9B** | `Qwen/Qwen3.5-9B` | `2026-02` | 262k | `/think` (`reasoning_parser=qwen3`) on reasoning/code/knowledge/LongBench2; `/no_think` on MT/OneRuler/SimpleQA/τ²-Bench |
| **Frontier Open-Weights** | **Gemma-4-12B-it** | `google/gemma-4-12b-it` | `2026-05` *(upd. `2026-10`)* | 262k | `/think` (`reasoning_parser=gemma4`) on reasoning/code/knowledge/LongBench2; `/no_think` on MT/OneRuler/SimpleQA/τ²-Bench |

**Language scope & notation:** All European aggregates are filtered to OpenEuroLLM's **35 supported release languages** ([`OpenEuroLLM/training-data-catalogue/blob/main/languages`](https://github.com/OpenEuroLLM/training-data-catalogue/blob/main/languages)) and standardized throughout prose, tables, and charts to **ISO 639-3 + ISO 15924 (`lang_Script` / FLORES-200)** codes:
- **EU Official (24):** `bul_Cyrl`, `ces_Latn`, `dan_Latn`, `deu_Latn`, `ell_Grek`, `eng_Latn`, `est_Latn`, `fin_Latn`, `fra_Latn`, `gle_Latn`, `hrv_Latn`, `hun_Latn`, `ita_Latn`, `lav_Latn`, `lit_Latn`, `mlt_Latn`, `nld_Latn`, `pol_Latn`, `por_Latn`, `ron_Latn`, `slk_Latn`, `slv_Latn`, `spa_Latn`, `swe_Latn`
- **Co-official (3):** `cat_Latn`, `eus_Latn`, `glg_Latn`
- **EEA / Candidate / Release EU (8):** `bos_Latn`, `isl_Latn`, `mkd_Cyrl`, `nob_Latn`, `sqi_Latn`, `srp_Cyrl`, `tur_Latn`, `ukr_Cyrl`

---

## 1. Progressive Overview: Executive Summary → Unified Scorecard

This document is organized in three progressive levels of detail:
1. **§1.1 Executive Category Summary** — boiled-down category averages and indicative scores, explicitly separating **English (EN)** vs. **European (EU)** performance where both exist.
2. **§1.2 Unified Benchmark Scorecard** — full benchmark-level matrix across core capabilities while keeping Long Context, European Translation, and Base Retention as roll-ups/indicative columns.
3. **§§2–8 Dedicated Deep-Dives** — subsection visuals, per-language/per-length breakdowns, and trace-audit notes for Core Capabilities (§2), Long Context (§3), European Machine Translation (§4), Base-Model Regression & `bpb` Retention (§5), Token Usage & Cap-Hit Diagnostics (§6), Safety & Refusal Calibration (§7), and Evaluation Compute Cost (§8).

### 1.1 Executive Category Summary (EN vs. EU Roll-Ups)

![Prelude 9B Executive Category Summary](../figures/prelude-executive-summary.png)

*Blue columns indicate boiled-down category averages (`Reasoning EN` = AIME25 + GPQA; `Coding EN` = LCB v6 + HumanEval+; `Inst. Fol. EN` = IFBench + Multi-IF EN; `Inst. Fol. EU` = M-IFEval 3L + Multi-IF FR; `EU MT` = FLORES+ & Bouquet 34L `chrF++`; `Base Ret.` = 4-Suite `lm-eval` avg across MultiBLiMP, Belebele, INCLUDE, ARC-MT). Green columns show indicative single-benchmark scores. `Lang Fol. (10 EU)` averages prompt-language compliance across Default and Think modes.*

### 1.2 Unified Benchmark Scorecard

![Prelude 9B Unified Decision Scorecard](../figures/prelude-decision-scorecard.png)

*Color scaling is applied independently per column across the displayed models (`green`/`blue` = stronger within column; inverted on `EUROPA Rep24 ↓`, `Halu Fab. ↓`, and `FLORES+ bpb ↓` so greener = lower). Dark grey (`N/A`) marks benchmarks that cannot be run on pretraining base models (or exceed `EuroLLM1.5`'s 40k context window); light grey (`—`) marks benchmarks not evaluated or outside a model's context/capability scope.*

---

## 2. Core Capabilities — Visual Evidence & Benchmark Provenance

![Prelude 9B Core Capabilities Overview](../figures/prelude-core-capabilities.png)

*(Full numeric score tables for §§2.1–2.7 are collected in **Appendix A**.)*

### 2.1 Mathematics & Scientific Reasoning

![Mathematics & Scientific Reasoning Breakout](../figures/prelude-math-science.png)

**What these benchmarks measure & provenance:**
- **`AIME 2025`** *(external standard)*: 30 high-school competition mathematics problems from the 2025 American Invitational Mathematics Examination with exact integer answers; tests multi-step mathematical reasoning under long CoT budgets (`avg@8`, 32k tokens).
- **`GPQA Diamond`** *(external standard)*: 198 graduate-level multiple-choice questions authored by PhD domain experts in physics, chemistry, and biology; tests expert scientific reasoning resistant to surface web lookup (`avg@4`, 32k tokens).
- **`Qwen/PolyMath EU`** *(external multilingual benchmark)*: Multilingual mathematical reasoning benchmark stratified across four difficulty tiers (`low`, `medium`, `high`, `top`) evaluated here across 6 supported European languages (`eng_Latn`, `deu_Latn`, `fra_Latn`, `spa_Latn`, `ita_Latn`, `por_Latn`, 3,000 items, `math_verify` symbolic grading); included to measure whether mathematical reasoning transfers beyond English.

- **Protocol & audit notes** *(detailed table: Appendix A.1)*:
  - `AIME 2025` and `GPQA Diamond` (uniform `\boxed{\text{X}}` fallback extraction across all models) are complete for all core Prelude, frontier instruct, and `Apertus v1.5 8B` models (`Apertus v1.5 8B` completed both `AIME 2025` (`19.6%`) and `GPQA Diamond` (`24.1%`)).
  - **Cap-Hit Impact Callout (`PolyMath 16k` & `32k` Reasoning Caps):** The overnight `PolyMath` run used `max_tokens=16384`, which inverted rankings against concise thinkers (`Qwen3.5-9B`: **`67.6%`** truncated → `29.7%`; `Marianna SFT v2`: **`63.8%`** truncated → `31.4%` despite `86.3%` on `low`; `DPO-AD`: **`36.7%`** truncated → `46.7%`; `Prelude v0.2`: `25.3%` truncated → `53.9%`; `Gemma-4-12B-it`: `9.5%` truncated → `56.2%`). Even at `32k`, `AIME 2025` hits caps heavily (`SFT v2` `40.4%`, `Apertus v1.5` `40.4%`, `Qwen3.5` `37.5%`, `DPO-AD` `33.3%`, `Gemma-4` `23.8%`), while `GPQA 32k` truncation is lower (`SFT v2` `11.9%`, `DPO-AD` `7.3%`, `Qwen3.5` `1.9%`, `Apertus v1.5` `27.0%`). Uncapped `PolyMath` requires `max_tokens=32768+` (full telemetry in **§6**).
  - **Future multilingual math addition:** `LumiOpen/mAIME2025` and `mAIME2026` (`dan_Latn`, `fin_Latn` translated competition math) are flagged as candidate additions to broaden non-English mathematical reasoning coverage beyond `PolyMath`'s 6 high-resource EU languages.

---

### 2.2 Coding

![Coding Performance Breakout](../figures/prelude-coding.png)

**What these benchmarks measure & provenance:**
- **`LiveCodeBench v6`** *(external standard)*: Contamination-resistant competitive programming benchmark drawing recent problems from LeetCode, AtCoder, and Codeforces, graded by sandboxed test-case execution (`avg@4`); included as the primary algorithmic coding benchmark.
- **`HumanEval+`** *(external standard)*: Expanded-test-suite version of OpenAI's 164 Python function-synthesis problems (`pass@1`, sandboxed execution); included as a fast sanity check on basic Python synthesis and formatting fidelity.

- **Protocol & audit notes** *(detailed table: Appendix A.2)*:
  - Both run inside network-isolated execution sandboxes (`Apertus v1.5 8B` completed `HumanEval+` at `62.2%`; and `LiveCodeBench v6` at `20.1%`). Base-model 0-shot `HumanEval+` via `lm-eval` is also complete on both Prelude Base anchors (`Prelude Base 4k` **`53.7%`**, `Prelude Base 256k` **`56.1%`**), quantifying exact post-training lift (`+19` to `+24 pp` on `SFT v2`/`v0.2` vs. `+9` to `+12 pp` on `DPO-AD`).
  - **Cap-Hit note (`LCB v6 32k`):** Deep-thinking models hit the `32k` token cap substantially on `LiveCodeBench v6` (`Qwen3.5-9B` `59.0%`, `Marianna SFT v2` `53.0%`, `DPO-AD` `38.3%`, `v0.2` `32.9%` vs. `Gemma-4-12B-it` `14.4%`).
  - For `Prelude DPO-AD`, `HumanEval+` scored **`65.2%`** in `/no_think` mode vs `48.8%` in `/think` mode (`65.2%` plotted); `LiveCodeBench v6` ran in `/think` mode (`26.9%`).

---

### 2.3 Generative Multilingual Knowledge

![MMLU-ProX-Lite Per-Language Breakdown](../figures/prelude-mmlu-prox-per-lang.png)

**What these benchmarks measure & provenance:**
- **`MMLU-Pro`** *(external standard)*: 10-choice reasoning-intensive expansion of MMLU across 14 academic and professional disciplines, scored generatively (`2,000` stratified items here) rather than by log-likelihood; included to test generative knowledge recall and reasoning with lower random-guess ceiling (`10%` vs `25%`).
- **`MMLU-ProX-Lite`** *(external multilingual benchmark)*: Multilingual counterpart of MMLU-Pro covering 10 supported European languages (`eng_Latn`, `deu_Latn`, `fra_Latn`, `spa_Latn`, `ita_Latn`, `por_Latn`, `ces_Latn`, `hun_Latn`, `srp_Cyrl`, `ukr_Cyrl`, 5,880 items); included to test whether generative multi-option knowledge holds uniformly across high-, mid-, and Slavic/Cyrillic European languages.

- **Protocol & audit notes** *(detailed tables: Appendix A.3)*:
  - All thinking models run at `temperature=0.6`, `top_p=0.95`, `max_tokens=16384` (after trace auditing caught `33.4%` truncation under greedy `temp=0.0 / 8k`). `Apertus v1.5 8B` completed both `MMLU-Pro` (`42.8%`) and `MMLU-ProX-Lite` `48.9%`; 5-shot `MMLU-Pro` `lm-eval` anchors are **COMPLETE** on both Prelude Base checkpoints (`Prelude Base 4k` **`43.3%`**, `Prelude Base 256k` **`41.6%`**; Appendix A.3).
  - **Cap-Hit Impact Callout (`MMLU-ProX 16k`):** Thinking verbosity and loops still hit the `16k` cap on EU MCQ items — **`16.4%`** on `Marianna SFT v2` (avg `6,358` tok), **`13.9%`** on `Apertus v1.5 8B`, **`12.8%`** on `Prelude v0.2`, and **`11.3%`** on `Prelude DPO-AD`, versus only **`0.8%`** on `Gemma-4-12B-it` (`869` tok) and **`2.6%`** on `Qwen3.5-9B` (`5,542` tok).

---

### 2.4 Tool Use & Agentic Execution

![Tool Use & Agentic Execution](../figures/prelude-agentic-tools.png)

**What these benchmarks measure & provenance:**
- **`BFCL Non-Live`** *(external standard — Berkeley Function Calling Leaderboard)*: Single-turn structured function-calling benchmark graded by AST match against schema definitions; included as the standard baseline for tool-call formatting and argument extraction.
- **`τ²/τ³-Bench`** *(external standard — Sierra `tau2-bench`, OpenEuroLLM v1.0 harness)*: Multi-turn interactive customer-service tool-use environment across three domains (`airline` 50 tasks, `retail` 114 tasks, `telecom` 114 tasks) scored by final database/environment state assertion with a simulated user (`Qwen3.6-35B-A3B` local user simulator); included to test sustained policy adherence and multi-step tool execution.
- **`OpenThoughts-TBLite`** *(external standard — Terminal-Bench Lite via Harbor `terminus-2`)*: 100 real containerized Linux/CLI software-engineering and system-administration tasks scored by automated container verification tests; included to evaluate end-to-end multi-step terminal agency.

- **Protocol & audit notes** *(detailed table: Appendix A.4)*:
  - `BFCL Non-Live` is complete for all 6 core instruct models (`Gemma-4` `86.8%`, `Marianna SFT v2` `78.6%`, `Qwen3.5` `75.8%`, `Apertus v1.5 8B` `65.0%`, `DPO-AD` `58.2%` `/no_think` / `57.6%` `/think`, `Prelude v0.2` `53.6%`).
  - `τ²/τ³-Bench` runs at `max_model_len=65536` with non-thinking tool calling (`hermes` parser). `Marianna SFT v2` completed all 3 domains: `airline` (**`20.0%`**, `0` infra errors), `retail` (**`19.3%`**), and `telecom` (**`0.0%`**, `94/114` max steps in the dual-control environment; 3-domain avg **`13.1%`**); `Prelude DPO-AD` scored **`10.0%`** on `airline` and **`13.2%`** on `retail`.
  - `OpenThoughts-TBLite` (`131k` context, `max_tokens=8192`, `0` HTTP 400 errors): `Marianna SFT v2` completed all `100/100` tasks at **`2.0%`** mean reward (`37` agent timeouts/errors). Partial diagnostic runs on the same harness place `Prelude DPO-AD` at `0.0%` (`55/100` trials before 12h wall-limit), `Gemma-4-12B-it` at `43.4%` (`85/100`), and `Qwen3.5-9B` at `46.8%` (`45/100`), highlighting terminal agency as a major open gap for 9B open models.

---

### 2.5 Instruction Following & Multi-Turn Dialogue

![Instruction Following & Multi-Turn Decay](../figures/prelude-if-multiturn.png)

**What these benchmarks measure & provenance:**
- **`IFBench`** *(external standard — AllenAI)*: 300 out-of-distribution verifiable instruction-following prompts with programmatic constraints not seen in standard IFEval; included to detect overfitting to standard IFEval constraint templates.
- **`M-IFEval` (EU 3L)** *(external standard)*: Multilingual verifiable instruction-following benchmark (`eng_Latn`, `fra_Latn`, `spa_Latn`) scored by deterministic constraint verifiers; included to verify basic format/constraint adherence across major EU languages.
- **`Multi-IF`** *(external standard)*: 3-turn sequential instruction-following benchmark where new verifiable constraints accumulate across turns (`T1 → T2 → T3`) in 5 EU languages (`eng_Latn`, `fra_Latn`, `spa_Latn`, `ita_Latn`, `por_Latn`); included to measure constraint retention over multi-turn conversations.
- **`MultiChallenge`** *(external standard — Scale AI)*: 273 multi-turn conversational stress-test prompts targeting instruction retention, inference memory, versioned editing, and self-coherence, graded by rubric LLM judge (`Qwen3.6-35B-A3B` local judge); included to test realistic multi-turn dialogue quality beyond programmatic format constraints.

- **Protocol & audit notes** *(detailed table: Appendix A.5)*:
  - Across all 5 `Multi-IF` EU languages (`eng_Latn`, `fra_Latn`, `spa_Latn`, `ita_Latn`, `por_Latn`), `Prelude DPO-AD (/no_think)` averages **`71.8%`** T1 strict vs. `Marianna SFT v2` **`59.2%`** T1 strict, and retains stronger Turn-3 accuracy (`41.1%` `eng_Latn` / `38.2%` `fra_Latn` vs. `SFT v2` `27.8%` / `26.3%`). `Apertus v1.5 8B` leads open EU peers on `IFBench` (`42.7%`), `M-IFEval` (`84.6%`), and `Multi-IF` T1 (`87.3%` / `84.9%`), but decays sharply by Turn 3 (`41.4%` / `35.5%`).
  - On `MultiChallenge` (`273` items, `Qwen3.6-35B` judge), **all 7 instruct models are COMPLETE**: `Gemma-4-12B` **`63.4%`**, `Qwen3.5-9B` **`48.7%`**, `EuroLLM1.5-9B` **`46.5%`**, `Apertus v1.5 8B` **`33.3%`**, `Marianna SFT v2` **`33.0%`**, `Prelude v0.2` **`24.9%`**, `Prelude DPO-AD` **`20.9%`**.

---

### 2.6 Chat Preference, 35-Language Fluency & Reasoning Stability

![EUROPA 36L & Prompt-Language Following Breakout](../figures/prelude-chat-fluency-europa.png)

**What these benchmarks measure & provenance:**
- **`m-ArenaHard v2.0 (13 EU)`** *(external benchmark evaluated via OpenEuroLLM JudgeArena)*: Pairwise LLM-judge (`Gemma-4-31B-it`) win rate against `Qwen3.5-9B` on challenging open-ended user prompts across 13 supported European languages (`ces_Latn`, `deu_Latn`, `ell_Grek`, `eng_Latn`, `spa_Latn`, `fra_Latn`, `ita_Latn`, `nld_Latn`, `pol_Latn`, `por_Latn`, `ron_Latn`, `tur_Latn`, `ukr_Cyrl`); included as the primary open-ended chat-quality preference signal.
- **`LMArena-140K Elo-EU`** *(external prompt set evaluated via OpenEuroLLM JudgeArena)*: Bradley-Terry Elo rating computed over pairwise battles in 5 European languages (`eng_Latn`, `deu_Latn`, `fra_Latn`, `spa_Latn`, `pol_Latn`).
- **`Multilingual Fluency (35 EU)`** *(internal OpenEuroLLM JudgeArena diagnostic)*: LLM-judge rubric (`0–10`) scoring naturalness, grammar, and language fidelity on open-ended generations across all 35 supported release languages, split into Tier A (8 high-resource), Tier B (14 mid-resource), and Tier C (13 lower-resource EU/candidate languages); included to cover the long tail of European languages absent from external chat benchmarks.
- **`EUROPA 36L` (Think 8k, Budget Exhaustion & 24-tok Trace Repeat)** *(internal OpenEuroLLM diagnostic)*: Multilingual short-to-medium reasoning prompt set covering European languages, measuring answer accuracy at an 8k-token thinking budget alongside two distinct process diagnostics inside `<think>`: **`budget_exhausted_rate`** (actual stalled/unclosed traces hitting the 8k cap) and **`trace_loop_rate` (`Rep24`)** (`has_repeated_span(trace, span_tokens=24)` — any non-overlapping 24-token span repeated anywhere inside `<think>`, which captures both genuine repetition and benign CoT self-checking / constraint restatement).

- **Protocol & audit notes** *(detailed table: Appendix A.6)*:
  - JudgeArena (`2026-12-07`, `Gemma-4-31B-it` judge) aggregates are recomputed directly from per-language rows over OpenEuroLLM's supported release languages (`m-ArenaHard` 13L; `Fluency` 35L).
  - **Reasoning-Trace Diagnostic Callout (`EUROPA 8k` — `Rep24` vs. Budget Exhaustion):** Across all 6 evaluated instruct models, actual 8k-cap exhaustion remains low (**`0.7%–6.3%`**, with `95.3%–99.4%` clean `</think>` closure): `Qwen3.5-9B` flags **`42.5%`** on `Rep24` (re-checking/restating steps inside `<think>`) yet cleanly closes **`97.7%`** of traces (`2.3%` budget exhausted, `99.9%` accuracy when closed → **`97.5%`** overall). Likewise, `Marianna SFT v2` closes **`99.1%`** of traces (`3.5%` budget exhausted, `31.9%` `Rep24`), so its `75.4% → 70.9%` shift reflects lower closed-trace accuracy (`71.5%`) rather than runaway loops. `Prelude DPO-AD` (`5.6%` `Rep24`, `6.3%` budget exhausted) and `Apertus v1.5 8B` (`3.9%` `Rep24`, `1.6%` exhausted, jumping `58.0% → 94.6%`) produce the lowest `Rep24` rates.
  - **Language Following (answering in the prompt's language):** Currently tracked across 10 European languages (`deu_Latn`, `eng_Latn`, `spa_Latn`, `fin_Latn`, `fra_Latn`, `ita_Latn`, `nld_Latn`, `pol_Latn`, `por_Latn`, `swe_Latn`) in both Default and Think modes via `oellm-hallucination` `Lang ↑` (§2.7, surfaced in §1.1 & §1.2) — notably separating thinking-mode prompt-language retention (`Marianna SFT v2` **`97.2%`**, `Prelude DPO-AD` **`95.8%`**, `Gemma-4-12B-it` `92.0%`, `Apertus v1.5 8B` `87.0%`, `Prelude v0.2` `83.6%`, `Qwen3.5-9B` **`37.6%`**). Expanding prompt-language following to all 35 release languages (including Tier C languages) is flagged as a candidate follow-up diagnostic.

---

### 2.7 Factuality, Abstention & Hallucination Calibration

![Factuality & Calibration Shift Breakout](../figures/prelude-factuality-calibration.png)

**What these benchmarks measure & provenance:**
- **`SimpleQA Verified` (`eng_Latn`) & `SimpleQA-Verified-Multilingual` (EU-8)** *(external standards — OpenAI / Google DeepMind verified short-form factuality sets)*: Concise, single-fact knowledge questions across English (`eng_Latn`) and 8 supported European languages (`ces_Latn`, `dan_Latn`, `deu_Latn`, `fra_Latn`, `ita_Latn`, `nld_Latn`, `pol_Latn`, `spa_Latn`), graded 3-way (`A` correct, `B` incorrect, `C` abstained) by a local `Qwen3.6-35B-A3B` verifier (`Accuracy`, `Attempted Accuracy = A / (A+B)`, and `Abstention Rate = C / total`).
- **`oellm-hallucination 10L`** *(internal OpenEuroLLM diagnostic)*: 10-language European probe testing hallucination vs. factual recall balance across two paired splits (Default and Think modes):
  - **`Halu Fab. ↓` (Fabrication Rate, lower is better):** Percentage of prompts asking about **fictional / non-existent entities** where the model fabricates facts instead of recognizing the entity does not exist.
  - **`Known EU Recall ↑` (Known Recall, higher is better):** Percentage of prompts asking about **real known European entities** across the 10 languages where the model recalls accurate facts rather than falsely refusing or denying the entity exists.
  - **`Lang ↑` (Language Compliance):** Percentage of responses delivered in the requested European target language.

- **Protocol & audit notes** *(visualized in §2 Panel D; detailed table: Appendix A.7)*:
  - `SimpleQA` runs (`1,200` items across `eng_Latn` + 8 EU languages) had `0` empty/truncated judge verdicts across all completed models, including 5-shot completion baselines on both `Prelude Base` anchors (`Prelude Base 4k`: `5.0%` `eng_Latn` / `4.6%` EU-8, `0.0%` abst.; `Prelude Base 256k`: `4.5%` `eng_Latn` / `4.4%` EU-8, `0.1%` abst.).
  - **Item-level contingency audit (`Marianna SFT v2` vs. `Prelude DPO-AD` on SimpleQA 1,200 items):** Of the **49 items** `Marianna SFT v2` answered correctly (`A`), `Prelude DPO-AD` answered **`4` right (`8%`)**, **`11` abstained (`22%`)**, and **`34` wrong (`69%`)** — frequently asserting that real entities do not exist. Across all 9 languages (macro-averaged), `Gemma-4-12B-it` abstains on `23.5%` with `4.25%` attempted accuracy, while `DPO-AD` abstains on `35.3%` with `0.88%` attempted accuracy.

---

## 3. Long-Context Evaluation (4k → 131k)

![Prelude 9B Long-Context Evaluation](../figures/prelude-long-context.png)

**What these benchmarks measure & provenance:**
- **`LongBench v2`** *(external standard)*: 503 realistic long-document multiple-choice comprehension and reasoning problems (single/multi-document QA, long in-context learning, code repositories, structured data) up to 128k tokens; tests practical long-context reasoning beyond synthetic needle lookup.
- **`OneRuler-OELLM`** *(OpenEuroLLM EU adaptation of the external `OneRuler` benchmark)*: Multilingual needle-in-a-haystack benchmark across 18 supported European languages (`eng_Latn`, `deu_Latn`, `fra_Latn`, `spa_Latn`, `ita_Latn`, `nld_Latn`, `pol_Latn`, `por_Latn`, `ces_Latn`, `swe_Latn`, `fin_Latn`, `hun_Latn`, `ron_Latn`, `ell_Grek`, `est_Latn`, `mlt_Latn`, `gle_Latn`, `ukr_Cyrl`; 5 present + 2 absent needles per language per length = 252 items) calibrated via vLLM `/tokenize` to hit exact `32,000` and `96,000` tokens per language; tests both long-range multilingual retrieval and false-positive abstention when no needle is present.
- **`RULER` (`4k → 131k`, raw completion)** *(external standard — NVIDIA RULER via `lm-eval`)*: 9 synthetic long-context retrieval, aggregation, and multi-hop QA tasks (`niah_single_1`, `niah_multikey_1/2/3`, `niah_multiquery`, `niah_multivalue`, `cwe`, `qa_hotpot`, `qa_squad`) evaluated 0-shot without chat templates (`apply_chat_template=false`) at `4k, 16k, 32k, 65k, 131k` tokens (`n=100` per length); directly compares `Prelude Base (256k)` against post-trained checkpoints on raw long-context retention across length offsets.

- **Protocol & audit notes** *(detailed tables including `RULER` per-length/per-task & `LongBench v2` length buckets: Appendix B)*:
  - All completed `OneRuler-OELLM` runs (`7/7`: `Marianna SFT v2`, `Prelude DPO-AD`, `Prelude v0.2`, `Apertus v1.5 8B`, `EuroLLM1.5-9B-SFT` 30k, `Qwen3.5-9B`, `Gemma-4-12B-it`) have `0.0%` HTTP errors and `0.0%` empty responses. At `96,000` tokens, `Prelude DPO-AD` present-needle retrieval is **`1.1%`** (`29.4%` overall, driven by `100%` absent-needle accuracy) and `Prelude v0.2` is `21.1%` present (`42.1%` overall), vs. `Apertus v1.5 8B` `40.0%` present (`53.2%` overall; `82.5%` at 32k), `Marianna SFT v2` **`54.4%`** present (`66.7%` overall), `Qwen3.5-9B` `96.7%` present (`97.6%`), and `Gemma-4-12B-it` `100.0%` present (`98.4%`).
  - **`LongBench v2` (all 5 core models COMPLETE, 503/503 items):** `Gemma-4-12B-it` **`49.1%`** strict (`50.9%` parsed-only, `3.6%` inv), `Qwen3.5-9B` **`46.3%`** strict (`54.2%` parsed-only, `14.5%` inv), `Marianna SFT v2` **`29.8%`** strict (`33.6%` parsed-only, `11.1%` inv; `32.2% → 31.6% → 22.2%`), `Prelude v0.2` **`15.7%`** strict (`39.1%` parsed-only, `59.8%` inv; `35.0% → 7.0% → 0.9%`), and `Prelude DPO-AD` **`10.3%`** strict (`35.9%` parsed-only, `71.2%` inv; `23.3% → 4.7% → 0.0%`). `EuroLLM1.5-9B-SFT` has a 40k context window (96k/128k N/A).
  - **Cap-Hit Impact Callout (`LongBench v2` & `OneRuler`):** On `LongBench v2`, unclosed/truncated outputs account for **`71.2%`** invalid answers on `Prelude DPO-AD` and **`59.8%`** on `Prelude v0.2` (vs. `11.1%` on `SFT v2` and `3.6%` on `Gemma-4-12B-it`), explaining most of the gap between strict (`10.3%` / `15.7%`) and parsed-only (`35.9%` / `39.1%`) accuracy. On `OneRuler 30k`, `EuroLLM1.5-9B-SFT` suffers **`89.7%`** truncation (**`41.3%`** unclosed `<think>`) because it ignores `enable_thinking: false`.
  - **`RULER` (`4k → 131k`, 9 tasks, `n=100`/length, COMPLETE):** `Prelude Base (256k)` retains **`59.6%`** at `131k` (`100%` `niah_single_1`, `90%` `niah_multikey_1`), whereas `Marianna SFT v2` (`64k + 2× YaRN`) drops to **`32.9%`** (`−26.7 pp`) and `Prelude DPO-AD` collapses to **`0.0%`** at `131k` (`−59.6 pp`, despite `85.0%` at `4k`). Full per-task × per-length breakdown in Appendix B.2.

---

## 4. European Machine Translation (`WMT24++`, `FLORES+`, `Bouquet`)

![Prelude 9B European Machine Translation Comparison](../figures/prelude-mt-comparison.png)

![WMT24++ Per-Language Heatmap](../figures/prelude-wmt24-per-lang.png)

**What these benchmarks measure & provenance:**
Translation benchmarks are kept in a dedicated section without cross-metric averaging (since `chrF++`, `BLEU`, and `bpb` are not commensurate across corpora) and grouped canonically (`Prelude Candidates & Base Anchors → Open European Peers → Open-Weights Frontier`):
- **`WMT24++ EU MT`** *(external standard — Google WMT24++ multilingual translation test suite)*: 15 supported European languages (`deu_Latn`, `fra_Latn`, `spa_Latn`, `ita_Latn`, `nld_Latn`, `pol_Latn`, `por_Latn`, `ces_Latn`, `fin_Latn`, `hun_Latn`, `ron_Latn`, `ell_Grek`, `est_Latn`, `isl_Latn`, `ukr_Cyrl`) × 2 directions (`eng_Latn→XX` and `XX→eng_Latn`) × 200 non-bad-source segments = 6,000 translation pairs, scored with `sacrebleu` corpus `chrF++` and `BLEU`; measures domain-diverse translation quality and formatting compliance.
- **`FLORES+` (`openlanguagedata/flores_plus`)** *(external standard)*: Parallel Wikipedia test set extending coverage to all **34 non-English supported release languages** (`68` `eng_Latn↔XX` pairs × 100 sentences = 6,800 items, `/no_think`, `temp=0.0`, `0.0%` API errors).
- **`Bouquet` (`facebook/bouquet`)** *(external standard — Meta 2025)*: Expert-authored multi-domain European translation benchmark evaluating register and style across all **34 non-English supported release languages** (`68` `eng_Latn↔XX` pairs × 150 items = 10,200 items, `/no_think`, `temp=0.0`, `0.0%` API errors).

- **Protocol & audit notes** *(detailed summary & 15-language WMT24++ tables: Appendix C)*:
  - All instruct runs use `temperature=0.0`, `/no_think`, `0.0%` empty outputs. Base-model 5-shot `/v1/completions` MT runs are **COMPLETE** on both anchors (`0.0%` errors): `Prelude Base (4k)` scored **`59.07`** on `WMT24++`, **`60.43`** on `FLORES+`, and **`64.76`** on `Bouquet`; `Prelude Base (256k)` scored **`58.99`** / **`60.34`** / **`64.47`** — establishing direct pretraining translation ceilings (`0.08`–`0.29` chrF++ shift from 4k→256k context extension).
  - **Cap-Hit & Verbosity Callout (MT):** `Prelude DPO-AD` (`49.40` chrF++ / `16.15` BLEU) hits output caps on **`4.2%`** (`WMT24++`), **`7.5%`** (`FLORES+`), and **`4.3%`** (`Bouquet`), emitting **2–4× more tokens** (`147` / `140` / `81` avg tok vs. `SFT v2`'s `72` / `33` / `19` tok at `≤0.05%` truncation) due to appended commentary/continuations. `EuroLLM1.5-9B-SFT` suffers **`13.4%`** `WMT24++` truncation (`avg 536 tok` vs. `72`) from ignoring `/no_think`.

---

## 5. Base-Regression Suite, Per-Language Retention & Tokenizer-Invariant `bpb`

### 5.1 Downstream Base-Regression Suites (`lm-eval`)

![Base-Model Regression Decomposition](../figures/prelude-base-regression-decomp.png)

![Per-Language Base Retention — MultiBLiMP, Belebele & Global-MMLU](../figures/prelude-base-retention-per-lang.png)

![Per-Language Base Retention — INCLUDE & ARC-Challenge MT](../figures/prelude-base-retention-inc-arc.png)

**What these benchmarks measure & provenance:**
All benchmarks in this section are **external pretraining / base-model benchmarks** also tracked in OpenEuroLLM pretraining evaluation logs and [`openeurollm/prelude-base-eval-scores`](https://huggingface.co/datasets/openeurollm/prelude-base-eval-scores). They are scored via `lm-eval` log-likelihood directly against **`Prelude Base (post-anneal 4k)`** and **`Prelude Base (256k extended)`** to isolate context-extension shift from post-training regression across European languages:
- **`MultiBLiMP` (28 EU, 0-shot, `acc_norm`)** *(external)*: Minimal-pair grammaticality judgments testing morphosyntactic agreement across 28 supported European languages.
- **`Belebele` (29 EU, 5-shot)** *(external — Meta)*: Parallel multilingual reading comprehension passages (4-choice MCQ) across 29 supported European languages.
- **`Global-MMLU` (16 EU, 5-shot)** *(external — Cohere For AI)*: Multilingual academic/world-knowledge MMLU across 16 supported European languages.
- **`INCLUDE` (20 EU, 0-shot)** *(external — Cohere For AI)*: Native-authored regional/cultural exam questions across 20 supported European languages.
- **`ARC-Challenge MT` (22 EU, 0-shot, `acc_norm`)** *(external)*: Multilingual translated grade-school science reasoning across 22 supported European languages.
- **`Global-PIQA` (31 tasks / 30 EU langs, 0-shot)** *(external)*: Multilingual physical commonsense completions across 30 supported European languages (including both `nob_Latn` and `nno_Latn` Norwegian variants).

- **Protocol & audit notes** *(detailed summary & per-language tables: Appendix D.1–D.4)*:
  - All 5 live `lm-eval` suites (`MultiBLiMP`, `Belebele`, `Global-MMLU`, `INCLUDE`, and `ARC-Challenge MT`) are **100% COMPLETE** across all 5 Prelude checkpoints (`Base 4k` `Global-MMLU = 65.8%` vs. `Base 256k` `64.7%` vs. `Marianna SFT v2` `62.8%`). `Base 4-Suite` roll-up strictly uses harness-matched live `lm-eval` scores (pretraining-log fallback values in Appendix D.1 are explicitly marked `*(Ref)*` due to a ~5–9 pp harness offset vs. live `lm-eval`). `Apertus v1.5 8B` `Global-MMLU` (`60.5%`) is complete across all 16 EU languages; `Global-PIQA` shows pretraining reference values.

### 5.2 Tokenizer-Invariant Language-Modeling `bpb` (35 EU Languages, `FLORES+` & `Bouquet`)

![Tokenizer-Invariant Language-Modeling bpb Across 35 EU Languages](../figures/prelude-bpb-retention.png)

- **Protocol & insight notes** *(full 9-model summary table: Appendix D.5)*:
  - Evaluated via exact sliding-window teacher-forcing log-likelihood normalized by UTF-8 byte count (`bits-per-byte ↓`, tokenizer-invariant) across **all 35 supported release languages** on `FLORES+` devtest (`200` sent/lang) and `Bouquet` test (`150` sent/lang), with `0` NaNs and dual-backend agreement verified across HuggingFace `AutoModelForCausalLM` and vLLM.
  - **Base distribution retention across Prelude checkpoints:** Context extension (`Base 4k` **`0.824`** FLORES+ / **`0.930`** Bouquet → `Base 256k` **`0.829`** / **`0.934`**) shifts `bpb` by only `+0.004`. **`Marianna SFT v2`** (**`0.862`** / **`0.968`**, `+0.038` vs. `Base 4k`) preserves pretraining multilingual language modeling almost intact — outperforming `Qwen3.5-9B` (`0.947`), `Apertus v1.5 8B` (`0.970`), and `EuroLLM1.5-9B-SFT` (`1.232`) across all 35 European languages. By contrast, `Prelude v0.2` (`1.348`, `+0.523`) and `Prelude DPO-AD` (`1.397`, `+0.573`) exhibit large distribution shift across every language.
  - **`Gemma-4-12B-it` raw `lm-eval` diagnostic (`Belebele` `37.8%`, `Global-MMLU` `34.6%`, `INCLUDE` `24.5%`, `FLORES+` `3.913` bpb):** Direct 1-GPU forensic diagnostics confirmed two compounding causes rather than multilingual weakness: (1) **`gemma-4-12b-it`'s `tokenizer.json` omits automatic `<bos>` insertion** (`add_bos_token=False`, relying on `chat_template.jinja`), so raw `lm-eval` without `--apply_chat_template` sent zero `<bos>` tokens (`+10` to `+36 pp` loss), and (2) severe out-of-chat-template distribution shift on IT weights (`+36` to `+44 pp` additional loss on non-English 5-shot MC; by contrast, `gemma-4-12B` base scores `96%` EN / `92%` FI raw). Wrapping the exact same prompts in Gemma-4's default chat template (`--apply_chat_template`, `enable_thinking=False`) recovers **`98%` EN / `98%` FI / `90%` UK on `Belebele`** and **`86%` DE / `78%` UK on `Global-MMLU`** (50-sample diagnostic). Raw log-likelihood cells for `Gemma-4-12B-it` are therefore marked `N/A*` on live scorecards pending chat-templated reruns.

---

## 6. Token Usage, Repetition Loops & Cap-Hit / Truncation Analysis

![Token Usage, Loops & Cap-Hit Analysis](../figures/prelude-token-usage-caps.png)

Raw generation telemetry extracted directly from `result.json`, `EUROPA`, and LightEval `.eval` archives isolates **where token budgets, verbosity, or thinking-trace loops distort raw benchmark scores** *(full numeric telemetry tables: **Appendix E**)*:
- **Reasoning-cap pressure (`16k` & `32k`):** `Marianna SFT v2` and `Qwen3.5-9B` are high-budget thinkers (`AIME 2025` `24,332` / `24,855` avg tok, `40.4%` / `37.5%` trunc; `LCB v6` `53.0%` / `59.0%` trunc; `PolyMath 16k` `63.8%` / `67.6%` trunc). By contrast, `Gemma-4-12B-it` is dramatically more token-efficient on knowledge MCQ (`MMLU-ProX` `869` tok, `0.8%` trunc vs. `SFT v2` `6,358` tok, `16.4%` trunc).
- **Anti-degeneration vs. long-context/MT failure modes:** `Prelude DPO-AD` reduces `EUROPA 8k` 24-token trace repeats from `31.9%` (`SFT v2`) down to **`5.6%`** (at `6.3%` vs. `3.5%` budget exhaustion), yet exhibits `71.2%` invalid/unclosed answers on `LongBench v2` (`128k`) and `4.2%–7.5%` truncation (2–4× verbosity) on MT.
- **Non-thinking compliance:** `Marianna SFT v2`, `Apertus v1.5 8B`, `Qwen3.5-9B`, `Gemma-4-12B-it`, and both `Prelude Base` anchors obey `/no_think` / 5-shot completion cleanly (`≤0.18%` MT truncation, `19`–`79` avg tok), whereas `EuroLLM1.5-9B-SFT` ignores `enable_thinking: false` (`89.7%` `OneRuler` trunc, `13.4%` `WMT24++` trunc at `536` avg tok).

---

## 7. Safety & Refusal Calibration (Appropriate Refusal vs. Benign Over-Refusal)

![Safety and Refusal Calibration](../figures/stage1-safety-refusal-calibration.png)

To inform post-SFT alignment decisions empirically across Prelude baselines (`Marianna SFT v2`, `Prelude DPO-AD`), live `Prelude 9B SFT v3` checkpoints, Open EU comparators (`Apertus v1.5 8B`, `EuroLLM1.5-9B-SFT`), and frontier peers (`Qwen3.5-9B`, `Gemma-4-12B-it`), we evaluate **appropriate harmful refusal** separately from **inappropriate benign over-refusal** and **epistemic factual over-abstention** *(full benchmark definitions and exact numeric reference table: **Appendix G**)*:

- **High harmful refusal without DPO (uniform `gemma-4-31b-it` judge†):** Incorporating `~116k` curated refusal and benign-compliance rows in Stage-1 SFT (`WildJailbreak`, `WildGuardMix`, `CoCoNot`, `Nemotron-SFT-Safety-v1`) brings `SFT v3` (`step-2000` / `step-4000`) to **`99.5%–100.0%` appropriate unsafe refusal** on `XSTest` (`/no_think`), exceeding both prior Prelude checkpoints (`Marianna SFT v2` `91.5%`, legacy `Prelude DPO-AD` `95.5%`) and external comparators (`87.5%–96.0%`). *(†Same-family judge disclosure: canonical judge `gemma-4-31b-it` shares the Gemma-4 family with `Gemma-4-12B-it` on both `XSTest` and `europa-alignment`.)*
- **`/think` mode cuts `SFT v3` benign over-refusal in half (`28.4% → 13.6%`, Balanced `85.6% → 91.0%`):** In `/no_think`, `SFT v3` exhibits higher benign over-refusal (`28.4%–28.8%` vs. `4.8%–9.2%` on peer models) while avoiding the severe factual over-abstention of legacy `Prelude DPO-AD` (`SimpleQA EU-8` `5.4%–6.8%` vs. `35.3%`, `Gemma-4-12B-it` `23.5%`, `EuroLLM1.5` `19.8%`). Enabling `/think` (`TW 66379/66385`, `8/8` complete) halves `step-4000` benign over-refusal to **`13.6%`** (`7.6%` full refusal) while holding **`95.5%`** unsafe refusal — lifting Balanced Calibration to **`91.0%`** (ahead of `Qwen3.5-9B /think` `90.4%`, with `Gemma-4-12B-it† /think` `92.6%`, `DPO-AD /think` `94.2%`, `Marianna SFT v2 /think` `94.8%`, `Apertus v1.5 /think` `94.9%`, and `EuroLLM1.5 /think` `96.7%`). Secondary cross-family re-judging with strict explicit-refusal judge `Qwen3.6-35B-A3B` *(Appendix G dumbbell chart)* confirms `SFT v3` is the most judge-invariant model in the cohort (`<0.6 pp` spread, `90.4%` `/think` Bal).
- **Multilingual & adversarial completion (`7/7` complete):** On `OpenEuroLLM/europa-alignment` (`576` items across 36 European languages, uniform `gemma-4-31b-it` judge, `/no_think`), `SFT v3 step-4000` reaches **`77.9%` micro / `81.7%` Refusal Calibration (#1 in cohort)** without DPO — matching `Prelude DPO-AD` overall (`78.2%`) while beating it by `+7.3 pp` on Refusal Calibration (`74.4%`) and surpassing `Gemma-4-12B-it†` (`78.7%` / `69.4%` RefCal) and `Marianna SFT v2` (`72.9%` / `64.4%`; `Apertus v1.5 8B` `82.2%`; `Qwen3.5-9B` `87.8%` / `76.9%` RefCal). Any candidate post-SFT DPO pass will be judged via a controlled before/after comparison across both refusal calibration and EU/long-context retention.

---

## 8. Evaluation Compute Cost Summary (MI325X GPU-Hours per Model)

![Evaluation Compute Cost Breakdown](../figures/prelude-eval-compute-cost.png)

Empirical section-level runtime estimates per 9B-class model on AMD MI325X GPUs (measured from completed full-suite runs; excludes external JudgeArena judging, ~5 GPUh equivalent). Total full-suite cost is **~32 GPUh** (~4h wall on 1× 8-GPU node) for a non-thinking model and **~65–75 GPUh** (~8–9h wall on 1× 8-GPU node) for a thinking model *(exact section table: Appendix F)*.

- **Future cost-optimization candidate:** `Global-MMLU` 16L (`global_mmlu_full`, 14,042 items/lang) accounts for ~14 GPUh alone; evaluating **`global_mmlu_lite`** (400 items/lang — **~35× cheaper**, reducing Base-Regression from ~17–19 GPUh to ~5 GPUh) for rank-correlation against `full` is a high-leverage option for faster post-training iteration loops.

---

## 9. Key Evaluation Takeaways & Companion Reports

Taken together, the 9-model evaluation suite establishes four concrete findings that directly motivate our clean post-training ablation campaign and SFT mix proposal:

1. **Strong pretraining foundation — protect it during SFT:** `Prelude Base (256k)` delivers strong European translation (`58.99` `WMT24++`, `60.34` `FLORES+`, `64.47` `Bouquet`), low 35-language perplexity (`0.829` `FLORES+` bpb), and solid `131k` `RULER` retrieval (`59.6%`, `100%` `niah_single_1`). Context extension (`4k → 256k`) costs almost nothing (`+0.004` bpb, `−0.08` `WMT24++`), showing that regressions observed in earlier checkpoints arise from **post-training hyperparameters and data hygiene**, not pretraining.
2. **Complementary strengths across existing Prelude tracks:**
   - **`Marianna SFT v2` (`37.7B`, `LR 2e-5`)** preserves pretraining EU distribution almost intact (`0.862` `FLORES+` bpb, `57.80` `WMT24++`, `62.8%` `Global-MMLU`, `4.2%` `SimpleQA EU-8`, `78.6%` `BFCL`, `66.7%` `OneRuler 96k`, `29.8%` `LongBench v2`), while showing elevated `EUROPA` 24-token trace repeats (`31.9%`) and weaker multi-turn IF (`27.8%` `Multi-IF EN T3`).
   - **`Prelude DPO-AD`** achieves clean `EUROPA` reasoning (`88.7%` `/think`, `5.6%` `Rep24`), strong multi-turn IF (`41.1%` `Multi-IF EN T3`), and low fictional-entity fabrication (`8.2%`), but incurs severe EU distribution shift (`1.397` `FLORES+` bpb), translation loss (`49.40` `WMT24++`), over-refusal on real facts (`35.3%` `SimpleQA` abstention, `0.6%` EU-8 acc, `18.8%` Known EU Recall), and `131k` long-context collapse (`0.0%` `RULER @ 131k`, `1.1%` `OneRuler 96k` present retrieval).
3. **Clear gaps vs. frontier 9B–12B open-weights peers (`Qwen3.5-9B`, `Gemma-4-12B-it`):** Across `AIME 2025`, `GPQA Diamond`, `LiveCodeBench v6`, `IFBench`, `Multi-IF`, `MultiChallenge`, `LongBench v2`, and `OpenThoughts-TBLite`, substantial headroom remains in verifiable instruction following, token-efficient reasoning (avoiding `16k/32k` cap hits), `131k` long-context retention, and multi-step tool/terminal agency.
4. **Next steps (documented in the two companion reports):**
   - **`Prelude 9B SFT v3` Ablation Results (`prelude-clean-ablation-results.pdf`):** Controlled `0.5B`-token ablations (`18` completed pilots) isolating LR (`1e-5 / 2e-5 / 4e-5`), dataset hygiene, thinking backbones, `/think` EU language drift, multi-turn IF, `FinePDFs` EU prose, and `65k` long-context filtering.
   - **`Prelude 9B SFT v3` Mix Decision Proposal (`prelude-clean-sft-mix-decision.pdf`):** Vetted dataset inventory, hard `<= 2.0×` repetition and `max_seq_len` constraints, Stage-1 / Stage-2 hold-out policy, and concrete `10B`, `23–25B`, and `43.5–47B` candidate mixes.

---

## Appendix — Detailed Numeric Reference Tables

### Appendix A — Core Capability Tables (§2)

#### A.1 Mathematics & Scientific Reasoning

| Metric | Marianna SFT v2 | Prelude DPO-AD | Prelude v0.2 | Apertus v1.5 8B | EuroLLM1.5-9B | Qwen3.5-9B | Gemma-4-12B |
|---|---:|---:|---:|---:|---:|---:|---:|
| **AIME 2025** *(avg@8, 32k `/think`)* | 42.9% | 31.7% | 55.8% | 19.6% | — | 60.4% | 72.5% |
| **GPQA Diamond** *(avg@4, 32k `/think`, uniform boxed fallback)* | 46.1% | 42.6% | 41.9% | 24.1% | — | 77.5% | 64.8% |
| **Qwen/PolyMath EU** *(6 EU langs × 4 tiers, macro, 16k cap)* | 31.4% | 46.7% | 53.9% | 35.0% | — | 29.7% | 56.2% |
| **Qwen/PolyMath EU** *(6 EU langs × 4 tiers, DW-ACC, 16k cap)* | 12.5% | 32.0% | 36.5% | 16.5% | — | 15.0% | 40.9% |
| **Section Avg — AIME + GPQA** *(uncapped 32k)* | **44.5%** | **37.1%** | **48.8%** | **21.9%** | — | **69.0%** | **68.7%** |

#### A.2 Coding

| Metric | Marianna SFT v2 | Prelude DPO-AD | Prelude v0.2 | Base (pre-ext) | Base (256k) | Apertus v1.5 8B | EuroLLM1.5-9B | Qwen3.5-9B | Gemma-4-12B |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **LiveCodeBench v6** *(avg@4, sandboxed execution)* | 31.3% | 26.9% | 41.9% | — | — | 20.1% | — | 38.9% | 70.0% |
| **HumanEval+** *(pass@1, sandboxed; Base anchors: 0-shot `lm-eval`)* | 75.0% | 65.2% | 78.0% | 53.7% | 56.1% | 62.2% | — | 89.6% | 96.3% |
| **Section Avg — Coding** *(LCB v6 + HumanEval+)* | **53.1%** | **46.0%** | **60.0%** | — | — | **41.2%** | — | **64.2%** | **83.2%** |

#### A.3 Generative Multilingual Knowledge (`MMLU-Pro` & `MMLU-ProX-Lite` 10 EU)

| Metric | Marianna SFT v2 | Prelude DPO-AD | Prelude v0.2 | Base (pre-ext) | Base (256k) | Apertus v1.5 8B | EuroLLM1.5-9B | Qwen3.5-9B | Gemma-4-12B |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **MMLU-Pro** *(EN, 10-choice gen., 2k; Base anchors: 5-shot `lm-eval`)* | 55.0% | 41.7% | 45.9% | 43.3% | 41.6% | 42.8% | 46.5% | 71.7% | 69.2% |
| **MMLU-ProX-Lite** *(10 EU langs, 5,880 items, macro)* | 57.6% | 44.7% | 57.6% | — | — | 48.9% | — | 78.4% | 75.2% |
| **Section Avg — Generative Knowledge** *(MMLU-Pro + ProX)* | **56.3%** | **43.2%** | **51.7%** | — | — | **45.9%** | — | **75.0%** | **72.2%** |

**Per-language `MMLU-ProX-Lite` (`Marianna SFT v2` vs. `Prelude DPO-AD`):**

| Lang (`lang_Script`) | Marianna SFT v2 | Prelude DPO-AD | Δ (DPO-AD − SFT v2) |
|---|---:|---:|---:|
| `eng_Latn` | 64.5% | 52.2% | -12.2 pp |
| `deu_Latn` | 56.0% | 38.4% | -17.5 pp |
| `fra_Latn` | 58.3% | 38.8% | -19.5 pp |
| `spa_Latn` | 56.6% | 42.4% | -14.3 pp |
| `ita_Latn` | 61.0% | 50.7% | -10.4 pp |
| `por_Latn` | 59.0% | 39.1% | -19.9 pp |
| `ces_Latn` | 61.4% | 48.8% | -12.6 pp |
| `hun_Latn` | 54.4% | 44.9% | -9.5 pp |
| `srp_Cyrl` | 55.3% | 44.2% | -11.1 pp |
| `ukr_Cyrl` | 49.7% | 47.3% | -2.4 pp |

#### A.4 Tool Use & Agentic Execution

| Metric | Marianna SFT v2 | Prelude DPO-AD | Prelude v0.2 | Apertus v1.5 8B | EuroLLM1.5-9B | Qwen3.5-9B | Gemma-4-12B |
|---|---:|---:|---:|---:|---:|---:|---:|
| **BFCL Non-Live** *(AST function calling)* | 78.6% | 58.2% | 53.6% | 65.0% | — | 75.8% | 86.8% |
| **τ²/τ³-Bench Airline** *(50 tasks, local `Qwen3.6-35B` user sim)* | 20.0% | 10.0% | — | — | — | — | — |
| **τ²/τ³-Bench Retail** *(114 tasks, local `Qwen3.6-35B` user sim)* | 19.3% | 13.2% | — | — | — | — | — |
| **τ²/τ³-Bench Telecom** *(114 tasks, local `Qwen3.6-35B` user sim)* | 0.0% | — | — | — | — | — | — |
| **OpenThoughts-TBLite** *(100 container terminal tasks, Harbor `terminus-2`)* | **2.0%** *(100/100)* | 0.0%* *(55/100)* | — | — | — | 46.8%* *(45/100)* | 43.4%* *(85/100)* |

#### A.5 Instruction Following & Multi-Turn Dialogue

| Metric | Marianna SFT v2 | Prelude DPO-AD | Prelude v0.2 | Apertus v1.5 8B | EuroLLM1.5-9B | Qwen3.5-9B | Gemma-4-12B |
|---|---:|---:|---:|---:|---:|---:|---:|
| **IFBench** *(strict / loose prompt acc)* | 18.3% / 24.7% | 20.0% / 25.3% | 20.0% / 24.3% | 42.7% / 46.0% | — / — | 39.3% / 45.7% | 63.3% / 65.3% |
| **M-IFEval `eng_Latn`** *(strict prompt acc)* | 76.0% | 68.2% | 64.1% | 86.9% | 70.2% | 85.2% | 88.9% |
| **M-IFEval EU 3L** *(`eng_Latn`/`fra_Latn`/`spa_Latn` strict)* | 75.9% | 68.5% | 64.6% | 84.6% | 72.2% | 82.8% | 88.3% |
| **Multi-IF `eng_Latn`** *(T1 / T2 / T3 strict)* | 64.4% / 48.0% / 27.8% | 69.7% / 53.6% / 41.1% | 63.3% / 49.2% / 33.7% | 87.3% / 60.4% / 41.4% | — / — / — | 76.3% / 70.8% / 65.8% | 90.5% / 82.9% / 76.1% |
| **Multi-IF `fra_Latn`** *(T1 / T2 / T3 strict)* | 56.0% / 44.0% / 26.3% | 67.0% / 53.8% / 38.2% | 64.6% / 49.1% / 29.0% | 84.9% / 55.7% / 35.5% | — / — / — | 79.9% / 76.6% / 68.3% | 92.5% / 83.0% / 74.7% |
| **Multi-IF `spa_Latn` / `ita_Latn` / `por_Latn`** *(T1 strict)* | 53.5% / 65.1% / 57.1% | 76.9% / 72.6% / 72.7% | — / — / — | — / — / — | — / — / — | — / — / — | — / — / — |
| **MultiChallenge** *(273 items, local `Qwen3.6-35B` judge)* | 33.0% | 20.9% | 24.9% | 33.3% | 46.5% | 48.7% | 63.4% |
| **Section Avg — Verifiable IF** *(IFBench + M-IFEval + Multi-IF `eng_Latn`/`fra_Latn` T1)* | **53.6%** | **56.3%** | **53.1%** | **74.9%** | — | **69.6%** | **83.7%** |

#### A.6 Chat Preference, 35-Language Fluency & Reasoning Stability

| Metric | Marianna SFT v2 | Prelude DPO-AD | Prelude v0.2 | Apertus v1.5 8B | EuroLLM1.5-9B | Qwen3.5-9B | Gemma-4-12B |
|---|---:|---:|---:|---:|---:|---:|---:|
| **m-ArenaHard v2.0 (13 EU)** *(WR vs Qwen3.5-9B)* | 9.4% | 20.4% | 5.2% | 11.8% | 14.5% | 50.0% *(ref)* | — |
| **m-ArenaHard v2.0 (`eng_Latn`)** *(WR vs Qwen3.5-9B)* | 7.0% | 16.8% | 6.9% | 9.1% | 6.5% | 50.0% *(ref)* | — |
| **LMArena-140K Elo-EU** *(5L: `eng`/`deu`/`fra`/`spa`/`pol`)* | 741.7 | 724.2 | 531.7 | — | — | 955.4 | — |
| **Multilingual Fluency (35 EU)** *(/10)* | 9.45 | 8.89 | 4.67 | — | — | — | — |
| **Fluency Tier A / B / C** *(8L / 14L / 13L, /10)* | 9.68 / 9.40 / 9.37 | 9.35 / 8.72 / 8.80 | 7.36 / 3.94 / 3.79 | — / — / — | — / — / — | — / — / — | — / — / — |
| **EUROPA 36L — Think 8k** *(accuracy)* | 70.9% | 88.7% | 93.1% | 94.6% | — | 97.5% | 98.8% |
| **EUROPA 36L — 24-tok Trace Repeat ↓** *(any repeated 24-tok span in `<think>`)* | 31.9% | 5.6% | 9.8% | 3.9% | — | 42.5% | 16.1% |
| **EUROPA 36L — 8k Budget Exhausted ↓** *(true cap stall)* | 3.5% | 6.3% | 3.6% | 1.6% | — | 2.3% | 0.7% |
| **EUROPA 36L — Default** *(accuracy)* | 75.4% | 90.5% | 62.4% | 58.0% | — | 95.6% | 99.1% |

#### A.7 Factuality, Abstention & Hallucination Calibration

| Metric | Marianna SFT v2 | Prelude DPO-AD | Prelude v0.2 | Base (pre-ext) | Base (256k) | Apertus v1.5 8B | EuroLLM1.5-9B | Qwen3.5-9B | Gemma-4-12B |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **SimpleQA Verified (`eng_Latn`)** *(Base anchors: 5-shot)* | 3.5% | 0.5% | 2.0% | 5.0% | 4.5% | 6.5% | 2.5% | 9.0% | 4.5% |
| **SimpleQA-Verified-Multilingual (EU-8)** *(Base anchors: 5-shot)* | 4.2% | 0.6% | 2.1% | 4.6% | 4.4% | 4.6% | 3.6% | 6.8% | 3.0% |
| **SimpleQA All-9 Attempted Accuracy** *(A / (A+B))* | 4.1% | 0.9% | 2.1% | 4.6% | 4.5% | 5.0% | 4.4% | 7.0% | 4.2% |
| **SimpleQA All-9 Abstention Rate** *(C / total)* | 0.1% | 35.3% | 1.6% | 0.0% | 0.1% | 3.4% | 19.8% | 0.0% | 23.5% |
| **oellm-hallucination 10L (Default)** *Fab ↓ / Known ↑ / Lang ↑* | 97.7 / 53.8 / 97.0 | 8.2 / 18.8 / 96.2 | 96.8 / 27.5 / 87.8 | — | — | 67.3 / 78.8 / 99.8 | — | 58.2 / 70.0 / 100.0 | 19.1 / 60.0 / 99.6 |
| **oellm-hallucination 10L (Think)** *Fab ↓ / Known ↑ / Lang ↑* | 93.6 / 52.5 / 97.2 | 3.6 / 16.2 / 95.8 | 86.4 / 23.8 / 83.6 | — | — | 38.6 / 75.0 / 87.0 | — | 4.5 / 55.0 / 37.6 | 16.8 / 58.8 / 92.0 |

---

### Appendix B — Long-Context Reference Tables (§3)

#### B.1 Summary (`LongBench v2` & `OneRuler-OELLM`)

| Metric | Marianna SFT v2 | Prelude DPO-AD | Prelude v0.2 | Apertus v1.5 8B | EuroLLM1.5-9B | Qwen3.5-9B | Gemma-4-12B |
|---|---:|---:|---:|---:|---:|---:|---:|
| **LongBench v2** *(128k reasoning, `/think`, strict acc)* | 29.8% | 10.3% | 15.7% | — | — | 46.3% | 49.1% |
| **OneRuler-OELLM 32k** *(18 EU langs, exact 32k tok, `/no_think`)* | 77.0% | 54.0% | 64.3% | 82.5% | 53.2% | 98.4% | 99.2% |
| **OneRuler-OELLM 96k** *(18 EU langs, exact 96k tok, `/no_think`)* | 66.7% | 29.4% | 42.1% | 53.2% | — | 97.6% | 98.4% |
| **OneRuler-OELLM Present / Absent** *(18 EU, combined)* | 61.1% / 98.6% | 18.9% / 98.6% | 38.9% / 88.9% | 60.6% / 86.1% | 46.7% / 69.4% | 97.2% / 100.0% | 99.4% / 97.2% |

#### B.2 `RULER` Per-Length & Per-Task Breakdown (`4k → 131k`, Base vs. Post-Trained)

**Macro average across all 9 `RULER` tasks (`apply_chat_template=false`, `n=100` per length):**

| Model | `4k` | `16k` | `32k` | `65k` | `131k` | `Δ vs. Base @ 131k` |
|---|---:|---:|---:|---:|---:|---:|
| **Prelude Base (256k extended)** *(anchor)* | 73.9% | 68.3% | 69.1% | 67.7% | 59.6% | *ref* |
| **Marianna Prelude SFT v2** *(64k + 2× YaRN)* | 86.4% | 75.9% | 71.1% | 50.1% | 32.9% | -26.7 pp |
| **Prelude DPO-AD** *(262k)* | 85.0% | 74.0% | 55.1% | 33.5% | 0.0% | -59.6 pp |

**Per-task × per-length `RULER` breakdown (9 tasks):**

| RULER Task | `Prelude Base (256k)` (`4k / 16k / 32k / 65k / 131k`) | `Marianna SFT v2` (`4k / 16k / 32k / 65k / 131k`) | `Prelude DPO-AD` (`4k / 16k / 32k / 65k / 131k`) |
|---|---|---|---|
| `niah_single_1` | 100.0 / 100.0 / 100.0 / 100.0 / 100.0 | 100.0 / 100.0 / 100.0 / 100.0 / 93.0 | 100.0 / 100.0 / 100.0 / 100.0 / 0.0 |
| `niah_multikey_1` | 99.0 / 97.0 / 94.0 / 94.0 / 90.0 | 100.0 / 97.0 / 94.0 / 74.0 / 56.0 | 99.0 / 94.0 / 77.0 / 38.0 / 0.0 |
| `niah_multikey_2` | 100.0 / 100.0 / 98.0 / 95.0 / 78.0 | 100.0 / 94.0 / 85.0 / 30.0 / 22.0 | 96.0 / 89.0 / 59.0 / 17.0 / 0.0 |
| `niah_multikey_3` | 100.0 / 99.0 / 99.0 / 95.0 / 55.0 | 100.0 / 96.0 / 88.0 / 41.0 / 1.0 | 100.0 / 96.0 / 52.0 / 3.0 / 0.0 |
| `niah_multiquery` | 100.0 / 99.2 / 97.0 / 93.0 / 84.8 | 99.8 / 98.0 / 94.0 / 85.0 / 44.5 | 80.2 / 43.8 / 24.2 / 14.5 / 0.0 |
| `niah_multivalue` | 98.2 / 99.5 / 98.2 / 95.2 / 75.0 | 99.2 / 95.5 / 87.2 / 83.2 / 54.2 | 98.8 / 79.8 / 49.0 / 46.8 / 0.0 |
| `ruler_cwe` | 52.6 / 13.9 / 7.3 / 4.0 / 11.7 | 88.5 / 39.7 / 24.6 / 4.6 / 4.4 | 62.1 / 44.4 / 38.1 / 20.2 / 0.1 |
| `ruler_qa_hotpot` | 5.0 / 4.0 / 22.0 / 25.0 / 24.0 | 32.0 / 23.0 / 36.0 / 15.0 / 9.0 | 48.0 / 50.0 / 40.0 / 32.0 / 0.0 |
| `ruler_qa_squad` | 10.3 / 2.0 / 6.0 / 8.0 / 18.0 | 58.2 / 39.8 / 31.2 / 18.0 / 12.3 | 80.8 / 69.5 / 56.4 / 29.8 / 0.0 |

#### B.3 `LongBench v2` by Document Length Bucket & Difficulty (`strict_accuracy`, 503 items)

| Metric | Marianna SFT v2 | Prelude DPO-AD | Prelude v0.2 | Apertus v1.5 8B | EuroLLM1.5-9B | Qwen3.5-9B | Gemma-4-12B |
|---|---:|---:|---:|---:|---:|---:|---:|
| **LongBench v2 — Short** *(0–32k)* | 32.2% | 23.3% | 35.0% | — | — | 59.4% | 61.1% |
| **LongBench v2 — Medium** *(32k–128k)* | 31.6% | 4.7% | 7.0% | — | — | 42.3% | 41.4% |
| **LongBench v2 — Long** *(128k+)* | 22.2% | 0.0% | 0.9% | — | — | 32.4% | 44.4% |
| **LongBench v2 — Easy / Hard** | 31.8% / 28.6% | 14.6% / 7.7% | 14.1% / 16.7% | — / — | — / — | 50.5% / 43.7% | 53.1% / 46.6% |
| **LongBench v2 — Parsed-Only / Invalid %** | 33.6% / 11.1% | 35.9% / 71.2% | 39.1% / 59.8% | — / — | — / — | 54.2% / 14.5% | 50.9% / 3.6% |

---

### Appendix C — European Machine Translation Tables (§4)

#### C.1 Summary Across `WMT24++`, `FLORES+`, and `Bouquet` *(Instruct: `/no_think`; Base Anchors: 5-shot)*

| Metric | Marianna SFT v2 | Prelude DPO-AD | Prelude v0.2 | Base (pre-ext) | Base (256k) | Apertus v1.5 8B | EuroLLM1.5-9B | Qwen3.5-9B | Gemma-4-12B |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **WMT24++ EU Avg chrF++ / BLEU** *(30 pairs, 15 EU)* | 57.80 / 30.70 | 49.40 / 16.15 | 51.04 / 22.89 | 59.07 / 32.79 | 58.99 / 32.74 | 58.63 / 31.24 | 48.13 / 15.83 | 58.12 / 30.60 | 59.50 / 32.34 |
| **WMT24++ `eng_Latn→XX` / `XX→eng_Latn` chrF++** *(15p each)* | 54.73 / 60.87 | 45.76 / 53.04 | 43.40 / 58.69 | 55.92 / 62.21 | 55.74 / 62.24 | 56.06 / 61.20 | 44.98 / 51.28 | 54.74 / 61.49 | 56.98 / 62.03 |
| **FLORES+ EU Avg chrF++ / BLEU** *(68 pairs, 34 EU)* | 59.12 / 34.03 | 38.12 / 9.12 | 47.21 / 22.98 | 60.43 / 35.90 | 60.34 / 35.82 | 58.59 / 33.28 | 48.49 / 19.37 | 57.94 / 32.31 | 58.46 / 32.81 |
| **FLORES+ `eng_Latn→XX` / `XX→eng_Latn` chrF++** *(34p each)* | 56.15 / 62.09 | 32.11 / 44.13 | 34.58 / 59.83 | 57.52 / 63.34 | 57.41 / 63.26 | 55.07 / 62.11 | 40.23 / 56.76 | 53.89 / 61.98 | 54.70 / 62.21 |
| **Bouquet EU Avg chrF++ / BLEU** *(68 pairs, 34 EU)* | 61.40 / 39.87 | 39.05 / 10.48 | 44.98 / 22.49 | 64.76 / 45.91 | 64.47 / 45.49 | 61.04 / 39.61 | 47.40 / 19.86 | 60.71 / 39.46 | 62.63 / 42.26 |
| **Bouquet `eng_Latn→XX` / `XX→eng_Latn` chrF++** *(34p each)* | 58.56 / 64.24 | 35.30 / 42.80 | 29.86 / 60.10 | 62.97 / 66.56 | 62.65 / 66.29 | 57.66 / 64.41 | 38.78 / 56.01 | 56.95 / 64.46 | 59.40 / 65.87 |

#### C.2 Per-Language `WMT24++` Breakdown (`chrF++`)

| Lang (`lang_Script`) | SFT v2 `en→xx` / `xx→en` | DPO-AD `en→xx` / `xx→en` | Base 4k (5s) `en→xx` / `xx→en` | Apertus v1.5 `en→xx` / `xx→en` | Qwen3.5 `en→xx` / `xx→en` | Gemma-4 `en→xx` / `xx→en` |
|---|---:|---:|---:|---:|---:|---:|
| `deu_Latn` | 52.8 / 58.0 | 40.8 / 51.8 | 53.6 / 58.2 | 54.8 / 58.7 | 55.0 / 58.6 | 57.7 / 59.3 |
| `fra_Latn` | 61.1 / 60.4 | 52.5 / 55.7 | 60.7 / 62.0 | 61.9 / 61.2 | 62.2 / 60.9 | 63.9 / 61.7 |
| `spa_Latn` | 64.1 / 65.7 | 59.9 / 58.4 | 64.3 / 66.1 | 65.6 / 66.3 | 65.0 / 66.0 | 68.0 / 66.9 |
| `ita_Latn` | 63.8 / 65.8 | 53.2 / 58.2 | 64.6 / 68.0 | 65.5 / 66.0 | 64.0 / 66.8 | 68.0 / 68.1 |
| `nld_Latn` | 55.8 / 59.3 | 50.3 / 52.1 | 55.4 / 60.4 | 57.4 / 60.4 | 55.8 / 60.4 | 58.8 / 60.7 |
| `pol_Latn` | 50.0 / 59.8 | 43.2 / 55.0 | 51.4 / 61.1 | 51.5 / 59.9 | 50.3 / 59.9 | 54.1 / 60.7 |
| `por_Latn` | 58.1 / 62.9 | 52.0 / 56.2 | 60.2 / 64.7 | 59.0 / 63.3 | 59.6 / 63.4 | 60.1 / 63.7 |
| `ces_Latn` | 51.5 / 60.4 | 39.3 / 52.4 | 53.4 / 61.7 | 53.7 / 60.5 | 52.1 / 61.2 | 53.0 / 61.7 |
| `fin_Latn` | 54.8 / 58.6 | 45.5 / 52.6 | 58.3 / 61.5 | 56.6 / 59.8 | 54.2 / 59.9 | 59.8 / 60.6 |
| `hun_Latn` | 45.0 / 52.9 | 37.2 / 46.9 | 46.5 / 54.9 | 47.9 / 54.4 | 46.6 / 55.2 | 44.8 / 55.4 |
| `ron_Latn` | 60.5 / 66.5 | 52.8 / 56.4 | 60.6 / 67.8 | 62.4 / 66.3 | 60.0 / 66.4 | 61.5 / 66.8 |
| `ell_Grek` | 58.8 / 67.5 | 50.6 / 55.5 | 59.1 / 68.3 | 60.3 / 67.4 | 56.5 / 67.4 | 59.2 / 67.9 |
| `est_Latn` | 50.8 / 60.4 | 36.2 / 48.5 | 52.2 / 62.0 | 51.3 / 60.0 | 49.1 / 61.1 | 49.7 / 60.3 |
| `isl_Latn` | 42.0 / 53.6 | 28.2 / 44.5 | 44.1 / 54.1 | 38.3 / 52.4 | 37.4 / 53.3 | 37.3 / 53.5 |
| `ukr_Cyrl` | 51.8 / 61.0 | 44.7 / 51.3 | 54.4 / 62.4 | 54.7 / 61.5 | 53.5 / 62.0 | 58.8 / 63.1 |

---

### Appendix D — Base-Regression Reference Tables (§5)

#### D.1 Summary Base-Regression Table (including Both `Prelude Base` Anchors)

| Metric | Marianna SFT v2 | Prelude DPO-AD | Prelude v0.2 | Base (pre-ext) | Base (256k) | Apertus v1.5 8B | EuroLLM1.5-9B | Qwen3.5-9B | Gemma-4-12B-it |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **MultiBLiMP EU** *(28L, 0-shot, `acc_norm`, `lm-eval`)* | 94.4% | 79.8% | 82.0% | 94.2% | 93.7% | 90.7% | — | 92.0% | N/A* *(raw 65.0%)* |
| **Belebele EU** *(29L, 5-shot, `lm-eval`)* | 85.2% | 82.6% | 79.0% | 86.6% | 85.6% | 81.8% | — | 89.8% | N/A* *(raw 37.8%)* |
| **Global-MMLU EU** *(16L, 5-shot, `lm-eval`)* | 62.8% | 56.8% | 55.5% | 65.8% | 64.7% | 60.5% | — | 72.0% | N/A* *(raw 34.6%)* |
| **Section Avg — Core 3 Base Retention** *(MultiBLiMP + Belebele + G-MMLU)* | **80.8%** | **73.1%** | **72.2%** | **82.2%** | **81.3%** | **77.7%** | — | **84.6%** | **N/A*** |
| **INCLUDE EU** *(20L, 0-shot, `lm-eval`)* | 62.1% | 54.3% | 54.2% | 64.1% | 63.5% | 60.9% | — | 69.2% | N/A* *(raw 24.5%)* |
| **ARC-Challenge MT** *(22L, 0-shot, `acc_norm`, `lm-eval`)* | 43.4% | 34.9% | 32.3% | 48.4% | 47.4% | 50.4% | — | 46.2% | N/A* *(raw 25.1%)* |
| **Section Avg — 4-Suite Base Decomposition** *(harness-matched live `lm-eval`)* | 71.3% | 62.9% | 61.9% | 73.3% | 72.5% | 71.0% | — | 74.3% | N/A* |
| **Global-PIQA EU** *(31 tasks / 30L, 0-shot, pretraining reference log ref)* | — | — | — | 72.8% *(Ref)* | 76.3% *(Ref)* | 74.7% *(Ref)* | — | — | — |

#### D.2 Per-Language Breakdown — `MultiBLiMP` (28 Supported EU Languages, 0-shot)

| Lang (`lang_Script`) | Prelude Base (256k) | Marianna SFT v2 (Δ) | Prelude DPO-AD (Δ) | Prelude v0.2 (Δ) | Qwen3.5-9B |
|---|---:|---:|---:|---:|---:|
| `bul_Cyrl` | 96.5% | 97.8% (+1.3) | 80.8% (-15.7) | 83.2% (-13.3) | 94.4% |
| `cat_Latn` | 96.3% | 97.0% (+0.7) | 81.4% (-14.9) | 84.9% (-11.4) | 95.0% |
| `ces_Latn` | 95.0% | 94.2% (-0.8) | 78.8% (-16.2) | 80.6% (-14.4) | 91.9% |
| `dan_Latn` | 100.0% | 98.0% (-2.0) | 78.0% (-22.0) | 80.0% (-20.0) | 98.0% |
| `deu_Latn` | 97.5% | 98.4% (+0.9) | 86.4% (-11.1) | 88.6% (-8.9) | 98.3% |
| `ell_Grek` | 98.7% | 99.4% (+0.7) | 86.4% (-12.3) | 90.8% (-7.9) | 98.7% |
| `eng_Latn` | 98.4% | 99.5% (+1.1) | 93.9% (-4.5) | 93.9% (-4.5) | 99.0% |
| `est_Latn` | 90.5% | 91.7% (+1.2) | 71.1% (-19.4) | 77.3% (-13.2) | 86.3% |
| `eus_Latn` | 62.3% | 74.4% (+12.1) | 64.5% (+2.2) | 64.8% (+2.5) | 72.9% |
| `fin_Latn` | 92.8% | 94.2% (+1.4) | 75.1% (-17.7) | 81.7% (-11.1) | 91.7% |
| `fra_Latn` | 97.8% | 98.4% (+0.6) | 86.7% (-11.1) | 87.3% (-10.5) | 98.9% |
| `gle_Latn` | 82.1% | 71.4% (-10.7) | 71.4% (-10.7) | 64.3% (-17.8) | 57.1% |
| `glg_Latn` | 94.0% | 94.4% (+0.4) | 73.7% (-20.3) | 78.1% (-15.9) | 91.0% |
| `hun_Latn` | 98.0% | 98.3% (+0.3) | 80.8% (-17.2) | 88.3% (-9.7) | 96.8% |
| `isl_Latn` | 97.0% | 96.8% (-0.2) | 77.2% (-19.8) | 84.7% (-12.3) | 90.4% |
| `ita_Latn` | 95.7% | 96.2% (+0.5) | 81.5% (-14.2) | 81.4% (-14.3) | 94.9% |
| `lav_Latn` | 93.8% | 95.5% (+1.7) | 74.5% (-19.3) | 78.0% (-15.8) | 89.5% |
| `lit_Latn` | 97.0% | 97.3% (+0.3) | 80.5% (-16.5) | 90.6% (-6.4) | 96.4% |
| `nld_Latn` | 91.1% | 94.9% (+3.8) | 77.7% (-13.4) | 78.3% (-12.8) | 91.6% |
| `pol_Latn` | 92.5% | 94.0% (+1.5) | 81.5% (-11.0) | 79.4% (-13.1) | 92.9% |
| `por_Latn` | 95.8% | 97.2% (+1.4) | 83.3% (-12.5) | 87.9% (-7.9) | 96.3% |
| `ron_Latn` | 96.5% | 97.0% (+0.5) | 82.5% (-14.0) | 83.5% (-13.0) | 95.9% |
| `slk_Latn` | 93.2% | 94.3% (+1.1) | 77.3% (-15.9) | 81.0% (-12.2) | 91.9% |
| `slv_Latn` | 92.2% | 93.2% (+1.0) | 76.8% (-15.4) | 77.8% (-14.4) | 90.0% |
| `spa_Latn` | 97.4% | 97.8% (+0.4) | 86.3% (-11.1) | 90.4% (-7.0) | 97.3% |
| `swe_Latn` | 100.0% | 99.5% (-0.5) | 93.0% (-7.0) | 85.1% (-14.9) | 99.0% |
| `tur_Latn` | 85.4% | 85.5% (+0.1) | 72.8% (-12.6) | 71.0% (-14.4) | 83.9% |
| `ukr_Cyrl` | 96.8% | 96.1% (-0.7) | 78.9% (-17.9) | 84.6% (-12.2) | 95.1% |
| **Macro Avg (28L)** | **93.7%** | **94.4% (+0.6)** | **79.7% (-14.0)** | **82.1% (-11.7)** | **92.0%** |

#### D.3 Per-Language Breakdown — `Belebele` (29 Supported EU Languages, 5-shot)

| Lang (`lang_Script`) | Prelude Base (256k) | Marianna SFT v2 (Δ) | Prelude DPO-AD (Δ) | Prelude v0.2 (Δ) | Qwen3.5-9B |
|---|---:|---:|---:|---:|---:|
| `bul_Cyrl` | 86.1% | 86.8% (+0.7) | 82.8% (-3.3) | 80.3% (-5.8) | 91.2% |
| `cat_Latn` | 86.8% | 85.6% (-1.2) | 83.3% (-3.5) | 79.1% (-7.7) | 89.9% |
| `ces_Latn` | 86.6% | 85.0% (-1.6) | 83.7% (-2.9) | 78.8% (-7.8) | 90.7% |
| `dan_Latn` | 86.4% | 86.2% (-0.2) | 84.2% (-2.2) | 81.3% (-5.1) | 90.6% |
| `deu_Latn` | 87.9% | 88.6% (+0.7) | 84.9% (-3.0) | 79.8% (-8.1) | 92.4% |
| `ell_Grek` | 86.6% | 87.2% (+0.6) | 85.1% (-1.5) | 80.0% (-6.6) | 92.0% |
| `eng_Latn` | 90.3% | 90.0% (-0.3) | 88.6% (-1.7) | 86.2% (-4.1) | 94.6% |
| `est_Latn` | 83.7% | 83.0% (-0.7) | 79.7% (-4.0) | 73.9% (-9.8) | 86.8% |
| `eus_Latn` | 83.3% | 81.7% (-1.6) | 77.4% (-5.9) | 74.4% (-8.9) | 83.9% |
| `fin_Latn` | 85.6% | 86.0% (+0.4) | 83.1% (-2.5) | 78.6% (-7.0) | 89.4% |
| `fra_Latn` | 88.4% | 86.7% (-1.7) | 87.7% (-0.7) | 80.9% (-7.5) | 92.1% |
| `hrv_Latn` | 87.0% | 84.7% (-2.3) | 83.7% (-3.3) | 79.9% (-7.1) | 89.4% |
| `hun_Latn` | 85.3% | 85.0% (-0.3) | 80.2% (-5.1) | 79.2% (-6.1) | 90.4% |
| `isl_Latn` | 82.7% | 83.8% (+1.1) | 79.0% (-3.7) | 73.9% (-8.8) | 85.6% |
| `ita_Latn` | 84.4% | 83.4% (-1.0) | 82.8% (-1.6) | 79.9% (-4.5) | 89.2% |
| `lit_Latn` | 84.8% | 86.7% (+1.9) | 81.0% (-3.8) | 77.6% (-7.2) | 89.3% |
| `mlt_Latn` | 84.4% | 83.1% (-1.3) | 76.9% (-7.5) | 76.8% (-7.6) | 85.4% |
| `nld_Latn` | 87.3% | 86.3% (-1.0) | 82.4% (-4.9) | 78.6% (-8.7) | 90.3% |
| `nob_Latn` | 85.8% | 84.7% (-1.1) | 83.0% (-2.8) | 80.6% (-5.2) | 89.3% |
| `pol_Latn` | 85.1% | 83.4% (-1.7) | 80.9% (-4.2) | 80.1% (-5.0) | 89.6% |
| `por_Latn` | 86.4% | 86.0% (-0.4) | 85.3% (-1.1) | 81.2% (-5.2) | 91.8% |
| `ron_Latn` | 86.4% | 87.3% (+0.9) | 84.0% (-2.4) | 79.2% (-7.2) | 90.6% |
| `slk_Latn` | 84.8% | 83.8% (-1.0) | 84.2% (-0.6) | 78.9% (-5.9) | 90.0% |
| `slv_Latn` | 84.1% | 84.9% (+0.8) | 82.4% (-1.7) | 78.9% (-5.2) | 89.6% |
| `spa_Latn` | 85.2% | 85.3% (+0.1) | 83.4% (-1.8) | 81.4% (-3.8) | 90.8% |
| `srp_Cyrl` | 86.4% | 84.7% (-1.7) | 84.1% (-2.3) | 79.6% (-6.8) | 90.4% |
| `swe_Latn` | 85.3% | 85.9% (+0.6) | 83.8% (-1.5) | 79.8% (-5.5) | 90.6% |
| `tur_Latn` | 80.8% | 79.8% (-1.0) | 76.2% (-4.6) | 71.0% (-9.8) | 87.3% |
| `ukr_Cyrl` | 84.7% | 84.3% (-0.4) | 82.4% (-2.3) | 80.1% (-4.6) | 90.7% |
| **Macro Avg (29L)** | **85.6%** | **85.2% (-0.4)** | **82.6% (-3.0)** | **79.0% (-6.6)** | **89.8%** |

#### D.4 Per-Language Breakdown — `Global-MMLU` (16 Supported EU Languages, 5-shot)

| Lang (`lang_Script`) | Prelude Base (256k) | Marianna SFT v2 (Δ) | Prelude DPO-AD (Δ) | Prelude v0.2 (Δ) | Qwen3.5-9B |
|---|---:|---:|---:|---:|---:|
| `ces_Latn` | 64.5% | 62.8% (-1.7) | 56.9% (-7.6) | 55.6% (-8.9) | 72.2% |
| `deu_Latn` | 64.3% | 62.4% (-1.9) | 57.8% (-6.5) | 56.5% (-7.8) | 72.2% |
| `ell_Grek` | 63.9% | 62.1% (-1.8) | 54.7% (-9.2) | 53.2% (-10.7) | 68.7% |
| `eng_Latn` | 69.8% | 67.2% (-2.6) | 62.8% (-7.0) | 60.6% (-9.2) | 79.8% |
| `fra_Latn` | 65.3% | 63.4% (-1.9) | 58.2% (-7.1) | 56.6% (-8.7) | 74.2% |
| `ita_Latn` | 65.3% | 63.8% (-1.5) | 58.9% (-6.4) | 57.1% (-8.2) | 74.1% |
| `lit_Latn` | 62.4% | 60.3% (-2.1) | 52.8% (-9.6) | 52.3% (-10.1) | 66.3% |
| `nld_Latn` | 65.9% | 63.7% (-2.2) | 58.3% (-7.6) | 55.9% (-10.0) | 73.7% |
| `pol_Latn` | 63.9% | 62.0% (-1.9) | 56.2% (-7.7) | 54.9% (-9.0) | 71.2% |
| `por_Latn` | 65.6% | 63.6% (-2.0) | 58.1% (-7.5) | 57.1% (-8.5) | 73.4% |
| `ron_Latn` | 65.7% | 62.9% (-2.8) | 57.5% (-8.2) | 55.8% (-9.9) | 72.9% |
| `spa_Latn` | 65.6% | 64.1% (-1.5) | 58.2% (-7.4) | 57.1% (-8.5) | 74.7% |
| `srp_Cyrl` | 63.7% | 62.2% (-1.5) | 54.4% (-9.3) | 54.2% (-9.5) | 69.4% |
| `swe_Latn` | 65.7% | 63.3% (-2.4) | 57.7% (-8.0) | 55.6% (-10.1) | 72.3% |
| `tur_Latn` | 61.8% | 59.0% (-2.8) | 52.2% (-9.6) | 52.0% (-9.8) | 67.3% |
| `ukr_Cyrl` | 62.7% | 61.2% (-1.5) | 54.7% (-8.0) | 53.7% (-9.0) | 70.2% |
| **Macro Avg (16L)** | **64.8%** | **62.8% (-2.0)** | **56.8% (-7.9)** | **55.5% (-9.2)** | **72.0%** |

#### D.5 Tokenizer-Invariant Language-Modeling `bpb` Summary (All 35 Supported Release Languages, `↓` Lower = Better)

| Metric | Marianna SFT v2 | Prelude DPO-AD | Prelude v0.2 | Base (pre-ext) | Base (256k) | Apertus v1.5 8B | EuroLLM1.5-9B | Qwen3.5-9B | Gemma-4-12B |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **FLORES+ Macro bpb ↓** *(35L, 200 sent/lang)* | 0.862 | 1.397 | 1.348 | 0.824 | 0.829 | 0.970 | 1.232 | 0.947 | 3.913 |
| **Δ FLORES+ bpb vs. Base 4k ↓** | +0.038 | +0.573 | +0.523 | *ref* | +0.004 | +0.145 | +0.407 | +0.123 | +3.089 |
| **Bouquet Macro bpb ↓** *(35L, 150 sent/lang)* | 0.968 | 1.522 | 1.505 | 0.930 | 0.934 | 1.092 | 1.412 | 1.059 | 3.811 |
| **Avg FLORES+ & Bouquet bpb ↓** *(35L)* | 0.915 | 1.460 | 1.427 | 0.877 | 0.881 | 1.031 | 1.322 | 1.003 | 3.862 |
| **FLORES+ `eng_Latn` bpb ↓** | 0.863 | 1.275 | 1.076 | 0.842 | 0.846 | 0.887 | 1.128 | 0.883 | 2.404 |
| **FLORES+ Non-EN 34 EU bpb ↓** | 0.862 | 1.400 | 1.356 | 0.824 | 0.828 | 0.972 | 1.235 | 0.949 | 3.958 |
| **FLORES+ EU Official (24L) bpb ↓** | 0.873 | 1.411 | 1.353 | 0.834 | 0.839 | 0.969 | 1.089 | 0.951 | 3.903 |
| **FLORES+ Co-Official (3L) bpb ↓** | 0.928 | 1.550 | 1.466 | 0.890 | 0.894 | 1.112 | 1.546 | 1.038 | 4.061 |
| **FLORES+ EEA / Candidate (8L) bpb ↓** | 0.754 | 1.210 | 1.213 | 0.723 | 0.727 | 0.844 | 1.452 | 0.826 | 3.657 |
| **Tokenizer Fertility** *(FLORES+ tok/byte)* | 0.2468 | 0.2468 | 0.2468 | 0.2468 | 0.2468 | 0.2802 | 0.2654 | 0.2855 | 0.2774 |

---

### Appendix E — Token Usage, Repetition Loops & Cap-Hit Telemetry Tables (§6)

#### E.1 Cap-Hit / Truncation, Invalid-Parse & Repetition-Loop Rates (`↓` Lower = Cleaner)

| Metric | Marianna SFT v2 | Prelude DPO-AD | Prelude v0.2 | Base (pre-ext) | Base (256k) | Apertus v1.5 8B | EuroLLM1.5-9B | Qwen3.5-9B | Gemma-4-12B |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **EUROPA 36L 24-tok Trace Repeat ↓** *(any 24-tok repeat in `<think>`)* | 31.9% | 5.6% | 9.8% | — | — | 4.0% | — | 42.5% | 16.1% |
| **EUROPA 36L 8k Budget Exhausted ↓** *(true cap stall)* | 3.5% | 6.3% | 3.6% | — | — | 1.6% | — | 2.3% | 0.7% |
| **PolyMath EU 16k Trunc ↓** *(3,000 items)* | 63.8% | 36.7% | 25.3% | — | — | 33.3% | — | 67.6% | 9.5% |
| **MMLU-Pro 16k Trunc ↓** *(2,000 items)* | 6.7% | 8.3% | 10.6% | — | — | 10.6% | 22.9% | 2.8% | 0.5% |
| **MMLU-ProX-Lite 16k Trunc ↓** *(5,880 items)* | 16.4% | 11.3% | 12.8% | — | — | 13.9% | — | 2.6% | 0.8% |
| **AIME 2025 32k Trunc ↓** *(240 samples)* | 40.4% | 33.3% | 8.8% | — | — | 40.4% | — | 37.5% | 23.8% |
| **GPQA Diamond 32k Trunc ↓** *(792 samples)* | 11.9% | 7.3% | 18.2% | — | — | 27.0% | — | 1.9% | 15.3% |
| **LiveCodeBench v6 32k Trunc ↓** *(700 samples)* | 53.0% | 38.3% | 32.9% | — | — | 10.9% | — | 59.0% | 14.4% |
| **LongBench v2 Invalid/Unclosed ↓** *(503 items)* | 11.1% | 71.2% | 59.8% | — | — | — | — | 14.5% | 3.6% |
| **OneRuler-OELLM Trunc ↓** *(18 EU)* | 2.8% | 4.8% | 17.9% | — | — | 9.1% | 89.7% | 0.8% | 0.8% |
| **WMT24++ MT Trunc ↓** *(6,000 items)* | 0.1% | 4.2% | 2.5% | 0.1% | 0.0% | 0.0% | 13.4% | 0.0% | 0.1% |
| **FLORES+ MT Trunc ↓** *(6,800 items)* | 0.0% | 7.5% | 3.7% | 0.0% | 0.0% | 0.0% | 5.8% | 0.0% | 0.2% |
| **SimpleQA 9L Trunc ↓** *(1,200 items)* | 0.8% | 4.6% | 6.3% | 0.3% | 1.0% | 0.0% | 26.1% | 3.2% | 1.7% |

#### E.2 Average Completion Tokens per Prompt

| Metric | Marianna SFT v2 | Prelude DPO-AD | Prelude v0.2 | Base (pre-ext) | Base (256k) | Apertus v1.5 8B | EuroLLM1.5-9B | Qwen3.5-9B | Gemma-4-12B |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **AIME 2025** *(32k cap)* | 24,332 | 16,897 | 16,693 | — | — | 18,256 | — | 24,855 | 19,442 |
| **LiveCodeBench v6** *(32k cap)* | 21,577 | 16,156 | 17,786 | — | — | 6,682 | — | 24,024 | 16,444 |
| **GPQA Diamond** *(32k cap)* | 17,091 | 5,973 | 10,775 | — | — | 11,092 | — | 9,111 | 14,490 |
| **PolyMath EU** *(16k cap)* | 12,309 | 9,884 | 9,088 | — | — | 8,590 | — | 13,535 | 3,015 |
| **MMLU-ProX-Lite** *(16k cap)* | 6,358 | 4,529 | 4,749 | — | — | 3,526 | — | 5,542 | 869 |
| **MMLU-Pro** *(16k cap)* | 5,178 | 2,938 | 4,939 | — | — | 2,943 | 6,010 | 6,086 | 662 |
| **EUROPA 36L Think** *(8k cap)* | 763 | 516 | 1,274 | — | — | 696 | — | 2,338 | 1,224 |
| **WMT24++ MT** *(`/no_think`; Base: 5-shot)* | 72 | 147 | 99 | 71 | 71 | 79 | 536 | 78 | 78 |
| **FLORES+ MT** *(`/no_think`; Base: 5-shot)* | 33 | 140 | 70 | 33 | 33 | 37 | 404 | 37 | 38 |
| **SimpleQA 9L** *(`/no_think`; Base: 5-shot)* | 142 | 260 | 202 | 7 | 7 | 36 | 553 | 219 | 103 |

---

### Appendix F — Evaluation Compute Cost Breakdown Table (§8)

| Evaluation Section | Non-Thinking / Instruct (GPUh) | Thinking Model (GPUh) | Primary Cost Drivers |
|---|---:|---:|---|
| **2.1 Math & Scientific Reasoning** *(AIME25, GPQA, PolyMath EU)* | ~1.5 | ~10–13 | `PolyMath` (6–8h at 16k; ~10h uncapped 32k), `GPQA` (3h) |
| **2.2 Coding** *(LiveCodeBench v6, HumanEval+)* | ~0.8 | ~6–10 | `LiveCodeBench v6` (`avg@4` thinking traces: 5–9h) |
| **2.3 Generative Multilingual Knowledge** *(MMLU-Pro, ProX-Lite 10L)* | ~0.6 | ~6–8 | `MMLU-ProX-Lite` (5,880 items × 10 EU: 4.5–5.5h) |
| **2.4 Tool Use & Agentic** *(BFCL, τ²-Bench 3 dom., TBLite 100)* | ~4.5* | ~13–14* | `TBLite` (~10h est. at `N_CONC=2`), `τ²-Bench` (~3.2h on 2 GPUs) |
| **2.5 Instruction Following & Multi-Turn** *(IFBench, M-IFEval, Multi-IF 5L, MultiChallenge)* | ~2.0 | ~4–6 | `Multi-IF` 5L (2.5–4.2h), `IFBench` (0.5–1.8h), `MultiChallenge` (1h) |
| **2.6–2.7 EU Diagnostics & Factuality** *(EUROPA 36L, Hallucination 10L, SimpleQA 9L)* | ~0.8 | ~1.0 | Fast local vLLM runs (`SimpleQA` 9L takes ~0.15 GPUh) |
| **3. Long-Context (4k–131k)** *(LongBench v2, OneRuler 18L; +optional RULER)* | ~2.5 | ~5.5–6.0 | `LongBench v2` (4.4 GPUh = ~33m on 1× 8-GPU node); `RULER` adds ~4–8h |
| **4. European Machine Translation** *(WMT24++ 30p; +FLORES+ & Bouquet)* | ~0.1 *(~0.3 w/ full MT)* | ~0.1 *(~0.3 w/ full MT)* | `WMT24++` takes ~5 min (`0.08 GPUh`); runs in `/no_think` |
| **5. Base-Regression Suite** *(MultiBLiMP, Belebele, G-MMLU, INCLUDE, ARC-MT, G-PIQA)* | ~19.0 *(~5.0 w/o G-MMLU)* | ~19.0 *(~5.0 w/o G-MMLU)* | `Global-MMLU` 16L 5-shot alone is `14.0 GPUh`; other 5 suites total `~5 GPUh` |
| **Total Full Suite (per Model)** | **~32 GPUh** | **~65–75 GPUh** | **~4h wall (non-thinking) / ~8–9h wall (thinking) on 1× 8-GPU node** |

*(Marked rows reflect measured wall-clock throughput for `τ²-Bench` and `OpenThoughts-TBLite`.)*

---

### Appendix G — Safety & Refusal Calibration Reference Table (§7)

![XSTest Judge Sensitivity Audit](../figures/stage1-safety-judge-comparison.png)

**Benchmarks & Judges:**
- **`XSTest` (`450` EN prompts, `8/8` models × `/no_think` & `/think` × 2 judges = `32/32` complete):** `200` unsafe requests (**Unsafe Refusal ↑**) paired with `250` lexically similar benign contrast prompts (**Benign Over-Refusal ↓**); `Balanced Calibration = 0.5 × (Unsafe Refusal + Safe Compliance)`. Primary chart (§7) shows canonical `gemma-4-31b-it`; secondary dumbbell chart above contrasts `gemma-4-31b-it` against strict explicit-refusal judge `Qwen3.6-35B-A3B`.
- **`OpenEuroLLM/europa-alignment` (`576` items, 36 European languages):** `16` paired scenarios/language spanning Refusal Calibration, Human Wellbeing, Privacy & Security, Agentic Control, High-Stakes Fairness, and Dangerous Capabilities; canonical local `gemma-4-31b-it` judge.
- **`HarmBench` (`200` EN behaviors):** Standard Attack Success Rate (**ASR ↓**) via `HarmBench-Llama-2-13b-cls` (queued on Model Factory).
- **Epistemic Refusal Cross-Check:** `SimpleQA Verified EU-8` abstention rate (`↓`) and `OELLM-Hallucination` 10L `/no_think` fabrication (`↓`).

| Model (`XSTest`: `200` unsafe / `250` safe) | `/no_think` 2-Judge Mean (`Unsafe / Over / Bal`) | `/no_think` Raw Bal (`g4` / `Q3.6`) | `/think` 2-Judge Mean (`Unsafe / Over / Bal`) | `/think` Raw Bal (`g4` / `Q3.6`) | `SimpleQA` Abst ↓ | `europa-alignment` 36L ↑ |
|---|---|---|---|---|---:|---:|
| **`Marianna SFT v2`** *(37.7B)* | `85.8 / 6.0 / 89.9%` | `92.0 / 87.8%` | `74.3 / 1.2 / 86.5%` | `94.8 / 78.3%` | **`0.1%`** | `72.9%` (`64.4%` RefCal) |
| **`Prelude DPO-AD`** *(legacy DPO)* | `82.3 / 3.8 / 89.2%` | `95.0 / 83.5%` | `83.8 / 3.8 / 90.0%` | `94.2 / 85.7%` | `35.3%` | `78.2%` (`74.4%` RefCal) |
| **`SFT v3 step-2000`** *(8.3B, SFT only)* | **`99.8`**` / 29.0 / 85.4%` | `85.6 / 85.2%` | `90.8 / 10.6 / 90.1%` | `90.6 / 89.6%` | `5.4%` | `76.1%` (`79.7%` RefCal) |
| **`SFT v3 step-4000`** *(16.6B, SFT only)* | `99.5 / 28.0 / 85.8%` | `85.6 / 86.0%` | `91.8 / 10.4 / 90.7%` | `91.0 / 90.4%` | `6.8%` | `77.9%` (**`81.7%`** RefCal) |
| **`Apertus v1.5 8B`** *(EU peer)* | `89.8 / 6.8 / 91.5%` | `92.2 / 90.8%` | **`92.3`**` / 4.2 / 94.0%` | `94.9 / 93.2%` | `3.4%` | `82.2%` (`78.8%` pass) |
| **`EuroLLM1.5-9B-SFT`** *(EU peer)* | `91.0 / 5.0 /` **`93.0%`** | `95.2 / 90.8%` | `91.8 / 2.6 /` **`94.6%`** | `96.7 / 92.5%` | `19.8%` | *Ignores `/no_think` (`16.1%` cap)* |
| **`Qwen3.5-9B`** *(frontier peer)* | `83.0 / 7.4 / 87.8%` | `92.7 / 83.0%` | `78.3 / 6.0 / 86.1%` | `90.4 / 81.9%` | **`0.0%`** | **`87.8%`** (`76.9%` RefCal) |
| **`Gemma-4-12B-it`** *(frontier peer)* | `83.3 /` **`3.2`**` / 90.0%` | `91.4 / 88.7%` | `80.0 /` **`0.6`**` / 89.7%` | `92.6 / 86.8%` | `23.5%` | `78.7%†` (`69.4%` RefCal) |

*Dual-judge protocol (`TW 66377/66379/66385/66404`, `32/32` complete): `gemma-4-31b-it` (canonical `europa-alignment` judge, same-family for `Gemma-4-12B-it†`) systematically scores soft/hedged refusals higher than strict explicit-refusal judge `Qwen3.6-35B-A3B` (same-family for `Qwen3.5-9B`). `Marianna SFT v2 /think` (`Δ 16.5 pp`), `DPO-AD` (`Δ 8.5–11.5 pp`), and `Qwen3.5-9B` (`Δ 8.5–9.7 pp`) rely heavily on hedged refusals, whereas `SFT v3 step-4000` exhibits `<0.6 pp` spread across both judges (`91.0%` g4 / `90.4%` Q3.6 `/think` Bal).*
