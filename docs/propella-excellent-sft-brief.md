# Audit Brief: `openeurollm/Propella-Excellent-SFT` (`OpenEuroLLM-Excellent-SFT`)

*Date: 2026-12-10 · Scope: Full 48-subsource licensing, teacher-provenance, and EN/multilingual quality audit across `openeurollm/Propella-Excellent-SFT` (`sha: 5c507a8543ef`, 62 shards, `6,187,716` rows, `~29.19B` Prelude 256k tokens; `openeurollm/OpenEuroLLM-Excellent-SFT` resolves to the exact same repo, and `-decontaminated-v0.1` removes 103 rows).*

---

## Executive Verdict

**Do not use `Propella-Excellent-SFT` as a production SFT dataset for OpenEuroLLM.**

Across its `6.19M` conversations (`29.19B` tokens), **only `11.66%` of tokens are simultaneously license-clean, non-monoculture, and quality-clean**:
- **`77.69%` of tokens** are degraded machine-translated STEM/code monoculture (`nemotron/multilingual_{ja,de,it,fr,es}`) that is `90.3%` English `<think>` tokens, spends `16.2%` of the entire dataset on **non-EU Japanese** (with `23.4%` Simplified-Chinese/Cyrillic corruption), and starves **29 of 35 European release languages to `0.0033%` of tokens**.
- **`29.95%` of all conversations (`1.85M` rows, `31 / 48` sub-sources)** and **`98.30%` of all multi-turn dialogues** fail clean-licensing hygiene (Llama-3.1-405B/70B, GPT-4.1 / GPT-4 / GPT-4o, Claude-2.1, and unspecified licenses).
- **`4.95%` of tokens** are non-MT `CLEAN_PERMISSIVE` rows with heavy quality defects (`OpenThoughts3_1.2M_think` carries `10.86%` 24-word repetition loops and `20.77%` Chinese leaks inside English `<think>`).

Every worthwhile open component is cleaner, un-pruned, and properly license-tracked directly from upstream (`LumiOpen/Silo-SFT-v1`, `allenai/Dolci-Instruct-SFT` / `Dolci-Think-SFT`, `EuroMultiSynth-Instruct`, and upstream `HuggingFaceTB/smoltalk2/multi_turn_reasoning_if_think`).

---

## 1. Licensing & Teacher-Provenance Breakdown (All 48 Sub-Sources)

| Compliance Category | Sub-Sources | Full Rows | Row Share | Token Share | Multi-Turn Share | Primary Provenance & Risk |
|---|---:|---:|---:|---:|---:|---|
| **`CLEAN_PERMISSIVE`** | 17 | `4,334,490` | **70.05%** | **94.31%** | **1.70%** (`43` rows) | `nemotron/*` (`80.25%` tok — DeepSeek-R1/Qwen3 teachers, **no Llama**, *but* Propella stripped NVIDIA's per-row `license` column, making `CC-BY-SA-4.0` StackOverflow rows un-separable) + `OpenThoughts3_1.2M` (`13.98%` tok, Apache-2.0) + tiny SmolTalk2 splits |
| **`PROPRIETARY_TEACHER_OR_UNCLEAR`** | 24 | `1,559,044` | **25.20%** | **4.38%** | **22.14%** | `dolci/train` (`~38.1k` **GPT-4.1** WildChat + GPT-4o Tulu-3 + `~2.6k` surviving OLMo identity rows; `0` `SYNTHETIC-2`), `orca/*` (`429k` **GPT-4** rows, literally outputting *"As an AI language model developed by OpenAI..."*), `opb/train` (`533k` GPT-4/Claude/Llama-2 with IDs hashed away), `LongAlign` (**Claude-2.1**), `OpenHermes-2.5` (**GPT-4**) |
| **`LLAMA_RESTRICTED`** | 4 | `219,953` | **3.55%** | **1.22%** | **76.16%** | `smol_magpie_ultra` (`112.5k` rows, **Llama-3.1-405B-Instruct**, `license: llama3.1`), `smoltalk_multilingual8*` (prompts translated from Llama-3.1 Magpie), `everyday_convs` (`Llama-3.1-70B-Instruct`) |
| **`UNSPECIFIED_LICENSE`** | 3 | `74,229` | **1.20%** | **0.10%** | `0.00%` | `Mixture_of_Thoughts_science` (`license: None`, parent `Llama-Nemotron`), `smol_summarize` & `smol_rewrite` (`license: None`, non-Apache `Qwen2.5-72B` license) |
| **Total Tainted / Unclear** | **31 / 48** | **`1,853,226`** | **29.95%** | **5.69%** | **98.30%** | **Nearly 30% of conversations and 98.3% of multi-turn dialogues fail clean-licensing hygiene** |

---

## 2. Data Quality Assessment (EN vs. Multilingual)

Setting licensing aside, quality splits sharply in two — directly explaining `Prelude v0.2`'s strong English STEM scores (`AIME25` `55.8%`, `HumanEval+` `78.0%`) alongside weak European fluency, translation, and Tier-B/C retention (`+0.52` to `+0.70 bpb` drift).

### A. Where Quality Is Strong (~17% of tokens: English STEM / Math / Code)
- **Clean non-thinking STEM & coding (`nemotron/{math,code,stem}`, `OpenThoughts3_no_think`):** Hard Olympiad math, competitive coding, and science with `0` unclosed `<think>`, `0` `<unused\d+>` tokens, and `<0.5%` script leaks.
- **High-difficulty reasoning (`smoltalk2/OpenThoughts3_1.2M_think`, `13.21%` of tokens):** Genuine competition-level reasoning, **but** as shipped in Propella it has ultra-long traces (**`39.4k`-char median `<think>`** ≈ `10k` tokens), **`10.86%` `Rep24 >= 3` repetition loops**, and **`20.77%` Chinese (`CJK`) leaks inside English `<think>`** (QwQ-32B artifacts). Similarly, `nemotron/chat` (`0.95%` tok) carries `8.55%` alien scripts and `2.31%` Chinese meta-instruction leaks.

### B. Where Quality Is Poor (~78% of tokens: Multilingual Bulk & Chat/Multi-Turn)
1. **`90.8%` English Token Illusion & Math/Code Monoculture:** Although labeled `52%` non-English by row, `99.97–100%` of `<think>` traces inside `nemotron/multilingual_*` are in **English** (`69.6%` of all tokens), plus `21.2%` English rows = **`90.8%` English tokens overall**. Only `9.16%` of tokens are non-English final answers — and **`17–20%` (`~581k` rows)** of those are **bare Python code with zero European prose**, while **`97.6%` of all `/no_think` tokens are English**.
2. **Severe 29-Language EU Starvation vs. `16.2%` Non-EU Japanese:**
   - Only 5 EU languages exist at scale (`en, de, fr, it, es`) plus `0.12%` `pt`.
   - **29 of 35 European release languages share just `290` rows (`0.0033%` of tokens)**, with **7 languages at literally `0` rows** (`et, mt, gl, bs, mk, sq, is`) and Latvian having **0 Latvian answers** (its lone row answers in English JSON).
   - **Japanese (`16.24%` of tokens, `4.67B` tok — not an OpenEuroLLM release language)** consumes **`4,900×` more tokens than all 29 Tier-B/C European languages combined**, while leaking `23.4%` Simplified Chinese / Cyrillic corruption.
3. **Translator Corruption & Broken LaTeX Even in Big-5 EU Languages:**
   - Chinese translator meta-instructions spliced verbatim mid-sentence (`0.4–1.1%` in `de/es/fr`, `1.4%` in `ja`):
     > *FR (`nemotron/multilingual_fr`):* `Ainsi, la décomposition en fractions部分不符合法语翻译，正确的应该是：`
   - Cyrillic mid-word splices (`"Elektronenkorrеляtion"`, `"tautомеро"`, `"Palinдромica"`) and garbled MT / broken LaTeX even in unflagged rows (e.g., IT `"rapporto di capacitar calorea"` and `\testo{variabili note}` translating `\text{}` into invalid LaTeX).
4. **Weak Multi-Turn & Identity/Tool Bugs:**
   - Multi-turn is only **`0.91%` of tokens** (`2.39%` of rows), `98.3%` license-tainted (`smol_magpie_ultra` includes Magpie self-talk artifacts where Turn-2 `<user>` pastes an assistant essay; `orca/follow_up` has `7.2%` refusals, `7.0%` `Rep24`, and literal `"developed by OpenAI"` leaks).
   - `~2,600` `olmo_hardcoded_identity` rows survived filtering, and `1/10` `hermes_function_calling_v1` rows double-wraps `<tool_response>` under `qwen3.jinja`.

---

## 3. Top Sub-Sources at a Glance (Stratified 62-Shard Audit, `106,014` Rows)

| Sub-Source | Full Tok % | License / Teacher Verdict | Think Med Chars | `Rep24` (Thk/Ans) | Alien / CJK-Thk | Code-Only | Key Issue |
|---|---:|---|---:|---:|---:|---:|---|
| `nemotron/multilingual_ja` | 16.24% | `CLEAN_PERMISSIVE`* | 15.1k | 2.6% / 0.1% | **23.4%** / 0.0% | **19.2%** | Non-EU language; `1.4%` ZH meta; `50.6%` defective tok |
| `nemotron/multilingual_{de,it,fr,es}` | 61.46% | `CLEAN_PERMISSIVE`* | 15.0k | 2.8% / 0.2% | 0.9% / 0.2% | **17.9%** | `90%` EN `<think>`, MT math/code monoculture, ZH meta & broken LaTeX |
| `smoltalk2/OpenThoughts3_1.2M_think` | 13.21% | `CLEAN_PERMISSIVE` | **39.4k** | **10.9%** / 0.0% | 1.2% / **20.8%** | 3.4% | Strong STEM, but `35.6%` defective tok (Rep24 + CJK `<think>`) |
| `dolci/train` | 1.74% | `PROPRIETARY_TEACHER` | — | 0.0% / 0.1% | 0.5% / 0.0% | 0.1% | `~38k` GPT-4.1 WildChat + `~2.6k` OLMo identity |
| `orca/*` (15 splits) | 1.43% | `PROPRIETARY_TEACHER` | — | 0.0% / up to 7.0% | <0.6% / 0.0% | up to 51% | 100% OpenAI GPT-4 (literal `"developed by OpenAI"` leaks) |
| `nemotron/chat` | 0.95% | `CLEAN_PERMISSIVE`* | 4.4k | 2.9% / 0.6% | **8.6%** / **6.7%** | 0.4% | `2.3%` ZH meta leaks; `23.3%` defective tok |
| `smoltalk2/smol_magpie_ultra` | 0.62% | `LLAMA_RESTRICTED` | — | 0.0% / 1.7% | 0.0% / 0.0% | 0.1% | Llama-3.1-405B (`76.2%` of all multi-turn in Propella) |
| `opb/train` | 0.61% | `PROPRIETARY_TEACHER` | — | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% | GPT-4/Claude/Llama-2; upstream provenance erased to hashes |

*\*`nemotron/*` stripped NVIDIA's per-row `license` column, leaving `CC-BY-SA-4.0` StackOverflow rows un-separable.*

---

## 4. Recommendation

1. **Keep `Propella-Excellent-SFT` strictly as a diagnostic control** (`Exp 1C`, `500M` tok @ `LR 2e-5` running tonight to cleanly separate `LR 8e-5` from dataset effects).
2. **Replace rather than salvage for clean release SFT:**
   - **EN `<think>` reasoning:** Cleaned `LumiOpen/Silo-SFT-v1` EN (`11.96B` tok, compact `2.5k` med `<think>`, `SYNTHETIC-2`/`Rep24`/CJK scrubbed) and/or cleaned `allenai/Dolci-Think-SFT` EN (ODC-BY).
   - **EU 35-language coverage:** Cleaned `EuroMultiSynth-Instruct` (`r03`, 33L balanced) + balanced 12-lang `Silo-SFT-v1` EU `[EU → EN <think> → EU]` bridge + optional native `FinePDFs` EU replay.
   - **Multi-turn & tools (if needed):** Pull cleanly from upstream `HuggingFaceTB/smoltalk2` (`multi_turn_reasoning_if_think` [`28.2k` rows upstream vs. only `2.7k` left in Propella] & `smolagents_toolcalling_traces_think` [`9.1k` vs. `1.2k`], both Apache-2.0, zero Llama) plus ODC-BY `Dolci` tool-use (`transform: dolci_tool_use`).
