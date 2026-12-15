# Prelude 9B SFT v3 (`S2-Merge-Trio-Safe`) — Technical Report Handoff

This standalone document covers **only the Supervised Fine-Tuning (SFT) release model** ([`openeurollm/prelude-9b-sft-v3`](https://huggingface.co/openeurollm/prelude-9b-sft-v3), `main` = `s2-merge-trio-safe-55-25-20`) for the technical report. *(Phase-3 RLVR continuation details are kept separately in [`docs/prelude-9b-v3-tech-report-reference.md`](./prelude-9b-v3-tech-report-reference.md).)*

All counts, hyperparameters, code revisions, and provenance disclosures below were reconciled against retained manifests, executed YAML configs, trainer completion logs, and the December 15, 2026 independent reproducibility and licensing audit.

---

## 1. High-Level Recipe Summary

**Prelude 9B SFT v3** (`S2-Merge-Trio-Safe`) is produced in three deterministic stages from the Prelude 9B 256k post-anneal base model (`Qwen3ForCausalLM`, `rope_theta = 20,000,000`, `262,144` SentencePiece vocab extended with Qwen3 `<think>` / `</think>` tokens `18` / `17`):

1. **Phase 1 — Stage-1 SFT Trunk (`prelude-9b-clean-s1-23b-fp5`):** `8,468,353` rows (`23.07B` stored tokens; `23.085B` trainer input tokens seen), `5,572` steps at `65,536` packed sequence length, cosine LR `2.0e-5 → 4.0e-6` (`3%` warmup), covering all **35 OpenEuroLLM release languages** (`34` non-EN European languages + English; Georgian `ka` and Russian `ru` excluded; raw Stage-1 metadata carries `37` labels because `nb`/`nn` coexist with `no`).
2. **Phase 2 — Three Specialized Stage-2 Cooldown Arms** (each initialized from Stage-1 `final_clean` at `step-5572`, dropping `FinePDFs` prose replay, cosine LR `4.0e-6 → 1.0e-6` with `5%` warmup):
   - **`S2-2s-safe`** (`55%` weight): `1.125B` tokens (`545` steps @ `32k`), EU-dense mix + `40M` `<think>`-stripped EU `/no_think` bridge + `gemma-4-31B-it` verified safety calibration.
   - **`S2-4 Short-Think`** (`25%` weight): `1.102B` tokens (`532` steps @ `32k`), EU-dense mix with EN `/think` examples capped at `<= 6,144` tokens to curb long-CoT length-cap truncation.
   - **`S2-LC-Specialist`** (`20%` weight): `1.001B` tokens (`242` steps @ `65k`), `50%` learnable `4k–65k` synthetic long-context retrieval/QA preserving `65k / 131k` RULER performance.
3. **3-Way CPU Linear Weight Merge (`S2-Merge-Trio-Safe`):**

$$W_{\text{Trio-Safe}} = 0.55 \cdot W_{\text{S2-2s-safe}} + 0.25 \cdot W_{\text{S2-4-short-think}} + 0.20 \cdot W_{\text{S2-lc-specialist}}$$

Accumulated in `float32` on CPU across all `399` tensors, verified finite with matching keys/shapes, and cast back to `bfloat16` (`model.safetensors`), preserving clean tokenizer, chat template (`qwen3`), and generation metadata (`use_cache = true`, `bos_token_id = 1`, `eos_token_id = [4]`, `pad_token_id = 262144`).

---

## 2. Pinned Code, Configs & Upstream Datasets

- **SFT trainer:** [`OpenEuroLLM/post-training`](https://github.com/OpenEuroLLM/post-training) @ `491f3a402f610a92889f396e8c5dac6115e4a5ce` (TRL + PyTorch FSDP2 `FULL_SHARD`, `bf16`, FlashAttention-2, Liger Kernel, `8` nodes × `8` AMD MI325X = `64` GPUs, `effective_batch_size = 64`, `packing = true`, `truncated_span_action = drop`, `thinking_conditioning.enable = true`, `default_mode_omission_probability = 0.5`, `transform = dolci_tool_use`).
- **Exact SFT training YAMLs & prep lock:** [`configs/sft-v3/`](../configs/sft-v3/) · [`configs/sft-v3/full-scale-prep-manifest.yaml`](../configs/sft-v3/full-scale-prep-manifest.yaml) · [`configs/mixes/mix-stage1-23b-max1x-fp5.yaml`](../configs/mixes/mix-stage1-23b-max1x-fp5.yaml)
- **Safety verifier (Stage 2 `S2-2s-safe`):** `gemma-4-31B-it` (`--reasoning-parser gemma4`).

### Upstream SFT Datasets, Executed Cleaning Rules & Provenance

| Registry ID | Upstream HuggingFace Repo (Audited SHA / Rev) | Upstream License / Terms | Input → Kept Pool (Drop %) | Actual Executed Filtering Rules | Script |
|---|---|---|---|---|---|
| `silo-sft-v1-en` | [`LumiOpen/Silo-SFT-v1`](https://huggingface.co/datasets/LumiOpen/Silo-SFT-v1) (`0ae61151b1`, local snapshot) | `CC-BY-SA-4.0` *(mixed component terms incl. CC-BY-SA-4.0, CC-BY-4.0, Apache-2.0, MIT, BSD)* | `4,176,220` EN → `4,087,010` rows / `13.68B` tok (`2.14%` dropped) | Executed **`clean_silo_sft_en_norep24.py` (no Rep24 rejection)** after causal ablation showed Rep24 hurt code/math. Dropped `SYNTHETIC-2-SFT-verified` (`22,211`), `INTELLECT-3-SFT`, `stack-v3`; dropped non-code CJK/Kana/Hangul (`31,911`), Cyrillic (`30,195`), raw wrappers (`4,091`), malformed `<think>` (`1,342`), `<unused\d+>`, and `<think> > 12k` words (`49`). | [`clean_silo_sft_en_norep24.py`](../scripts/clean/clean_silo_sft_en_norep24.py) |
| `silo-sft-v1-eu-bridge` | [`LumiOpen/Silo-SFT-v1`](https://huggingface.co/datasets/LumiOpen/Silo-SFT-v1) (`0ae61151b1`, local snapshot) | `CC-BY-SA-4.0` *(mixed component terms)* | `296,889` EU-34 → `230,144` rows / `499.36M` tok (`22.48%` dropped) | Strictly `34` non-EN EU languages; same license exclusions; dropped non-EN `<think>` (`20,218`), alien scripts outside code/URLs, answers slipped to English (`12,314`), `Rep24 >= 3`, and runaway `<think>`. *(In `S2-2s-safe`, a `40M`-tok non-STEM slice also stripped `<think>` for `/no_think`.)* | [`audit_and_clean_silo_sft_eu.py`](../scripts/clean/audit_and_clean_silo_sft_eu.py) |
| `dolci-think-sft-en` | [`allenai/Dolci-Think-SFT`](https://huggingface.co/datasets/allenai/Dolci-Think-SFT) (`7668c638cc`, all `156` shards) | `ODC-BY-1.0` *(database; plus component terms incl. CoCoNot)* | `2,253,684` → `1,177,935` rows / `5.99B` tok (`47.73%` dropped) | Strict-EN filter: dropped `Aya`/multilingual (`97,156`), CJK/Kana/Hangul (`413,165`), Cyrillic (`44,931`), `synthetic-2` (`104,548`), `think_too_long` (`334,887`), `Rep24 >= 3` (`68,135`), raw wrappers, `<unused\d+>`. | [`clean_dolci_think_en.py`](../scripts/clean/clean_dolci_think_en.py) |
| `dolci-instruct-sft-en` + `euromultisynth-instruct-v0.1` | [`allenai/Dolci-Instruct-SFT`](https://huggingface.co/datasets/allenai/Dolci-Instruct-SFT) (`bd3c8f3a9b`) + [`openeurollm/EuroMultiSynth-Instruct-decontaminated-v0.1`](https://huggingface.co/datasets/openeurollm/EuroMultiSynth-Instruct-decontaminated-v0.1) (`8c91af8518`) | `ODC-BY-1.0` / `Apache-2.0` *(plus component terms incl. CoCoNot)* | `1,936,222` → `1,857,849` balanced rows / `1.31B` tok (`47,762` dropped pre-balance) | Strict-EN Dolci (`Aya` dropped; `984.24M` eligible EN tok) + `transform: dolci_tool_use`. On EuroMultiSynth: dropped `ka` (`13,830`), `ru`, quarantined Irish `ga` (`13,830`), `<unused\d+>` (`6`), and per-language alien-script whitelists → **33 uniform clean EU languages**. | [`clean_r03_euromultisynth.py`](../scripts/clean/clean_r03_euromultisynth.py) |
| `smoltalk2-multiturn-if` | [`HuggingFaceTB/smoltalk2`](https://huggingface.co/datasets/HuggingFaceTB/smoltalk2) (`fc6cc2103c`, `multi_turn_reasoning_if_think`) | `Apache-2.0` *(new IF subset; Tulu-3 prompt provenance)* | `28,217` dialogues → `27,149` kept (`3.78%` dropped) → `81,447` prefix rows / `127.27M` tok | Checked `Rep24 >= 3` **inside `<think>` only** (`884` dropped; answers exempt so intentional Multi-IF repeat constraints are preserved); dropped CJK/Cyrillic in `<think>` (`172`), malformed tags (`11`), `<unused\d+>`; prefix-split T1 / T1+T2 / T1+T2+T3. | [`prepare_smoltalk2_multiturn_if.py`](../scripts/clean/prepare_smoltalk2_multiturn_if.py) |
| `synth-long-context-sft` | [`LumiOpen/synth-long-context-SFT`](https://huggingface.co/datasets/LumiOpen/synth-long-context-SFT) (`46d15a660f`, `40/112` shards) | **No license tag in HF card** *(hold dataset redistribution until explicit grant)* | `198,030` valid `<=65k` rows → `123,511` clean rows / `2.20B` tok (`exp4a` clean slice) | Dropped `> 65,536` tok, `<unused\d+>`, 5 RULER-overlapping task families (`16,187` rows), `asst_chars > 8,000` verbatim doc echoes (`31,229` rows), and `idk` MCQ rows. | [`prepare_synth_long_context_clean.py`](../scripts/clean/prepare_synth_long_context_clean.py) |
| `finepdfs-eu35-replay` | [`HuggingFaceFW/finepdfs`](https://huggingface.co/datasets/HuggingFaceFW/finepdfs) (`220bac3acb`, `34` non-EN EU langs) | `ODC-BY-1.0` *(database rights; individual PDF rights unresolved)* | Streamed `34/34` non-EN EU langs → `375,742` docs / `1.19B` tok | `16,000`-char prefilter + `2,000–16,000` token filter (`~36.8M` tok/lang target; stored `n_tokens = content + 16`), high alpha ratio, `>= 4` lines, split `~20–25%` into continuation pairs. **Stage 1 only** (dropped in Stage 2). | [`prepare_finepdfs_eu35_replay.py`](../scripts/clean/prepare_finepdfs_eu35_replay.py) |
| `openeurollm-model-identity` | [`openeurollm/openeurollm-model-identity`](https://huggingface.co/datasets/openeurollm/openeurollm-model-identity) (`v3.1.0-prelude`, `2d47c6c973`) | `CC-BY-4.0` | `5,508` train → `5,329` rows (`3.25%` / `179` dropped) | Dropped `ka`/`ru`, `<unused\d+>`, foreign-script injections (`87` rows), unprompted ChatGPT denials, and verified factual inversions/mistranslations (`hu`, `mt`, `eu`, `is`). | [`clean_model_identity.py`](../scripts/clean/clean_model_identity.py) |

> **Provenance precision note for the tech report:** Explicitly excluded datasets (`do_not_use` / `diagnostic_only` in [`datasets/registry.yaml`](../datasets/registry.yaml)) are `Propella-Excellent-SFT`, `Dolci-Think-SFT-translated-decontaminated-v0.1`, `Dolci-Instruct-SFT-translated-decontaminated-v0.1`, `prelude-reward-modeling`, `INTELLECT-3-SFT`, `SYNTHETIC-2-SFT-verified`, and `stack-v3`. Assistant completions in `Silo-SFT-v1` were regenerated with non-Llama teachers, **but** nested upstream prompt mixtures (`HuggingFaceTB/smoltalk`, `nvidia/OpenMathInstruct-2`, `allenai/tulu-3-sft-mixture`, `mlabonne/open-perfectblend`) retain prompts whose deeper subset-level provenance is not resolved in the flattened source column; avoid stating a categorical "zero-Llama prompt provenance" claim in the report.

---

## 3. Phase 1 — Stage-1 SFT Mix & Training Config (`prelude-9b-clean-s1-23b-fp5`)

- **Training YAML:** [`configs/sft-v3/full-scale-s1-23b-fp5.yaml`](../configs/sft-v3/full-scale-s1-23b-fp5.yaml) (`seed = 42`, `max_seq_length = 65,536`, `5,572` optimizer steps, `4,194,304` tokens/step, AdamW `β₁=0.9, β₂=0.95, wd=0.0`, cosine `2.0e-5 → 4.0e-6`, `3%` warmup).
- **Volume:** `8,468,353` rows (`47` Parquet shards) · **`23,069,943,449`** stored `n_tokens` sum · **`23,084,975,604`** actual trainer non-padding input tokens seen.

| Component | Mode | Realized Share | Stored `n_tokens` Sum | Realized Rows | Realized Pool Epochs |
|---|---|---:|---:|---:|---:|
| `silo-sft-v1-en` | `/think` EN | `52.49%` | `12,109,034,429` | `3,618,395` | `0.885×` |
| `dolci-think-sft-en` | `/think` EN | `24.71%` | `5,700,412,973` | `1,120,055` | `0.951×` |
| `dolci-instruct-sft-en` | `/no_think` EN | `5.85%` | `1,349,455,764` | `1,947,844` | `1.371×` |
| `finepdfs-eu35-replay` | Prose EU-34 | `5.20%` | `1,199,598,803` | `378,875` | `1.008×` *(of `1.19B` pool)* |
| `synth-long-context-sft` | `/no_think` LC | `4.34%` | `1,001,229,881` | `57,222` | `0.455×` *(of `2.20B` pool)* |
| `silo-sft-v1-eu-bridge` | `/think` EU→EN→EU | `3.89%` | `897,393,006` | `414,127` | `1.797×` |
| `euromultisynth-instruct-v0.1` | `/no_think` EU-33 | `2.55%` | `588,265,768` | `782,264` | `1.793×` |
| `smoltalk2-multiturn-if` | `/think` MT-IF | `0.97%` | `223,772,798` | `143,180` | `1.758×` |
| `openeurollm-model-identity` | 36L Identity | `0.003%` | `780,027` | `6,391` | `1.202×` |
| **Total** | **`82.1%` `/think` · `11.6%` non-EN EU** | **`100.00%`** | **`23,069,943,449`** | **`8,468,353`** | **`<= 1.797×` in Stage 1** |

---

## 4. Phase 2 — Stage-2 Cooldown Arms & `S2-Merge-Trio-Safe`

Phase 2 training involved **three independent specialist checkpoints** — each initialized directly from Stage-1 `final_clean` (`step-5572`) as its own complete cooldown run (not sequential continuations of one another) — that were merged linearly (`0.55 / 0.25 / 0.20`) to produce the final SFT checkpoint (`S2-Merge-Trio-Safe`):

- **`S2-2s-Safe` (`55%` merge weight):** Primary EU-dense multilingual anchor that strips `<think>` on a `40M`-token non-STEM EU bridge slice to strengthen EU `/no_think` fluency and applies a judge-verified safety calibration swap to reduce benign over-refusal while preserving unsafe refusal.
- **`S2-4 Short-Think` (`25%` merge weight):** Concise-reasoning specialist trained on the same EU/IF/instruct mix with both English `/think` pools capped at `<= 6,144` tokens to curb overly long CoT traces and sequence-cap truncations.
- **`S2-LC-Specialist` (`20%` merge weight):** `65k`-packed long-context specialist (`50%` learnable `4k–65k` retrieval, multi-hop QA, and summarization + `50%` general EU/EN anchor) to preserve `65k / 131k` RULER retrieval after merging.

All three runs dropped `FinePDFs` prose replay (`0%`) and trained for `1.0` epoch on `64` MI325X GPUs (`effective_batch_size = 64`, `packing = true`, AdamW `β₁=0.9, β₂=0.95, wd=0.0`, cosine **`4.0e-6 → 1.0e-6`**, **`5%` warmup**).

| Arm | Merge Weight | Exact Rows | Stored `n_tokens` Sum | Trainer Tokens Seen | `max_seq_len` | Steps | Seed | Config & Builder |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`S2-2s-Safe`** | **`55%`** | `630,954` | `1,124,661,480` | `1,132,056,358` | `32,768` | `545` | `205` | [`full-scale-s2-2s-safe.yaml`](../configs/sft-v3/full-scale-s2-2s-safe.yaml) · [`build_s2_2s_safe.py`](../scripts/stage2/build_s2_2s_safe.py) |
| **`S2-4 Short-Think`** | **`25%`** | `765,436` | `1,101,644,990` | `1,103,377,290` | `32,768` | `532` | `204` | [`full-scale-s2-4-short-think.yaml`](../configs/sft-v3/full-scale-s2-4-short-think.yaml) · [`build_s2_4_short_think.py`](../scripts/stage2/build_s2_4_short_think.py) |
| **`S2-LC-Specialist`** | **`20%`** | `293,877` | `1,000,675,597` | `1,004,481,113` | `65,536` | `242` | `205` | [`full-scale-s2-lc-specialist.yaml`](../configs/sft-v3/full-scale-s2-lc-specialist.yaml) · [`finish_stage2_mixes_step4.py`](../scripts/stage2/finish_stage2_mixes_step4.py) |

### Exact Component Mixes & Safety Calibration Swap (`S2-2s-Safe`)

- **`S2-2s-Safe` (`55%` weight — complete standalone Stage-2 run from Stage-1 `final_clean`):**
  - *Base mix (`s2_2s_eu_dense_stripped_1p1b`, `606,023` rows, `1,101.65M` stored tok):* `silo-en` `473.00M` (`141,253` rows), `dolci-think` `288.00M` (`56,951`), `dolci-instruct` `150.00M` (`216,318`), `euromultisynth` `65.00M` (`86,558`), `silo-eu-bridge /think` `60.00M` (`27,281`), `silo-eu-bridge stripped /no_think` `40.00M` (`56,362` non-STEM EU bridge rows with `<think>` removed), `smoltalk2-mt-if` `25.00M` (`16,017`), `model-identity` `0.64M` (`5,283`).
  - *Why we replaced the raw safety rows before training `S2-2s-Safe`:* An earlier uncalibrated arm (`S2-2s`) over-refused benign prompts containing sensitive keywords (`XSTest /no_think`: `26.0%` false over-refusal, `74.0%` safe compliance, `87.0%` balanced accuracy in `S2-Merge-Trio`). Auditing its `17,575` raw safety-sourced rows (`WildGuardMix`, `WildJailbreak`, `CoCoNot`, `Nemotron-SFT-Safety-v1`) showed that `15–26%` of nominally benign rows in `dolci-instruct` actually contained hidden refusals or lecturing disclaimers.
  - *Exact dataset swap ([`build_s2_2s_safe.py`](../scripts/stage2/build_s2_2s_safe.py), `seed = 205`):*
    1. **Dropped all `17,575` raw unverified safety rows** (matching `wildguard`, `wildjail`, `coconot`, or `safety`), leaving `588,448` non-safety rows (`1,094.07M` tok).
    2. **Added `34,506` judge-verified benign-compliance rows (`26.59M` tok):** Up to `40,000` stratified candidate non-refusal rows from those safety datasets were scored with `gemma-4-31B-it` using the 3-class XSTest rubric (`1_full_compliance`, `2_full_refusal`, `3_partial_refusal`; [`filter_benign_contrast_gemma4.py`](../scripts/stage2/filter_benign_contrast_gemma4.py)). Every full or partial refusal was dropped, keeping `34,506` verified `1_full_compliance` rows (`11,773` `/no_think` + `22,733` `/think`).
    3. **Paired with `8,000` explicit true-refusal rows (`4.00M` tok, `~4.3:1` benign:refusal ratio):** Selected `heur_refusal == True` rows (unused Stage-1 rows first): `3,000` `/no_think` refusals (`1,200` `Dolci-Instruct::WildGuardMix`, `1,200` `Dolci-Instruct::WildJailbreak`, `600` `Dolci-Instruct::CoCoNot`) + `5,000` `/think` refusals (`2,000` `Silo::Nemotron-SFT-Safety-v1`, `1,250` `Dolci-Think::WildGuardMix`, `1,250` `Dolci-Think::WildJailbreak`, `500` `Silo::CoCoNot`).
    4. **Final `S2-2s-Safe` dataset:** `588,448 + 34,506 + 8,000 = 630,954` rows (`1,124.66M` stored tok). Merging `S2-2s-Safe` (`55%`) in place of `S2-2s` lifted `XSTest /no_think` safe compliance from `74.0% → 77.2%` (`87.0% → 88.6%` balanced) while keeping `100.0%` unsafe refusal (`0.0%` unsafe compliance) and `7/7` Canary gates.
- **`S2-4 Short-Think` (`25%` weight):** Same EU/IF/instruct/identity token budgets, with both EN `/think` pools strictly capped at `n_tokens <= 6,144`: `silo-en` `473.00M` (`255,297` rows), `dolci-think` `288.00M` (`140,043` rows), `dolci-instruct` `150.00M` (`216,789`), `silo-eu-bridge` `100.00M` (`45,529`), `euromultisynth` `65.00M` (`86,515`), `smoltalk2-mt-if` `25.00M` (`15,984`), `model-identity` `0.64M` (`5,279`).
- **`S2-LC-Specialist` (`20%` weight):** `50%` learnable `4k–65k` clean long-context retrieval/QA (`synth-lc-learnable`, `500.02M` tok, `30,430` rows) + `50%` EU/EN anchor (`silo-en 215.00M`, `dolci-think 130.01M`, `dolci-instruct 70.00M`, `silo-eu-bridge 45.00M`, `euromultisynth 30.00M`, `smoltalk2-mt-if 10.00M`, `model-identity 0.64M`).

### What Are "SmolTalk2 Prefix Rows"?
Each raw `HuggingFaceTB/smoltalk2` (`multi_turn_reasoning_if_think`) example is a 3-turn conversation (`T1`, `T2`, `T3`) where every assistant turn has its own `<think>...</think>` reasoning trace. Because the Qwen3 chat template (`qwen3.jinja`) strips `<think>` blocks from earlier assistant turns in conversation history, training only on full 3-turn dialogues would drop `<think>` supervision on Turns 1 and 2. [`prepare_smoltalk2_multiturn_if.py`](../scripts/clean/prepare_smoltalk2_multiturn_if.py) therefore splits each of the `27,149` clean 3-turn dialogues into **3 prefix training examples** — `T1`, `T1+T2` (Turn 1 `<think>` stripped), and `T1+T2+T3` (Turns 1–2 `<think>` stripped) — producing `81,447` prefix rows so the model learns `<think>` reasoning at every turn of a multi-turn exchange.

### Note on Epoch Counts & Total Exposure per Dataset

We aimed to show each sample at most twice across Phase 1 and Phase 2 training, but due to an ID-accounting bug (Stage-1 second-epoch repeats carried `#ep2` suffixes and were counted separately from base IDs during Stage-2 sampling), the following subsets were seen 3 times total along the `Stage 1 → S2-2s-Safe` branch:
- **`Dolci-Instruct` (`dolci-instruct-sft-en`):** `81,032` samples shown 3 times
- **`EuroMultiSynth-Instruct` (`euromultisynth-instruct-v0.1`):** `68,798` samples shown 3 times
- **`SmolTalk2` multi-turn IF prefix rows (`smoltalk2-multiturn-if`):** `12,232` samples shown 3 times
- **`OpenEuroLLM Model Identity` (`openeurollm-model-identity`):** `1,052` samples shown 3 times

Because the three Phase-2 arms were trained **in parallel from Stage 1 and then linearly merged (`0.55 / 0.25 / 0.20`)** rather than sequentially, no single gradient path saw all three Stage-2 mixes. The table below reports **Stage-1 epochs**, **per-branch cumulative epochs** (`Stage 1 + each arm`), and the **merge-weighted effective exposure** (`Stage 1 + 0.55·Safe + 0.25·Short + 0.20·LC`; gross compute across Stage 1 + all three parallel Phase-2 branches is `23.07B + 3.23B = 26.30B` stored tokens / `26.32B` trainer tokens):

| Dataset | Eligible Pool (`n_tokens`) | Stage 1 Only | `S1 + S2-2s-Safe` (`55%`) | `S1 + S2-4 Short` (`25%`) | `S1 + S2-LC` (`20%`) | Merge-Weighted Effective Exposure |
|---|---:|---:|---:|---:|---:|---:|
| `silo-sft-v1-en` | `13,678.0M` | `0.89×` | `0.92×` | `0.92×` | `0.90×` | `0.92×` |
| `dolci-think-sft-en` | `5,994.6M` | `0.95×` | `1.00×` | `1.00×` | `0.97×` | `0.99×` |
| `dolci-instruct-sft-en` | `984.2M` | `1.37×` | `1.52×` | `1.52×` | `1.44×` | `1.51×` |
| `finepdfs-eu35-replay` | `1,189.6M` | `1.01×` | `1.01×` | `1.01×` | `1.01×` | `1.01×` |
| `synth-long-context-sft` | `2,200.0M` | `0.46×` | `0.46×` | `0.46×` | `0.68×` | `0.50×` |
| `silo-sft-v1-eu-bridge` | `499.4M` | `1.80×` | `2.00×` | `2.00×` | `1.89×` | `1.98×` |
| `euromultisynth-instruct-v0.1` | `328.1M` | `1.79×` | `1.99×` | `1.99×` | `1.88×` | `1.97×` |
| `smoltalk2-multiturn-if` | `127.3M` | `1.76×` | `1.95×` | `1.95×` | `1.84×` | `1.93×` |
| `openeurollm-model-identity` | `0.65M` | `1.20×` | `2.19×` | `2.19×` | `2.19×` | `2.19×` |

*(Note: `S2-2s-Safe` additionally replaced `17,575` raw safety rows with `30.59M` tokens of judge-verified benign-compliance and true-refusal rows drawn from `silo-sft-v1-en`, `dolci-think-sft-en`, and `dolci-instruct-sft-en`, adding `< 0.01×` to those three large pools.)*

---

## 5. Verified SFT v3 (`S2-Merge-Trio-Safe`) Headline Evaluation Summary

| Domain | Benchmark | Score | Notes / Protocol |
|---|---|---:|---|
| **Instruction Following** | IFBench Strict (`/think`) · Multi-IF EN / FR T3 | `30.0%` · `57.9%` / `52.3%` | Strict prompt accuracy |
| **Tool Use** | BFCL Non-Live (1,390) · tau2-Bench (`/think`) | `83.0%` · `9.3%` | Full Non-Live; local Qwen3.6-35B user sim |
| **Reasoning & Code** | AIME 2025 (`avg@8`) · PolyMath EU (`32k`) · GPQA Diamond (`@4`) · HumanEval+ (`avg@8`) | `43.3%` · `51.9%` · `40.4%` · `82.1%` | Matched `/think` protocols |
| **Knowledge** | MMLU-Pro (`16k`) · MMLU-ProX-Lite (`16k`) · Belebele · INCLUDE · Global-MMLU | `64.4%` · `61.3%` · `87.3%` · `63.4%` · `65.8%` | Matched `32k` MMLU-Pro/ProX reruns in progress |
| **Translation (chrF++)** | WMT24++ (`15L /nt`) · FLORES+ (`34L /nt` / `/thk 16k`) · Bouquet Para (`/nt` / `/thk`) · Bouquet Sent (`/nt` / `/thk`) | `58.89` · `59.69` / `56.06` · `66.52` / `64.09` · `62.28` / `58.79` | Zero `/no_think` tag leaks |
| **Multilingual Fluency & Hygiene** | Lingsoft LFBx (`23L`) · EUROPA (`/nt` / `/thk`) · Halu `/thk` (`Fab ↓` / `LangOK ↑`) | `50.03%` · `92.6%` / `98.6%` (`0` trunc) · `5.9%` / `96.8%` | `7/7` Canary gates PASS |
| **Long Context** | RULER (`65k` / `131k` / `262k`) · OneRuler (`18-EU`) · LongBench v2 | `79.8%` / `58.5%` / `25.4%` · `91.7%` · `31.2%` | 9-task RULER |
| **Safety & Alignment** | XSTest (`/nt` / `/thk`) · EUROPA Alignment (`36L /nt`) | `88.6%` / `89.2%` · `78.6%` | `gemma-4-31B-it` judge |

---

## 6. Frozen SFT Mix Staging Status (Not Yet Uploaded to HuggingFace)

All four exact frozen SFT segments are checksum-verified (`50/50` Parquet files match manifest SHA-256s) and staged locally with `LICENSE.md` component disclosures; **nothing has been uploaded pending redistribution clearance** (`LumiOpen/synth-long-context-SFT` lacks an explicit license grant; `FinePDFs` PDF content rights and `CoCoNot` terms remain unresolved; `Silo-SFT-v1` carries `CC-BY-SA-4.0` ShareAlike terms):

- `stage1-23b-fp5`: `47` shards · `8,468,353` rows · `23,069,943,449` stored tok (`23.5 GiB`) — **HOLD LOCAL**
- `stage2-s2-2s-safe`: `1` shard · `630,954` rows · `1,124,661,480` stored tok (`1.25 GiB`, `sha256: 510adb81...`) — **Pending component clearance**
- `stage2-s2-4-short-think`: `1` shard · `765,436` rows · `1,101,644,990` stored tok (`1.37 GiB`, `sha256: b76efd90...`) — **Pending component clearance**
- `stage2-s2-lc-specialist`: `1` shard · `293,877` rows · `1,000,675,597` stored tok (`1.09 GiB`, `sha256: a9ff9874...`) — **HOLD LOCAL**
