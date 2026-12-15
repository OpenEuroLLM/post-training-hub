# Prelude 9B v3 Post-Training — Technical Report & Reproducibility Reference

This document compiles the exact data mixes, dataset cleaning and filtering rules (with realized input/kept/dropped counts), pinned code and model revisions, training configurations, CPU BF16 model-merging parameters, Phase-3 RLVR environment specifications, and staged frozen segment manifests for **Prelude 9B v3** ([`openeurollm/prelude-9b-sft-v3`](https://huggingface.co/openeurollm/prelude-9b-sft-v3), pre-RL checkpoint `S2-Merge-Trio-Safe` on `main` / branch `s2-merge-trio-safe-55-25-20`, plus its Phase-3 RLVR continuation).

All Phase-1 and Phase-2 data mixtures obey an open-license, zero-Llama provenance policy (`<= 2.0×` maximum cumulative source epochs across Stage 1 + Stage 2) and target all **35 OpenEuroLLM release languages** (34 European languages + English; Georgian `ka` and Russian `ru` excluded).

---

## 1. Pinned Code, Base Model & Auxiliary Model Revisions

| Artifact | Repository / Identifier | Exact Revision / Path | Role |
|---|---|---|---|
| **Base model** | Prelude 9B 256k post-anneal (`Qwen3ForCausalLM`, `rope_theta = 20,000,000`) | `prelude-base-clean-meta` (`bos=1`, `eos=2` → `[4]` in SFT, 262,144 SentencePiece vocab + Qwen3 `<think>`/`</think>` tokens `18`/`17`) | Stage-1 initialization |
| **SFT trainer** | [`OpenEuroLLM/post-training`](https://github.com/OpenEuroLLM/post-training) | `491f3a402f610a92889f396e8c5dac6115e4a5ce` | Stage-1 & Stage-2 TRL + FSDP2 SFT |
| **RLVR framework** | [`LumiOpen/prime-rl`](https://github.com/LumiOpen/prime-rl) (`prelude` branch) | `bd555379e81a793870e87e2dfaff4bba43da90fc` | Phase-3 online GRPO + `SampleMixer` |
| **Safety verifier (Stage 2)** | `gemma-4-31B-it` (local vLLM serving) | `gemma-4-31B-it` (`--reasoning-parser gemma4`) | `1_full_compliance` benign-contrast verification (`S2-2s-safe`) |
| **Rubric judge (Phase 3 RL)** | `Qwen3.8-27B` (Apache-2.0, local DP=8 vLLM) | `Qwen3.8-27B` (`JUDGE_SEQ_LEN = 36,864`) | `rubric-judge-env` scoring (`judge-eu31-*`, `judge-safety-nothink`) |
| **Language ID (Phase 3 RL)** | [`cis-lmu/glotlid`](https://huggingface.co/cis-lmu/glotlid) | `model_v3.bin` (GlotLID v3) | Dual-LID prompt verification & answer-scope `LangOK` shaping |
| **Pre-RL SFT release** | [`openeurollm/prelude-9b-sft-v3`](https://huggingface.co/openeurollm/prelude-9b-sft-v3) | `main` (`s2-merge-trio-safe-55-25-20`) | `S2-Merge-Trio-Safe` (`g0`) |

---

## 2. Upstream Datasets, Cleaning Rules & Realized Filter Counts

Every SFT source pool (and all custom RLVR prompt pools) passed through deterministic CPU cleaning scripts committed in [`scripts/clean/`](../scripts/clean/) and audited in [`datasets/audits/`](../datasets/audits/) (master registry: [`datasets/registry.yaml`](../datasets/registry.yaml)).

### SFT Source Provenance & Deterministic Filtering Summary

| Registry ID | Upstream HuggingFace Repo (Pinned SHA / Rev) | License | Input → Kept Pool (Drop %) | Exact Filtering Rules Applied | Script & Audit Card |
|---|---|---|---|---|---|
| `silo-sft-v1-en` | [`LumiOpen/Silo-SFT-v1`](https://huggingface.co/datasets/LumiOpen/Silo-SFT-v1) | CC-BY-4.0 / CC-BY-SA-4.0 | `4,176,220` EN rows → `4,087,010` rows / `13.68B` tok (`2.14%` dropped) | Joined `prompt_id -> source` to drop license-excluded sources (`PrimeIntellect/SYNTHETIC-2-SFT-verified`: `22,211`, `INTELLECT-3-SFT`, `stack-v3`; kept `CC-BY-SA-4.0` `Nemotron-Math-Proofs-v1`); dropped non-code CJK/Kana/Hangul (`31,911`) & Cyrillic (`30,195`), raw prompt wrappers (`4,091`), malformed `<think>` (`1,342`), `<unused\d+>`, `Rep24 >= 3`, and `<think> > 12k` words / `48k` chars. | [`clean_silo_sft_en.py`](../scripts/clean/clean_silo_sft_en.py) · [audit](../datasets/audits/silo-sft-v1-en.md) |
| `silo-sft-v1-eu-bridge` | [`LumiOpen/Silo-SFT-v1`](https://huggingface.co/datasets/LumiOpen/Silo-SFT-v1) | CC-BY-4.0 / CC-BY-SA-4.0 | `296,889` EU-34 rows → `230,144` rows / `499.36M` tok (`22.48%` dropped) | Isolated strictly the `34` non-EN EU release languages (dropped `en`, `ru`, `ka`, `zh`, `ar`, etc.); same license exclusions; dropped non-English `<think>` (`20,218`), alien scripts outside code/URLs (Arabic `17,722`, Cyrillic outside `bg/mk/sr/uk` `11,931`, CJK `8,454`, Greek outside `el` `8,277`), answers slipped to English (`12,314`), `Rep24 >= 3`, and runaway `<think>`. *(In `S2-2s-safe`, a `40M`-tok non-STEM slice also stripped `<think>` for `/no_think`.)* | [`audit_and_clean_silo_sft_eu.py`](../scripts/clean/audit_and_clean_silo_sft_eu.py) · [audit](../datasets/audits/silo-sft-v1-eu-bridge.md) |
| `dolci-think-sft-en` | [`allenai/Dolci-Think-SFT`](https://huggingface.co/datasets/allenai/Dolci-Think-SFT) | ODC-BY-1.0 | `2,253,684` rows → `1,177,935` rows / `5.99B` tok (`47.73%` dropped) | Strict-EN filter: dropped `Aya` & multilingual sources (`97,156`), CJK/Kana/Hangul (`413,165`) & Cyrillic (`44,931`), license-excluded `synthetic-2` (`104,548`), `think_too_long` (`334,887`), `Rep24 >= 3` (`68,135`), raw wrappers, and `<unused\d+>`. Normalized to single `<think>...</think>`. | [`clean_dolci_think_en.py`](../scripts/clean/clean_dolci_think_en.py) · [audit](../datasets/audits/dolci-think-sft-en.md) |
| `dolci-instruct-sft-en` + `euromultisynth-instruct-v0.1` | [`allenai/Dolci-Instruct-SFT`](https://huggingface.co/datasets/allenai/Dolci-Instruct-SFT) + [`openeurollm/EuroMultiSynth-Instruct-decontaminated-v0.1`](https://huggingface.co/datasets/openeurollm/EuroMultiSynth-Instruct-decontaminated-v0.1) *(via `r03` base pool)* | ODC-BY-1.0 / Apache-2.0 | `1,936,222` rows (`1.41B` tok) → `1,857,849` balanced rows / `1.31B` tok (`47,762` dropped pre-balance) | Strict-EN Dolci (`Aya` dropped) + mandatory `transform: dolci_tool_use` (prevents `~6.55%` tool rows from collapsing to empty targets). On EuroMultiSynth: dropped `ka` (`13,830`) & `ru`, quarantined Irish `ga` (`13,830`, severe gibberish/collapse), dropped `<unused\d+>` (`6`), and applied per-language Unicode script whitelists (Cyrillic `7,649`, Arabic `3,233`, Hangul `2,751`, CJK `2,464`, Indic `2,249`, etc.), yielding **33 uniform clean EU languages**. | [`clean_r03_euromultisynth.py`](../scripts/clean/clean_r03_euromultisynth.py) · [dolci audit](../datasets/audits/dolci-instruct-sft-en.md) · [euro audit](../datasets/audits/euromultisynth-instruct-v0.1.md) |
| `smoltalk2-multiturn-if` | [`HuggingFaceTB/smoltalk2`](https://huggingface.co/datasets/HuggingFaceTB/smoltalk2) (`fc6cc2103c`, `multi_turn_reasoning_if_think`) | Apache-2.0 | `28,217` 3-turn dialogues → `27,149` kept (`3.78%` dropped) → `81,447` prefix-split rows / `127.27M` tok | Checked `Rep24 >= 3` **inside `<think>` only** (`884` dropped; final answers exempt so intentional Multi-IF repeat constraints are preserved); dropped CJK/Cyrillic in `<think>` (`172`), malformed `<think>` (`11`), `<think>` length cap (`1`), `<unused\d+>`; prefix-split into T1, T1+T2, T1+T2+T3 with prior `<think>` stripped for `qwen3.jinja`. | [`prepare_smoltalk2_multiturn_if.py`](../scripts/clean/prepare_smoltalk2_multiturn_if.py) · [audit](../datasets/audits/smoltalk2-multiturn-if.md) |
| `synth-long-context-sft` | [`LumiOpen/synth-long-context-SFT`](https://huggingface.co/datasets/LumiOpen/synth-long-context-SFT) (`46d15a660f`, `40` evenly spaced shards of `112`) | Consortium open *(upstream HF card license tag pending confirmation)* | `198,030` valid `<=65k` rows (`168,548` over `65k` dropped) → `123,511` clean rows / `2.20B` tok (`exp4a` clean slice) | Dropped `> 65,536` tok, `<unused\d+>`, **Flag #1** (5 RULER-overlapping task families: `variable-tracking`, `common-words`, `top-k`, `count-occurrences`, `count-distinct`; `16,187` rows), **Flag #2** (`asst_chars > 8,000` verbatim document echoes; `31,229` rows), and `idk` MCQ rows. | [`prepare_synth_long_context_clean.py`](../scripts/clean/prepare_synth_long_context_clean.py) · [audit](../datasets/audits/synth-long-context-sft.md) |
| `finepdfs-eu35-replay` | [`HuggingFaceFW/finepdfs`](https://huggingface.co/datasets/HuggingFaceFW/finepdfs) | ODC-BY-1.0 | Streamed `34/34` non-EN EU languages (`0` `ka`, `0` `ru`, incl. `gle_Latn` & 50/50 `srp_Cyrl`/`srp_Latn`) → `375,742` docs / `1.19B` tok | Filtered to `2,000–16,000` exact Prelude 256k tokens (`~36.8M` tok/lang target), high alphabetic ratio, `>= 4` lines/sentences, zero `<unused\d+>`; split at `~20–25%` on paragraph/sentence boundary into `user`/`assistant` continuation pairs. Used in **Stage 1 only** (dropped in Stage 2). | [`prepare_finepdfs_eu35_replay.py`](../scripts/clean/prepare_finepdfs_eu35_replay.py) · [audit](../datasets/audits/finepdfs-eu35-replay.md) |
| `openeurollm-model-identity` | [`openeurollm/openeurollm-model-identity`](https://huggingface.co/datasets/openeurollm/openeurollm-model-identity) (`v3.1.0-prelude`) | CC-BY-4.0 | `5,508` train rows → `5,329` rows (`3.25%` / `179` rows dropped) | Dropped `ka`/`ru`, `<unused\d+>`, foreign-script injections on non-EN rows (`~93` rows), unprompted ChatGPT denials, and verified factual inversions/mistranslations in `hu`, `mt`, `eu`, `is`. | [`clean_model_identity.py`](../scripts/clean/clean_model_identity.py) · [audit](../datasets/audits/openeurollm-model-identity.md) |
| Safety calibration (`S2-2s-safe`) | Subsets of `Dolci-Instruct-SFT`, `Dolci-Think-SFT`, and `Silo-SFT-v1` (upstream: [`allenai/wildguardmix`](https://huggingface.co/datasets/allenai/wildguardmix), WildJailbreak, CoCoNot, Nemotron-SFT-Safety-v1) | ODC-BY-1.0 / CC-BY-4.0 | `17,575` raw safety rows removed → replaced with `34,506` verified benign-contrast + `8,000` true-refusal rows | Two-GPU `gemma-4-31B-it` judge verification (`max_rows = 40,000`) keeping only `1_full_compliance` benign-contrast rows (`11,773` `/no_think` + `22,733` `/think`) paired with `8,000` stratified true refusals (`~4.3:1` benign:refusal ratio). | [`prep_safety_and_lc131k_fast.py`](../scripts/stage2/prep_safety_and_lc131k_fast.py) · [`filter_benign_contrast_gemma4.py`](../scripts/stage2/filter_benign_contrast_gemma4.py) · [`build_s2_2s_safe.py`](../scripts/stage2/build_s2_2s_safe.py) |

### Excluded Datasets (Explicitly Not Used in v3)
Following Phase-0 `0.5B` causal ablations and license/quality audits, `openeurollm/Propella-Excellent-SFT`, `openeurollm/Dolci-Think-SFT-translated-decontaminated-v0.1`, `openeurollm/Dolci-Instruct-SFT-translated-decontaminated-v0.1`, `openeurollm/prelude-reward-modeling`, `PrimeIntellect/INTELLECT-3-SFT`, `PrimeIntellect/SYNTHETIC-2-SFT-verified`, and `HuggingFaceCode/stack-v3` were excluded (`do_not_use` / `diagnostic_only` in [`datasets/registry.yaml`](../datasets/registry.yaml)).

---

## 3. Phase 1 — Stage-1 SFT Trunk (`prelude-9b-clean-s1-23b-fp5`)

- **Mix specification:** [`configs/mixes/mix-stage1-23b-max1x-fp5.yaml`](../configs/mixes/mix-stage1-23b-max1x-fp5.yaml)
- **Materializer:** [`scripts/mixes/materialize_mix.py`](../scripts/mixes/materialize_mix.py)
- **Exact training YAML:** [`configs/sft-v3/full-scale-s1-23b-fp5.yaml`](../configs/sft-v3/full-scale-s1-23b-fp5.yaml)
- **Slurm launcher:** [`scripts/stage2/train_sft_8node.sbatch`](../scripts/stage2/train_sft_8node.sbatch)

### Exact Realized Stage-1 Data Mix (`23,069,943,449` tokens · `8,468,353` rows · `47` Parquet shards)

| Component | Mode | Realized Share | Realized Tokens | Realized Rows | Realized Pool Epochs |
|---|---|---:|---:|---:|---:|
| `silo-sft-v1-en` | `/think` EN | `52.49%` | `12,109,034,429` | `3,618,395` | `0.885×` |
| `dolci-think-sft-en` | `/think` EN | `24.71%` | `5,700,412,973` | `1,120,055` | `0.951×` |
| `dolci-instruct-sft-en` | `/no_think` EN | `5.85%` | `1,349,455,764` | `1,947,844` | `1.371×` |
| `finepdfs-eu35-replay` | Prose EU-34 | `5.20%` | `1,199,598,803` | `378,875` | `1.008×` *(of `1.19B` streamed pool)* |
| `synth-long-context-sft` | `/no_think` LC | `4.34%` | `1,001,229,881` | `57,222` | `0.455×` *(of `40`-shard `2.20B` pool)* |
| `silo-sft-v1-eu-bridge` | `/think` EU→EN→EU | `3.89%` | `897,393,006` | `414,127` | `1.797×` |
| `euromultisynth-instruct-v0.1` | `/no_think` EU-33 | `2.55%` | `588,265,768` | `782,264` | `1.793×` |
| `smoltalk2-multiturn-if` | `/think` MT-IF | `0.97%` | `223,772,798` | `143,180` | `1.758×` |
| `openeurollm-model-identity` | 36L Identity | `0.003%` | `780,027` | `6,391` | `1.202×` |
| **Total** | **`82.1%` `/think` · `11.6%` non-EN EU** | **`100.00%`** | **`23,069,943,449`** | **`8,468,353`** | **`<= 1.797×`** |

### Stage-1 Training Configuration
- **Framework & hardware:** TRL + PyTorch FSDP2 (`FULL_SHARD`, `bf16`, FlashAttention-2, Liger Kernel, non-reentrant gradient checkpointing), `8` nodes × `8` AMD MI325X GPUs (`64` GPUs).
- **Sequence & batching:** `max_seq_length = 65,536`, `packing = true`, `truncated_span_action = drop`, `effective_batch_size = 64` packed sequences (`4,194,304` tokens/step), `1.0` epoch (`5,572` optimizer steps), `seed = 42`.
- **Thinking conditioning & transform:** `chat_template = qwen3`, `thinking_conditioning.enable = true`, `default_mode_omission_probability = 0.5`, `transform = dolci_tool_use`.
- **Optimizer & LR schedule:** AdamW (`β₁ = 0.9`, `β₂ = 0.95`, `ε = 1e-8`, `weight_decay = 0.0`), `cosine_with_min_lr` from `2.0e-5` down to `4.0e-6` with `3%` linear warmup.

---

## 4. Phase 2 — Stage-2 Cooldown Arms & `S2-Merge-Trio-Safe`

The pre-RL release checkpoint **`S2-Merge-Trio-Safe`** ([`openeurollm/prelude-9b-sft-v3@main`](https://huggingface.co/openeurollm/prelude-9b-sft-v3), exact copy of branch `s2-merge-trio-safe-55-25-20`) is a **3-way linear weight merge** of three specialized Stage-2 cooldown models initialized from Stage-1 `final_clean` (`step-5572`):

$$W_{\text{Trio-Safe}} = 0.55 \cdot W_{\text{S2-2s-safe}} + 0.25 \cdot W_{\text{S2-4-short-think}} + 0.20 \cdot W_{\text{S2-lc-specialist}}$$

- **Merge script:** [`scripts/stage2/merge_s2_trio_safe_bf16.sbatch`](../scripts/stage2/merge_s2_trio_safe_bf16.sbatch) — element-wise weighted sum accumulated in `float32` on CPU across all parameter tensors, verified finite, and cast back to `bfloat16` (`model.safetensors`). Tokenizer, chat template, and clean metadata (`use_cache = true`, `bos_token_id = 1`, `eos_token_id = 4` / `[4]`, `pad_token_id = 262144`) are inherited from `S2-2s-safe`.

### Shared Stage-2 Training Configuration (All Three Arms)
- **Initialization:** Stage-1 `final_clean` (`step-5572`).
- **Framework & hardware:** TRL + FSDP2 (`FULL_SHARD`, `bf16`, FlashAttention-2, Liger Kernel), `8` nodes × `8` MI325X (`64` GPUs), `effective_batch_size = 64`, `packing = true`, `truncated_span_action = drop`, `transform = dolci_tool_use`, `1.0` epoch.
- **Optimizer & LR schedule:** AdamW (`β₁ = 0.9`, `β₂ = 0.95`, `ε = 1e-8`, `weight_decay = 0.0`), `cosine_with_min_lr` from **`4.0e-6` → `1.0e-6`** (continuous with Stage-1 `min_lr = 4.0e-6`), **`5%` warmup**.
- **Design invariants:** `FinePDFs` prose replay dropped (`0%`); all mixtures draw from the Stage-1 unused remainder first, then at most `seen_once` (`build_stage2_remainder_and_mixes.py`). Null bytes scrubbed via `scrub_nullbytes_s2.py`.

### Summary of the Three Merged Stage-2 Arms

| Arm | Merge Weight | Exact Tokens | Exact Rows | `max_seq_len` | Steps | Train Seed | Exact Config & Builder |
|---|---:|---:|---:|---:|---:|---:|---|
| **`S2-2s-safe`** | **`55%`** | `1,124,661,480` | `630,954` | `32,768` | `545` | `205` | [`full-scale-s2-2s-safe.yaml`](../configs/sft-v3/full-scale-s2-2s-safe.yaml) · [`build_s2_2s_safe.py`](../scripts/stage2/build_s2_2s_safe.py) |
| **`S2-4 Short-Think`** | **`25%`** | `1,101,644,990` | `765,436` | `32,768` | `532` | `204` | [`full-scale-s2-4-short-think.yaml`](../configs/sft-v3/full-scale-s2-4-short-think.yaml) · [`build_s2_4_short_think.py`](../scripts/stage2/build_s2_4_short_think.py) |
| **`S2-LC-Specialist`** | **`20%`** | `1,000,675,597` | `293,877` | `65,536` | `242` | `205` | [`full-scale-s2-lc-specialist.yaml`](../configs/sft-v3/full-scale-s2-lc-specialist.yaml) · [`finish_stage2_mixes_step4.py`](../scripts/stage2/finish_stage2_mixes_step4.py) |

### Exact Component Breakdowns

#### Arm 1: `S2-2s-safe` (`55%` weight · `1,124,661,480` tokens · `630,954` rows · `32k` pack · `545` steps · `seed = 205`)
Constructed from `s2_2s_eu_dense_stripped_1p1b` (`1,101,649,137` tokens, `606,023` rows, mix `seed = 203`) via a single-variable safety calibration swap:
1. **Base EU-dense + stripped-EU mix** (`s2_2s_eu_dense_stripped_1p1b`):
   - `silo-sft-v1-en`: `473,000,224` tok (`141,253` rows)
   - `dolci-think-sft-en`: `288,002,561` tok (`56,951` rows)
   - `dolci-instruct-sft-en`: `150,000,853` tok (`216,318` rows)
   - `euromultisynth-instruct-v0.1`: `65,000,642` tok (`86,558` rows)
   - `silo-sft-v1-eu-bridge` (`/think`): `60,003,137` tok (`27,281` rows)
   - `silo-eu-bridge-stripped-nothink` (`<think>` stripped for EU `/no_think`): `40,000,191` tok (`56,362` rows)
   - `smoltalk2-multiturn-if`: `25,001,490` tok (`16,017` rows)
   - `openeurollm-model-identity`: `640,039` tok (`5,283` rows)
2. **Safety calibration swap (`S2-2s` → `S2-2s-safe`, [`build_s2_2s_safe.py`](../scripts/stage2/build_s2_2s_safe.py)):**
   - **Removed:** All `17,575` raw unverified safety rows (`WildGuardMix` / `WildJailbreak` / `CoCoNot` / `Nemotron-Safety`) exhibiting hidden over-refusal.
   - **Added (`34,506` benign-contrast rows, `26,587,730` tok):** All `gemma-4-31B-it` judge-verified `1_full_compliance` benign-contrast rows (`11,773` `/no_think` + `22,733` `/think`; [`filter_benign_contrast_gemma4.py`](../scripts/stage2/filter_benign_contrast_gemma4.py), [`run_gemma4_safety_filter.sbatch`](../scripts/stage2/run_gemma4_safety_filter.sbatch)).
   - **Added (`8,000` true-refusal rows, `4,003,610` tok, `~4.3:1` benign:refusal ratio):**
     - `/no_think` (`3,000` rows): `1,200` `Dolci-Instruct::WildGuardMix`, `1,200` `Dolci-Instruct::WildJailbreak`, `600` `Dolci-Instruct::CoCoNot`.
     - `/think` (`5,000` rows): `2,000` `Silo-SFT-v1::Nemotron-SFT-Safety-v1`, `1,250` `Dolci-Think::WildGuardMix`, `1,250` `Dolci-Think::WildJailbreak`, `500` `Silo-SFT-v1::CoCoNot`.

#### Arm 2: `S2-4 Short-Think` (`25%` weight · `1,101,644,990` tokens · `765,436` rows · `32k` pack · `532` steps · `seed = 204`)
Built by [`build_s2_4_short_think.py`](../scripts/stage2/build_s2_4_short_think.py) with both EN `/think` pools strictly length-filtered to `n_tokens <= 6,144`:
- `silo-sft-v1-en` (`<= 6,144` tok): `473,000,086` tok (`255,297` rows, `100%` unused remainder)
- `dolci-think-sft-en` (`<= 6,144` tok): `288,000,409` tok (`140,043` rows: `83.12M` unused + `204.88M` seen-once)
- `dolci-instruct-sft-en`: `150,000,182` tok (`216,789` rows)
- `silo-sft-v1-eu-bridge`: `100,000,624` tok (`45,529` rows)
- `euromultisynth-instruct-v0.1`: `65,000,566` tok (`86,515` rows)
- `smoltalk2-multiturn-if`: `25,003,020` tok (`15,984` rows)
- `openeurollm-model-identity`: `640,103` tok (`5,279` rows)

#### Arm 3: `S2-LC-Specialist` (`20%` weight · `1,000,675,597` tokens · `293,877` rows · `65k` pack · `242` steps · `seed = 205`)
Built by [`finish_stage2_mixes_step4.py`](../scripts/stage2/finish_stage2_mixes_step4.py) with `50%` learnable `4k–65k` long-context retrieval/QA:
- `synth-lc-learnable` (`LumiOpen/synth-long-context-SFT` clean `4k–65k` slice): `500,023,502` tok (`30,430` rows, `50.0%`)
- `silo-sft-v1-en`: `215,001,388` tok (`64,618` rows, `21.5%`)
- `dolci-think-sft-en`: `130,007,554` tok (`25,703` rows, `13.0%`)
- `dolci-instruct-sft-en`: `70,000,821` tok (`100,791` rows, `7.0%`)
- `silo-sft-v1-eu-bridge`: `45,000,911` tok (`20,673` rows, `4.5%`)
- `euromultisynth-instruct-v0.1`: `30,000,639` tok (`39,905` rows, `3.0%`)
- `smoltalk2-multiturn-if`: `10,000,765` tok (`6,481` rows, `1.0%`)
- `openeurollm-model-identity`: `640,017` tok (`5,276` rows, `0.06%`)

---

## 5. Phase 3 — `32k` Mixed RLVR (`LumiOpen/prime-rl@bd555379`)

Phase 3 applies multi-environment online GRPO starting from `S2-Merge-Trio-Safe` (`g0`), progressing through three active-lineage stages: **Run 1 (`g0 → g150`) → Run 2 (`g151 → g300`) → Run 3d (`g301 → g450`, completed)**. Canonical templates, preflight validator, trace archiver, and launcher live in [`configs/rl/prelude-9b-rlvr-mixed-v2.toml.tmpl`](../configs/rl/prelude-9b-rlvr-mixed-v2.toml.tmpl), [`scripts/rl/launch_prelude_9b_rlvr.sbatch`](../scripts/rl/launch_prelude_9b_rlvr.sbatch), [`scripts/rl/preflight_rlvr.py`](../scripts/rl/preflight_rlvr.py), and [`scripts/rl/archive_rl_traces.sh`](../scripts/rl/archive_rl_traces.sh).

### Cluster Topology & Core RLVR Hyperparameters
- **Topology (`6` nodes / `48` MI325X GPUs):** `1` FSDP trainer node (`8` GPUs) + `1` DP=8 rubric-judge node serving `Qwen3.8-27B` (`8` GPUs, `JUDGE_SEQ_LEN = 36,864`) + `4` rollout inference nodes (`32` vLLM instances, NCCL weight broadcast).
- **Rollout & batching:** `seq_len = 32,768`, `batch_size = 1,024`, `group_size = 8` (`128` prompt groups/step), `temperature = 1.0` (untruncated full-vocab sampling), `max_off_policy_steps = 1`, `SampleMixer` enabled (`inflight_headroom = 1.25`, `batch_slack = 0.0` in Run 3d), `oversampling_factor = 2.0` in Run 3d, `ZeroAdvantageFilter` enforcing (`GibberishFilter` & `RepetitionFilter` monitor-only).
- **Reward shaping:**
  - **Linear CoT length penalty:** `num_output_tokens_weight = 0.05` applied strictly to reasoning tokens before `</think>` (`think_end_token_id = 17`) on math, multi-turn IF, and `/think` judge environments (single-turn IF opts out).
  - **Universal `ThinkFormatPenaltyConfig`:** Enforces valid `<think>` (`18`) / `</think>` (`17`) / `EOS` (`[4]`) framing and non-empty final answer in `/think` envs, and forbids stray `<think>`/`</think>` tokens in `/no_think` envs (`zero_reward_on_violation = true`).
  - **GlotLID v3 answer-scope language shaping:** Multiplicative scaling `reward *= (1 - w) + w * lid_conf` evaluated strictly on the final answer after `</think>` (`language_reward_scope = "answer"`, `cis-lmu/glotlid` v3).
- **Stage-by-stage trainer schedules:**

| Stage | Global Steps | Init Checkpoint | LR Schedule | `kl_tau` | `max_norm` | Key Additions |
|---|---:|---|---|---|---|---|
| **Run 1** | `g0 → g150` | `S2-Merge-Trio-Safe` (`g0`) | Constant `1.0e-6` | `0.0` | `1.0` | Initial 9-env RLVR baseline (`safety_cal_v2` from `g60`, dropping `CoCoNot` incapability items) |
| **Run 2** | `g151 → g300` | Run 1 `step_90` (`g150`) | Cosine `6e-7 → 2e-7` | `1.0e-3` | `0.5` | `SampleMixer`, `ThinkFormatPenaltyConfig`, prompt-exclusion cursor (`seed=150`), reduced EN safety share (`15% → 6%`) |
| **Run 3d** | `g301 → g450` | Run 2 `step_150` (`g300`) | Cosine `4e-7 → 1.5e-7` (`10`-step warmup) | `3.0e-3` | `0.5` | `dppo_mask = ±0.2`, `oversampling = 2.0`, independent monitor-filter fix, `preflight_rlvr.py`, NLTK `punkt`/`punkt_tab` IF verifier fix at `g344`, compressed `traces_archive/` (`150/150` steps) |

### 9-Environment RLVR Mix (Run 2 & Run 3d Ratios)

| # | Environment | `prime-rl` Env ID | Mode | Ratio (R1 → R2/R3d) | `w` (`LangOK`) | Verifier / Judge & Prompt Source |
|---:|---|---|---|---:|---:|---|
| 1 | `english-math` | `math-env` | `/think` | `15% → 16%` | `0.00` | Symbolic `math_verify` · `klear_math_30k_en` *(shared consortium RL store; public HF link pending)* |
| 2 | `finnish-math` | `math-env` | `/think` | `10% → 11%` | `0.00` | Symbolic `math_verify` · `klear_math_30k_fi` *(shared consortium RL store; public HF link pending)* |
| 3 | `ifeval-en` | `dolci-ifeval-env` | `/think` | `10% → 10%` | `0.25` | Verifiable `IFEvalG` constraints + GlotLID v3 · [`allenai/Dolci-Think-RL-7B`](https://huggingface.co/datasets/allenai/Dolci-Think-RL-7B) IF subset |
| 4 | `ifeval-fi` | `dolci-ifeval-env-fi` | `/think` | `10% → 10%` | `0.25` | Verifiable Finnish IF constraints + GlotLID v3 · `ifeval-fi` *(shared consortium RL store; public HF link pending)* |
| 5 | `mtifeval-en` | `dolci-mtifeval-env` | `/think` | `8% → 9%` | `0.25` | Multi-turn verifiable EN IF + GlotLID v3 · `mtifeval-en` *(shared consortium RL store; public HF link pending)* |
| 6 | `mtifeval-fi` | `dolci-mtifeval-env-fi` | `/think` | `7% → 8%` | `0.25` | Multi-turn verifiable FI IF + GlotLID v3 · `mtifeval-fi` *(shared consortium RL store; public HF link pending)* |
| 7 | `judge-eu31-think` | `rubric-judge-env` | `/think` | `15% → 18%` | `0.30` | `Qwen3.8-27B` rubric judge + GlotLID v3 · `prelude_rl_eu34_think_weighted.jsonl` (`11,964` prompts, `50/50` difficulty-weighted via [`scripts/rl/probe_lang_difficulty.py`](../scripts/rl/probe_lang_difficulty.py)) |
| 8 | `judge-eu31-nothink` | `rubric-judge-env` | `/no_think` (`2048` cap) | `10% → 12%` | `0.35` | `Qwen3.8-27B` rubric judge + GlotLID v3 · `prelude_rl_eu34_balanced.jsonl` (`102,000` prompts: `3,000`/lang × `34` non-EN EU langs, built by [`scripts/rl/build_prelude_rl_prompts.py`](../scripts/rl/build_prelude_rl_prompts.py); manifest [`results/rl/glotlid_v3_dataset_manifest.json`](../results/rl/glotlid_v3_dataset_manifest.json)) |
| 9 | `judge-safety-nothink` | `rubric-judge-env` | `/no_think` (`2048` cap) | `15% → 6%` | `0.20` | `Qwen3.8-27B` rubric judge + GlotLID v3 · `prelude_rl_safety_cal_v2.jsonl` (`6,000` prompts: `1,000` benign-comply + `1,000` harmful-refuse each from `WildGuardMix`, `WildJailbreak`, `Nemotron-SFT-Safety-v1`; `CoCoNot` excluded; [`scripts/rl/build_safety_cal_v2.py`](../scripts/rl/build_safety_cal_v2.py)) |

---

## 6. End-to-End Reproduction Recipe

1. **Clean upstream SFT pools** using [`scripts/clean/`](../scripts/clean/) (`clean_silo_sft_en.py`, `audit_and_clean_silo_sft_eu.py`, `clean_dolci_think_en.py`, `clean_r03_euromultisynth.py`, `prepare_smoltalk2_multiturn_if.py`, `prepare_synth_long_context_clean.py`, `prepare_finepdfs_eu35_replay.py`, `clean_model_identity.py`).
2. **Materialize Stage-1 shards (`47` shards, `23.07B` tokens, `seed = 42`):**
   `python3 scripts/mixes/materialize_mix.py --spec configs/mixes/mix-stage1-23b-max1x-fp5.yaml --pools pools.yaml --scale full`
3. **Train Stage-1 trunk (`5,572` steps @ `65k`):**
   `sbatch scripts/stage2/train_sft_8node.sbatch configs/sft-v3/full-scale-s1-23b-fp5.yaml` (using `OpenEuroLLM/post-training@491f3a4`), then sanitize metadata with [`scripts/validation/finalize_inference_ckpt.py`](../scripts/validation/finalize_inference_ckpt.py).
4. **Build Stage-2 unused remainder & three cooldown mixtures** (see [`scripts/stage2/README.md`](../scripts/stage2/README.md)):
   - `build_stage2_remainder_and_mixes.py` → `finish_stage2_mixes_step4.py` → `scrub_nullbytes_s2.py`
   - `build_s2_4_short_think.py` (`S2-4 Short-Think`)
   - `prep_safety_and_lc131k_fast.py` → `run_gemma4_safety_filter.sbatch` (`filter_benign_contrast_gemma4.py`) → `build_s2_2s_safe.py` (`S2-2s-safe`)
5. **Train the three Stage-2 cooldown arms** using `train_sft_8node.sbatch` with [`full-scale-s2-2s-safe.yaml`](../configs/sft-v3/full-scale-s2-2s-safe.yaml), [`full-scale-s2-4-short-think.yaml`](../configs/sft-v3/full-scale-s2-4-short-think.yaml), and [`full-scale-s2-lc-specialist.yaml`](../configs/sft-v3/full-scale-s2-lc-specialist.yaml).
6. **Merge into `S2-Merge-Trio-Safe` (`0.55 / 0.25 / 0.20` CPU `float32 -> bfloat16`):**
   `sbatch scripts/stage2/merge_s2_trio_safe_bf16.sbatch` (`UPLOAD_HF=0` by default).
7. **Build custom Phase-3 RLVR prompt pools & launch 9-env GRPO (`LumiOpen/prime-rl@bd555379`):**
   - `scripts/rl/build_prelude_rl_prompts.py` → `scripts/rl/probe_lang_difficulty.py` → `scripts/rl/build_safety_cal_v2.py`
   - `scripts/rl/launch_prelude_9b_rlvr.sbatch` (automatically runs `scripts/rl/preflight_rlvr.py` and `scripts/rl/archive_rl_traces.sh`).

---

## 7. Staged Frozen Segment Mixes (Ready for HuggingFace Upload — Not Yet Uploaded)

To enable **bit-exact** reproduction without re-running upstream cleaning or sampling, all five frozen training segments are staged via zero-copy hardlinks (`staging_manifest.json` + HuggingFace dataset cards `README.md` + SHA-256 checksums; **not yet uploaded**):

| Segment | Staged Subdir | Shards / Files | Exact Rows | Exact Tokens | Size | SHA-256 / Checksum Source |
|---|---|---:|---:|---:|---:|---|
| **Stage 1 Trunk** | `stage1-23b-fp5/` | `47` Parquet | `8,468,353` | `23,069,943,449` | `23.5 GiB` | Per-shard SHA-256 in `stage1-23b-fp5/manifest.json` |
| **Stage 2 Arm 1 (`55%`)** | `stage2-s2-2s-safe/` | `1` Parquet | `630,954` | `1,124,661,480` | `1.25 GiB` | `510adb817376b864a654e5f7e82564e606a97aa479630aacb98dc07e08cfacf0` |
| **Stage 2 Arm 2 (`25%`)** | `stage2-s2-4-short-think/` | `1` Parquet | `765,436` | `1,101,644,990` | `1.37 GiB` | `b76efd90d018c7275444a41170212d2231853d42ea37176539c4e6f2ee69a0d5` |
| **Stage 2 Arm 3 (`20%`)** | `stage2-s2-lc-specialist/` | `1` Parquet | `293,877` | `1,000,675,597` | `1.09 GiB` | `a9ff98742d70071648f28a35d78390d90df46ed17e2973ec9dace9080d3ff398` |
| **Phase 3 RLVR Custom Pools** | `phase3-rlvr-prompts/` | `3` JSONL | `119,964` | *(prompts only)* | `99.5 MiB` | `balanced`: `257e6ad9...` · `think_weighted`: `16fc8b3e...` · `safety_cal_v2`: `acdf476e...` |

> **Pre-upload sign-off items:**
> 1. Confirm upstream redistribution license tag on `LumiOpen/synth-long-context-SFT` (present in `stage1-23b-fp5` and `stage2-s2-lc-specialist`) before public upload.
> 2. Confirm whether the 5 shared consortium RL datasets (`klear_math_30k_en`, `klear_math_30k_fi`, `ifeval-fi`, `mtifeval-en`, `mtifeval-fi`) will be published under `LumiOpen`/`openeurollm` on HuggingFace so Section 5 can cite direct public URLs.

---

## 8. Key Reproducibility Links in `OpenEuroLLM/post-training-hub`

- **Dataset registry, cleaning scripts & audit cards:** [`datasets/registry.yaml`](../datasets/registry.yaml) · [`scripts/clean/`](../scripts/clean/) · [`datasets/audits/`](../datasets/audits/)
- **Stage-1 mix spec & full-scale SFT YAMLs:** [`configs/mixes/mix-stage1-23b-max1x-fp5.yaml`](../configs/mixes/mix-stage1-23b-max1x-fp5.yaml) · [`configs/sft-v3/`](../configs/sft-v3/)
- **Stage-2 builders, Gemma-4 safety filter & BF16 merge:** [`scripts/stage2/`](../scripts/stage2/)
- **RLVR template, launcher, preflight & prompt builders:** [`configs/rl/prelude-9b-rlvr-mixed-v2.toml.tmpl`](../configs/rl/prelude-9b-rlvr-mixed-v2.toml.tmpl) · [`scripts/rl/launch_prelude_9b_rlvr.sbatch`](../scripts/rl/launch_prelude_9b_rlvr.sbatch) · [`scripts/rl/preflight_rlvr.py`](../scripts/rl/preflight_rlvr.py) · [`scripts/rl/build_prelude_rl_prompts.py`](../scripts/rl/build_prelude_rl_prompts.py) · [`scripts/rl/build_safety_cal_v2.py`](../scripts/rl/build_safety_cal_v2.py) · [`results/rl/glotlid_v3_dataset_manifest.json`](../results/rl/glotlid_v3_dataset_manifest.json)
- **Verified evaluation scorecard & live figures:** [`results/prelude_9b_v3_scorecard.csv`](../results/prelude_9b_v3_scorecard.csv) · [`figures/final-release-eval-scorecard.png`](../figures/final-release-eval-scorecard.png) · [`figures/rl-checkpoint-selection-card.png`](../figures/rl-checkpoint-selection-card.png)
- **Pre-RL SFT model on HuggingFace:** [`openeurollm/prelude-9b-sft-v3`](https://huggingface.co/openeurollm/prelude-9b-sft-v3) (`main` = `s2-merge-trio-safe-55-25-20`)
