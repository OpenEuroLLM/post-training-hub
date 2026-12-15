# Prelude 9B v3 Post-Training — Technical Report & Reproducibility Reference

This document compiles the verified data mixes, executed cleaning and filtering transformations, pinned code/config records, training hyperparameters, CPU BF16 model-merging parameters, Phase-3 RLVR executed schedules, and staged frozen segment manifests for **Prelude 9B v3** ([`openeurollm/prelude-9b-sft-v3`](https://huggingface.co/openeurollm/prelude-9b-sft-v3), pre-RL checkpoint `S2-Merge-Trio-Safe` on `main` / branch `s2-merge-trio-safe-55-25-20`, plus its Phase-3 RLVR continuation).

All numbers and historical caveats below have been reconciled against retained manifests, executed TOML/YAML configs, trainer completion logs, and the December 15, 2026 independent reproducibility and licensing audit.

> **Provenance & Licensing Scope:** Phase-1 and Phase-2 data selection excluded `openeurollm/Propella-Excellent-SFT`, `PrimeIntellect/INTELLECT-3-SFT`, `PrimeIntellect/SYNTHETIC-2-SFT-verified`, and `HuggingFaceCode/stack-v3`, and targets all **35 OpenEuroLLM release languages** (34 European languages + English; Georgian `ka` and Russian `ru` excluded; raw Stage-1 metadata contains `37` language tags because `nb`/`nn` coexist with `no`). Assistant responses in `LumiOpen/Silo-SFT-v1` were regenerated with non-Llama teachers, **but** nested upstream prompt pools (`HuggingFaceTB/smoltalk`, `nvidia/OpenMathInstruct-2`, `allenai/tulu-3-sft-mixture`, `mlabonne/open-perfectblend`) retain prompts whose deeper subset-level provenance is not resolved in the flattened source column; we therefore do **not** make a categorical "zero-Llama prompt provenance" claim.

---

## 1. Pinned Code, Executed Configs & Auxiliary Models

| Artifact | Repository / Identifier | Exact Revision / Config Record | Role |
|---|---|---|---|
| **Base model** | Prelude 9B 256k post-anneal (`Qwen3ForCausalLM`, `rope_theta = 20,000,000`) | `prelude-base-clean-meta` (`bos=1`, `eos=2` → `[4]` in SFT, `model_vocab_size = 262,145` [`262,144` SentencePiece pieces + pad slot `262144`], Qwen3 `<think>`/`</think>` tokens `18`/`17`) | Stage-1 initialization |
| **SFT trainer** | [`OpenEuroLLM/post-training`](https://github.com/OpenEuroLLM/post-training) | `491f3a402f610a92889f396e8c5dac6115e4a5ce` (`primus_v26.1.sif`, Python 3.10 + `tw_v261.env`) | Stage-1 & Stage-2 TRL + FSDP2 SFT |
| **RLVR framework** | [`LumiOpen/prime-rl`](https://github.com/LumiOpen/prime-rl) (`prelude` branch) | `bd555379e81a793870e87e2dfaff4bba43da90fc` (`primus_v26.2_moefix.sif`, Python 3.12; NLTK `punkt`/`punkt_tab` verifier resources fixed live at `g344`) | Phase-3 online GRPO + `SampleMixer` |
| **Executed SFT & RL configs** | [`configs/sft-v3/`](../configs/sft-v3/) · [`configs/rl/executed/`](../configs/rl/executed/) | Exact SFT YAMLs, [`full-scale-prep-manifest.yaml`](../configs/sft-v3/full-scale-prep-manifest.yaml), and sanitized Run 1 (`j66852`), Run 2 (`j67029`), Run 3d (`j67615`) TOMLs | Stage-by-stage provenance lock |
| **Safety verifier (Stage 2)** | `gemma-4-31B-it` (local vLLM serving) | `gemma-4-31B-it` (`--reasoning-parser gemma4`) | `1_full_compliance` benign-contrast verification (`S2-2s-safe`) |
| **Rubric judge (Phase 3 RL)** | `Qwen3.8-27B` (Apache-2.0, local DP=8 vLLM) | `Qwen3.8-27B` (`JUDGE_SEQ_LEN = 36,864`) | `rubric-judge-env` scoring |
| **Language ID (Phase 3 RL)** | [`cis-lmu/glotlid`](https://huggingface.co/cis-lmu/glotlid) | `model_v3.bin` (GlotLID v3) | Dual-LID prompt verification & answer-scope `LangOK` shaping |
| **Pre-RL SFT release** | [`openeurollm/prelude-9b-sft-v3`](https://huggingface.co/openeurollm/prelude-9b-sft-v3) | `main` (`s2-merge-trio-safe-55-25-20`) | `S2-Merge-Trio-Safe` (`g0`) |

---

## 2. Upstream Datasets, Executed Cleaning Rules & Realized Filter Counts

Full-scale invocation arguments and pinned upstream revisions are recorded in [`configs/sft-v3/full-scale-prep-manifest.yaml`](../configs/sft-v3/full-scale-prep-manifest.yaml). Upstream license tags below reflect the current HuggingFace declarations audited on December 15, 2026 (see Section 7 for unresolved redistribution items).

| Registry ID | Upstream HuggingFace Repo (Audited SHA / Rev) | Upstream License / Terms | Input → Kept Pool (Drop %) | Actual Executed Filtering Rules | Script & Audit Card |
|---|---|---|---|---|---|
| `silo-sft-v1-en` | [`LumiOpen/Silo-SFT-v1`](https://huggingface.co/datasets/LumiOpen/Silo-SFT-v1) (`0ae61151b1`, local snapshot) | `CC-BY-SA-4.0` *(mixed component terms incl. CC-BY-SA-4.0, CC-BY-4.0, Apache-2.0, MIT, BSD)* | `4,176,220` EN rows → `4,087,010` rows / `13.68B` stored tok (`2.14%` / `89,210` dropped) | Executed **`clean_silo_sft_en_norep24.py` (no Rep24 rejection)** after causal ablation showed Rep24 hurt code/math. Joined `prompt_id -> source` to drop `PrimeIntellect/SYNTHETIC-2-SFT-verified` (`22,211`), `INTELLECT-3-SFT`, `stack-v3`; dropped non-code CJK/Kana/Hangul (`31,911`) & Cyrillic (`30,195`), raw prompt wrappers (`4,091`), malformed `<think>` (`1,342`), `<unused\d+>`, and `<think> > 12k` words / `48k` chars (`49`). | [`clean_silo_sft_en_norep24.py`](../scripts/clean/clean_silo_sft_en_norep24.py) · [audit](../datasets/audits/silo-sft-v1-en.md) |
| `silo-sft-v1-eu-bridge` | [`LumiOpen/Silo-SFT-v1`](https://huggingface.co/datasets/LumiOpen/Silo-SFT-v1) (`0ae61151b1`, local snapshot) | `CC-BY-SA-4.0` *(mixed component terms)* | `296,889` EU-34 rows → `230,144` rows / `499.36M` stored tok (`22.48%` dropped) | Isolated strictly `34` non-EN EU release languages; same license exclusions; dropped non-English `<think>` (`20,218`), alien scripts outside code/URLs (Arabic `17,722`, Cyrillic outside `bg/mk/sr/uk` `11,931`, CJK `8,454`, Greek outside `el` `8,277`), answers slipped to English (`12,314`), `Rep24 >= 3`, and runaway `<think>`. *(In `S2-2s-safe`, a `40M`-tok non-STEM slice also stripped `<think>` for `/no_think`.)* | [`audit_and_clean_silo_sft_eu.py`](../scripts/clean/audit_and_clean_silo_sft_eu.py) · [audit](../datasets/audits/silo-sft-v1-eu-bridge.md) |
| `dolci-think-sft-en` | [`allenai/Dolci-Think-SFT`](https://huggingface.co/datasets/allenai/Dolci-Think-SFT) (`7668c638cc`, all `156` shards, `6.5B` target) | `ODC-BY-1.0` *(database; plus component terms incl. CoCoNot — see Sec. 7)* | `2,253,684` rows → `1,177,935` rows / `5.99B` stored tok (`47.73%` dropped) | Strict-EN filter: dropped `Aya`/multilingual (`97,156`), CJK/Kana/Hangul (`413,165`) & Cyrillic (`44,931`), `synthetic-2` (`104,548`), `think_too_long` (`334,887`), `Rep24 >= 3` (`68,135`), raw wrappers, and `<unused\d+>`. | [`clean_dolci_think_en.py`](../scripts/clean/clean_dolci_think_en.py) · [audit](../datasets/audits/dolci-think-sft-en.md) |
| `dolci-instruct-sft-en` + `euromultisynth-instruct-v0.1` | [`allenai/Dolci-Instruct-SFT`](https://huggingface.co/datasets/allenai/Dolci-Instruct-SFT) (`bd3c8f3a9b`) + [`openeurollm/EuroMultiSynth-Instruct-decontaminated-v0.1`](https://huggingface.co/datasets/openeurollm/EuroMultiSynth-Instruct-decontaminated-v0.1) (`8c91af8518`) *(via `r03` base pool)* | `ODC-BY-1.0` / `Apache-2.0` *(plus component terms incl. CoCoNot)* | `1,936,222` rows (`1.41B` tok) → `1,857,849` balanced rows / `1.31B` stored tok (`47,762` dropped pre-balance) | Strict-EN Dolci (`Aya` dropped; `984.24M` eligible EN tokens) + mandatory `transform: dolci_tool_use`. On EuroMultiSynth: dropped `ka` (`13,830`) & `ru`, quarantined Irish `ga` (`13,830`), dropped `<unused\d+>` (`6`), and applied per-language Unicode script whitelists, yielding **33 uniform clean EU languages**. | [`clean_r03_euromultisynth.py`](../scripts/clean/clean_r03_euromultisynth.py) · [dolci audit](../datasets/audits/dolci-instruct-sft-en.md) · [euro audit](../datasets/audits/euromultisynth-instruct-v0.1.md) |
| `smoltalk2-multiturn-if` | [`HuggingFaceTB/smoltalk2`](https://huggingface.co/datasets/HuggingFaceTB/smoltalk2) (`fc6cc2103c`, `multi_turn_reasoning_if_think`, target `999,999,999`) | `Apache-2.0` *(new IF subset; preserve Tulu-3 prompt provenance)* | `28,217` 3-turn dialogues → `27,149` kept (`3.78%` dropped) → `81,447` prefix-split rows / `127.27M` stored tok | Checked `Rep24 >= 3` **inside `<think>` only** (`884` dropped; answers exempt to preserve Multi-IF repeat constraints); dropped CJK/Cyrillic in `<think>` (`172`), malformed `<think>` (`11`), `<think>` cap (`1`), `<unused\d+>`; prefix-split into T1, T1+T2, T1+T2+T3 with prior `<think>` stripped. | [`prepare_smoltalk2_multiturn_if.py`](../scripts/clean/prepare_smoltalk2_multiturn_if.py) · [audit](../datasets/audits/smoltalk2-multiturn-if.md) |
| `synth-long-context-sft` | [`LumiOpen/synth-long-context-SFT`](https://huggingface.co/datasets/LumiOpen/synth-long-context-SFT) (content `46d15a660f`, license commit `0b781bb4a7`, `40/112` shards, `sample_frac=1.0`, `2.2B` target) | `Apache-2.0` *(recorded in `LICENSE` & `README.md` at `0b781bb4a7`, explicitly covering snapshot `46d15a660f`)* | `198,030` valid `<=65k` rows (`168,548` over `65k` dropped) → `123,511` clean rows / `2.20B` stored tok (`exp4a` slice) | Dropped `> 65,536` tok, `<unused\d+>`, **Flag #1** (5 RULER-overlapping task families: `variable-tracking`, `common-words`, `top-k`, `count-occurrences`, `count-distinct`; `16,187` rows), **Flag #2** (`asst_chars > 8,000` verbatim doc echoes; `31,229` rows), and `idk` MCQ rows. | [`prepare_synth_long_context_clean.py`](../scripts/clean/prepare_synth_long_context_clean.py) · [audit](../datasets/audits/synth-long-context-sft.md) |
| `finepdfs-eu35-replay` | [`HuggingFaceFW/finepdfs`](https://huggingface.co/datasets/HuggingFaceFW/finepdfs) (`220bac3acb`, `34` non-EN EU langs, `1.25B` target, `max_scan=80,000`) | `ODC-BY-1.0` *(database rights only; individual PDF content rights unresolved)* | Streamed `34/34` non-EN EU languages (`0` `ka`, `0` `ru`, incl. `gle_Latn` & 50/50 `srp_Cyrl`/`srp_Latn`) → `375,742` docs / `1.19B` stored tok | Applied `16,000`-char prefilter + `2,000–16,000` token filter (`~36.8M` tok/lang target; stored `n_tokens = content_tokens + 16`), high alphabetic ratio, `>= 4` lines/sentences, zero `<unused\d+>`; split `~20–25%` into continuation pairs. **Stage 1 only** (dropped in Stage 2). | [`prepare_finepdfs_eu35_replay.py`](../scripts/clean/prepare_finepdfs_eu35_replay.py) · [audit](../datasets/audits/finepdfs-eu35-replay.md) |
| `openeurollm-model-identity` | [`openeurollm/openeurollm-model-identity`](https://huggingface.co/datasets/openeurollm/openeurollm-model-identity) (`v3.1.0-prelude`, `2d47c6c973`) | `CC-BY-4.0` | `5,508` train rows → `5,329` rows (`3.25%` / `179` dropped) | Dropped `ka`/`ru`, `<unused\d+>`, foreign-script injections on non-EN rows (`87` rows), unprompted ChatGPT denials, and verified factual inversions/mistranslations in `hu`, `mt`, `eu`, `is`. | [`clean_model_identity.py`](../scripts/clean/clean_model_identity.py) · [audit](../datasets/audits/openeurollm-model-identity.md) |
| Safety calibration (`S2-2s-safe`) | Subsets of `Dolci-Instruct-SFT`, `Dolci-Think-SFT`, and `Silo-SFT-v1` (upstream: `wildguardmix`, `wildjailbreak`, `coconot`, `Nemotron-SFT-Safety-v1`) | Mixed (`ODC-BY-1.0` / `CC-BY-SA-4.0` / `CoCoNot` unresolved) | `17,575` raw safety rows removed → replaced with `34,506` verified benign-contrast + `8,000` true-refusal rows | Two-GPU `gemma-4-31B-it` judge verification (`max_rows = 40,000`) keeping `1_full_compliance` benign-contrast rows (`11,773` `/no_think` + `22,733` `/think`) paired with `8,000` stratified true refusals (`~4.3:1` benign:refusal ratio). | [`prep_safety_and_lc131k_fast.py`](../scripts/stage2/prep_safety_and_lc131k_fast.py) · [`filter_benign_contrast_gemma4.py`](../scripts/stage2/filter_benign_contrast_gemma4.py) · [`build_s2_2s_safe.py`](../scripts/stage2/build_s2_2s_safe.py) |

### Excluded Datasets (Explicitly Not Used in v3)
`openeurollm/Propella-Excellent-SFT`, `openeurollm/Dolci-Think-SFT-translated-decontaminated-v0.1`, `openeurollm/Dolci-Instruct-SFT-translated-decontaminated-v0.1`, `openeurollm/prelude-reward-modeling`, `PrimeIntellect/INTELLECT-3-SFT`, `PrimeIntellect/SYNTHETIC-2-SFT-verified`, and `HuggingFaceCode/stack-v3` (`do_not_use` / `diagnostic_only` in [`datasets/registry.yaml`](../datasets/registry.yaml)).

---

## 3. Phase 1 — Stage-1 SFT Trunk (`prelude-9b-clean-s1-23b-fp5`)

- **Mix specification & pool map:** [`configs/mixes/mix-stage1-23b-max1x-fp5.yaml`](../configs/mixes/mix-stage1-23b-max1x-fp5.yaml) · [`configs/sft-v3/tw_pools_full_scale.yaml`](../configs/sft-v3/tw_pools_full_scale.yaml) *(note: YAML header notes were pre-materialization estimates; realized figures below come from the executed shard manifest)*
- **Materializer:** [`scripts/mixes/materialize_mix.py`](../scripts/mixes/materialize_mix.py)
- **Exact training YAML & launcher:** [`configs/sft-v3/full-scale-s1-23b-fp5.yaml`](../configs/sft-v3/full-scale-s1-23b-fp5.yaml) · [`scripts/stage2/train_sft_8node.sbatch`](../scripts/stage2/train_sft_8node.sbatch)

### Exact Realized Stage-1 Data Mix (`8,468,353` rows · `47` Parquet shards)
- **Stored `n_tokens` sum:** `23,069,943,449` tokens (component-level token counts stored in Parquet metadata)
- **Actual trainer non-padding input tokens seen:** `23,084,975,604` tokens (after `qwen3.jinja` rendering, `dolci_tool_use` transform, and `65,536` packing)

| Component | Mode | Realized Share | Stored `n_tokens` Sum | Realized Rows | Realized Pool Epochs |
|---|---|---:|---:|---:|---:|
| `silo-sft-v1-en` | `/think` EN | `52.49%` | `12,109,034,429` | `3,618,395` | `0.885×` |
| `dolci-think-sft-en` | `/think` EN | `24.71%` | `5,700,412,973` | `1,120,055` | `0.951×` |
| `dolci-instruct-sft-en` | `/no_think` EN | `5.85%` | `1,349,455,764` | `1,947,844` | `1.371×` *(of `984.2M` eligible pool)* |
| `finepdfs-eu35-replay` | Prose EU-34 | `5.20%` | `1,199,598,803` | `378,875` | `1.008×` *(of `1.19B` streamed pool)* |
| `synth-long-context-sft` | `/no_think` LC | `4.34%` | `1,001,229,881` | `57,222` | `0.455×` *(of `40`-shard `2.20B` pool)* |
| `silo-sft-v1-eu-bridge` | `/think` EU→EN→EU | `3.89%` | `897,393,006` | `414,127` | `1.797×` |
| `euromultisynth-instruct-v0.1` | `/no_think` EU-33 | `2.55%` | `588,265,768` | `782,264` | `1.793×` |
| `smoltalk2-multiturn-if` | `/think` MT-IF | `0.97%` | `223,772,798` | `143,180` | `1.758×` |
| `openeurollm-model-identity` | 36L Identity | `0.003%` | `780,027` | `6,391` | `1.202×` |
| **Total** | **`82.1%` `/think` · `11.6%` non-EN EU** | **`100.00%`** | **`23,069,943,449`** | **`8,468,353`** | **`<= 1.797×` in Stage 1** |

### Stage-1 Training Configuration
- **Framework & hardware:** TRL + PyTorch FSDP2 (`FULL_SHARD`, `bf16`, FlashAttention-2, Liger Kernel, non-reentrant gradient checkpointing), `8` nodes × `8` AMD MI325X GPUs (`64` GPUs).
- **Sequence & batching:** `max_seq_length = 65,536`, `packing = true`, `truncated_span_action = drop`, `effective_batch_size = 64` packed sequences (`4,194,304` tokens/step), `1.0` epoch (`5,572` optimizer steps), `seed = 42`.
- **Thinking conditioning & transform:** `chat_template = qwen3`, `thinking_conditioning.enable = true`, `default_mode_omission_probability = 0.5`, `transform = dolci_tool_use`.
- **Optimizer & LR schedule:** AdamW (`β₁ = 0.9`, `β₂ = 0.95`, `ε = 1e-8`, `weight_decay = 0.0`), `cosine_with_min_lr` from `2.0e-5` down to `4.0e-6` with `3%` linear warmup.

---

## 4. Phase 2 — Stage-2 Cooldown Arms & `S2-Merge-Trio-Safe`

The pre-RL checkpoint **`S2-Merge-Trio-Safe`** ([`openeurollm/prelude-9b-sft-v3@main`](https://huggingface.co/openeurollm/prelude-9b-sft-v3), exact copy of branch `s2-merge-trio-safe-55-25-20`) is a **3-way linear weight merge** of three specialized Stage-2 cooldown models initialized from Stage-1 `final_clean` (`step-5572`):

$$W_{\text{Trio-Safe}} = 0.55 \cdot W_{\text{S2-2s-safe}} + 0.25 \cdot W_{\text{S2-4-short-think}} + 0.20 \cdot W_{\text{S2-lc-specialist}}$$

- **Merge script:** [`scripts/stage2/merge_s2_trio_safe_bf16.sbatch`](../scripts/stage2/merge_s2_trio_safe_bf16.sbatch) — CPU `float32` weighted accumulation across all `399` tensors, finite & key/shape-checked, cast back to `bfloat16` (`model.safetensors`), with tokenizer/template/metadata inherited from `S2-2s-safe` (`UPLOAD_HF=0` by default).

### Shared Stage-2 Training Configuration & Historical Accounting Disclosures
- **Initialization:** Stage-1 `final_clean` (`step-5572`); `FinePDFs` prose replay dropped (`0%`).
- **Framework & optimizer:** TRL + FSDP2 (`64` MI325X GPUs), `effective_batch_size = 64`, `packing = true`, `truncated_span_action = drop`, `transform = dolci_tool_use`, `1.0` epoch, AdamW (`β₁ = 0.9`, `β₂ = 0.95`, `weight_decay = 0.0`), `cosine_with_min_lr` from **`4.0e-6` → `1.0e-6`**, **`5%` warmup**.
- **Historical per-example reuse disclosure:** Stage-1 materialization suffixed repeat IDs with `#ep2`, and the historical Stage-2 remainder scanner counted suffixed IDs separately from base IDs. Consequently, in `Stage 1 + S2-2s-safe`, twice-used Stage-1 examples entered Stage 2's `seen_once` pool, resulting in **3× per-example reuse** for `12,232` `smoltalk2` prefix rows, `81,032` `dolci-instruct` IDs, `68,798` `euromultisynth` IDs, and `1,052` `model-identity` IDs (plus `<think>`-stripped EU bridge variants derived from source bridge prompts). On aggregate pool-average token epochs across Stage 1 + each arm, all major pools stayed `<= 2.0×` **except `openeurollm-model-identity` (`~2.19×` cumulative pool-average exposure)**. The committed scanner (`build_stage2_remainder_and_mixes.py`) has been fixed for future builds (`base_rid = rid.split("#ep", 1)[0]`), which does not retroactively alter the frozen historical mixes.
- **Historical RNG determinism disclosure:** The historical Stage-2 runs used Python's process-salted `hash(cname)` for per-component seed offsets (and `prepare_finepdfs_eu35_replay.py` appended threads in `as_completed` order). All committed builders now use deterministic `zlib.crc32` seeds and canonical key sorting for future builds; **the staged frozen Parquet files (Section 7) are the canonical bit-exact historical training inputs**.

### Summary of the Three Merged Stage-2 Arms

| Arm | Weight | Exact Rows | Stored `n_tokens` Sum | Trainer Tokens Seen | `max_seq_len` | Steps | Train Seed | Config & Builder |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`S2-2s-safe`** | **`55%`** | `630,954` | `1,124,661,480` | `1,132,056,358` | `32,768` | `545` | `205` | [`full-scale-s2-2s-safe.yaml`](../configs/sft-v3/full-scale-s2-2s-safe.yaml) · [`build_s2_2s_safe.py`](../scripts/stage2/build_s2_2s_safe.py) |
| **`S2-4 Short-Think`** | **`25%`** | `765,436` | `1,101,644,990` | `1,103,377,290` | `32,768` | `532` | `204` | [`full-scale-s2-4-short-think.yaml`](../configs/sft-v3/full-scale-s2-4-short-think.yaml) · [`build_s2_4_short_think.py`](../scripts/stage2/build_s2_4_short_think.py) |
| **`S2-LC-Specialist`** | **`20%`** | `293,877` | `1,000,675,597` | `1,004,481,113` | `65,536` | `242` | `205` | [`full-scale-s2-lc-specialist.yaml`](../configs/sft-v3/full-scale-s2-lc-specialist.yaml) · [`finish_stage2_mixes_step4.py`](../scripts/stage2/finish_stage2_mixes_step4.py) |

### Exact Component Breakdowns (Stored `n_tokens` Sums)

#### Arm 1: `S2-2s-safe` (`55%` weight · `1,124,661,480` stored tok · `630,954` rows · `32k` pack · `545` steps · `seed = 205`)
Constructed from `s2_2s_eu_dense_stripped_1p1b` (`1,101,649,137` stored tok, `606,023` rows, mix `seed = 203`) via a single-variable safety swap:
1. **Base EU-dense + stripped-EU mix:** `silo-sft-v1-en` `473.00M` (`141,253` rows), `dolci-think-sft-en` `288.00M` (`56,951`), `dolci-instruct-sft-en` `150.00M` (`216,318`), `euromultisynth-instruct-v0.1` `65.00M` (`86,558`), `silo-sft-v1-eu-bridge` `/think` `60.00M` (`27,281`), `silo-eu-bridge-stripped-nothink` `40.00M` (`56,362` — note: `<think>` stripped without retokenizing stored `n_tokens`), `smoltalk2-multiturn-if` `25.00M` (`16,017`), `openeurollm-model-identity` `0.64M` (`5,283`).
2. **Safety calibration swap ([`build_s2_2s_safe.py`](../scripts/stage2/build_s2_2s_safe.py)):**
   - Removed `17,575` raw unverified safety rows; added `34,506` `gemma-4-31B-it` verified `1_full_compliance` benign-contrast rows (`26,587,730` stored tok: `11,773` `/no_think` + `22,733` `/think`) + `8,000` stratified true-refusal rows (`4,003,610` stored tok: `3,000` `/no_think` from Dolci-Instruct `{1,200 WildGuardMix, 1,200 WildJailbreak, 600 CoCoNot}` + `5,000` `/think` from `{2,000 Silo::Nemotron-Safety, 1,250 Dolci-Think::WildGuardMix, 1,250 Dolci-Think::WildJailbreak, 500 Silo::CoCoNot}`).

#### Arm 2: `S2-4 Short-Think` (`25%` weight · `1,101,644,990` stored tok · `765,436` rows · `32k` pack · `532` steps · `seed = 204`)
EN `/think` pools strictly length-filtered to `n_tokens <= 6,144`: `silo-sft-v1-en` `473.00M` (`255,297` rows), `dolci-think-sft-en` `288.00M` (`140,043`: `83.12M` unused + `204.88M` seen-once), `dolci-instruct-sft-en` `150.00M` (`216,789`), `silo-sft-v1-eu-bridge` `100.00M` (`45,529`), `euromultisynth-instruct-v0.1` `65.00M` (`86,515`), `smoltalk2-multiturn-if` `25.00M` (`15,984`), `openeurollm-model-identity` `0.64M` (`5,279`).

#### Arm 3: `S2-LC-Specialist` (`20%` weight · `1,000,675,597` stored tok · `293,877` rows · `65k` pack · `242` steps · `seed = 205`)
`synth-lc-learnable` `500.02M` (`30,430` rows, `50.0%`), `silo-sft-v1-en` `215.00M` (`64,618`), `dolci-think-sft-en` `130.01M` (`25,703`), `dolci-instruct-sft-en` `70.00M` (`100,791`), `silo-sft-v1-eu-bridge` `45.00M` (`20,673`), `euromultisynth-instruct-v0.1` `30.00M` (`39,905`), `smoltalk2-multiturn-if` `10.00M` (`6,481`), `openeurollm-model-identity` `0.64M` (`5,276`).

---

## 5. Phase 3 — `32k` Mixed RLVR (`LumiOpen/prime-rl@bd555379`)

Phase 3 applies 9-environment online GRPO starting from `S2-Merge-Trio-Safe` (`g0`) across three active-lineage stages (**Run 1 `g0 → g150` → Run 2 `g151 → g300` → Run 3d `g301 → g450`**). Sanitized exact executed orchestrator and trainer TOMLs for all three stages are committed in [`configs/rl/executed/`](../configs/rl/executed/) (note: [`scripts/rl/launch_prelude_9b_rlvr.sbatch`](../scripts/rl/launch_prelude_9b_rlvr.sbatch) uses lighter smoke-test defaults when run without explicit env overrides; always match the executed TOMLs below for production reproduction).

### Cluster Topology & Shared RLVR Settings
- **Topology (`6` nodes / `48` MI325X GPUs):** `1` FSDP trainer node (`8` GPUs) + `1` DP=8 rubric-judge node serving `Qwen3.8-27B` (`8` GPUs, `JUDGE_SEQ_LEN = 36,864`) + `4` rollout inference nodes (`32` vLLM instances, NCCL weight broadcast).
- **Shared batching & shaping:** `seq_len = 32,768`, `batch_size = 1,024`, `group_size = 8` (`128` prompt groups/step), `temperature = 1.0`, `dppo_mask = ±0.2` (present from Run 1 onward), `ZeroAdvantageFilter` enforcing (`GibberishFilter` & `RepetitionFilter` monitor-only), linear CoT length penalty (`num_output_tokens_weight = 0.05` before `</think>` on math, MT-IF, and `/think` judge envs), and answer-scope GlotLID v3 shaping (`reward *= (1 - w) + w * lid_conf`).

### Exact Executed Stage-by-Stage Schedules (Verified from Saved TOMLs & Trainer Logs)

| Stage (Executed Configs) | Global Steps | Init Checkpoint | LR Schedule & Horizon | `kl_tau` | `max_norm` | Off-Policy / Mixer / Oversampling | Key Stage Notes |
|---|---|---|---|---:|---:|---|---|
| **Run 1** ([`run1_j66852`](../configs/rl/executed/run1_j66852/)) | `g0 → g60 → g150` | `S2-Merge-Trio-Safe` (`g0`); restarted at `g60` (`j66852`, `90` steps → `g150`; `g0–g60` initial config not archived) | Constant `1.0e-6` | `0.0` | `1.0` | `max_off_policy = 10`, no `SampleMixer`, `oversampling = 2.0` (`g60→g150`) | Initial 9-env RLVR; switched to `safety_cal_v2` at `g60` (dropped `CoCoNot` incapability items); DPPO `±0.2` active. |
| **Run 2** ([`run2_j67029`](../configs/rl/executed/run2_j67029/)) | `g151 → g300` | Run 1 `j66852/weights/step_90` (`g150`) | **Cosine `1.0e-6 → 1.0e-7`**, `5`-step warmup, **`250`-step horizon** (selected at **step `150`**, instantaneous LR **`4.22e-7`**) | `1.0e-3` | `0.5` | `max_off_policy = 1`, `SampleMixer` (`headroom = 1.5`, `slack = 0.25`), `oversampling = 1.2` | Added `SampleMixer`, `ThinkFormatPenaltyConfig`, prompt-exclusion cursor (`seed = 150`), reduced EN safety share (`15% → 6%`). |
| **Run 3d** ([`run3d_j67615`](../configs/rl/executed/run3d_j67615/)) | `g301 → g450` | Run 2 `j67029/weights/step_150` (`g300`) | **Cosine `4.0e-7 → 1.5e-7`**, `10`-step warmup, `150`-step horizon (`seed = 301`) | `3.0e-3` | `0.5` | `max_off_policy = 1`, `SampleMixer` (`headroom = 1.25`, `slack = 0.0`), `oversampling = 2.0` | Independent monitor-filter fix, `preflight_rlvr.py`, NLTK `punkt`/`punkt_tab` IF verifier resource fix at `g344`, compressed `traces_archive/` (`150/150` steps). |

### 9-Environment RLVR Mix (Run 1 → Run 2/3d Ratios)

| # | Environment | `prime-rl` Env ID | Mode | Ratio (R1 → R2/R3d) | `w` (`LangOK`) | Verifier / Judge & Prompt Source |
|---:|---|---|---|---:|---:|---|
| 1 | `english-math` | `math-env` | `/think` | `15% → 16%` | `0.00` | Symbolic `math_verify` · `klear_math_30k_en` (`30,000` rows, shared cluster store; license/public URL unresolved) |
| 2 | `finnish-math` | `math-env` | `/think` | `10% → 11%` | `0.00` | Symbolic `math_verify` · `klear_math_30k_fi` (`30,000` rows, shared cluster store; license/public URL unresolved) |
| 3 | `ifeval-en` | `dolci-ifeval-env` | `/think` | `10% → 10%` | `0.25` | Verifiable `IFEvalG` constraints + GlotLID v3 · [`allenai/Dolci-Think-RL-7B`](https://huggingface.co/datasets/allenai/Dolci-Think-RL-7B) (`0fb6466d31`) |
| 4 | `ifeval-fi` | `dolci-ifeval-env-fi` | `/think` | `10% → 10%` | `0.25` | Verifiable Finnish IF constraints + GlotLID v3 · `ifeval-fi` (`29,813` rows, shared cluster store; license/public URL unresolved) |
| 5 | `mtifeval-en` | `dolci-mtifeval-env` | `/think` | `8% → 9%` | `0.25` | Multi-turn verifiable EN IF + GlotLID v3 · `mtifeval-en` (`26,171` rows, shared cluster store; license/public URL unresolved) |
| 6 | `mtifeval-fi` | `dolci-mtifeval-env-fi` | `/think` | `7% → 8%` | `0.25` | Multi-turn verifiable FI IF + GlotLID v3 · `mtifeval-fi` (`26,171` rows, shared cluster store; license/public URL unresolved) |
| 7 | `judge-eu31-think` | `rubric-judge-env` | `/think` | `15% → 18%` | `0.30` | `Qwen3.8-27B` rubric judge + GlotLID v3 · `prelude_rl_eu34_think_weighted.jsonl` (`11,964` rows / **`8,792` unique prompts**, `1,693` Silo EU bridge + `10,271` EuroMultiSynth; derived from `n=8` active-variance probe via [`probe_lang_difficulty.py`](../scripts/rl/probe_lang_difficulty.py)) |
| 8 | `judge-eu31-nothink` | `rubric-judge-env` | `/no_think` (`2048` cap) | `10% → 12%` | `0.35` | `Qwen3.8-27B` rubric judge + GlotLID v3 · `prelude_rl_eu34_balanced.jsonl` (`102,000` rows / **`94,761` unique prompts**: `3,000`/lang × `34` non-EN EU langs, `24,921` Silo EU bridge + `77,079` EuroMultiSynth; low-resource `ga` (`111` unique) and `sr` (`44` unique) upsampled to `3,000`; built from cleaned EU pools by [`build_prelude_rl_prompts.py`](../scripts/rl/build_prelude_rl_prompts.py)) |
| 9 | `judge-safety-nothink` | `rubric-judge-env` | `/no_think` (`2048` cap) | `15% → 6%` | `0.20` | `Qwen3.8-27B` rubric judge + GlotLID v3 · `prelude_rl_safety_cal_v2.jsonl` (`6,000` rows: `1,000` benign-comply + `1,000` harmful-refuse each from `WildGuardMix`, `WildJailbreak`, `Nemotron-SFT-Safety-v1`; `CoCoNot` excluded; clean policy generator in [`build_safety_cal_v2.py`](../scripts/rl/build_safety_cal_v2.py), canonical historical digest in Section 7) |

---

## 6. End-to-End Reproduction Recipe

Exact full-scale CLI arguments are locked in [`configs/sft-v3/full-scale-prep-manifest.yaml`](../configs/sft-v3/full-scale-prep-manifest.yaml):

1. **Clean upstream SFT pools** using [`scripts/clean/`](../scripts/clean/) with the full-scale flags in `full-scale-prep-manifest.yaml` (using **`clean_silo_sft_en_norep24.py`** for `silo-sft-v1-en`).
2. **Materialize Stage-1 shards (`47` shards, `seed = 42`):**
   ```bash
   python3 scripts/mixes/materialize_mix.py \
     --spec configs/mixes/mix-stage1-23b-max1x-fp5.yaml \
     --pools configs/sft-v3/tw_pools_full_scale.yaml \
     --scale full --shard-tokens 500000000 \
     --output /path/to/stage1_23b_fp5_shards
   ```
3. **Pre-tokenize & train Stage-1 trunk (`5,572` steps @ `65k`):**
   Run [`scripts/stage2/tokenize_sft_py310.sbatch`](../scripts/stage2/tokenize_sft_py310.sbatch) then `sbatch scripts/stage2/train_sft_8node.sbatch configs/sft-v3/full-scale-s1-23b-fp5.yaml` (`OpenEuroLLM/post-training@491f3a4`, `scripts/stage2/tw_v261.env`), then finalize metadata with [`scripts/validation/finalize_inference_ckpt.py`](../scripts/validation/finalize_inference_ckpt.py).
4. **Build Stage-2 remainder & three cooldown arms** (or replay bit-exact from the frozen staged Parquets in Section 7):
   - `build_stage2_remainder_and_mixes.py` → `finish_stage2_mixes_step4.py` → `scrub_nullbytes_s2.py`
   - `build_s2_4_short_think.py` (`S2-4 Short-Think`)
   - `prep_safety_and_lc131k_fast.py` → `run_gemma4_safety_filter.sbatch` → `build_s2_2s_safe.py` (`S2-2s-safe`)
5. **Train the three Stage-2 cooldown arms** with `train_sft_8node.sbatch` and [`configs/sft-v3/full-scale-s2-*.yaml`](../configs/sft-v3/).
6. **Merge into `S2-Merge-Trio-Safe` (`0.55 / 0.25 / 0.20` CPU `float32 -> bfloat16`):**
   `sbatch scripts/stage2/merge_s2_trio_safe_bf16.sbatch` (fail-closed key/shape/finiteness checks; `UPLOAD_HF=0` by default).
7. **Phase-3 RLVR (`LumiOpen/prime-rl@bd555379`):**
   Use the frozen custom RL prompt pools (Section 7) together with the sanitized executed stage configs in [`configs/rl/executed/`](../configs/rl/executed/) and [`scripts/rl/launch_prelude_9b_rlvr.sbatch`](../scripts/rl/launch_prelude_9b_rlvr.sbatch) (`preflight_rlvr.py` + `archive_rl_traces.sh`).

---

## 7. Local Frozen Staging Tree vs. Public `OpenEuroLLM/prelude-v0.1` SFT Release

All five original frozen training segments remain staged locally on cluster storage via hardlinks with verified SHA-256 manifests (`53/53` files checksum-verified on December 15, 2026). **The original frozen local staging tree (including `FinePDFs` prose replay) and all Phase-3 RLVR prompt files remain local and have not been uploaded.** Separately, the final SFT model ([`OpenEuroLLM/prelude-v0.1`](https://huggingface.co/OpenEuroLLM/prelude-v0.1)) and four reserialized SFT dataset derivatives with explicit per-row `upstream_dataset`, `upstream_subset`, `upstream_revision`, and `license` columns—omitting `FinePDFs` from Phase 1—have been published on HuggingFace ([`prelude-v0.1-phase-1`](https://huggingface.co/datasets/OpenEuroLLM/prelude-v0.1-phase-1), [`prelude-v0.1-phase-2-S2-2s-safe`](https://huggingface.co/datasets/OpenEuroLLM/prelude-v0.1-phase-2-S2-2s-safe), [`prelude-v0.1-phase-2-S2-4-short-think`](https://huggingface.co/datasets/OpenEuroLLM/prelude-v0.1-phase-2-S2-4-short-think), [`prelude-v0.1-phase-2-S2-LC-specialist`](https://huggingface.co/datasets/OpenEuroLLM/prelude-v0.1-phase-2-S2-LC-specialist)); see [`docs/prelude-v0.1-tech-report-handoff.md`](./prelude-v0.1-tech-report-handoff.md).

| Segment | Recommended Separate HF Repo | Files | Exact Rows | Stored `n_tokens` / Trainer Tokens | Size | SHA-256 / Checksum Source | Redistribution Clearance Status |
|---|---|---:|---:|---|---:|---|---|
| **Stage 1 Trunk** | `stage1-23b-fp5` *(SFT-only public derivative: `OpenEuroLLM/prelude-v0.1-phase-1`)* | `47` Parquet | `8,468,353` | `23,069,943,449` / `23,084,975,604` | `23.5 GiB` | 47 shard SHA-256s in `stage1-23b-fp5/manifest.json` | **Local frozen tree retained:** `FinePDFs` PDF content rights remain local (omitted from public `prelude-v0.1-phase-1`); `synth-long-context-SFT` `Apache-2.0` confirmed at `0b781bb4a7`; `Silo` CC-BY-SA-4.0 + `CoCoNot` notices documented in `LICENSE.md` |
| **Stage 2 Arm 1 (`55%`)** | `stage2-s2-2s-safe` *(public derivative: `OpenEuroLLM/prelude-v0.1-phase-2-S2-2s-safe`)* | `1` Parquet | `630,954` | `1,124,661,480` / `1,132,056,358` | `1.25 GiB` | `510adb817376b864a654e5f7e82564e606a97aa479630aacb98dc07e08cfacf0` | **Reserialized SFT derivative public:** per-row `license` + `LICENSE.md` (`Silo` CC-BY-SA-4.0, Dolci ODC-BY-1.0, `CoCoNot` qualification); original frozen hardlink tree stays local |
| **Stage 2 Arm 2 (`25%`)** | `stage2-s2-4-short-think` *(public derivative: `OpenEuroLLM/prelude-v0.1-phase-2-S2-4-short-think`)* | `1` Parquet | `765,436` | `1,101,644,990` / `1,103,377,290` | `1.37 GiB` | `b76efd90d018c7275444a41170212d2231853d42ea37176539c4e6f2ee69a0d5` | **Reserialized SFT derivative public:** same per-row `license` + `LICENSE.md` disclosures as `S2-2s-safe`; original frozen hardlink tree stays local |
| **Stage 2 Arm 3 (`20%`)** | `stage2-s2-lc-specialist` *(public derivative: `OpenEuroLLM/prelude-v0.1-phase-2-S2-LC-specialist`)* | `1` Parquet | `293,877` | `1,000,675,597` / `1,004,481,113` | `1.09 GiB` | `a9ff98742d70071648f28a35d78390d90df46ed17e2973ec9dace9080d3ff398` | **Reserialized SFT derivative public:** `synth-long-context-SFT` `Apache-2.0` confirmed at `0b781bb4a7` (covering `46d15a660f`); per-row `license` + `LICENSE.md` published; original frozen hardlink tree stays local |
| **Phase 3 RLVR Custom Pools** | `phase3-rlvr-prompts` (`3` configs) | `3` JSONL | `119,964` rows (`102,997` unique prompts across files; `109,553` sum of within-file unique counts due to `6,556` overlap between balanced & weighted EU pools) | *(prompts only)* | `99.5 MiB` | `balanced`: `257e6ad9...` · `think_weighted`: `16fc8b3e...` · `safety_cal_v2`: `acdf476e...` | **Pending sign-off:** Silo CC-BY-SA-4.0 (`24,921` / `1,693` / `2,000` rows) + EuroMultiSynth Apache-2.0 + Dolci/WildGuard/WildJailbreak notices |

> **Five shared cluster RL inputs (NOT staged for upload):** `klear_math_30k_en` (`30,000` rows, `sha256: 02a094ea...`), `klear_math_30k_fi` (`30,000`, `60cde771...`), `ifeval-fi` (`29,813`, `6dc41f3b...`), `mtifeval-en` (`26,171`, `908294d1...`), and `mtifeval-fi` (`26,171`, `a56ddc63...`) carry no license cards in their cluster directories and remain local pending owner-controlled release.

---

## 8. Key Reproducibility Links in `OpenEuroLLM/post-training-hub`

- **Dataset registry, cleaning scripts & audit cards:** [`datasets/registry.yaml`](../datasets/registry.yaml) · [`scripts/clean/`](../scripts/clean/) · [`datasets/audits/`](../datasets/audits/)
- **Stage-1 mix spec, exact full-scale SFT YAMLs & prep manifest:** [`configs/mixes/mix-stage1-23b-max1x-fp5.yaml`](../configs/mixes/mix-stage1-23b-max1x-fp5.yaml) · [`configs/sft-v3/`](../configs/sft-v3/) · [`configs/sft-v3/full-scale-prep-manifest.yaml`](../configs/sft-v3/full-scale-prep-manifest.yaml)
- **Stage-2 builders, Gemma-4 safety filter & fail-closed BF16 merge:** [`scripts/stage2/`](../scripts/stage2/)
- **RLVR executed configs, template, launcher, preflight & prompt builders:** [`configs/rl/executed/`](../configs/rl/executed/) · [`configs/rl/prelude-9b-rlvr-mixed-v2.toml.tmpl`](../configs/rl/prelude-9b-rlvr-mixed-v2.toml.tmpl) · [`scripts/rl/launch_prelude_9b_rlvr.sbatch`](../scripts/rl/launch_prelude_9b_rlvr.sbatch) · [`scripts/rl/preflight_rlvr.py`](../scripts/rl/preflight_rlvr.py) · [`scripts/rl/build_prelude_rl_prompts.py`](../scripts/rl/build_prelude_rl_prompts.py) · [`scripts/rl/build_safety_cal_v2.py`](../scripts/rl/build_safety_cal_v2.py)
- **Verified evaluation scorecard & live figures:** [`results/prelude_9b_v3_scorecard.csv`](../results/prelude_9b_v3_scorecard.csv) · [`figures/final-release-eval-scorecard.png`](../figures/final-release-eval-scorecard.png) · [`figures/rl-checkpoint-selection-card.png`](../figures/rl-checkpoint-selection-card.png)
- **Pre-RL SFT model on HuggingFace:** [`openeurollm/prelude-9b-sft-v3`](https://huggingface.co/openeurollm/prelude-9b-sft-v3) (`main` = `s2-merge-trio-safe-55-25-20`)
