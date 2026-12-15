# Prelude 9B v3 Post-Training — Technical Report Reference

This document compiles the exact data mixes, dataset provenance (HuggingFace links and licenses), training configurations, model-merging parameters, and Phase-3 RLVR environment specifications for **Prelude 9B v3** ([`openeurollm/prelude-9b-sft-v3`](https://huggingface.co/openeurollm/prelude-9b-sft-v3), pre-RL release checkpoint `S2-Merge-Trio-Safe` on `main` / branch `s2-merge-trio-safe-55-25-20`, plus its Phase-3 RLVR continuation).

All Phase-1 and Phase-2 data mixtures obey an open-license, zero-Llama provenance policy (`<= 2.0×` maximum cumulative source epochs across Stage 1 + Stage 2) and target all **35 OpenEuroLLM release languages** (34 European languages + English; Georgian `ka` and Russian `ru` excluded).

---

## 1. Upstream Datasets & HuggingFace Provenance

All SFT and RLVR data pools are derived from the following upstream datasets (verified in [`datasets/registry.yaml`](../datasets/registry.yaml)):

### SFT Sources (Phase 1 & Phase 2)

| Registry ID | HuggingFace Repository | License | Role in Prelude 9B v3 |
|---|---|---|---|
| `silo-sft-v1-en` | [`LumiOpen/Silo-SFT-v1`](https://huggingface.co/datasets/LumiOpen/Silo-SFT-v1) | CC-BY-4.0 / CC-BY-SA-4.0 | Primary EN `/think` backbone (Rep24-filtered) |
| `silo-sft-v1-eu-bridge` | [`LumiOpen/Silo-SFT-v1`](https://huggingface.co/datasets/LumiOpen/Silo-SFT-v1) | CC-BY-4.0 / CC-BY-SA-4.0 | 34L EU prompt → EN `<think>` → EU answer bridge (and stripped `/no_think` variant in `S2-2s-safe`) |
| `dolci-think-sft-en` | [`allenai/Dolci-Think-SFT`](https://huggingface.co/datasets/allenai/Dolci-Think-SFT) | ODC-BY-1.0 | EN `/think` reasoning & multi-turn backbone (MT-enriched) |
| `dolci-instruct-sft-en` | [`allenai/Dolci-Instruct-SFT`](https://huggingface.co/datasets/allenai/Dolci-Instruct-SFT) | ODC-BY-1.0 | EN `/no_think` instruction & tool-use (`dolci_tool_use` transform) |
| `euromultisynth-instruct-v0.1` | [`openeurollm/EuroMultiSynth-Instruct-decontaminated-v0.1`](https://huggingface.co/datasets/openeurollm/EuroMultiSynth-Instruct-decontaminated-v0.1) | Apache-2.0 | Uniform 33L clean EU `/no_think` dialogue (excludes `en`, `ka`, `ga`) |
| `smoltalk2-multiturn-if` | [`HuggingFaceTB/smoltalk2`](https://huggingface.co/datasets/HuggingFaceTB/smoltalk2) | Apache-2.0 | Multi-turn verifiable instruction following (`/think`) |
| `synth-long-context-sft` | [`LumiOpen/synth-long-context-SFT`](https://huggingface.co/datasets/LumiOpen/synth-long-context-SFT) | Consortium open *(card TBD)* | Clean `4k–65k` synthetic long-context retrieval/QA (`/no_think`) |
| `finepdfs-eu35-replay` | [`HuggingFaceFW/finepdfs`](https://huggingface.co/datasets/HuggingFaceFW/finepdfs) | ODC-BY-1.0 | Uniform 34L native EU long-doc prose replay (`~35M` tok/lang; Stage 1 only, dropped in Stage 2) |
| `openeurollm-model-identity` | [`openeurollm/openeurollm-model-identity`](https://huggingface.co/datasets/openeurollm/openeurollm-model-identity) | CC-BY-4.0 | 36-language OpenEuroLLM model identity |
| Safety calibration subset (`S2-2s-safe`) | Subsets extracted from `allenai/Dolci-Instruct-SFT`, `allenai/Dolci-Think-SFT`, and `LumiOpen/Silo-SFT-v1` (upstream sources: [`allenai/wildguardmix`](https://huggingface.co/datasets/allenai/wildguardmix), WildJailbreak, CoCoNot, Nemotron-SFT-Safety-v1) | ODC-BY-1.0 / CC-BY-4.0 | Judge-verified (`gemma-4-31B-it`) benign-compliance contrast + explicit true-refusal pairing |

> **Availability note on derived Stage-1/Stage-2 shards:** The packed Parquet shards and filtered Stage-2 cooldown mixtures are currently built reproducibly from the upstream HuggingFace repositories above rather than uploaded as standalone HuggingFace dataset repos. All Stage-1 mix definitions live in [`configs/mixes/`](../configs/mixes/), and RLVR prompt-pool construction is reproduced by [`scripts/rl/build_prelude_rl_prompts.py`](../scripts/rl/build_prelude_rl_prompts.py).

### Excluded Datasets (Explicitly Not Used in v3)
Following Phase-0 `0.5B` causal ablations and license/quality audits, `openeurollm/Propella-Excellent-SFT`, `openeurollm/Dolci-Think-SFT-translated-decontaminated-v0.1`, `openeurollm/Dolci-Instruct-SFT-translated-decontaminated-v0.1`, `openeurollm/prelude-reward-modeling`, `PrimeIntellect/INTELLECT-3-SFT`, and `HuggingFaceCode/stack-v3` were excluded (`do_not_use` / `diagnostic_only` in `datasets/registry.yaml`).

---

## 2. Phase 1 — Stage-1 SFT Trunk (`prelude-9b-clean-s1-23b-fp5`)

Yes — [`configs/mixes/mix-stage1-23b-max1x-fp5.yaml`](../configs/mixes/mix-stage1-23b-max1x-fp5.yaml) is the exact Stage-1 mix.

### Data Mix (`23.08B` tokens realized; `23.07B` target)

| Component | Mode | Share | Tokens | Epochs (Stage 1) | Notes |
|---|---|---:|---:|---:|---|
| `silo-sft-v1-en` | `/think` EN | `52.49%` | `12.11B` | `0.96×` | Rep24-filtered; `0.04×` held back for Stage 2 |
| `dolci-think-sft-en` | `/think` EN | `24.71%` | `5.70B` | `0.95×` | MT-enriched; `0.05×` held back for Stage 2 |
| `dolci-instruct-sft-en` | `/no_think` EN | `5.85%` | `1.35B` | `0.90×` | Includes `dolci_tool_use`; `0.10×` held back |
| `finepdfs-eu35-replay` | Prose EU-34 | `5.20%` | `1.20B` | `~0.001×` | Uniform `34/34` non-EN EU languages (`~35M`/lang); dropped in Stage 2 |
| `synth-long-context-sft` | `/no_think` LC | `4.34%` | `1.00B` | `0.50×` | Clean `4k–65k` retrieval/QA |
| `silo-sft-v1-eu-bridge` | `/think` EU→EN→EU | `3.89%` | `0.90B` | `1.80×` | Full 34L EU bridge; `0.20×` held back |
| `euromultisynth-instruct-v0.1` | `/no_think` EU-33 | `2.55%` | `0.59B` | `1.79×` | Uniform 33L EU dialogue; `0.20×` held back |
| `smoltalk2-multiturn-if` | `/think` MT-IF | `0.97%` | `0.22B` | `1.79×` | Apache-2.0 multi-turn IF; `0.20×` held back |
| `openeurollm-model-identity` | 36L Identity | fixed | `0.78M` | `1.00×` | 36-language identity; `1.00×` held back |

### Stage-1 Training Configuration
- **Base model:** Prelude 9B 256k post-anneal base (`rope_theta = 20,000,000` preserved, 262,144 SentencePiece vocab extended with Qwen3-style `<think>`/`</think>` special tokens: `bos_token_id = 1`, `eos_token_id = [4]`, `<think> = 18`, `</think> = 17`).
- **Framework & parallelism:** TRL + PyTorch FSDP2 (`FULL_SHARD`, `bf16`, FlashAttention-2, Liger Kernel, non-reentrant gradient checkpointing), `8` nodes × `8` AMD MI325X GPUs (`64` GPUs).
- **Sequence & batching:** `max_seq_length = 65,536`, `packing = true`, `truncated_span_action = drop`, `effective_batch_size = 64` packed sequences (`4,194,304` tokens/step), `1.0` epoch (`5,572` optimizer steps), `seed = 42`.
- **Thinking conditioning:** `chat_template = qwen3`, `thinking_conditioning.enable = true`, `default_mode_omission_probability = 0.5`.
- **Optimizer & LR schedule:** AdamW (`β₁ = 0.9`, `β₂ = 0.95`, `ε = 1e-8`, `weight_decay = 0.0`), `cosine_with_min_lr` from `2.0e-5` down to `4.0e-6` with `3%` linear warmup.

---

## 3. Phase 2 — Stage-2 Cooldown Arms & `S2-Merge-Trio-Safe`

The final pre-RL checkpoint **`S2-Merge-Trio-Safe`** ([`openeurollm/prelude-9b-sft-v3@main`](https://huggingface.co/openeurollm/prelude-9b-sft-v3), exact copy of branch `s2-merge-trio-safe-55-25-20`) is a **3-way linear weight merge** of three specialized Stage-2 cooldown models, each initialized from Stage-1 `final_clean` (`step-5572`):

$$W_{\text{Trio-Safe}} = 0.55 \cdot W_{\text{S2-2s-safe}} + 0.25 \cdot W_{\text{S2-4-short-think}} + 0.20 \cdot W_{\text{S2-lc-specialist}}$$

- **Merge implementation:** Element-wise weighted sum accumulated in `float32` on CPU across all parameter tensors, checked for finiteness, and cast back to `bfloat16` (`model.safetensors`). Tokenizer, chat template, and clean metadata (`use_cache = true`, `bos_token_id = 1`, `eos_token_id = [4]`, `pad_token_id = 262144`) are preserved from `S2-2s-safe`.

### Shared Stage-2 Training Configuration (All Three Arms)
- **Initialization:** Stage-1 `final_clean` (`step-5572`).
- **Framework & hardware:** TRL + FSDP2 (`FULL_SHARD`, `bf16`, FlashAttention-2, Liger Kernel), `8` nodes × `8` MI325X (`64` GPUs), `effective_batch_size = 64`, `packing = true`, `1.0` epoch, `seed = 42`.
- **Optimizer & LR schedule:** AdamW (`β₁ = 0.9`, `β₂ = 0.95`, `ε = 1e-8`, `weight_decay = 0.0`), `cosine_with_min_lr` from **`4.0e-6` → `1.0e-6`** (continuous with Stage-1 `min_lr = 4.0e-6`), **`5%` warmup**.
- **Design invariants:** `FinePDFs` prose replay dropped (`0%`); all mixtures draw from the Stage-1 held-out unused remainder first, then at most `seen_once` (`<= 2.0×` cumulative epochs across Stage 1 + Stage 2).

### Summary of the Three Merged Stage-2 Arms

| Arm | Merge Weight | Total Tokens | Rows | `max_seq_len` | Steps | Primary Purpose |
|---|---:|---:|---:|---:|---:|---|
| **`S2-2s-safe`** | **`55%`** | `1,124.66M` (`1.125B`) | `630,954` | `32,768` | `545` | EU-dense cooldown + `/no_think` stripped EU bridge + Gemma-4-verified refusal calibration |
| **`S2-4 Short-Think`** | **`25%`** | `1,101.64M` (`1.102B`) | `765,436` | `32,768` | `532` | Short-CoT reasoning (`<= 6,144` tokens on EN `/think` pools) to reduce length-cap truncation |
| **`S2-LC-Specialist`** | **`20%`** | `1,000.68M` (`1.001B`) | `293,877` | `65,536` | `242` | `50%` learnable `4k–65k` long-context specialist preserving `65k/131k` RULER retrieval |

### Exact Component Breakdowns

#### Arm 1: `S2-2s-safe` (`55%` weight · `1,124.66M` tokens · `630,954` rows · `32k` pack · `545` steps)
Constructed from `s2_2s_eu_dense_stripped_1p1b` (`1,101.65M` tokens) via a single-variable safety calibration pass (`seed = 205`):
1. **Base EU-dense + stripped-EU mix** (`s2_2s_eu_dense_stripped_1p1b`, before safety swap):
   - `silo-sft-v1-en`: `473.00M` tok (`141,253` rows)
   - `dolci-think-sft-en`: `288.00M` tok (`56,951` rows)
   - `dolci-instruct-sft-en`: `150.00M` tok (`216,318` rows)
   - `euromultisynth-instruct-v0.1`: `65.00M` tok (`86,558` rows)
   - `silo-sft-v1-eu-bridge` (`/think`): `60.00M` tok (`27,281` rows)
   - `silo-eu-bridge-stripped-nothink` (`<think>` stripped to strengthen EU `/no_think`): `40.00M` tok (`56,362` rows)
   - `smoltalk2-multiturn-if`: `25.00M` tok (`16,017` rows)
   - `openeurollm-model-identity`: `0.64M` tok (`5,283` rows)
2. **Safety calibration swap (`S2-2s` → `S2-2s-safe`):**
   - **Removed:** All `17,575` raw unverified safety rows (`WildGuardMix` / `WildJailbreak` / `CoCoNot` / `Nemotron-Safety`) that exhibited hidden over-refusal in `dolci-instruct`.
   - **Added (`34,506` benign-contrast rows, `26.59M` tok):** All `gemma-4-31B-it` judge-verified `1_full_compliance` benign-contrast rows (`11,773` `/no_think` + `22,733` `/think`).
   - **Added (`8,000` true-refusal rows, `4.00M` tok, `~4.3:1` benign:refusal ratio):**
     - `/no_think` (`3,000` rows): `1,200` `Dolci-Instruct::WildGuardMix`, `1,200` `Dolci-Instruct::WildJailbreak`, `600` `Dolci-Instruct::CoCoNot`.
     - `/think` (`5,000` rows): `2,000` `Silo-SFT-v1::Nemotron-SFT-Safety-v1`, `1,250` `Dolci-Think::WildGuardMix`, `1,250` `Dolci-Think::WildJailbreak`, `500` `Silo-SFT-v1::CoCoNot`.

#### Arm 2: `S2-4 Short-Think` (`25%` weight · `1,101.64M` tokens · `765,436` rows · `32k` pack · `532` steps)
Identical EU/IF/instruct/identity token budgets to `S2-2` EU-Dense, with both EN `/think` pools strictly length-filtered to `n_tokens <= 6,144` (`seed = 204`):
- `silo-sft-v1-en` (`n_tokens <= 6,144`): `473.00M` tok (`255,297` rows, `100%` from unused Stage-1 remainder)
- `dolci-think-sft-en` (`n_tokens <= 6,144`): `288.00M` tok (`140,043` rows: `83.12M` unused + `204.88M` seen-once)
- `dolci-instruct-sft-en`: `150.00M` tok (`216,789` rows)
- `silo-sft-v1-eu-bridge`: `100.00M` tok (`45,529` rows)
- `euromultisynth-instruct-v0.1`: `65.00M` tok (`86,515` rows)
- `smoltalk2-multiturn-if`: `25.00M` tok (`15,984` rows)
- `openeurollm-model-identity`: `0.64M` tok (`5,279` rows)

#### Arm 3: `S2-LC-Specialist` (`20%` weight · `1,000.68M` tokens · `293,877` rows · `65k` pack · `242` steps)
High-ratio learnable long-context cooldown at `65,536` packed sequence length:
- `synth-lc-learnable` (`LumiOpen/synth-long-context-SFT` clean `4k–65k` slice): `500.02M` tok (`30,430` rows, `50.0%`)
- `silo-sft-v1-en`: `215.00M` tok (`64,618` rows, `21.5%`)
- `dolci-think-sft-en`: `130.01M` tok (`25,703` rows, `13.0%`)
- `dolci-instruct-sft-en`: `70.00M` tok (`100,791` rows, `7.0%`)
- `silo-sft-v1-eu-bridge`: `45.00M` tok (`20,673` rows, `4.5%`)
- `euromultisynth-instruct-v0.1`: `30.00M` tok (`39,905` rows, `3.0%`)
- `smoltalk2-multiturn-if`: `10.00M` tok (`6,481` rows, `1.0%`)
- `openeurollm-model-identity`: `0.64M` tok (`5,276` rows, `0.06%`)

---

## 4. Phase 3 — `32k` Mixed RLVR (`LumiOpen/prime-rl@prelude`)

Phase 3 applies multi-environment online GRPO (`prime-rl`, `LumiOpen/prime-rl@prelude`) starting from `S2-Merge-Trio-Safe` (`g0`), progressing through three active-lineage stages: **Run 1 (`g0 → g150`) → Run 2 (`g151 → g300`) → Run 3d (`g301 → g450`, completed)**. Canonical templates and launcher live in [`configs/rl/prelude-9b-rlvr-mixed-v2.toml.tmpl`](../configs/rl/prelude-9b-rlvr-mixed-v2.toml.tmpl) and [`scripts/rl/launch_prelude_9b_rlvr.sbatch`](../scripts/rl/launch_prelude_9b_rlvr.sbatch).

### Cluster Topology & Core RLVR Hyperparameters
- **Topology (`6` nodes / `48` MI325X GPUs):** `1` FSDP trainer node (`8` GPUs) + `1` DP=8 rubric-judge node serving `Qwen3.8-27B` (`8` GPUs, `JUDGE_SEQ_LEN = 36,864`) + `4` rollout inference nodes (`32` vLLM instances, NCCL weight broadcast).
- **Rollout & batching:** `seq_len = 32,768`, `batch_size = 1,024`, `group_size = 8` (`128` prompt groups/step), `temperature = 1.0` (untruncated full-vocab sampling), `max_off_policy_steps = 1`, `SampleMixer` enabled (`inflight_headroom = 1.25`, `batch_slack = 0.0` in Run 3d), `oversampling_factor = 2.0` in Run 3d, `ZeroAdvantageFilter` enforcing (`GibberishFilter` & `RepetitionFilter` monitor-only).
- **Reward shaping:**
  - **Linear CoT length penalty:** `num_output_tokens_weight = 0.05` applied strictly to reasoning tokens before `</think>` (`think_end_token_id = 17`) on math, multi-turn IF, and `/think` judge environments (single-turn IF opts out).
  - **Universal `ThinkFormatPenaltyConfig`:** Enforces valid `<think>` (`18`) / `</think>` (`17`) / `EOS` (`[4]`) framing and non-empty final answer in `/think` envs, and forbids stray `<think>`/`</think>` tokens in `/no_think` envs (`zero_reward_on_violation = true`).
  - **GlotLID v3 answer-scope language shaping:** Multiplicative scaling `reward *= (1 - w) + w * lid_conf` evaluated strictly on the final answer after `</think>` (`language_reward_scope = "answer"`, model `cis-lmu/glotlid` v3).
- **Stage-by-stage trainer schedules:**

| Stage | Global Steps | Init Checkpoint | LR Schedule | `kl_tau` | `max_norm` | Key Additions |
|---|---:|---|---|---|---|---|
| **Run 1** | `g0 → g150` | `S2-Merge-Trio-Safe` (`g0`) | Constant `1.0e-6` | `0.0` | `1.0` | Initial 9-env RLVR baseline (`safety_cal_v2` from `g60`, dropping `CoCoNot` incapability items) |
| **Run 2** | `g151 → g300` | Run 1 `step_90` (`g150`) | Cosine `6e-7 → 2e-7` | `1.0e-3` | `0.5` | `SampleMixer`, `ThinkFormatPenaltyConfig` (eliminated `/no_think` tag leaks), prompt-exclusion cursor (`seed`), reduced EN safety share (`15% → 6%`) |
| **Run 3d** | `g301 → g450` | Run 2 `step_150` (`g300`) | Cosine `4e-7 → 1.5e-7` (`10`-step warmup) | `3.0e-3` | `0.5` | `dppo_mask = ±0.2`, `oversampling = 2.0`, independent monitor-filter fix, fail-fast container preflight (`preflight_rlvr.py`), live NLTK `punkt`/`punkt_tab` IF verifier fix at `g344`, compressed `traces_archive/` (`150/150` steps) |

### 9-Environment RLVR Mix (Run 2 & Run 3d Ratios)

| # | Environment | `prime-rl` Env ID | Mode | Ratio (R1 → R2/R3d) | `w` (`LangOK`) | Verifier / Judge & Prompt Source |
|---:|---|---|---|---:|---:|---|
| 1 | `english-math` | `math-env` | `/think` | `15% → 16%` | `0.00` | Symbolic `math_verify` · `klear_math_30k_en` |
| 2 | `finnish-math` | `math-env` | `/think` | `10% → 11%` | `0.00` | Symbolic `math_verify` · `klear_math_30k_fi` (Finnish translation) |
| 3 | `ifeval-en` | `dolci-ifeval-env` | `/think` | `10% → 10%` | `0.25` | Verifiable `IFEvalG` constraints + GlotLID v3 · [`allenai/Dolci-Think-RL-7B`](https://huggingface.co/datasets/allenai/Dolci-Think-RL-7B) IF subset |
| 4 | `ifeval-fi` | `dolci-ifeval-env-fi` | `/think` | `10% → 10%` | `0.25` | Verifiable Finnish IF constraints + GlotLID v3 · `ifeval-fi` |
| 5 | `mtifeval-en` | `dolci-mtifeval-env` | `/think` | `8% → 9%` | `0.25` | Multi-turn verifiable EN IF + GlotLID v3 · `mtifeval-en` |
| 6 | `mtifeval-fi` | `dolci-mtifeval-env-fi` | `/think` | `7% → 8%` | `0.25` | Multi-turn verifiable FI IF + GlotLID v3 · `mtifeval-fi` |
| 7 | `judge-eu31-think` | `rubric-judge-env` | `/think` | `15% → 18%` | `0.30` | `Qwen3.8-27B` rubric judge + GlotLID v3 · `prelude_rl_eu34_think_weighted.jsonl` (`50/50` difficulty-weighted from `n=8` active-variance probe across `34` non-EN EU langs) |
| 8 | `judge-eu31-nothink` | `rubric-judge-env` | `/no_think` (`2048` cap) | `10% → 12%` | `0.35` | `Qwen3.8-27B` rubric judge + GlotLID v3 · `prelude_rl_eu34_balanced.jsonl` (`102,000` prompts: `3,000`/lang × `34` non-EN EU langs, dual-LID verified from unseen Stage-1 remainder of `479,385` prompts; see [`results/rl/glotlid_v3_dataset_manifest.json`](../results/rl/glotlid_v3_dataset_manifest.json)) |
| 9 | `judge-safety-nothink` | `rubric-judge-env` | `/no_think` (`2048` cap) | `15% → 6%` | `0.20` | `Qwen3.8-27B` rubric judge + GlotLID v3 · `prelude_rl_safety_cal_v2.jsonl` (benign-compliance vs. unsafe-refusal calibration, `CoCoNot` incapability items removed) |

---

## 5. Key Reproducibility Links in `OpenEuroLLM/post-training-hub`

- **Dataset registry & licenses:** [`datasets/registry.yaml`](../datasets/registry.yaml)
- **Stage-1 mix specification:** [`configs/mixes/mix-stage1-23b-max1x-fp5.yaml`](../configs/mixes/mix-stage1-23b-max1x-fp5.yaml)
- **RLVR orchestrator template & launcher:** [`configs/rl/prelude-9b-rlvr-mixed-v2.toml.tmpl`](../configs/rl/prelude-9b-rlvr-mixed-v2.toml.tmpl) · [`scripts/rl/launch_prelude_9b_rlvr.sbatch`](../scripts/rl/launch_prelude_9b_rlvr.sbatch) · [`scripts/rl/preflight_rlvr.py`](../scripts/rl/preflight_rlvr.py)
- **GlotLID v3 EU-34 RL prompt builder & manifest:** [`scripts/rl/build_prelude_rl_prompts.py`](../scripts/rl/build_prelude_rl_prompts.py) · [`results/rl/glotlid_v3_dataset_manifest.json`](../results/rl/glotlid_v3_dataset_manifest.json)
- **Verified evaluation scorecard (CSV & live figures):** [`results/prelude_9b_v3_scorecard.csv`](../results/prelude_9b_v3_scorecard.csv) · [`figures/final-release-eval-scorecard.png`](../figures/final-release-eval-scorecard.png) · [`figures/rl-checkpoint-selection-card.png`](../figures/rl-checkpoint-selection-card.png)
- **Pre-RL SFT model on HuggingFace:** [`openeurollm/prelude-9b-sft-v3`](https://huggingface.co/openeurollm/prelude-9b-sft-v3) (`main` = `s2-merge-trio-safe-55-25-20`)
