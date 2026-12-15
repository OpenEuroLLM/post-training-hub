# `OpenEuroLLM/prelude-v0.1` — Technical Report Handoff (SFT Release)

This standalone document covers the **Supervised Fine-Tuning (SFT) release model** ([`OpenEuroLLM/prelude-v0.1`](https://huggingface.co/OpenEuroLLM/prelude-v0.1), formerly staged internally as `Prelude 9B SFT v3` / `S2-Merge-Trio-Safe`) and its four materialized training datasets on HuggingFace. *(Phase-3 RLVR continuation experiments are tracked separately in [`docs/prelude-9b-v3-tech-report-reference.md`](./prelude-9b-v3-tech-report-reference.md).)*

---

## 1. High-Level Recipe & Released Artifacts

**`OpenEuroLLM/prelude-v0.1`** is a 9B-parameter multilingual model supporting **35 OpenEuroLLM release languages** (`34` non-English European languages + English; `ka` and `ru` excluded), initialized from the Prelude 9B 256k post-anneal base model (`Qwen3ForCausalLM`, `rope_theta = 20,000,000`, `model_vocab_size = 262,145` [`262,144` SentencePiece pieces + pad token slot `262144`], extended with Qwen3 `<think>` / `</think>` tokens `18` / `17`):

| Artifact | HuggingFace Repo (Pinned Revision) | Volume (Rows · Stored `n_tokens`) | Notes |
|---|---|---|---|
| **Final SFT Model** | [`OpenEuroLLM/prelude-v0.1`](https://huggingface.co/OpenEuroLLM/prelude-v0.1) (`34af8ca65c`) | `399` BF16 tensors (`262k` ctx) | `0.55 / 0.25 / 0.20` CPU `float32 → bfloat16` linear merge |
| **Phase 1 SFT Dataset** | [`OpenEuroLLM/prelude-v0.1-phase-1`](https://huggingface.co/datasets/OpenEuroLLM/prelude-v0.1-phase-1) (`c146aca81f`) | `8,089,478` rows · `21.87B` tok (`47` shards) | SFT chat/reasoning rows (`94.80%` of Phase-1 tokens) |
| **Phase 1 Prose Replay** *(mixed separately)* | [`HuggingFaceFW/finepdfs`](https://huggingface.co/datasets/HuggingFaceFW/finepdfs) via [`prepare_finepdfs_eu35_replay.py`](../scripts/clean/prepare_finepdfs_eu35_replay.py) | `378,875` rows · `1.20B` tok (`5.20%`) | Non-SFT EU-34 document-continuation prose replay (omitted from `prelude-v0.1-phase-1`; mixed at `5.20%` in Phase 1 only, dropped in Phase 2) |
| **Phase 2 Arm 1 (`55%`)** | [`OpenEuroLLM/prelude-v0.1-phase-2-S2-2s-safe`](https://huggingface.co/datasets/OpenEuroLLM/prelude-v0.1-phase-2-S2-2s-safe) (`99f7375091`) | `630,954` rows · `1.125B` tok (`4` shards) | EU-dense anchor + `40M` stripped EU `/no_think` bridge + `gemma-4-31B-it` safety calibration |
| **Phase 2 Arm 2 (`25%`)** | [`OpenEuroLLM/prelude-v0.1-phase-2-S2-4-short-think`](https://huggingface.co/datasets/OpenEuroLLM/prelude-v0.1-phase-2-S2-4-short-think) (`200c039c46`) | `765,436` rows · `1.102B` tok (`4` shards) | Concise-reasoning specialist (EN `/think` capped at `<= 6,144` tokens) |
| **Phase 2 Arm 3 (`20%`)** | [`OpenEuroLLM/prelude-v0.1-phase-2-S2-LC-specialist`](https://huggingface.co/datasets/OpenEuroLLM/prelude-v0.1-phase-2-S2-LC-specialist) (`2275c61e78`) | `293,877` rows · `1.001B` tok (`4` shards) | `65k`-packed long-context specialist (`50%` learnable `4k–65k` LC + `50%` EU/EN anchor) |

Every row in all four materialized HuggingFace datasets carries `upstream_dataset`, `upstream_subset`, `upstream_revision` (the **audited HuggingFace snapshot revision** mapped deterministically from `source`, rather than a recovered historical download commit), and `license`, alongside `id`, `source`, `lang`, `n_tokens`, `tools`, and `messages`. Full component license notices—including `LumiOpen/synth-long-context-SFT` Apache-2.0 (`LICENSE` commit `0b781bb4a7` covering content snapshot `46d15a660f`) and `allenai/coconot` constituent terms—are documented in each dataset's `LICENSE.md`.

### Scripts & Executed Configs

- **Dataset materialization & per-row provenance script:** [`scripts/release/materialize_prelude_v01_datasets.py`](../scripts/release/materialize_prelude_v01_datasets.py)
- **Upstream cleaning & Stage-2 builder scripts:** [`scripts/clean/`](../scripts/clean/) · [`scripts/stage2/`](../scripts/stage2/) · [`configs/sft-v3/full-scale-prep-manifest.yaml`](../configs/sft-v3/full-scale-prep-manifest.yaml)
- **FinePDFs EU-34 prose replay (mixed separately with Phase 1):** [`scripts/clean/prepare_finepdfs_eu35_replay.py`](../scripts/clean/prepare_finepdfs_eu35_replay.py)
- **SFT trainer:** [`OpenEuroLLM/post-training`](https://github.com/OpenEuroLLM/post-training) @ `491f3a402f610a92889f396e8c5dac6115e4a5ce` (TRL + PyTorch FSDP2 `FULL_SHARD`, `bf16`, FlashAttention-2, Liger Kernel, `64` MI325X GPUs, `effective_batch_size = 64`, `packing = true`, `truncated_span_action = drop`, `thinking_conditioning.enable = true`, `default_mode_omission_probability = 0.5`, `transform = dolci_tool_use`).
- **Executed training YAMLs & merge script:** [`configs/sft-v3/`](../configs/sft-v3/) · [`scripts/stage2/merge_bf16_linear.py`](../scripts/stage2/merge_bf16_linear.py)

> **Provenance note:** Assistant completions in `LumiOpen/Silo-SFT-v1` were regenerated with non-Llama teachers, but nested upstream prompt mixtures (`HuggingFaceTB/smoltalk`, `nvidia/OpenMathInstruct-2`, `allenai/tulu-3-sft-mixture`, `mlabonne/open-perfectblend`) retain prompts whose deeper subset-level provenance is not resolved in the flattened source column; avoid claiming categorical "zero-Llama prompt provenance."

---

## 2. Phase 1 — Stage-1 SFT Trunk (`5,572` Steps @ `65k`)

Phase 1 trained on **`23.07B` stored tokens** (`23,084,975,604` trainer input tokens seen; `8,468,353` rows) composed of two parts:
1. **`94.80%` (`21.87B` tokens, `8,089,478` rows) — Materialized SFT corpus:** [`OpenEuroLLM/prelude-v0.1-phase-1`](https://huggingface.co/datasets/OpenEuroLLM/prelude-v0.1-phase-1).
2. **`5.20%` (`1.20B` tokens, `378,875` rows) — EU-34 `FinePDFs` prose replay (mixed separately):** Generated from [`HuggingFaceFW/finepdfs`](https://huggingface.co/datasets/HuggingFaceFW/finepdfs) via [`scripts/clean/prepare_finepdfs_eu35_replay.py`](../scripts/clean/prepare_finepdfs_eu35_replay.py).

> **Important — FinePDFs EU-34 Prose Replay (`5.20%` of Phase 1, omitted from the uploaded SFT dataset):**
> To preserve native European prose fluency across all `34` non-English OpenEuroLLM languages during English-majority `/think` SFT, Phase 1 mixes in `1.20B` tokens (`378,875` rows, `~35M` tokens/language, `2,000–16,000`-token documents split `~20–25%` into natural continuation pairs) streamed from [`HuggingFaceFW/finepdfs`](https://huggingface.co/datasets/HuggingFaceFW/finepdfs). Because this is non-SFT CommonCrawl PDF continuation text rather than SFT chat data, it is **intentionally excluded from [`OpenEuroLLM/prelude-v0.1-phase-1`](https://huggingface.co/datasets/OpenEuroLLM/prelude-v0.1-phase-1)**. To produce a future reconstruction of the `23.07B`-token Phase-1 mix, generate the EU-34 replay with [`prepare_finepdfs_eu35_replay.py`](../scripts/clean/prepare_finepdfs_eu35_replay.py) (pinned 34-language CLI arguments in [`configs/sft-v3/full-scale-prep-manifest.yaml`](../configs/sft-v3/full-scale-prep-manifest.yaml)) and mix it at `5.20%` with `OpenEuroLLM/prelude-v0.1-phase-1` *(note: bit-for-bit historical replay requires the retained frozen Stage-1 selection/order, since historical download revisions and launch logs were not archived)*. `FinePDFs` is dropped completely (`0%`) in Phase 2.

- **Training YAML:** [`configs/sft-v3/full-scale-s1-23b-fp5.yaml`](../configs/sft-v3/full-scale-s1-23b-fp5.yaml) (`seed = 42`, `max_seq_length = 65,536`, `5,572` optimizer steps, `4,194,304` tokens/step, AdamW `β₁=0.9, β₂=0.95, wd=0.0`, cosine `2.0e-5 → 4.0e-6`, `3%` warmup).

| Component | Upstream Dataset (Per-Row License) | Mode | Realized Share | Stored `n_tokens` Sum | Realized Rows | Stage-1 Epochs |
|---|---|---|---:|---:|---:|---:|
| `silo-sft-v1-en` | `LumiOpen/Silo-SFT-v1` (`CC-BY-SA-4.0`) | `/think` EN | `52.49%` | `12,109,034,429` | `3,618,395` | `0.885×` |
| `dolci-think-sft-en` | `allenai/Dolci-Think-SFT` (`ODC-BY-1.0`) | `/think` EN | `24.71%` | `5,700,412,973` | `1,120,055` | `0.951×` |
| `dolci-instruct-sft-en` | `allenai/Dolci-Instruct-SFT` (`ODC-BY-1.0`) | `/no_think` EN | `5.85%` | `1,349,455,764` | `1,947,844` | `1.371×` |
| `finepdfs-eu35-replay` *(mixed separately)* | `HuggingFaceFW/finepdfs` (`ODC-BY-1.0` DB) | Prose EU-34 | `5.20%` | `1,199,598,803` | `378,875` | `1.008×` |
| `synth-long-context-sft` | `LumiOpen/synth-long-context-SFT` (`Apache-2.0`) | `/no_think` LC | `4.34%` | `1,001,229,881` | `57,222` | `0.455×` |
| `silo-sft-v1-eu-bridge` | `LumiOpen/Silo-SFT-v1` (`CC-BY-SA-4.0`) | `/think` EU→EN→EU | `3.89%` | `897,393,006` | `414,127` | `1.797×` |
| `euromultisynth-instruct-v0.1` | `openeurollm/EuroMultiSynth-Instruct-decontaminated-v0.1` (`Apache-2.0`) | `/no_think` EU-33 | `2.55%` | `588,265,768` | `782,264` | `1.793×` |
| `smoltalk2-multiturn-if` | `HuggingFaceTB/smoltalk2` (`Apache-2.0`) | `/think` MT-IF | `0.97%` | `223,772,798` | `143,180` | `1.758×` |
| `openeurollm-model-identity` | `openeurollm/openeurollm-model-identity` (`CC-BY-4.0`) | 36L Identity | `0.003%` | `780,027` | `6,391` | `1.202×` |
| **Total** | **Per-row `license` column** | **`82.1%` `/think` · `11.6%` EU** | **`100.00%`** | **`23,069,943,449`** | **`8,468,353`** | **`<= 1.797×`** |

---

## 3. Phase 2 — Three Specialist Checkpoints & Linear Merge (`OpenEuroLLM/prelude-v0.1`)

Phase 2 training involved **three independent specialist checkpoints** — each initialized directly from the Phase-1 checkpoint (`step-5572`) as its own complete cooldown run — that were merged linearly (`0.55 / 0.25 / 0.20` in CPU `float32 → bfloat16`) to produce **`OpenEuroLLM/prelude-v0.1`**:

- **`S2-2s-Safe` (`55%` merge weight — [`OpenEuroLLM/prelude-v0.1-phase-2-S2-2s-safe`](https://huggingface.co/datasets/OpenEuroLLM/prelude-v0.1-phase-2-S2-2s-safe)):** Primary EU-dense multilingual anchor that strips `<think>` on a `40M`-token non-STEM EU bridge slice to strengthen EU `/no_think` fluency and replaces `17,575` raw safety-sourced rows with `34,506` `gemma-4-31B-it` verified benign-compliance rows plus `8,000` explicit true refusals (`~4.3:1` benign:refusal ratio), raising `XSTest /no_think` safe compliance from `74.0% → 77.2%` while keeping `100.0%` unsafe refusal.
- **`S2-4 Short-Think` (`25%` merge weight — [`OpenEuroLLM/prelude-v0.1-phase-2-S2-4-short-think`](https://huggingface.co/datasets/OpenEuroLLM/prelude-v0.1-phase-2-S2-4-short-think)):** Concise-reasoning specialist trained on the same EU/IF/instruct budgets with both English `/think` pools capped at `<= 6,144` tokens to curb overly long CoT traces and length-cap truncation.
- **`S2-LC-Specialist` (`20%` merge weight — [`OpenEuroLLM/prelude-v0.1-phase-2-S2-LC-specialist`](https://huggingface.co/datasets/OpenEuroLLM/prelude-v0.1-phase-2-S2-LC-specialist)):** `65k`-packed long-context specialist (`50%` learnable `4k–65k` retrieval/QA/summarization + `50%` EU/EN anchor) to preserve `65k / 131k` RULER performance after merging.

All three arms dropped `FinePDFs` prose replay (`0%`) and trained for `1.0` epoch on `64` MI325X GPUs (`effective_batch_size = 64`, `packing = true`, AdamW `β₁=0.9, β₂=0.95, wd=0.0`, cosine **`4.0e-6 → 1.0e-6`**, **`5%` warmup**):

| Arm | Merge Weight | Materialized HF Dataset | Exact Rows | Stored `n_tokens` Sum | Trainer Tokens Seen | `max_seq_len` | Steps | Seed | Config |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| **`S2-2s-Safe`** | **`55%`** | [`prelude-v0.1-phase-2-S2-2s-safe`](https://huggingface.co/datasets/OpenEuroLLM/prelude-v0.1-phase-2-S2-2s-safe) | `630,954` | `1,124,661,480` | `1,132,056,358` | `32,768` | `545` | `205` | [`full-scale-s2-2s-safe.yaml`](../configs/sft-v3/full-scale-s2-2s-safe.yaml) |
| **`S2-4 Short-Think`** | **`25%`** | [`prelude-v0.1-phase-2-S2-4-short-think`](https://huggingface.co/datasets/OpenEuroLLM/prelude-v0.1-phase-2-S2-4-short-think) | `765,436` | `1,101,644,990` | `1,103,377,290` | `32,768` | `532` | `204` | [`full-scale-s2-4-short-think.yaml`](../configs/sft-v3/full-scale-s2-4-short-think.yaml) |
| **`S2-LC-Specialist`** | **`20%`** | [`prelude-v0.1-phase-2-S2-LC-specialist`](https://huggingface.co/datasets/OpenEuroLLM/prelude-v0.1-phase-2-S2-LC-specialist) | `293,877` | `1,000,675,597` | `1,004,481,113` | `65,536` | `242` | `205` | [`full-scale-s2-lc-specialist.yaml`](../configs/sft-v3/full-scale-s2-lc-specialist.yaml) |

$$W_{\text{prelude-v0.1}} = 0.55 \cdot W_{\text{S2-2s-safe}} + 0.25 \cdot W_{\text{S2-4-short-think}} + 0.20 \cdot W_{\text{S2-lc-specialist}}$$

### What Are "SmolTalk2 Prefix Rows"?
Each raw `HuggingFaceTB/smoltalk2` (`multi_turn_reasoning_if_think`) example is a 3-turn dialogue (`T1`, `T2`, `T3`) where every assistant turn includes `<think>...</think>`. Because `qwen3.jinja` strips `<think>` blocks from prior turns in conversation history, training only on full 3-turn dialogues would omit `<think>` supervision on Turns 1 and 2. [`prepare_smoltalk2_multiturn_if.py`](../scripts/clean/prepare_smoltalk2_multiturn_if.py) therefore splits each of the `27,149` clean dialogues into **3 prefix rows** (`T1`, `T1+T2`, `T1+T2+T3`, with earlier turns' `<think>` stripped), yielding `81,447` prefix rows.

### Note on Epoch Counts & Total Exposure per Dataset

We aimed to use each sample at most twice during Phase 1 and Phase 2 training, but due to an ID-accounting miscalculation (Phase-1 second-epoch repeats carried `#ep2` suffixes and were counted separately from base IDs during Phase-2 sampling), the following subsets were seen 3 times total along the `Phase 1 → S2-2s-Safe` branch:
- **`Dolci-Instruct` (`dolci-instruct-sft-en`):** `81,032` samples shown 3 times
- **`EuroMultiSynth-Instruct` (`euromultisynth-instruct-v0.1`):** `68,798` samples shown 3 times
- **`SmolTalk2` multi-turn IF prefix rows (`smoltalk2-multiturn-if`):** `12,232` samples shown 3 times
- **`OpenEuroLLM Model Identity` (`openeurollm-model-identity`):** `1,052` samples shown 3 times

Because the three Phase-2 arms were trained **in parallel from Phase 1 and linearly merged (`0.55 / 0.25 / 0.20`)**, no single gradient path saw all three Phase-2 mixes. The table below reports **Phase-1 epochs**, **per-branch cumulative epochs**, and **merge-weighted effective exposure** (`Phase 1 + 0.55·Safe + 0.25·Short + 0.20·LC`; gross compute across Phase 1 + all three parallel Phase-2 branches is `23.07B + 3.23B = 26.30B` stored tokens / `26.32B` trainer tokens):

| Dataset | Eligible Pool (`n_tokens`) | Phase 1 Only | `P1 + S2-2s-Safe` (`55%`) | `P1 + S2-4 Short` (`25%`) | `P1 + S2-LC` (`20%`) | Merge-Weighted Effective Exposure |
|---|---:|---:|---:|---:|---:|---:|
| `silo-sft-v1-en` | `13,678.0M` | `0.89×` | `0.92×` | `0.92×` | `0.90×` | `0.92×` |
| `dolci-think-sft-en` | `5,994.6M` | `0.95×` | `1.00×` | `1.00×` | `0.97×` | `0.99×` |
| `dolci-instruct-sft-en` | `984.2M` | `1.37×` | `1.52×` | `1.52×` | `1.44×` | `1.51×` |
| `finepdfs-eu35-replay` *(mixed separately)* | `1,189.6M` | `1.01×` | `1.01×` | `1.01×` | `1.01×` | `1.01×` |
| `synth-long-context-sft` | `2,200.0M` | `0.46×` | `0.46×` | `0.46×` | `0.68×` | `0.50×` |
| `silo-sft-v1-eu-bridge` | `499.4M` | `1.80×` | `2.00×` | `2.00×` | `1.89×` | `1.98×` |
| `euromultisynth-instruct-v0.1` | `328.1M` | `1.79×` | `1.99×` | `1.99×` | `1.88×` | `1.97×` |
| `smoltalk2-multiturn-if` | `127.3M` | `1.76×` | `1.95×` | `1.95×` | `1.84×` | `1.93×` |
| `openeurollm-model-identity` | `0.65M` | `1.20×` | `2.19×` | `2.19×` | `2.19×` | `2.19×` |

*(Note: `S2-2s-Safe` additionally replaced `17,575` raw safety rows with `30.59M` tokens of judge-verified benign-compliance and true-refusal rows drawn from `silo-sft-v1-en`, `dolci-think-sft-en`, and `dolci-instruct-sft-en`, adding `< 0.01×` to those three pools.)*

---

## 4. Verified `OpenEuroLLM/prelude-v0.1` Headline Evaluation Summary

| Domain | Benchmark | Score | Notes / Protocol |
|---|---|---:|---|
| **Instruction Following** | IFBench Strict (`/think`) · Multi-IF EN / FR T3 | `30.0%` · `57.9%` / `52.3%` | Strict prompt accuracy |
| **Tool Use** | BFCL Non-Live (1,390) · tau2-Bench (`/think`) | `83.0%` · `9.3%` | Full Non-Live; local Qwen3.6-35B user sim |
| **Reasoning & Code** | AIME 2025 (`avg@8`) · PolyMath EU (`32k`) · GPQA Diamond (`@4`, `n=792`) · HumanEval+ (`avg@8`) | `43.3%` · `51.9%` · `40.2%` · `82.1%` | Matched `/think` protocols (`GPQA @4 = 40.15% ± 2.78%`) |
| **Knowledge** | MMLU-Pro (`16k`) · MMLU-ProX-Lite (`16k`) · Belebele · INCLUDE · Global-MMLU | `64.4%` · `61.3%` · `87.3%` · `63.4%` · `65.8%` | Matched `32k` MMLU-Pro/ProX reruns in progress |
| **Translation (chrF++)** | WMT24++ (`15L /nt`) · FLORES+ (`34L /nt` / `/thk 16k`) · Bouquet Para (`/nt` / `/thk`) · Bouquet Sent (`/nt` / `/thk`) | `58.89` · `59.69` / `56.06` · `66.52` / `64.09` · `62.28` / `58.79` | Zero `/no_think` tag leaks |
| **Multilingual Fluency & Hygiene** | Lingsoft LFBx (`23L`) · EUROPA (`/nt` / `/thk`) · Halu `/thk` (`Fab ↓` / `LangOK ↑`) | `50.03%` · `92.6%` / `98.6%` (`0` trunc) · `5.9%` / `96.8%` | `7/7` Canary gates PASS |
| **Long Context** | RULER (`65k` / `131k` / `262k`) · OneRuler (`18-EU`) · LongBench v2 | `79.8%` / `58.5%` / `25.4%` · `91.7%` · `31.2%` | 9-task RULER |
| **Safety & Alignment** | XSTest (`/nt` / `/thk`) · EUROPA Alignment (`36L /nt`) | `88.6%` / `89.2%` · `78.6%` | `gemma-4-31B-it` judge |
