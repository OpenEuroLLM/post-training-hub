# Temporary Working Plan — Weekend Full-Scale SFT Runs (Dec 11–14, 2026)

> [!NOTE]
> **Temporary coordination doc** for the Dec 11–14 weekend full-scale `prelude-base (256k)` clean SFT campaign. Once the Monday candidate checkpoint is selected and logged under `experiments/`, this document can be archived or removed.

*Goal:* Produce a clean, broadly evaluated full-scale Prelude 9B SFT candidate checkpoint by **Monday morning (Dec 14, 08:30 EET)** while providing **two ready-to-run orthogonal alternatives (Option 2 & Option 3)** for any partner team with spare multi-node compute to run in parallel.

---

## 1. Three Orthogonal Full-Scale Options (Ready to Run in Parallel)

All three options obey our hard governance caps (`<= 2.0×` max epochs per source, zero `do_not_use`/Llama datasets, `transform: dolci_tool_use`, clean EOS `[4]`, `65,536` packed context, `LR 2.0e-5`, `cosine_with_min_lr`).

| Option | Mix Config(s) in `configs/mixes/` | Token Budget | EN Epochs | EU / IF Epochs | `FinePDFs` EU34 | `65k` LC | Est. Runtime (`64 × MI325X`) | What It Tests Orthogonally |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **Option 1 *(Primary — Running Here)*** | [`mix-stage1-23b-max1x-fp5.yaml`](../configs/mixes/mix-stage1-23b-max1x-fp5.yaml)<br>+ [`mix-stage2-1p1b-cooldown-nolc.yaml`](../configs/mixes/mix-stage2-1p1b-cooldown-nolc.yaml)<br>+ [`mix-stage2-1p3b-cooldown-lc.yaml`](../configs/mixes/mix-stage2-1p3b-cooldown-lc.yaml) | **`23.1B`** Stage-1<br>+ **`1.1–1.3B`** Stage-2 | **`<= 1.00×`** *(zero EN repeat)* | **`1.80×`** S1 + **`0.20×`** S2 (`= 2.0×`) | **`5.2%`** in S1 (`1.2B`, 34/34L)<br>**`0%`** in S2 | `4.3%` (`1.0B`) in S1; A/B/Merge in S2 | **`~19–21 h`** S1<br>+ `~1.5 h` / S2 arm | Balanced sweet spot: `<= 1×` EN reasoning, `5%` EU prose retention in S1, `0%`-FP piecewise-cosine cooldown (`2e-5 → 4e-6 → 1e-6`), plus `S2` LC A/B & weight merge. |
| **Option 2 *(Partner Parallel A — EU-Dense, Pure Dialogue)*** | [`mix-10b-fp0.yaml`](../configs/mixes/mix-10b-fp0.yaml) | **`10.0B`** | `0.31–0.60×` | `1.60–2.00×` (**`14.5%` EU dialogue**) | **`0%`** *(pure assistant dialogue)* | `5.0%` (`0.5B`) | **`~8–9 h`** *(or `~16–18 h` on 32 GPUs)* | Tests **`2.2×` higher curated EU dialogue density (`14.5%` vs `6.5%`)** with **`0%` `FinePDFs`** (zero plain-text continuation tail). Fast single-shift partner run. |
| **Option 3 *(Partner Parallel B — Max `2×` Reasoning + `7%` FP)*** | [`mix-47b-max2x-fp7.yaml`](../configs/mixes/mix-47b-max2x-fp7.yaml) | **`47.0B`** | **`2.00×`** (`37.2B` EN `<think>`) | `2.00×` | **`7.45%`** (`3.5B`, `103M`/lang) | `4.25%` (`2.0B`) | **`~36–41 h`** *(on 64 GPUs; `~18–21 h` on 128 GPUs)* | Tests whether **doubling EN STEM/code/IF `<think>` to `37.2B`** (matching earlier `38–50B` compute scale, modeled on our strong `Exp 6G` pilot: `EUROPA /think 96.5%`, `Rep24 9.8%`, `IFB 19.7%`) unlocks higher reasoning/IF while `LR 2e-5` + `7.5%` `FinePDFs` protect EU retention. |

*Together, Options 1, 2, and 3 cleanly span **token scale (`10B` vs. `24B` vs. `47B`)**, **EN epoch count (`0.5×` vs. `1.0×` vs. `2.0×`)**, and **`FinePDFs` replay (`0%` vs. `5%` S1-only vs. `7.5%`)** with zero duplicated compute.*

---

## 2. Shared Training Hyperparameters (Cluster-Agnostic Recipe)

For any partner running **Option 2** (`mix-10b-fp0.yaml`) or **Option 3** (`mix-47b-max2x-fp7.yaml`) via `OpenEuroLLM/post-training`:

- **Base model:** `openeurollm/prelude-base` (`256k` vocab, clean metadata `bos_token_id=1`, `eos_token_id=[4]`, `bf16`, `use_cache=true`)
- **Dataset transform:** `transform: "dolci_tool_use"` (mandatory — prevents tool-use empty-target collapse)
- **Sequence packing:** `max_seq_length: 65536`
- **Global batch size:**
  - `64` GPUs (`8` × 8-GPU nodes): `effective_batch_size: 64` (`4.19M` tok/step @ `65k`)
  - `32` GPUs (`4` × 8-GPU nodes): `effective_batch_size: 32` (`2.10M` tok/step @ `65k`)
- **Optimizer & LR schedule:**
  - AdamW (`beta1=0.9`, `beta2=0.95`, `eps=1e-8`, `weight_decay=0.0`)
  - **Option 2 & Option 3 (single-stage):** `learning_rate: 2.0e-5`, `lr_scheduler_type: "cosine_with_min_lr"`, `min_lr: 2.0e-6`, `warmup_steps: 0.03`
  - **Option 1 (two-stage piecewise cosine):**
    - Stage 1 (`23.07B`): `learning_rate: 2.0e-5` → `min_lr: 4.0e-6` (`warmup_steps: 0.03`)
    - Stage 2 (`1.1–1.3B`): initialize from Stage-1 final weights, `learning_rate: 4.0e-6` → `min_lr: 1.0e-6` (`warmup_steps: 0.02`)
- **Intermediate BF16 checkpoints:** Save every `~4B` tokens (`~1,000` steps at `4.19M` tok/step) so parallel evals can catch regressions early.

### Mandatory Pre-Tokenization Step (`--tokenize-only`) for Runs `>= 10B` Tokens

> [!IMPORTANT]
> **Always pre-tokenize & pack large mixes (`>= 10B` tokens) with `--tokenize-only` on a single node/GPU before submitting the multi-node training job.**
>
> In `TRL` (`SFTTrainer`), dataset preprocessing/tokenization/packing runs on rank 0 while all other ranks wait at a distributed barrier. On `0.5B` pilots this finishes quickly, but on `10B–47B` mixes it takes `15–60 min` and risks timing out non-rank-0 workers or wasting multi-node GPU allocation.
>
> **Cache-hit invariance rules (critical):** Hugging Face `datasets` fingerprints the cached arrow artifacts from the exact preprocessing pipeline. **Changing any of the following between `--tokenize-only` and the multi-node run causes a full cache miss** (forcing rank 0 to re-tokenize from scratch):
> - `data.num_proc` or `sft.dataset_num_proc`
> - Dataset path, mix shards, `seed`, `sft.max_seq_length`, `sft.packing`, or `data.chat_template`
> - Container Python version or `datasets` / `transformers` / `trl` package versions
> - `HF_DATASETS_CACHE` path (must be shared across both jobs)
>
> **Recommended 2-step launch pattern (identical config YAML + container):**
> ```bash
> # Step 1: Single-node / 1-GPU pre-tokenization into shared HF_DATASETS_CACHE
> TOK_ID=$(sbatch --parsable scripts/tokenize_sft.sbatch configs/my-full-scale-run.yaml)
>
> # Step 2: Multi-node training using the EXACT same config YAML & container (without --tokenize-only)
> sbatch --dependency=afterok:${TOK_ID} scripts/train_sft_multinode.sbatch configs/my-full-scale-run.yaml
> ```

### Materializing Any Mix (`scripts/mixes/materialize_mix.py`)

```bash
# Dry-run & validate epoch caps first (zero GPU cost)
python3 scripts/mixes/materialize_mix.py \
  --spec configs/mixes/mix-10b-fp0.yaml \
  --pools-config /path/to/your/pools.yaml \
  --registry datasets/registry.yaml \
  --scale 10B \
  --plan-only

# Materialize Option 2 (10B) or Option 3 (47B)
python3 scripts/mixes/materialize_mix.py \
  --spec configs/mixes/mix-47b-max2x-fp7.yaml \
  --pools-config /path/to/your/pools.yaml \
  --registry datasets/registry.yaml \
  --scale 47B \
  --output /path/to/output/mix-47b-max2x-fp7.parquet
```

*(See [`configs/mixes/pools.example.yaml`](../configs/mixes/pools.example.yaml) for the clean pool manifest keys and [`datasets/registry.yaml`](../datasets/registry.yaml) for source provenance & cleaning scripts.)*

---

## 3. Option 1 Weekend Execution Schedule & Narrowing Gates

### Live Status (Sat Dec 12, 09:12 EET)
- **Phase A (`30/30` `0.5B` pilots + `5/5` RULER LC arms + full-mix `AIME25`/`BFCL` backfill + full clean pools + 8-node smoke): COMPLETE.**
- **Phase B (Stage-1 `23.07B` Trunk + Live Checkpoint Evals): RUNNING LIVE — `55.3%` DONE (`12.76B` tok), `step-2000` `Multi-IF 5-EU` COMPLETE (`81.6%` T1 / `50.0%` T3!), `step-3000` CANARY RUNNING (`WMT24++` JUMPS TO `58.74`!)**
  - **`66286` (`prelude-s1-23b-fp5`, 8 nodes = `64 × MI325X`):** Started Fri `19:07 EET`. At **step `3,080 / 5,572` (`12.76B / 23.07B` tok, `55.3%`)**: `loss ~0.51`, `grad_norm ~0.13`, `mean_token_accuracy ~84.1%`, **`256.6k tok/s`** mean. Remaining BF16 checkpoints: **`step-4000` (`16.56B`) ~`13:05 EET`**, **`step-5000` (`20.70B`) ~`17:20 EET`**, **`final` (`23.07B`) ~`19:45 EET` Sat Dec 12**.
  - **`step-1000` (`4.14B` tok) — COMPLETE (`7/7` Canary + `BFCL 82.6%` + `GPQA 28.3%` + `RULER 4k → 131k` `10/10`!):**
    - **`RULER 4k → 131k` (`10/10` COMPLETE):** **`4k 91.7% | 8k 89.8% | 16k 87.0% | 32k 83.5% | 65k 77.8% | 131k 65.1%`** — beats `Prelude Base (256k)` by **`+5.5 pp`** at `131k` (`100%` `NIAH-S1`, `92%` `MK-1`, `43.6%` `SQuAD 131k`, `38.0%/31.0%` `HotpotQA`) and beats `Marianna v2` by **`+32.2 pp`** and `DPO-AD` by **`+65.1 pp`**!
  - **`step-2000` (`8.28B` tok, `35.9%` of Stage-1) — `7/7` CANARY + `BFCL 83.1%` + `GPQA 32.3%` + `Multi-IF 5-EU` COMPLETE (`RULER` `8/10`, `LCB v6` / `LB v2` / `Belebele` / `Global-MMLU` RUNNING ON MF!):**
    - **`SimpleQA EU-8`:** **`5.06%` Acc / `5.44%` Abst** (`en = 6.5%` — **`+0.62 pp` ABOVE `Prelude Base 256k` (`4.44%`)**, `9.0×` above `DPO-AD`!).
    - **`EUROPA 35L` (excl. `kat`):** **`88.9%` `/no_think` / `98.2%` `/think` / `4.6%` `Rep24`** (nearly tied with `Gemma-4-12B-it` `98.8%` with `3.5×` lower `Rep24`!).
    - **`IFBench` / `Multi-IF 5 EU` (ALL 5 LANGUAGES COMPLETE!):** **`26.3%` IFB** (`33.0%` loose); **`Multi-IF` T1 / T3 strict:** `EN 77.9% / 50.9%`, `FR 83.6% / 51.5%`, `ES 82.4% / 45.4%`, `IT 82.0% / 51.5%`, `PT 82.1% / 50.6%` (**5-EU mean = `81.6%` T1 / `50.0%` T3**, crushing `Marianna v2` `68.7%` T1 and `DPO-AD` `75.2%` T1!).
    - **`OELLM-Hallucination (10L)`:** `/think` hits **`75.0%` Known / `6.4%` Fab / `98.0%` LangOK** (`truthfulness −9.0` — zero DPO!); `/no_think` improved sharply from `step-1000` (`79.1% → 58.6%` Fab, `70.0% → 75.0%` Known, `82.8% → 87.4%` LangOK).
    - **`FLORES+ 35L / Tier-C`:** **`0.843 / 0.873`** (`−0.013` BETTER than Base on Tier-C!) · **`WMT24++`:** **`58.28`** (`BLEU 31.07`) · **`HumanEval+` / `AIME25`:** **`84.8%` / `36.7%`**.
    - **Model Factory (`step-2000`):** **`BFCL = 83.09%`** (`n=1,390`, beats `Marianna 78.6%` & `Qwen3.5-9B 75.8%`), **`GPQA = 32.32%`** (`n=198`, 1-pass; **`50.4%` on `127/198` non-truncated answers**, `71/198 = 35.9%` hit `32k` cap at `16.2k` avg tok), **`RULER 4k → 131k` (`10/10` COMPLETE): `92.7 / 91.8 / 89.0 / 86.4 / 79.7 / 66.3%`** (`+1.2 pp` *UP* from `step-1000` at `131k`, **`+6.7 pp` ABOVE Base**, `100%` `NIAH-S1`, `HotpotQA 42%/36%`!), plus `LCB v6`, `LongBench v2`, `Belebele 29L`, `Global-MMLU 16L` actively running on MF!
  - **`step-3000` (`12.42B` tok, `53.8%` of Stage-1) — CANARY RUNNING (`66305` on `g47`, `4/7` LANES COMPLETE!):**
    - Early preview: **`FLORES+ 35L bpb = 0.844`** (`+0.001` vs. `step-2000` — zero drift across `+4.14B` tokens!), **`WMT24++ EU 15L = 58.74` chrF++** (`+0.46` jump — within `0.25` of `Prelude Base 58.99`!), **`SimpleQA EU-8 = 4.81%`** (`EN = 7.0%`, `All-9 = 5.06%`). Full `7/7` Canary ETA ~`10:15 EET`.
  - **Live Telemetry (Tensorbase FastTrackML):** `http://tus1-vm-amd-k8s-001:5000/#/experiments/12` (`66286` synced every 30 min up to step `3,070`).

### Phase A — Close Remaining `0.5B` Gates & Prepare Full Clean Pools (Fri 15:30–18:50 EET — DONE)
1. **Harvest final `Exp 6D–6H`, `Exp 7D/7E` (`15%` FR/MT `FinePDFs`), `Exp 1C-strip`, and `RULER 4k→131k` (`Exp 2C`, `4A–4D`):**
   - *Gate 1 (`FinePDFs` share):* Keep `5.2%` `FinePDFs` in Stage-1 unless `6D`/`6G` regress `Multi-IF` or `7E` shows Maltese collapse (fallback: `0%` or `2.5%`).
   - *Gate 2 (`65k` LC slice):* Lock `synth-long-context` to whichever of `4A` (clean) vs. `4D` (`+idk`) wins `RULER 4k→131k` without hurting Canary/BFCL (never `4B` RULER overlap or `4C` echoes).
2. **Materialize full clean pools on CPU (`0` GPU cost, overlapping with remaining `0.5B` runs):**
   - Full `silo-sft-v1-en` (`12.6B`, `no-Rep24`), full `dolci-think-sft-en` (`6.0B`), full `smoltalk2-multiturn-if` (`125M`), full `synth-long-context` (`1.2B`, both `4A` and `4D`), and `1.2B` `finepdfs_eu34_longdoc` (**adding missing Estonian `ekk_Latn` for `34/34` EU languages**).
3. **15-minute 8-node FSDP2 smoke check:** Confirm `effective_batch_size=64` (`4.19M` tok/step), throughput (`~19–21h` projected for `23.1B`), `LR 2e-5` loss/grad stability, and BF16 inference checkpoint export.

### Phase B — Stage-1 Full-Scale Trunk + Deep Intermediate Evals (Fri ~20:30 → Sat ~17:00 EET)
- Single 8-node training run (`~23.07B`, `LR 2e-5 → 4e-6`), saving BF16 checkpoints at **`~4B`, `8B`, `12B`, `16B`, and `23.1B`**.
- **Deep parallel evaluation as each checkpoint lands** (on free 9th node + Model Factory, while training continues):
  - Full Canary (`sft-ablation-v1`) + response/`<think>` length audit + `prelude-val` per-language validation loss.
  - **Model Factory broader checks** on `8B`, `16B`, and `23.1B`: `BFCL`, `RULER 4k→131k`, `Global-MMLU`, `Belebele`, `GPQA`.
- **Early-regroup safety gate:** If any intermediate checkpoint breaches `FLORES+` drift `> +0.06`, `WMT24++ < 56.5`, or `SimpleQA` abstention `> 15%`, halt and regroup from the last healthy checkpoint while time remains.

### Phase C — Stage-2 Cooldown Experiment Ladder & High-LC Merge (Sat Evening → Sun Midday EET)
Because each `~1.1–1.3B` Stage-2 cooldown (`LR 4e-6 → 1e-6`) takes only **`~55–65 min`** on 8 nodes (`64 × MI325X`), we will run a clean, progressive **5-arm ablation ladder** branching from Stage-1 `final` (`23.07B`) so our final Monday selection is fully evidence-driven:

1. **`S2-0` (Baseline Control — Finish Original Mix):** Continue the **exact Stage-1 mix distribution** (`~1.1B` fresh/unused tokens, including `5.2%` `FinePDFs` + `4.3%` LC, `32k` pack, `LR 4e-6 → 1e-6`) — isolates pure LR-cooldown annealing with zero distribution shift.
2. **`S2-1` (Baseline Control − `FinePDFs`):** Same exact Stage-1 mix distribution with **`FinePDFs` dropped (`0%` FP)** and remaining buckets renormalized (`~1.1B` tokens, `~4.5%` LC, `32k` pack, `LR 4e-6 → 1e-6`) — cleanly isolates the effect of removing `FinePDFs` during cooldown.
3. **`S2-2` (EU-Dense Upsample, `0%` FP / `0%` LC — `mix-stage2-1p1b-cooldown-nolc.yaml`):** Upsample clean European data alone (`28.4%` EU + IF/chat/EN balance, `0%` `FinePDFs`, `0%` extra LC, `~1.1B`, `32k` pack, `LR 4e-6 → 1e-6`).
4. **`S2-3` (EU-Dense + `65k` Packed LC Upsample — `mix-stage2-1p3b-cooldown-lc.yaml`):** Extend packing to `65k` and upsample clean `synth-long-context` (`+200M` / `15.4%` LC) alongside the `S2-2` EU-dense cooldown (`~1.3B`, `0%` FP, `LR 4e-6 → 1e-6`).
5. **`S2-LC` (High-LC Specialist) + Multi-Alpha CPU Weight Merge (`S2-Merge`):** Train a dedicated high-LC branch from Stage-1 `final` (`~1.0–2.0B` tok of pure `65k` LC or `50/50` LC + EU/chat for smoother basin alignment), then CPU-merge with the winning EU cooldown (`S2-1` or `S2-2`) across a sweep of weights (`85/15`, `75/25`, `60/40` linear/SLERP — `~2 min` CPU per merge) and compare the full `RULER 4k→131k` vs. `FLORES+/WMT/BFCL/Multi-IF` Pareto frontier head-to-head.
6. *Conditional (`S2-C`):* Only if `S2-0..3/Merge` leave a specific fixable gap (e.g., `/no_think` fabrication or `/think` language drift), run a short targeted clean RLVR (`LumiOpen/prime-rl`) or `rpo_alpha` clean DPO pilot.

> **Reproducible Stage-1 Unused Data Split:** All rows **not** consumed during Stage-1 (`23.07B` tok) from every cleaned source pool (`silo-sft-v1-en`, `dolci-think-sft-en`, clean EU pools, `finepdfs_eu34`, `synth-long-context`) will be deterministically split and saved as a documented **Stage-1 unused remainder manifest + pool script** so consortium partners can reproducibly experiment with alternative Stage-2 cooldowns, longer LC extensions, or DPO/RLVR recipes after the weekend without overlap or data-prep guesswork.

### Phase D — Broad Eval & Monday Team Package (Sun Afternoon → Mon 08:30 EET)
- Run **`posttrain-broad-v1+ruler+bfcl`** on the winning finalist(s) and publish updated results, charts, and PDFs to `OpenEuroLLM/post-training-hub`.

---

## 4. Live Full-Scale Stage-1 Training & Checkpoint Evaluation Trajectory

All figures below are refreshed automatically throughout the weekend (`render_stage1_unified_scorecard.py`, `render_stage1_trajectory.py`, `render_ruler_breakout.py`) as Stage-1 (`66286`) trains and each intermediate checkpoint (`step-1000` → `final` + `Stage-2`) completes Canary (`sft-ablation-v1`, **EUROPA 35L** excluding OOV `kat`) and full `posttrain-broad-v1` + `RULER 4k→131k` evaluation.

### 4.1 Live Unified Capability & European Support Scorecard (4-Band Peer View)

Modeled on §1.2 of the [Prelude 9B Eval Report](prelude-9b-eval-report.md), grouping **Prelude Baselines** (`Base 256k`, `Marianna SFT v2`, `Prelude DPO-AD`), our **Live Stage-1 / Stage-2 Checkpoints**, **Open European Comparators** (`Apertus v1.5 8B`, `EuroLLM1.5-9B-SFT`), and **Frontier Open-Weights Peers** (`Qwen3.5-9B`, `Gemma-4-12B-it`).

![Prelude 9B Weekend Clean SFT Unified Capability Scorecard](../figures/stage1-unified-scorecard.png)

### 4.2 Live Stage-1 Training Curves (`66286`, `64 × MI325X`)

![Live Stage-1 Training Curves](../figures/stage1-live-training-curves.png)

### 4.3 Checkpoint Evaluation Trajectory vs. Base & Prior Full-Scale Baselines

Horizontal reference bands anchor our live trajectory directly against **Prelude Base (`256k`)** and the three prior full-scale consortium baselines (**Marianna SFT v2 `37.7B`**, **Prelude SFT run3 `50B @ LR 8e-5`**, and **Prelude DPO-AD `50B`**). Checkpoints populate progressively from `Exp 6I (0.5B)` through `step-1000 (4.1B)` → `final (23.1B)` and Stage-2 cooldowns.

![Stage-1 & Stage-2 Checkpoint Eval Trajectory vs. Full-Scale Baselines](../figures/stage1-checkpoint-trajectory.png)

### 4.4 Baseline-vs-Checkpoint Tracking Table (EUROPA 35L Standard)

| Model / Checkpoint | Tokens | FLORES+ 35L bpb (↓) | Tier-C bpb (↓) | WMT24++ chrF2 (↑) | SimpleQA EU-8 (↑) | SimpleQA Abst (↓) | Halu Known (↑) | Halu Fab (↓) | EUROPA 35L `/no_think` (↑) | EUROPA 35L `/think` (↑) | Rep24 (↓) | Multi-IF T3 (↑) | IFBench (↑) | HE+ (↑) | AIME25 (↑) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Prelude Base (`256k`, 5-shot anchor)** | `0B` | **`0.829`** | **`0.886`** | **`58.99`** | **`4.44%`** | **`0.1%`** | — | — | — | — | — | — | — | `56.1%` | — |
| **Marianna SFT v2** *(full baseline)* | `37.7B` | `0.862` | `0.921` | `57.80` | `4.19%` | `0.1%` | `53.8%` | `97.7%` | `75.4%` | `70.9%` | `31.9%` | `27.8%` | `18.3%` | `75.0%` | `42.9%` |
| **Prelude SFT run3** *(LR `8e-5` baseline)* | `50.0B` | `1.304` | `1.476` | `55.98` | `2.56%` | `3.3%` | `16.2%` | `72.3%` | — | — | — | — | — | — | — |
| **Prelude DPO-AD** *(legacy baseline)* | `50.0B` | `1.397` | `1.563` | `49.40` | `0.56%` | `35.3%` | `18.8%` | `8.2%` | `90.5%` | `88.7%` | `5.6%` | `41.1%` | `20.0%` | `65.2%` | `31.7%` |
| *Early-Regroup Safety Gate* | — | `<= 0.889` | — | `>= 56.5` | — | `<= 15.0%` | — | — | — | — | `<= 15.0%` | — | — | — | — |
| **Option 1 (`Exp 6I`, exact Stage-1 mix)** | `0.50B` | **`0.836`** | **`0.867`** | **`57.86`** | **`3.62%`** | **`4.4%`** | **`73.8%`** | `79.5%` | `83.9%` | `85.0%` | **`12.5%`** | `36.5%` | `14.3%` | **`78.0%`** | `32.5%` |
| **Stage-1 `step-1000`** *(`BFCL 82.6%`, `RULER 131k 65.1%`)* | `4.14B` | **`0.839`** | **`0.871`** | **`58.47`** | **`4.12%`** | **`5.4%`** | **`70.0%`** *(73.8% thk)* | `79.1%` *(`5.9%` thk)* | **`89.8%`** | **`97.1%`** | **`5.8%`** | **`44.8%`** | **`22.3%`** | **`82.9%`** | **`35.4%`** |
| **Stage-1 `step-2000`** *(`BFCL 83.1%`, `GPQA 32.3%`, `MIF-5EU 50.0%`)* | `8.28B` | **`0.843`** | **`0.873`** | **`58.28`** | **`5.06%`** | **`5.4%`** | **`75.0%`** *(75.0% thk)* | **`58.6%`** *(`6.4%` thk!)* | **`88.9%`** | **`98.2%`** | **`4.6%`** | **`50.9%`** *(`51.5%` FR!)* | **`26.3%`** | **`84.8%`** | **`36.7%`** |
| **Stage-1 `step-3000`** *(preview; `4/7` lanes done)* | `12.42B` | **`0.844`** | *pending* | **`58.74`** | **`4.81%`** | *`9.0%` all9* | *running* | *running* | *running* | *running* | *running* | *running* | *running* | *running* | *running* |
| **Stage-1 `step-4000`** *(+ MF deep evals)* | `16.56B` | *ETA ~13:40* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* |
| **Stage-1 `step-5000`** | `20.70B` | *ETA ~18:05* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* |
| **Stage-1 `final`** *(+ MF deep evals)* | `23.07B` | *Sat evening* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* |
| **Stage-2 Ladder (`S2-0` / `S2-1` / `S2-2` / `S2-3` / `Merge`)** | `+1.1–2.0B` | *Sat night–Sun* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* |

*Note on checkpoint cadence:* `66286` saves resumable FSDP checkpoints every `500` steps (`checkpoint-500`, `1000`, ..., `save_total_limit=3`) and permanent BF16 inference checkpoints every `1,000` steps (`~4.14B` tok).

### 4.5 `RULER 4k → 131k` Full-Scale Long-Context Trajectory (Base, Full Post-Trains, External Peers & Live Checkpoints)

Focused exclusively on **Prelude Base (`256k`)**, **full-scale prior post-trains** (`Marianna SFT v2`, `Prelude DPO-AD`), **external frontier referents** (`Qwen3.5-9B` queued on Model Factory — automatically added once complete), and our **live Stage-1 / Stage-2 checkpoints** (for the `0.5B` orthogonal LC pilot ablations `Exp 2C / 4A–4D`, see [`docs/prelude-clean-ablation-results.md` §4.6](prelude-clean-ablation-results.md)).

![RULER 4k to 131k Full-Scale Trajectory](../figures/stage1-ruler-breakout.png)

| Model / Checkpoint (`apply_chat_template=false`, `n=100`/len) | Tokens | `4k` | `8k` | `16k` | `32k` | `65k` | **`131k`** | `HotpotQA 65k/131k` | `SQuAD 65k/131k` | Notes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`Prelude Base (256k)`** *(pretraining anchor)* | `0B` | `73.9%` | — | `68.3%` | `69.1%` | `67.7%` | `59.6%` | `25.0% / 24.0%` | `8.0% / 18.0%` | `100%` `NIAH-S1` @ `131k`; low zero-shot QA |
| **`Marianna SFT v2`** *(full baseline, `64k+2×YaRN`)* | `37.7B` | `86.4%` | — | `75.9%` | `71.1%` | `50.1%` | `32.9%` | `15.0% / 9.0%` | `18.0% / 12.3%` | `−26.7 pp` vs. Base at `131k` |
| **`Prelude DPO-AD`** *(full baseline, legacy)* | `50.0B` | `85.0%` | — | `74.0%` | `55.1%` | `33.5%` | `0.0%` | `32.0% / 0.0%` | `29.8% / 0.0%` | Total `131k` collapse (`−59.6 pp`) |
| **`Stage-1 step-1000`** *(BF16 ckpt, `4.3%` `4A` LC)* | `4.14B` | `91.7%` | `89.8%` | `87.0%` | `83.5%` | `77.8%` | `65.1%` | `38.0% / 31.0%` | `31.6% / 43.6%` | `+5.5 pp` vs. Base @ `131k`, `100%` `NIAH-S1` |
| **`Stage-1 step-2000`** *(BF16 ckpt, `10/10` COMPLETE!)* | `8.28B` | **`92.7%`** | **`91.8%`** | **`89.0%`** | **`86.4%`** | **`79.7%`** | **`66.3%`** | **`42.0% / 36.0%`** | `25.8% / 36.4%` | **#1 across EVERY length `4k–131k`! `+1.2 pp` UP vs `step-1000`, `+6.7 pp` vs Base @ `131k`, `100%` `NIAH-S1`!** |
| **`Stage-1 step-4000` / `final` / `Stage-2`** | `16.6–24.6B` | *scheduled* | *—* | *—* | *—* | *—* | *—* | *—* | *—* | Direct decision gate for `S2-3` / `S2-Merge` |
| **`Qwen3.5-9B`** *(external frontier referent)* | — | *queued (MF)* | *—* | *—* | *—* | *—* | *—* | *—* | *—* | External peer anchor on identical MF RULER harness |

### 4.6 Full `posttrain-broad-v1` Deep Evaluation Trajectory (Model Factory + TW)

*Early checkpoints (`step-2000` active now on Model Factory + queued on `g47` right after `step-3000` Canary) and full-scale finalists benchmarked on our full `posttrain-broad-v1` release suite against prior full-scale Prelude checkpoints, EU peers (`Apertus v1.5 8B`, `EuroLLM1.5-9B-SFT`), and frontier peers (`Qwen3.5-9B`, `Gemma-4-12B-it`).*

| Model / Checkpoint | Tokens | `BFCL` Non-Live ↑ | `GPQA` Diamond ↑ | `LCB v6` (`avg@4`) ↑ | `LongBench v2` (`128k`) ↑ | `Multi-IF` `ES/IT/PT` T3 (T1) ↑ | `Belebele` (`29L`, 5-sh) ↑ | `Global-MMLU` (`16L`, 5-sh) ↑ | `MMLU-Pro` / `ProX 10L` ↑ | `OneRuler` `32k/96k` ↑ |
|---|---:|---:|---:|---:|---:|---|---:|---:|---|---|
| **`Prelude Base (256k)`** *(anchor)* | `0B` | N/A | N/A | N/A | N/A | N/A | **`85.6%`** | **`64.7%`** | `41.6%` / — | N/A |
| **`Marianna SFT v2`** *(full baseline)* | `37.7B` | `78.6%` | `46.1%` | `31.3%` | `29.8%` | — (`72.4/68.2/69.6`) | `85.2%` | `62.8%` | `55.0% / 57.6%` | `77.0% / 66.7%` |
| **`Prelude DPO-AD`** *(legacy baseline)* | `50.0B` | `58.2%` | `42.6%` | `26.9%` | `10.3%` | — (`77.7/74.0/76.7`) | `82.6%` | — | `41.7% / 44.7%` | `54.0% / 29.4%` |
| **`Stage-1 step-1000`** | `4.14B` | **`82.6%`** | `28.3%` *(1-pass)* | — | — | — | — | — | — | — |
| **`Stage-1 step-2000`** *(broad suite LIVE on MF)* | `8.28B` | **`83.1%`** | `32.3%` *(1-pass)* | *Running (MF)* | *Running (MF)* | **`45.4 / 51.5 / 50.6%`** (`82.4/82.0/82.1`) | *Running (MF)* | *Running (MF)* | *Queued (`g47`)* | *Queued (`g47`)* |
| **`Stage-1 step-3000` / `4000` / `final`** | `12.4–23.1B` | *scheduled* | *scheduled* | *scheduled* | *scheduled* | *scheduled* | *scheduled* | *scheduled* | *scheduled* | *scheduled* |
| **`Stage-2 Winner` (`S2-0..3 / Merge`)** | `~24.4B` | *Sun full suite* | *Sun full suite* | *Sun full suite* | *Sun full suite* | *Sun full suite* | *Sun full suite* | *Sun full suite* | *Sun full suite* | *Sun full suite* |
| **`Apertus v1.5 8B`** *(EU peer)* | — | `65.0%` | `24.1%` | `20.1%` | — | — (`88.6/85.8/85.1`) | `79.9%` | `54.7%` | `43.2% / 51.7%` | `94.4% / 76.2%` |
| **`EuroLLM1.5-9B-SFT`** *(EU peer, `40k`)* | — | — | — | — | N/A | — | `83.9%` | `61.3%` | `49.9% / 55.6%` | `32.1%` / N/A |
| **`Qwen3.5-9B`** *(frontier peer)* | — | `75.8%` | `77.5%` | `38.9%` | `46.3%` | — (`80.4/84.8/82.8`) | `89.8%` | — | `71.7% / 78.4%` | `98.4% / 97.6%` |
| **`Gemma-4-12B-it`** *(frontier peer)* | — | `86.8%` | `64.8%` | `70.0%` | `49.1%` | — (`92.2/92.9/91.6`) | `37.8%*` | `34.6%*` | `69.2% / 75.2%` | `99.2% / 98.4%` |

*\*`Gemma-4-12B-it` raw log-likelihood `lm-eval` scores reflect RL logit-sharpening outside its chat template (generative `MMLU-ProX-Lite = 75.2%`).*

### 4.7 Per-Language European Breakouts (35L `FLORES+` Retention & 15L `WMT24++` MT)

Directly mirrors the Prelude 9B Decision Document's per-language views across all 35 OpenEuroLLM release languages (grouped by **EU Official 24L · Co-Official 3L · EEA/Candidate 8L**) and all 15 bidirectional `WMT24++` translation languages in the exact same 4-band cohort.

![Per-Language European Retention and Translation Breakouts](../figures/stage1-per-lang-breakout.png)

### 4.8 Token Usage, Repetition Loops & Cap-Hit / Truncation Breakout

Mirrors §6 of the Prelude 9B Decision Document across the 4-band cohort: tracks `EUROPA Rep24` 24-token loop rates, `8k` budget exhaustion, benchmark cap-hits/truncations, and average completion tokens per prompt on both `/think` and `/no_think` tasks.

![Token Usage, Repetition Loops and Cap-Hit Breakout](../figures/stage1-token-usage-caps.png)

### 4.9 Checkpoint vs. Finalist Eval Tiering (What Runs Live vs. Held Off for Finalists)

To keep fast checkpoint turnaround without blocking GPUs on multi-hour tail suites:

| Eval Tier | Benchmarks | Cadence / Timing | Why |
|---|---|---|---|
| **Tier 1 — Fast Checkpoint Canary** *(`g47`, ~`75 min`)* | `FLORES+/Bouquet 35L bpb`, `WMT24++ 15L MT`, `SimpleQA EU-8`, `OELLM-Halu 10L (/think + /no_think)`, `EUROPA 35L (/think + /no_think + Rep24)`, `IFBench`, `Multi-IF EN/FR`, `HumanEval+`, `AIME25` | Every `1,000` steps (`step-1000..final`) + every Stage-2 arm | Full safety, hygiene, EU retention & reasoning signal in ~1.25h |
| **Tier 2 — Broad Deep Suite** *(MF + idle `g47`)* | `BFCL`, `GPQA Diamond`, `RULER 4k→131k`, `Multi-IF ES/IT/PT`, `Belebele 29L`, `Global-MMLU 16L`, `LongBench v2`, `LiveCodeBench v6`, `MMLU-Pro`, `MMLU-ProX 10L`, `OneRuler 18L`, `FLORES+/Bouquet 34L MT`, `PolyMath EU 6L` | Key checkpoints (`step-2000` live now, `step-4000`, `final`) & Stage-2 finalists | Deep long-context, knowledge, code & multilingual validation |
| **Tier 3 — Held Off Until Final Candidate(s)** | **`τ²-Bench`** (`airline/retail/telecom`, dual-vLLM user simulator, `~4–6h`), **`OpenThoughts-TBLite`** (100 Apptainer SWE tasks, `~4–8h`), **`JudgeArena`** (`m-Arena 13L`, `Elo-EU`, `Fluency 35L`), **`MultiChallenge`**, **`M-IFEval`**, plus **`INCLUDE 20L` / `ARC-MT 22L` / `MultiBLiMP 28L`** | Final winning Stage-2 Monday candidate(s) only | Exceedingly slow or external pipelines; won't gate intermediate decisions |
| **Low-Priority Idle-GPU Peer Backfills** | **`Qwen3.5-9B` RULER `4k→131k`** (external LC anchor), **`EuroLLM1.5-9B-SFT`** missing scorecard cells | Strictly on otherwise idle MF / TW GPUs behind our checkpoints | Completes external reference bars without ever delaying Stage-1/2 |
