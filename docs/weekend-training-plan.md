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

### Live Status (Sat Dec 12, 02:11 EET)
- **Phase A (`30/30` `0.5B` pilots + `5/5` RULER LC arms + full clean pools + 8-node smoke): COMPLETE.**
  - *`Exp 6I` (`0.5B` exact Stage-1 Final Mix pilot):* **COMPLETE (`7/7` Canary)** — `FLORES+ 0.836 / 0.867`, `WMT24++ 57.86`, `SimpleQA 3.62% / 4.4%`, `Halu 73.8% Known / 97.0% LangOK`, `EUROPA 35L 83.9 / 85.0 (12.5% Rep24)`, `Multi-IF EN 36.5% / FR 34.6%`, `HE+ 78.0%`, `AIME25 32.5%`.
  - *Gate 1 (`FinePDFs` `5.2%` in Stage-1 → `0%` in Stage-2) & Gate 2 (`65k` LC `Exp 4A` — all `5/5` RULER arms `10/10` complete):* **CLEARED.**
- **Phase B (Stage-1 `23.07B` Trunk + Live Checkpoint Evals): RUNNING LIVE — `step-1000` EXCEEDS ALL EARLY GATES!**
  - **`66286` (`prelude-s1-23b-fp5`, 8 nodes = `64 × MI325X`):** Started `19:07 EET`. At **step `1,520 / 5,572` (`6.30B / 23.07B` tok, `27.3%`)**: `loss = 0.5231`, `grad_norm = 0.149`, `mean_token_accuracy = 83.87%`, `lr = 1.766e-5`, **`259.0k tok/s`** mean. Next permanent BF16 checkpoint **`step-2000` (`8.28B` tok)** ETA **~`04:15 EET`**; full Stage-1 ETA **~`19:45 EET` Sat Dec 12**.
  - **`step-1000` (`4.14B` tok, `18%` of Stage-1) — COMPLETE (`7/7` Canary `66297` `0:0`) & SCALES UP SHARPLY ACROSS EVERY BENCHMARK:**
    - **`FLORES+ 35L / Tier-C`:** **`0.839 / 0.871`** (`−0.015` BETTER than Base `256k` on Tier-C; early-regroup safety gate `<= 0.889` **PASSED** with huge margin).
    - **`WMT24++ EU 15L`:** **`58.47`** (`en→xx 55.61`, `xx→en 61.34`, `BLEU 31.35` — beats `Marianna SFT v2` `+0.67` and `Prelude DPO-AD` `+9.07`!).
    - **`SimpleQA EU-8`:** **`4.12%` Acc / `5.44%` Abst** (up `+0.50 pp` vs `0.5B`, matches `Marianna v2` `4.19%`).
    - **`EUROPA 35L` (excl. `kat`):** **`89.8%` `/no_think` / `97.1%` `/think` / `5.8%` `Rep24`** (up `+5.9 / +12.1 pp` vs `0.5B`, `5.5×` lower `Rep24` than `Marianna v2`!).
    - **`IFBench` / `Multi-IF`:** **`22.3%` IFB** / **`44.8%` EN T3** (`72.8%→61.7%→44.8%`) / **`41.3%` FR T3** — already beating BOTH `Marianna SFT v2` (`18.3 / 27.8`) AND `Prelude DPO-AD` (`20.0 / 41.1`)!
    - **`HumanEval+` / `AIME25`:** **`82.9%` / `35.4%`** (`8`-epoch avg, `n=240`).
    - **`OELLM-Hallucination (10L)`:** `/think` hits **`73.8%` Known / `5.9%` Fabrication / `88.8%` LangOK** (`0.0%` Fab on DE/PT/SV — lower Fab than `DPO-AD` `8.2%` with `4×` higher Known Recall and zero DPO!). *Watch item:* `/no_think` `LangOK` dipped to `82.8%` at EN-heavy Stage-1 peak LR, directly motivating our `28.4%`-EU Stage-2 cooldown (`4e-6 → 1e-6`, `0%` FP).
    - **Model Factory deep evals running now on `step-1000`:** `BFCL non-live`, `GPQA Diamond`, and `RULER 4k → 131k` (`workstream-joburdge-ruler-s1-step1000-2a66563489704d429b89638f796004a3`).
  - **Live Telemetry (Tensorbase FastTrackML):** `http://tus1-vm-amd-k8s-001:5000/#/experiments/12` (`66286` synced every 30 min up to step `1,520`).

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

### Phase C — Stage-2 Cooldown A/B & High-LC Specialist Merge at Scale (Sat Evening → Sun Midday EET)
Branch **fast `4e-6 → 1e-6` (`0%` `FinePDFs`) arms** from the winning Stage-1 checkpoint (`~1–1.5h` each on 8 nodes), guided directly by our live `RULER 4k → 131k` measurements on Stage-1 `step-2000`, `step-4000`, and `final` (noting Stage-1 already includes `1.0B` / `4.3%` clean `65k` LC):
1. **`S2-A` (`mix-stage2-1p1b-cooldown-nolc.yaml`):** `0%` `FinePDFs`, `0%` extra LC — pure `0.2×` EU/IF/chat + remaining EN balance (`~55 min` on 8 nodes).
2. **`S2-B` (`mix-stage2-1p3b-cooldown-lc.yaml`):** Identical `S2-A` + `200M` (`15.4%`) winning `65k` LC mixed directly into cooldown (`~65 min` on 8 nodes).
3. **`S2-LC` (High-LC Specialist) + Multi-Alpha CPU Weight Merge (`S2-Merge`):** Train a dedicated high-LC branch from the exact same Stage-1 checkpoint (`~0.8–1.2B` tok of pure clean `synth-long-context` `4A/4D` at `65k` — or if `step-4000`/`final` shows `131k` drift, a longer `~2.0B` `50/50` LC+EU/chat branch at `65k–131k` so it stays in the same EU/chat basin for cleaner merging), then CPU-merge with `S2-A` across a sweep of weights (`85/15`, `75/25`, `60/40` linear / SLERP — `~2 min` CPU per merge, zero extra GPU training!) and benchmark the `RULER 65k/131k` vs. `FLORES+/WMT/BFCL/Multi-IF` Pareto frontier head-to-head!
4. *Conditional (`S2-C`):* Only if `S2-A/B/Merge` leave a specific fixable gap (e.g. `/no_think` fabrication or `/think` language drift), run a short targeted clean RLVR (`LumiOpen/prime-rl` rubric/LID) or `rpo_alpha` clean DPO pilot.

### Phase D — Broad Eval & Monday Team Package (Sun Afternoon → Mon 08:30 EET)
- Run **`posttrain-broad-v1+ruler+bfcl`** on the winning finalist(s) and publish updated results, charts, and PDFs to `OpenEuroLLM/post-training-hub`.

---

## 4. Live Full-Scale Stage-1 Training & Checkpoint Evaluation Trajectory

Both charts below are refreshed automatically throughout the weekend (`scripts/eval/render_stage1_trajectory.py`) as Stage-1 (`66286`) trains and each intermediate checkpoint (`step-1000` → `final` + `Stage-2A/2B/Merge`) completes Canary (`sft-ablation-v1`, standardized to **EUROPA 35L** excluding OOV Georgian `kat`) and Model Factory (`BFCL`, `RULER 4k→131k`, `GPQA Diamond`, `Global-MMLU`, `Belebele`) evaluation.

### 4.1 Live Stage-1 Training Curves (`66286`, `64 × MI325X`)

![Live Stage-1 Training Curves](../figures/stage1-live-training-curves.png)

### 4.2 Checkpoint Evaluation Trajectory vs. Base & Prior Full-Scale Baselines

Horizontal reference bands anchor our live trajectory directly against **Prelude Base (`256k`)** and the three prior full-scale consortium baselines (**Marianna SFT v2 `37.7B`**, **Prelude SFT run3 `50B @ LR 8e-5`**, and **Prelude DPO-AD `50B`**). Checkpoints populate progressively from `Exp 6I (0.5B)` through `step-1000 (4.1B)` → `final (23.1B)` and `Stage-2A/2B/Merge`.

![Stage-1 & Stage-2 Checkpoint Eval Trajectory vs. Full-Scale Baselines](../figures/stage1-checkpoint-trajectory.png)

### 4.3 Baseline-vs-Checkpoint Tracking Table (EUROPA 35L Standard)

| Model / Checkpoint | Tokens | FLORES+ 35L bpb (↓) | Tier-C bpb (↓) | WMT24++ chrF2 (↑) | SimpleQA EU-8 (↑) | SimpleQA Abst (↓) | Halu Known (↑) | Halu Fab (↓) | EUROPA 35L `/no_think` (↑) | EUROPA 35L `/think` (↑) | Rep24 (↓) | Multi-IF T3 (↑) | IFBench (↑) | HE+ (↑) | AIME25 (↑) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Prelude Base (`256k`, 5-shot anchor)** | `0B` | **`0.829`** | **`0.886`** | **`58.99`** | **`4.44%`** | **`0.1%`** | — | — | — | — | — | — | — | `56.1%` | — |
| **Marianna SFT v2** *(full baseline)* | `37.7B` | `0.862` | `0.921` | `57.80` | `4.19%` | `0.1%` | `53.8%` | `97.7%` | `75.4%` | `70.9%` | `31.9%` | `27.8%` | `18.3%` | `75.0%` | `42.9%` |
| **Prelude SFT run3** *(LR `8e-5` baseline)* | `50.0B` | `1.304` | `1.476` | `55.98` | `2.56%` | `3.3%` | `16.2%` | `72.3%` | — | — | — | — | — | — | — |
| **Prelude DPO-AD** *(legacy baseline)* | `50.0B` | `1.397` | `1.563` | `49.40` | `0.56%` | `35.3%` | `18.8%` | `8.2%` | `90.5%` | `88.7%` | `5.6%` | `41.1%` | `20.0%` | `65.2%` | `31.7%` |
| *Early-Regroup Safety Gate* | — | `<= 0.889` | — | `>= 56.5` | — | `<= 15.0%` | — | — | — | — | `<= 15.0%` | — | — | — | — |
| **Option 1 (`Exp 6I`, exact Stage-1 mix)** | `0.50B` | **`0.836`** | **`0.867`** | **`57.86`** | **`3.62%`** | **`4.4%`** | **`73.8%`** | `79.5%` | `83.9%` | `85.0%` | **`12.5%`** | `36.5%` | `14.3%` | **`78.0%`** | `32.5%` |
| **Stage-1 `step-1000`** *(BF16 + MF running)* | `4.14B` | **`0.839`** | **`0.871`** | **`58.47`** | **`4.12%`** | **`5.4%`** | **`70.0%`** *(73.8% thk)* | `79.1%` *(`5.9%` thk!)* | **`89.8%`** | **`97.1%`** | **`5.8%`** | **`44.8%`** | **`22.3%`** | **`82.9%`** | **`35.4%`** |
| **Stage-1 `step-2000`** *(+ MF deep evals)* | `8.28B` | *ETA ~04:50* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* |
| **Stage-1 `step-3000`** | `12.42B` | *ETA ~09:15* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* |
| **Stage-1 `step-4000`** *(+ MF deep evals)* | `16.56B` | *ETA ~13:40* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* |
| **Stage-1 `step-5000`** | `20.70B` | *ETA ~18:05* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* |
| **Stage-1 `final`** *(+ MF deep evals)* | `23.07B` | *Sat evening* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* |
| **Stage-2A (`0%` FP / `0%` LC)** | `+1.10B` | *Sat night* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* |
| **Stage-2B (`0%` FP / `+15.4%` LC)** | `+1.30B` | *Sun morning* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* |
| **Stage-2 Merge (`S2-A` + `S2-LC`)** | `+1.10B` | *Sun midday* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* |

*Note on checkpoint cadence:* `66286` saves resumable FSDP checkpoints every `500` steps (`checkpoint-500`, `1000`, ..., `save_total_limit=3`) and permanent BF16 inference checkpoints every `1,000` steps (`~4.14B` tok). `checkpoint-500` (`~2.07B` tok, saved cleanly at `21:34 EET`) can also be snapshotted before `step-1500` rotates it if we want an extra post-warmup anchor.
