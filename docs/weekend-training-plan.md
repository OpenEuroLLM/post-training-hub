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

### Live Status (Fri Dec 11, 18:52 EET)
- **Phase A (`29/29` `0.5B` pilots + full clean pools + 8-node smoke): COMPLETE.**
  - *Gate 1 (`FinePDFs` `5.2%` in Stage-1 → `0%` in Stage-2):* **CLEARED.** `Exp 6D` (`10B · 5% FP`) matched `6H` (`0% FP`) on `Multi-IF T3` (`40.0%` vs `40.1%`) while beating it on `FLORES+`, `WMT`, `SimpleQA`, and `IFBench`; `Exp 6G` (`47B · 7% FP`) beat `6F` (`0% FP`, `EUROPA /think 96.5%`, `Rep24 9.8%`, `IFB 19.7%`); `15%` stress tests (`7D` FR, `7E` MT) showed zero collapse.
  - *Gate 2 (`65k` LC `Exp 4A`):* **CLEARED.** `Exp 4A` (`5%` clean `65k` LC) beat `Exp 2C` (`0%` LC) at all 6 RULER lengths (`65k: 76.2% vs 72.9%`, `131k: 67.1% vs 65.4%`, `+7.5 pp` above Base `59.6%`). `Exp 4B–4D` RULER finishing on Model Factory (`4B` at `7/10`).
  - *All 5 full-scale clean pools & mixes materialized (`0:0`):* Stage-1 (`8.47M` rows, `23.07B` tok, `34/34` EU langs incl. Estonian `ekk_Latn` at `36.8M` tok), Stage-2A (`1.10B` tok, `0%` FP / `0%` LC), Stage-2B (`1.30B` tok, `0%` FP / `+15.4%` LC).
  - *8-node FSDP2 smoke check (`66283`, `64 × MI325X`, `primus_v26.1.sif` + ROCm 7.1 signal-pool fix, `65k` pack, `effective_batch_size=64`):* **PASSED (`0:0`)** at **`301k–318k tok/s`** (`4,716–4,964 tok/s/GPU`, `13.0–14.2 s/step`), smooth loss (`0.729 → 0.639`) and grad norm (`6.11 → 0.57`), piecewise cosine `2.0e-5 → 4.0e-6` verified, and `inference_checkpoints/step-10` exported cleanly in `16s`. Projected full `23.07B` Stage-1 runtime: **`~21.5 h`**.
- **Phase B (Stage-1 `23.07B` Trunk): QUEUED & AUTO-TRIGGERING.**
  - `66284` (`tok-s1-py310`, 1 node): finishing Python 3.10 `HF_DATASETS_CACHE` tokenization/packing for Stage-1 (~18 min).
  - `66286` (`prelude-s1-23b-fp5`, **8 nodes = `64 × MI325X`**, `--dependency=afterok:66284`, `amd-tw-verification`): launches automatically on completion of `66284` (~19:10 EET → ETA ~Sat Dec 12 16:45 EET), saving inference checkpoints every `1,000` steps (`~4.2B` tok) for live Canary + Model Factory evals.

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

### Phase C — Stage-2 Cooldown A/B & LC Merge at Scale (Sat Evening → Sun Midday EET)
Branch **`3` fast `4e-6 → 1e-6` (`0%` `FinePDFs`) arms** from the winning Stage-1 checkpoint (`~1–1.5h` each on 8 nodes):
1. **`S2-A` (`mix-stage2-1p1b-cooldown-nolc.yaml`):** `0%` `FinePDFs`, `0%` extra LC — pure `0.2×` EU/IF/chat + remaining EN balance.
2. **`S2-B` (`mix-stage2-1p3b-cooldown-lc.yaml`):** Identical `S2-A` + `200M` (`15.4%`) winning `65k` LC mixed directly into cooldown.
3. **`S2-LC` + `S2-Merge`:** Short dedicated `65k` LC-only cooldown (`~0.5–0.8B` tok, `<1h`) from the exact same Stage-1 checkpoint, then CPU-merged (`80/20` and `70/30` linear/SLERP) with `S2-A` to compare `S2-A` vs. `S2-B` vs. `S2-Merge` head-to-head on Canary + `RULER 4k→131k`!
4. *Conditional (`S2-C`):* Only if `S2-A/B/Merge` leave a specific fixable gap (e.g. `/no_think` fabrication or `/think` language drift), run a short targeted clean RLVR (`LumiOpen/prime-rl` rubric/LID) or `rpo_alpha` clean DPO pilot.

### Phase D — Broad Eval & Monday Team Package (Sun Afternoon → Mon 08:30 EET)
- Run **`posttrain-broad-v1+ruler+bfcl`** on the winning finalist(s) and publish updated results, charts, and PDFs to `OpenEuroLLM/post-training-hub`.
