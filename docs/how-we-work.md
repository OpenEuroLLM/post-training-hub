# How We Work: OpenEuroLLM Post-Training Collaboration Guide

This hub is the **shared coordination layer** across OpenEuroLLM partners, clusters, and agents. Training and evaluation engines live in their own repositories ([`configs/external-repos.yaml`](../configs/external-repos.yaml)); this repo holds the **glue**: dataset governance, declarative mix specs, versioned evaluation suites, experiment cards, and standardized result comparisons.

---

## 1. End-to-End Post-Training Workflow

```text
[1. Audit & Register Dataset]   datasets/registry.yaml + datasets/audits/<id>.md + scripts/clean/
             │
             ▼
[2. Declare & Materialize Mix]  configs/mixes/<mix>.yaml  ──►  materialize_mix.py  ──►  validate_mix.py
             │                                                 (deterministic, <= 2.0x hard cap)
             ▼
[3. Train via Upstream Repo]    OpenEuroLLM/post-training  ──►  finalize_inference_ckpt.py (BF16, clean EOS)
             │                  (via clusters/<site>/ wrapper)
             ▼
[4. Evaluate on Versioned Suite] sft-ablation-v1 (fast 0.5B-2B)  ──►  posttrain-broad-v1 (+ruler/+tblite)
             │
             ▼
[5. Publish & Compare Results]  results/canary/<run>.json  ──►  configs/views/  ──►  standardized charts & docs
```

---

## 2. Working with the Upstream Training Pipeline (`OpenEuroLLM/post-training`)

All SFT and DPO training runs execute using the pinned revision of [`OpenEuroLLM/post-training`](https://github.com/OpenEuroLLM/post-training) recorded in [`configs/external-repos.yaml`](../configs/external-repos.yaml).

**Mandatory pipeline safeguards (validated in `scripts/validation/`):**
1. **Tool-use formatting:** Always set `transform: dolci_tool_use` on mixes containing Dolci tool-use rows (`transform: null` silently collapses tool dialogues into empty targets).
2. **Multi-turn supervision:** Under `qwen3.jinja` (`assistant_only_loss=True`), only the final assistant turn receives loss unless multi-turn conversations are prefix-split (`[T1]`, `[T1,T2]`, `[T1,T2,T3]`, as done in `scripts/clean/prepare_smoltalk2_multiturn_if.py`).
3. **Checkpoint finalization:** Always run [`scripts/validation/finalize_inference_ckpt.py`](../scripts/validation/finalize_inference_ckpt.py) after FSDP2 export to cast weights to `BF16`, restore `use_cache: true`, and enforce clean tokenizer stop tokens (`bos=1`, `eos=[4]`, zero stale Qwen3 `151643`/`151645` IDs).

---

## 3. Preparing Datasets & Materializing Mixes

1. **Register & audit first:** Every dataset gets a `datasets/registry.yaml` entry and a 6-section card in `datasets/audits/<id>.md` (provenance/license, volume, quality defects, deterministic cleaning recipe with pinned seed, ablation evidence, and decision rationale).
   - **Hard licensing rule:** Llama-derived datasets are excluded (viral license). Document any other license nuances (`CC-BY-SA`, teacher provenance) transparently on the audit card.
2. **Define mixes declaratively:** Create a YAML spec in [`configs/mixes/`](../configs/mixes/README.md) specifying full-scale token budgets and shares under a **hard `<= 2.0×` max-epoch cap** (for full-scale production runs, target `<= 1.80×` in Stage 1 to hold a `0.20×` reserve for Stage 2).
3. **Materialize & validate locally on your cluster:**
   ```bash
   # Preview exact shares, token budgets, and epoch multipliers (no data required)
   python3 scripts/mixes/materialize_mix.py --mix configs/mixes/mix-23b-max1x-fp0.yaml --plan-only

   # Materialize a 500M pilot (or 2B / full) using your cluster's pools.yaml
   python3 scripts/mixes/materialize_mix.py \
     --mix configs/mixes/mix-23b-max1x-fp0.yaml \
     --pools clusters/<your-cluster>/pools.yaml \
     --scale 500m \
     --output /path/to/out/mix_23b_fp0_500m.parquet

   # Validate schema, share tolerance, <= 2.0x cap, unique IDs, <think> closure, and leak checks
   python3 scripts/mixes/validate_mix.py \
     --manifest /path/to/out/mix_23b_fp0_500m_manifest.json
   ```

---

## 4. Standardized Evaluation & Comparing Results

- **Fast screening (`0.5B–2.0B` pilots):** Run **[`sft-ablation-v1`](../configs/eval-suites/sft-ablation-v1.yaml)** (`~45–55 min` on 1× 8-GPU node) + [`scripts/eval/audit_response_lengths.py`](../scripts/eval/audit_response_lengths.py). Optionally add `+bfcl`, `+reasoning`, or `+ruler`.
- **Finalists & release candidates:** Run **[`posttrain-broad-v1`](../configs/eval-suites/posttrain-broad-v1.yaml)** across all 35 OpenEuroLLM release languages, plus composable extensions **`+ruler`**, **`+tblite`**, and **`+val-loss`** as needed.
- **Submitting results:** Drop compact summary JSON (`results/canary/<run-tag>.json`) and per-language breakout JSON (`results/canary/per_lang/<run-tag>.json`) into `results/`, regenerate standardized figures using the renderers listed in [`configs/views/ablation-view-v1.yaml`](../configs/views/ablation-view-v1.yaml), and verify with:
  ```bash
  python3 scripts/validate_registry.py
  PYTHONPATH=. pytest -q
  ```
