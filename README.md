# OpenEuroLLM Post-Training Hub

Central, reproducible registry of **audited post-training datasets, deterministic CPU cleaning recipes, SFT pipeline validation gates, Canary & full evaluation protocols, and Prelude 9B post-training experiment results** (snapshot: **December 2026**).

> **Architecture principle:** This repository is a lightweight metadata, audit, recipe, and results hub (modeled on `faroese-collection`). It **references pinned revisions of upstream training and evaluation repos** (`OpenEuroLLM/post-training`, `lighteval`, `lm-eval`, `Model Factory`) in [`configs/external-repos.yaml`](configs/external-repos.yaml) rather than vendoring training code or storing multi-GB raw parquets.

---

## Current Highlights

- **Controlled Causal Attribution (`75` harness-matched eval runs, `0` NaNs):**
  - **`FLORES+ 35L` forgetting (`+0.568 bpb`):** `83.6%` is caused by SFT (`LR 8e-5` + `Propella-Excellent-SFT`), with `58%–67%` occurring by `0.21–0.25 epochs` (early high-LR shock, **not** Epoch-2 overfitting). Keeping **`EuroMultiSynth-Instruct`** was strongly protective (**saved `-0.361 bpb` overall, `-0.579 Tier-C bpb`, and `+4.05 chrF++`**) ([causal chart](figures/dataset-audit-causal-decomp.png) · [forgetting curve](figures/dataset-audit-forgetting-curve.png) · [`experiments/forgetting-onset-sweep.yaml`](experiments/forgetting-onset-sweep.yaml)).
  - **DPO collapse:** `65.1%` of `WMT24++` collapse (`-6.24 chrF++`, `+75%` output bloat) and `71.5%` of `SimpleQA` over-abstention (`3.3% → 28.5%`) came directly from DPO (`prelude-reward-modeling` + `Dolci-DPO EN` + `thinking_conditioning=false`), plus another `+6.83 pp` abstention from `anti-degeneration-run3`.
- **Pipeline Code Validation (Gates 1–4): 100% PASS on MI325X (`69–71k tok/s/node`),** catching 3 upstream bugs before pilot launch (`transform: dolci_tool_use` rescue of `6.55%` tool rows, stale Qwen3 `151643`/`151645` stop IDs fixed via HF PRs [#9](https://huggingface.co/openeurollm/prelude-base/discussions/9) & [#1](https://huggingface.co/openeurollm/prelude-long/discussions/1), and `F32 → BF16` export via [`scripts/validation/finalize_inference_ckpt.py`](scripts/validation/finalize_inference_ckpt.py)).
- **Audited Dataset Registry (`17` datasets governed by CI):** Every dataset carries a structured 1-page audit card in `datasets/audits/<id>.md` and is enforced by [`scripts/validate_registry.py`](scripts/validate_registry.py).

---

## Dataset Governance Lifecycle

All datasets live in a single source of truth ([`datasets/registry.yaml`](datasets/registry.yaml)) governed by a strict **4-state lifecycle** verified automatically in [GitHub Actions](.github/workflows/validate-hub.yml):

| Status | Meaning | CI Requirements (`scripts/validate_registry.py`) |
|---|---|---|
| **`approved`** | Production-ready for OpenEuroLLM post-training mixes | `license_status == approved` **AND** checked-in `ablation_ref` in `results/` or `experiments/` **AND** complete 6-section audit card (`datasets/audits/<id>.md`) **AND** existing cleaning script if `cleaning_recipe != null` |
| **`candidate`** | Passed quality audit (and has deterministic CPU cleaner if needed); **awaiting Wave 1–3 Canary ablation result** before promotion | Complete 6-section audit card + existing cleaning script (if applicable); lists scheduled ablation arm |
| **`diagnostic_only`** | Retained strictly for controlled ablation baselines (never production mixes) | Complete audit card; explicitly blocked from production promotion |
| **`do_not_use`** | Rejected on licensing, quality, policy, or causal ablation grounds | Complete audit card documenting rejection evidence so defects are never reintroduced |

### Current Registry Snapshot (`datasets/registry.yaml`)

| Dataset ID | Stage | Status | License Status | Quality Grade | Audit Card & Recipe |
|---|---|---|---|---|---|
| `euromultisynth-instruct-v0.1` | `sft` | **`approved`** | `approved` | `3.0/5` raw → clean 33L | [card](datasets/audits/euromultisynth-instruct-v0.1.md) · [`clean_r03_euromultisynth.py`](scripts/clean/clean_r03_euromultisynth.py) |
| `dolci-instruct-sft-en` | `sft` | `candidate` | `approved` | `3.8/5` | [card](datasets/audits/dolci-instruct-sft-en.md) *(req. `transform: dolci_tool_use`)* |
| `silo-sft-v1-en` | `sft` | `candidate` | `approved` | `4.1/5` cleaned | [card](datasets/audits/silo-sft-v1-en.md) · [`clean_silo_sft_en.py`](scripts/clean/clean_silo_sft_en.py) |
| `silo-sft-v1-eu-bridge` | `sft` | `candidate` | `approved` | `4.2/5` cleaned | [card](datasets/audits/silo-sft-v1-eu-bridge.md) · [`audit_and_clean_silo_sft_eu.py`](scripts/clean/audit_and_clean_silo_sft_eu.py) |
| `dolci-think-sft-en` | `sft` | `candidate` | `approved` | `3.9/5` cleaned | [card](datasets/audits/dolci-think-sft-en.md) · [`clean_dolci_think_en.py`](scripts/clean/clean_dolci_think_en.py) |
| `openeurollm-model-identity` | `identity` | `candidate` | `approved` | `3.6/5` raw → clean | [card](datasets/audits/openeurollm-model-identity.md) · [`clean_model_identity.py`](scripts/clean/clean_model_identity.py) |
| `synth-long-context-sft` | `sft` | `candidate` | `pending_confirmation` | `3.3/5` raw → clean | [card](datasets/audits/synth-long-context-sft.md) · [`prepare_synth_long_context_clean.py`](scripts/clean/prepare_synth_long_context_clean.py) |
| `finepdfs-eu35-replay` | `replay` | `candidate` | `approved` | `4.3/5` | [card](datasets/audits/finepdfs-eu35-replay.md) · [`prepare_finepdfs_eu35_replay.py`](scripts/clean/prepare_finepdfs_eu35_replay.py) |
| `wildguardmix` | `dpo` | `candidate` | `approved` | `4.0/5` | [card](datasets/audits/wildguardmix.md) *(conditional DPO reserve)* |
| `smoltalk2-multiturn-if` | `sft` | `candidate` | `approved` | `4.0/5` | [card](datasets/audits/smoltalk2-multiturn-if.md) *(prefix-split for `qwen3.jinja`)* |
| `propella-excellent-sft` | `sft` | `diagnostic_only` | `rejected_tainted` | `1.8/5` EU (`11.7%` usable) | [card](datasets/audits/propella-excellent-sft.md) · [`prepare_propella_500m.py`](scripts/clean/prepare_propella_500m.py) |
| `dolci-think-sft-translated` | `sft` | `do_not_use` | `approved` | `2.0/5` | [card](datasets/audits/dolci-think-sft-translated.md) |
| `dolci-instruct-sft-translated` | `sft` | `do_not_use` | `approved` | `2.6/5` | [card](datasets/audits/dolci-instruct-sft-translated.md) |
| `prelude-reward-modeling` | `dpo` | `do_not_use` | `rejected_tainted` | `2.0/5` | [card](datasets/audits/prelude-reward-modeling.md) |
| `anti-degeneration-run3` | `dpo` | `do_not_use` | `approved` | `2.6/5` | [card](datasets/audits/anti-degeneration-run3.md) |
| `intellect-3-sft` | `sft` | `do_not_use` | `rejected_unspecified` | `3.7/5` EN (license drop) | [card](datasets/audits/intellect-3-sft.md) |
| `stack-v3` | `replay` | `do_not_use` | `rejected_unspecified` | N/A (`~95%` `no_license`) | [card](datasets/audits/stack-v3.md) |

To add a dataset or promote a `candidate` to `approved`, open a PR using [`.github/PULL_REQUEST_TEMPLATE/add_dataset.md`](.github/PULL_REQUEST_TEMPLATE/add_dataset.md).

---

## Documentation & Results Map

| Page | What's inside |
|---|---|
| **[Clean Post-Training Roadmap](docs/prelude-clean-posttrain-roadmap.md)** | Locked design principles (EN `<think>` → 35L EU answers, strict licensing), CPU cleaning plan, 7-benchmark Canary Eval gates, and `Exp 0 → Exp 5` experimental ladder. |
| **[Master Dataset Inventory & Quality Audit](docs/prelude-posttrain-dataset-audit.md)** | Full cross-track lineage, controlled before/after causal attribution, 4-track forgetting onset curve, and per-language quality audit with verbatim defect examples. |
| **[Propella-Excellent-SFT Deep Audit Brief](docs/propella-excellent-sft-brief.md)** | 48-subsource license, teacher-provenance, and quality breakdown showing why only `11.66%` of tokens are net usable. |
| **[Clean Ablation Results & Heatmaps](docs/prelude-clean-ablation-results.md)** | Wave 1–3 campaign scorecard, visual per-language heatmaps (`FLORES+`, `WMT24++`, `OELLM-Hallucination`, `EUROPA`), and SHA-256 registry of cleaned dataset releases. |
| **[Clean SFT Mix Decision Memo](docs/prelude-clean-sft-mix-decision.md)** | Vetted dataset strengths/weaknesses, 34-language `FinePDFs` audit, `max_seq_len` & hold-out analysis, and `10B` / `23–25B` / `43.5–47B` candidate mixes (`<= 2.0×`). |
| **[Declarative Candidate Mix Specs](configs/mixes/README.md)** | Shareable YAML mix specs (`configs/mixes/mix-*.yaml`) + deterministic materializer ([`materialize_mix.py`](scripts/mixes/materialize_mix.py)) and validator ([`validate_mix.py`](scripts/mixes/validate_mix.py)). |
| **[TensorWave MI325X Setup & Staging Guide](docs/prelude-posttrain-tw-prep.md)** | Pinned `OpenEuroLLM/post-training @ 491f3a40` container, ROCm 7.2 / `trl==1.17.1` overlay, and Slurm launch sequence. |

---

## Quickstart

### 1. Validate the registry, audit cards, configs, and hygiene
```bash
python3 scripts/validate_registry.py
```

### 2. Reconstruct any cleaned dataset deterministically on CPU (0 GPU, pinned `--seed 42`)
```bash
# Local execution (or wrap via scripts/clean/run_cpu_job.sbatch on Slurm)
python3 scripts/clean/clean_r03_euromultisynth.py --workers 32 --seed 42
python3 scripts/clean/clean_silo_sft_en.py --workers 32 --seed 42
python3 scripts/clean/audit_and_clean_silo_sft_eu.py --workers 32 --seed 42
python3 scripts/clean/clean_dolci_think_en.py --num-shards 20 --seed 42
python3 scripts/clean/clean_model_identity.py --seed 42
python3 scripts/clean/prepare_synth_long_context_clean.py --num-shards 12 --seed 42
python3 scripts/clean/prepare_finepdfs_eu35_replay.py --workers 8 --seed 42
```
*(Every cleaner emits a JSON manifest with input/output SHA-256 checksums matching `datasets/registry.yaml`, a row-level `changelog.jsonl`, and a 50-row human spot-check sample.)*

### 2b. Materialize and validate any approved candidate mix (`10B`, `23–25B`, or `43.5–47B`, subsampled to `500m`/`2b` or `full`)
```bash
# Dry-run governance, pool availability, and <= 2.0x epoch checks
python3 scripts/mixes/materialize_mix.py \
  --spec configs/mixes/mix-23b-max1x-fp0.yaml \
  --pools-config configs/mixes/pools.example.yaml \
  --scale 500m --plan-only

# Materialize deterministically and validate schema, weights, and hygiene
python3 scripts/mixes/materialize_mix.py \
  --spec configs/mixes/mix-23b-max1x-fp0.yaml \
  --pools-config /path/to/local_pools.yaml \
  --scale 500m --output /path/to/out/mix_23b_500m.parquet
python3 scripts/mixes/validate_mix.py \
  --spec configs/mixes/mix-23b-max1x-fp0.yaml \
  --mix-path /path/to/out/mix_23b_500m.parquet
```

### 3. Run SFT pipeline validation Gates 1–4 (TensorWave MI325X)
```bash
SB=(--account=amd-tw-verification --partition=amd-tw-verification)
sbatch "${SB[@]}" scripts/validation/gate1_masking_packing.sbatch
sbatch "${SB[@]}" scripts/validation/gate1b_dolci_tool_use.sbatch
sbatch "${SB[@]}" scripts/validation/gate2_kernel_parity.sbatch
sbatch "${SB[@]}" scripts/validation/gate3_overfit_check.sbatch
sbatch "${SB[@]}" scripts/validation/gate4_fsdp2_smoke_resume.sbatch
sbatch "${SB[@]}" scripts/validation/gate4_eval_export.sbatch
```

### 4. Run the 1-node 7-Benchmark Canary Eval (~10–15 min wall-clock)
```bash
# Hybrid (/no_think + /think) pilot checkpoint:
sbatch --account=amd-tw-verification --partition=amd-tw-verification \
  scripts/eval/run_canary_eval.sbatch /path/to/checkpoint <run_tag>

# Pure /no_think pilot (e.g., Exp 1A/1B r03):
REASONING_MODE=nothink sbatch --export=ALL \
  --account=amd-tw-verification --partition=amd-tw-verification \
  scripts/eval/run_canary_eval.sbatch /path/to/checkpoint exp1b-r03-clean-500m
```

---

## Repository Layout

```text
├── .github/
│   ├── PULL_REQUEST_TEMPLATE/add_dataset.md   # Dataset addition & promotion checklist
│   └── workflows/validate-hub.yml             # CI running scripts/validate_registry.py
├── configs/
│   ├── external-repos.yaml                    # Pinned training, model, tokenizer & harness refs
│   ├── canary-suite-v1.yaml                   # 7+1 benchmark Canary Eval manifest & Go/No-Go gates
│   └── pilot-sft/                             # Reproducible Wave 1 & Wave 2 SFT YAML configs
├── datasets/
│   ├── registry.yaml                          # Single source of truth (17 audited datasets)
│   └── audits/<id>.md                         # 1-page structured audit + ablation cards
├── docs/                                      # Roadmap, master audit, Propella brief & TW setup
├── experiments/                               # YAML experiment run cards (see _template.yaml)
├── figures/                                   # Dataset audit, causal decomp & forgetting charts
├── results/                                   # Compact aggregate JSON snapshots (no raw corpora)
└── scripts/
    ├── validate_registry.py                   # Registry, audit-card, config & hygiene validator
    ├── clean/                                 # Deterministic CPU cleaners, auditors & mix builders
    ├── validation/                            # Gates 1–4 scripts, 1-node launcher & ckpt finalizer
    └── eval/                                  # Canary Eval runner, table renderer & trajectory sbatch
```
