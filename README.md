# OpenEuroLLM Post-Training Hub

**The consortium coordination home and glue for OpenEuroLLM post-training** — housing shared standards, vetted dataset governance, declarative mix specs, versioned evaluation suites, experiment logs, and standardized result comparisons for both **human contributors and AI agents**.

> **Scope & Philosophy:** This repository is the **coordination layer**, not the place that owns every training or evaluation engine. Training runs in [`OpenEuroLLM/post-training`](https://github.com/OpenEuroLLM/post-training) and evaluations run in upstream harnesses (`lighteval`, `lm-eval`, `Harbor`, `JudgeArena`), all pinned in [`configs/external-repos.yaml`](configs/external-repos.yaml). Standards are **enforced by code** via [`scripts/validate_registry.py`](scripts/validate_registry.py) and `pytest`.

---

## Start Here (Humans & Agents)

- **New contributor?** Read **[How We Work (`docs/how-we-work.md`)](docs/how-we-work.md)** for the end-to-end dataset → mix → training → eval → PR workflow.
- **AI coding agent?** Read **[`AGENTS.md`](AGENTS.md)** first for code-enforced rules and validation commands.
- **Running on a cluster?** See **[`clusters/README.md`](clusters/README.md)** (active: [`clusters/tensorwave/`](clusters/tensorwave/README.md); template for LUMI / MareNostrum / Leonardo / Jupiter: [`clusters/_template/`](clusters/_template/README.md)).

### Five Ways to Contribute
1. **Audit & register a dataset:** Add an entry to [`datasets/registry.yaml`](datasets/registry.yaml) + 6-section card in `datasets/audits/<id>.md` + reproducible cleaning script in `scripts/clean/` ([PR template](.github/PULL_REQUEST_TEMPLATE/add_dataset.md)).
2. **Propose or test a data mix:** Add a declarative YAML spec in [`configs/mixes/`](configs/mixes/README.md) (`<= 2.0×` max-epoch cap enforced by code) and materialize/validate it with [`materialize_mix.py`](scripts/mixes/materialize_mix.py) & [`validate_mix.py`](scripts/mixes/validate_mix.py).
3. **Run an ablation or training experiment:** Log a run card in `experiments/` (from [`experiments/_template.yaml`](experiments/_template.yaml)) and train using [`OpenEuroLLM/post-training`](https://github.com/OpenEuroLLM/post-training).
4. **Submit standardized evaluation results:** Run a versioned suite from [`configs/eval-suites/`](configs/eval-suites/README.md), commit the summary + per-language JSONs under `results/`, and refresh the view figures in [`configs/views/`](configs/views/ablation-view-v1.yaml).
5. **Add a cluster adapter or track an open question:** Add scheduler glue under `clusters/<site>/` or log follow-up research items in [`docs/open-questions.md`](docs/open-questions.md).

---

## Standardized Evaluation Suites

All model comparisons anchor to versioned, code-validated manifests in **[`configs/eval-suites/`](configs/eval-suites/README.md)** (strictly scoped to all **35 OpenEuroLLM release languages** in [`configs/target-languages.yaml`](configs/target-languages.yaml)):

| Suite / Extension | Manifest | Cost (8× GPU Node) | Purpose |
|---|---|---|---|
| **`sft-ablation-v1`** | [`sft-ablation-v1.yaml`](configs/eval-suites/sft-ablation-v1.yaml) | `~45–55 min` | Fast screening suite for `0.5B–2.0B` SFT data, cleaning, mix, and LR ablations (`8` core tasks + response-length audit; optional `+bfcl`, `+reasoning`, `+ruler`). |
| **`posttrain-broad-v1`** | [`posttrain-broad-v1.yaml`](configs/eval-suites/posttrain-broad-v1.yaml) | `~4h` (`/no_think`) / `~8h` (`/think`) | Full 9-pillar release-candidate suite across all 35 EU release languages (Reasoning, Coding, Multilingual Knowledge, Tools, IF/Multi-Turn, Fluency/Hygiene, Factuality, Long Context, EU MT, Base Retention & 35L BPB). |
| **`+ruler`** *(extension)* | `posttrain-broad-v1.yaml` | `+2–4h` *(n=100)* | `RULER 4k → 131k` (9 raw-completion tasks, NIAH/QA vs. CWE split) — separated for runtime. |
| **`+tblite`** *(extension)* | `posttrain-broad-v1.yaml` | `+10–12h` | `OpenThoughts-TBLite` (100 containerized Linux terminal tasks via Harbor). |
| **`+val-loss`** *(extension)* | `posttrain-broad-v1.yaml` | `+15–30 min` | Per-dataset & per-language pretraining validation-set loss decomposition. |

---

## Active Campaign #1: Prelude 9B Post-Training

Our current consortium post-training campaign (`prelude-base` 9B @ 256k) is documented across three companion reports plus a live backlog:

| Document | Focus |
|---|---|
| **[Comprehensive Evaluation Report](docs/prelude-9b-eval-report.md)** | Full 9-model `posttrain-broad-v1` baseline & comparator evaluation (Prelude tracks, base anchors, open EU peers, frontier open-weights). |
| **[Clean Ablation Results & Heatmaps](docs/prelude-clean-ablation-results.md)** | Controlled `0.5B`-token `sft-ablation-v1` campaign (`18` completed pilots: LR sweep, dataset cleaning, thinking backbones, `/think` EU drift, multi-turn IF, `FinePDFs`, `65k` LC). |
| **[SFT v3 Mix Decision Proposal](docs/prelude-clean-sft-mix-decision.md)** | Vetted open-license dataset inventory, 34-language `FinePDFs` audit, `max_seq_len` & Stage-1 (`<=1.80×`) / Stage-2 (`0.20×` reserve) policy, and `10B` / `23–25B` / `43.5–47B` candidate mixes. |
| **[Open Research & Policy Questions](docs/open-questions.md)** | Living backlog (`Q1–Q8`) of follow-up empirical & policy questions. |
| **[Dataset Audits & Registry](datasets/registry.yaml)** | 17 audited datasets with per-dataset cards ([`datasets/audits/`](datasets/audits/)) and master audit ([`docs/prelude-posttrain-dataset-audit.md`](docs/prelude-posttrain-dataset-audit.md)). |

---

## Quickstart & Code-Enforced Validation

```bash
# 1. Verify all standards (registry, eval suites, mix <= 2.0x caps, results, hygiene)
python3 scripts/validate_registry.py
PYTHONPATH=. pytest -q

# 2. Preview any declarative mix plan (no local dataset paths needed)
python3 scripts/mixes/materialize_mix.py --mix configs/mixes/mix-23b-max1x-fp0.yaml --plan-only

# 3. Materialize & validate a mix on your cluster (see clusters/README.md)
python3 scripts/mixes/materialize_mix.py \
  --mix configs/mixes/mix-23b-max1x-fp0.yaml \
  --pools clusters/<your-cluster>/pools.yaml \
  --scale 500m --output ./out/mix_500m.parquet
python3 scripts/mixes/validate_mix.py --manifest ./out/mix_500m_manifest.json
```

---

## Repository Layout

```text
├── AGENTS.md                   # Operating rules & workflows for AI coding agents
├── clusters/                   # Cluster-specific adapters & Slurm wrappers (tensorwave/, _template/)
├── configs/
│   ├── eval-suites/            # Versioned eval suite manifests (sft-ablation-v1, posttrain-broad-v1 + extensions)
│   ├── mixes/                  # Declarative SFT mix YAMLs (hard <= 2.0x epoch cap) + pools.example.yaml
│   ├── views/                  # Standardized comparison view configs (charts + docs)
│   ├── external-repos.yaml     # Pinned upstream training & eval repositories
│   └── target-languages.yaml   # Canonical 35 OpenEuroLLM release languages
├── datasets/                   # Governed dataset registry.yaml + 6-section audit cards (audits/*.md)
├── docs/                       # How-we-work guide, open questions, and campaign reports
├── experiments/                # Structured YAML run cards (_template.yaml + active waves)
├── figures/                    # Auto-rendered scorecards, heatmaps, and mix/coverage charts (opaque RGB)
├── results/                    # Compact aggregate summary & per-language JSON records
├── scripts/
│   ├── clean/                  # Portable, seeded dataset cleaning & auditing scripts
│   ├── mixes/                  # Portable deterministic mix materializer & validator
│   ├── eval/                   # Portable chart renderers, response-length auditor, result pullers
│   ├── validation/             # Pipeline sanity gates & checkpoint finalizer
│   └── validate_registry.py    # Code-enforced governance, suite, mix, result, and hygiene checker
└── tests/                      # Automated pytest suite enforcing hub standards
```

## Core Principles (Enforced by Code)

1. **Glue, not monolith:** Pin upstream training (`OpenEuroLLM/post-training`) and eval engines in `configs/external-repos.yaml` instead of forking them here.
2. **Cluster-agnostic core:** Portable YAML + Python at the top level; cluster paths & Slurm scripts isolated under `clusters/<site>/`.
3. **Versioned eval suites & single canonical primary metrics:** Every comparison cites a manifest in `configs/eval-suites/` and separates base-completion from post-trained chat protocols.
4. **Reproducible, bounded data mixes:** Every mix is declarative, deterministic, registry-checked, and hard-capped at `<= 2.0×` epochs (`<= 1.80×` Stage 1 + `0.20×` Stage-2 reserve for scaled runs).
5. **Zero raw text or secrets in git:** Track only metadata, configs, scripts, compact JSONs, and figures; strictly enforce the 35-language scope (zero `ru`/`ka` leakage in EU roll-ups).
