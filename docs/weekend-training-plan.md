# Prelude 9B v3 Post-Training — Live Tracker Moved to `OpenEuroLLM/Taskboard#467`

> [!IMPORTANT]
> **This weekend training document has been retired.** All live status, visual scorecards, phase completion records, open questions, and ongoing Phase 3 RLVR tracking have been migrated to the canonical OpenEuroLLM Taskboard issue:
>
> **👉 https://github.com/OpenEuroLLM/Taskboard/issues/467** *(tracked on `WP4 - LLM building task board`)*

### Direct Phase Links on `OpenEuroLLM/Taskboard#467`
- **Live Executive Dashboard & Phase 3 (`32k` Mixed RLVR):** https://github.com/OpenEuroLLM/Taskboard/issues/467
- **Phase 0 Complete (`0.5B` Causal Ablations, `30/30` runs & partner mix options):** https://github.com/OpenEuroLLM/Taskboard/issues/467#issuecomment-7676198590
- **Phase 1 Complete (Stage-1 Full-Scale SFT Trunk, `23.08B` tok, `step-5572`):** https://github.com/OpenEuroLLM/Taskboard/issues/467#issuecomment-7676198880
- **Phase 2 Complete (Stage-2 Cooldown Ladder & CPU Merges → Locked `S2-Merge-Trio-Safe`):** https://github.com/OpenEuroLLM/Taskboard/issues/467#issuecomment-7676199280

### Reproducible Artifacts Still Maintained in This Repository
This repository (`OpenEuroLLM/post-training-hub`) remains the canonical source for all reproducible scripts, configs, dataset registry, canonical evaluation JSONs, and rendered figures referenced by `Taskboard#467`:
- Dataset registry & ablation report: [`datasets/registry.yaml`](../datasets/registry.yaml) · [`docs/prelude-clean-ablation-results.md`](prelude-clean-ablation-results.md) · [`docs/prelude-9b-eval-report.md`](prelude-9b-eval-report.md)
- SFT mixes: [`configs/mixes/`](../configs/mixes/)
- RLVR launcher, configs & data pipeline: [`scripts/rl/`](../scripts/rl/) · [`configs/rl/`](../configs/rl/) · [`results/rl/`](../results/rl/)
- Evaluation runners, canonical JSONs & figures: [`scripts/eval/`](../scripts/eval/) · [`results/`](../results/) · [`figures/`](../figures/)
