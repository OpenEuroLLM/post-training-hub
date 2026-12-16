# Dataset Audit Card: `wildguardmix`

| Field | Value |
|---|---|
| **Registry ID** | `wildguardmix` |
| **Upstream Repo** | `allenai/wildguardmix` @ `d29c47f41c8b` (MN5 filtered safety subset) |
| **Stage / Mode** | `dpo` · `no_think` |
| **Governance Status** | **`candidate`** *(DPO safety reserve — conditional Exp 5)* |
| **License Status** | `approved` (`ODC-BY-1.0`) |
| **Quality Grade** | `4.0 / 5` |
| **Audit Date** | `2026-12-10` |

## License & Provenance
- **License:** `ODC-BY-1.0` (Ai2 WildGuardMix; approved, HF gated access granted).
- **Provenance:** Curated safety preference pairs balancing genuine harmful refusals against benign compliance.

## Scope & Volume
- **Upstream Pool:** `86.8k` rows (English only).
- **DPO Subset:** `5,000` balanced pairs (`2,500` harmful refusal + `2,500` benign compliance; `1.96%` of Prelude DPO-AD).

## Quality Findings

```quality-review
{"decision": "pending"}
```
- **Clean safety signal (`4.0 / 5`):** Zero role-tag artifacts in `chosen` (minor `[ASS]` artifacts only in raw `rejected`).
- **Actively counters over-refusal:** Length ratio is **`0.42×` on harmful prompts** (concise refusals) and **`2.24×` on benign prompts** (helpful full answers preferred over false refusals).
- **Not a driver of DPO-AD regressions:** Unlike `prelude-reward-modeling` (`48.2%`) and `Dolci-DPO EN` (`48.2%`), `wildguardmix` pushes *against* benign over-refusal and represents `< 2%` of pairs.

## Cleaning Recipe
- **Text cleaning:** None required (`cleaning_recipe: null`); use the balanced `2.5k` harmful / `2.5k` benign MN5 filter if activated for Stage-2 DPO.

## Ablation Evidence
- **Pending — reserved for conditional Stage-2 DPO (`Exp 5`):**
  - Per our locked roadmap ([`docs/prelude-clean-posttrain-roadmap.md`](../../docs/prelude-clean-posttrain-roadmap.md)), Stage-2 DPO is **not run by default** and is only triggered if full-budget clean SFT still exhibits safety gaps, high hallucination fabrication (`> 50%`), or `EUROPA` looping (`> 20%`).

## Decision Rationale
**Candidate (DPO safety reserve).** Audited clean (`4.0 / 5`, `ODC-BY-1.0`); held in reserve for conditional Stage-2 DPO gated strictly on the Canary Eval.
