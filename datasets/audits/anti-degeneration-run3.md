# Dataset Audit Card: `anti-degeneration-run3`

| Field | Value |
|---|---|
| **Registry ID** | `anti-degeneration-run3` |
| **Upstream Repo** | Local artifact: `anti-degeneration/preferences_dpo_decontam.parquet` (on-policy `run3@step-42000`) |
| **Stage / Mode** | `dpo` · `no_think` (`100%` direct) |
| **Governance Status** | **`do_not_use`** |
| **License Status** | `approved` (internal OpenEuroLLM on-policy rollouts) |
| **Quality Grade** | `2.6 / 5` |
| **Audit Date** | `2026-12-10` |

## License & Provenance
- **License:** OpenEuroLLM internal on-policy rollouts from `openeurollm/prelude-sft-ablation-minus-dolci-instruct@step-42000` (`79.5%` `prelude-reward-modeling` prompts, `20.5%` `Dolci` prompts).

## Scope & Volume
- **Volume:** `2,944` preference pairs (`1.5×` upsampled = `4,416` pairs = `1.73%` of `Prelude DPO-AD` only) across `37` languages (`38.8%` EN, 35 EU langs + `15` non-release `ka` Georgian rows).

## Quality Findings

```quality-review
{"decision": "pending"}
```
Full 100% row-by-row forensic audit ([`results/anti_degeneration_run3.json`](../../results/anti_degeneration_run3.json)):
- **Extreme `0.128×` length inversion:** `chosen` (`2,752` med chars) is **`8.8×` shorter** than runaway looping `rejected` (`24,264` med chars, `84.6%` looping, `58.6%` truncated), creating strong early-stopping / short-answer pressure.
- **Nearly 1 in 5 `chosen` rows STILL loop (`19.43%` `rep12 >= 3`, `10.56%` `rep12 >= 5`):**
  - Worst per-language `chosen` loop rates: `uk 32.8%`, `pt 27.0%`, `it/es 24.8%`, `cs 24.7%`, `fr 23.9%`, `el 23.1%`.
  - Verbatim: `ad-rm-mlp128k-010229` (`en`) `chosen` is `19,131` chars and loops `8×`; `ad-rm-mlp128k-030955` (`fr`) repeats `"Clara la suivit..."` `4×`.
- **`2.05×` refusal/caveat bias in `chosen` (`1.39%` vs. `0.68%`):** Short refusals never hit loop detectors, so they systematically beat longer speculative completions.
- **Severe `en`-bucket language mislabeling & on-policy hallucinated gibberish (`2.58%` CJK, `3.67%` Cyrillic in Latin-EU, `68` Arabic rows):**
  - `ad-dolci-tulu_v3.9_aya_100k-request-72-41` (labeled `en`, Kyrgyz prompt): `chosen` hallucinates `"Кыргыз тилиндеги түгөйлүү үнсүздөр кайсылар (Cessation and Desistance Orders) — это административные акти... для priпологания"`.
  - `ad-rm-mlp128k-025496` (`en` IFEval prompt): `chosen` completely ignores the prompt and writes a guide on pulling a stuck car out of mud.

## Cleaning Recipe
- **None (`do_not_use`).** Address repetition loops upstream in SFT via `Rep24 >= 3` scrubbing (tested in `Exp 2A` vs `Exp 2C`).

## Ablation Evidence
- **Direct Before/After `+AD` Causal Measurement ([`results/causal_ablation_evals.json`](../../results/causal_ablation_evals.json), [`results/anti_degeneration_run3.json`](../../results/anti_degeneration_run3.json)):**
  - `DPO no-AD` (`-dolci-instruct`) → `Prelude DPO-AD` (`+AD`): pushed `SimpleQA` abstention up another **`+6.83 pp` (`28.50% → 35.33%`)** while delivering near-zero `FLORES+ bpb` (`1.396 → 1.397`) and slightly worse `WMT24++` (`49.74 → 49.40 chrF++`).

## Decision Rationale
**Do not use.** Proven to exacerbate factual over-abstention (`+6.83 pp`) while shipping `19.4%` looping `chosen` completions and mislabeled hallucinated gibberish.
