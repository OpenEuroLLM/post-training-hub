# Dataset Audit Card: `intellect-3-sft`

| Field | Value |
|---|---|
| **Registry ID** | `intellect-3-sft` |
| **Upstream Repo** | `PrimeIntellect/INTELLECT-3-SFT` @ `ff48f664af32` |
| **Stage / Mode** | `sft` · `think_en` |
| **Governance Status** | **`do_not_use`** |
| **License Status** | **`rejected_unspecified`** *(empty HF license card)* |
| **Quality Grade** | `3.7 / 5` (EN; rejected on license) |
| **Audit Date** | `2026-12-10` |

## License & Provenance
- **License:** **Unspecified (empty Hugging Face dataset card)** — fails OpenEuroLLM's strict licensing hygiene policy (`license_status: rejected_unspecified`).
- **Teachers:** Mixed open and proprietary reasoning teachers across 8 configs (math, code, science, chat, IF, tool, SWE).

## Scope & Volume
- **Historical Exposure:** `75.6%` (`28.5B` seen tokens / `3.32M` trained rows) of `Marianna SFT v2` (`marianna13/prelude-9b-sft-v2`), English + code only (`0%` European languages).

## Quality Findings

```quality-review
{"decision": "pending"}
```
- **Runaway repetitive `<think>` traces in `OpenCodeReasoning-2`:** Median **`8.7k` tokens** / p90 **`17.6k` tokens** (`10:1` think-to-answer ratio) with **`63.2%` 24-token repetition loops** — directly aligning with `Marianna SFT v2`'s `LCB v6` 32k token cap hits (`53%`) and `EUROPA Rep24` (`31.9%`).
- **Zero multi-turn IF:** `0%` multi-turn instruction-following (`am_if` also shows `16.4%` chatty preambles), aligning with `Marianna SFT v2`'s weak `IFBench` (`18.3%`) and `Multi-IF` T3 (`27.8%`).

## Cleaning Recipe
- **None (`do_not_use`).** Replaced cleanly by license-verified `silo-sft-v1-en` (`CC-BY-4.0 / CC-BY-SA-4.0`, compact `2.5k`-char med `<think>`) and `dolci-think-sft-en` (`ODC-BY-1.0`).

## Ablation Evidence
- **Not scheduled for clean ablations (disqualified upfront on license).** `Marianna SFT v2` serves as the historical benchmark anchor in [`configs/canary-suite-v1.yaml`](../../configs/canary-suite-v1.yaml).

## Decision Rationale
**Do not use.** Disqualified under strict licensing hygiene (unspecified/empty HF license card), and superseded in quality by compact, cleanly licensed EN `<think>` corpora.
