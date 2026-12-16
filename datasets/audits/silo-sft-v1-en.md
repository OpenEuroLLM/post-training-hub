# Dataset Audit Card: `silo-sft-v1-en`

| Field | Value |
|---|---|
| **Registry ID** | `silo-sft-v1-en` |
| **Upstream Repo** | `LumiOpen/Silo-SFT-v1` (EN slice, `train_sft.jsonl` on TensorWave) |
| **Stage / Mode** | `sft` · `think_en` |
| **Governance Status** | **`candidate`** *(awaiting Wave 2 Canary ablation)* |
| **License Status** | `approved` (`CC-BY-4.0 / CC-BY-SA-4.0`) |
| **Quality Grade** | `4.1 / 5` after deterministic CPU cleaning |
| **Audit Date** | `2026-12-10` |

## License & Provenance
- **License:** `CC-BY-4.0` and `CC-BY-SA-4.0` (both approved for OpenEuroLLM; `nvidia/Nemotron-Math-Proofs-v1` [`4.3%`] is kept).
- **License scrub:** `100%` of unspecified-license `PrimeIntellect/SYNTHETIC-2-SFT-verified` (`22,211` rows) is joined by `prompt_id -> source` and dropped deterministically.
- **Teacher:** `google/gemma-4-31B-it`.

## Scope & Volume
- **Raw EN Volume:** `4,176,220` rows (of `5.12M` total).
- **Cleaned Release (`silo-sft-v1-en-clean-v0.1`):** `3,894,504` rows kept (`93.25%`) = **`11.964B` Prelude 256k tokens** (`162,665` rows / `500.00M` tok pilot slice; avg `3,072` tok/row).
- **Domain Balance:** `math 31%`, `code 27%`, `writing 10%`, `reasoning 9%`, `knowledge 8%`, `science 7%`, `IF 5%`.

## Quality Findings

```quality-review
{"decision": "legacy"}
```
- **Strengths:** `100.0%` clean `</think>` closure, `0.0%` empty answers, `0.0%` `<unused\d+>` tokens, and compact `<think>` traces (**`2.5k` median / `17.9k` p90 chars** vs. `35k` median in `OpenCodeReasoning-2`).
- **Defects scrubbed (`281,716` rows, `6.75%`):**
  - `22,211` unspecified-license `SYNTHETIC-2-SFT-verified` rows (`100%` removed).
  - `192,506` `Rep24 >= 3` repetition loops (protects `EUROPA` from looping).
  - `62,106` non-code CJK/Cyrillic character leaks (`0.64%` CJK, `0.68%` Cyrillic).
  - `4,091` raw stringified prompt wrappers (e.g. `Assistant: User: System: [{'type':'text'...`).
  - `1,365` malformed or runaway `<think>` traces (`> 12k words` / `48k chars`).
- **Structural caveat:** **`100%` single-turn (`0.0%` multi-turn)** — must always be paired with multi-turn data (`dolci-instruct-sft-en` and/or `smoltalk2-multiturn-if`). `~1%` of rows use inline `<tool_call>[{...}]</tool_call>` syntax.

## Cleaning Recipe
- **Script:** [`scripts/clean/clean_silo_sft_en.py`](../../scripts/clean/clean_silo_sft_en.py)
- **Reproduce:**
  ```bash
  python3 scripts/clean/clean_silo_sft_en.py --workers 32 --seed 42
  ```
- **Expected SHA-256 prefixes:** `silo_en_clean_full`: `262b6335`, `silo_en_clean_500m`: `89fe9f6a` (50-row human spot-check passed).

## Ablation Evidence
- **Pending — scheduled in Wave 2 ([`experiments/wave2-en-think-backbones.yaml`](../../experiments/wave2-en-think-backbones.yaml)):**
  - `Exp 2A` (`silo-en-think-500m`): `40%` cleaned `Silo-EN` + `35%` `Dolci-EN` + `25%` cleaned `EuroMultiSynth` + clean identity.
  - `Exp 2C` (`silo-en-norep24-500m`): paired before/after control keeping `Rep24 >= 3` & script leaks (`SYNTHETIC-2` still dropped) to quantify `EUROPA Rep24` lift.

## Decision Rationale
**Candidate (primary EN `<think>` contender).** Compact, license-clean, balanced STEM/code/IF reasoning traces already staged on TensorWave; promotes to `approved` upon passing Wave 2 Canary gates (`HumanEval+ >= 75%`, `AIME25 >= 40%`, `EUROPA Rep24 <= 15%`).
