# Dataset Audit Card: `dolci-think-sft-en`

| Field | Value |
|---|---|
| **Registry ID** | `dolci-think-sft-en` |
| **Upstream Repo** | `allenai/Dolci-Think-SFT` @ `main` (20 evenly spaced shards audited & cleaned) |
| **Stage / Mode** | `sft` · `think_en` |
| **Governance Status** | **`candidate`** *(awaiting Wave 2 Exp 2B Canary ablation)* |
| **License Status** | `approved` (`ODC-BY-1.0`) |
| **Quality Grade** | `3.9 / 5` after cleaning (`47.1%` raw rows dropped) |
| **Audit Date** | `2026-12-10` |

## License & Provenance
- **License:** `ODC-BY-1.0` (pure Ai2 Dolci Think mix; approved).
- **License scrub:** `100%` of unspecified-license `PrimeIntellect/SYNTHETIC-2-SFT-Verified` (`13,328` rows in the 20-shard slice) and `100%` of `Olmo Identity` (`58` rows) dropped deterministically.
- **Teachers:** Open reasoning teachers (DeepSeek-R1 / QwQ-32B).

## Scope & Volume
- **Audited Sample:** `20 / 156` evenly spaced shards (`288,934` raw rows → `152,760` kept [`52.9%`]).
- **Cleaned Pilot Release (`dolci-think-en-clean-v0.1`):** `99,230` rows / **`500.00M` exact Prelude 256k tokens** (avg `5,039` tok/row vs. `3,072` in `silo-sft-v1-en`).
- **Multi-turn note:** Contains ODC-BY multi-turn reasoning rows (`WildChat` / `OpenAssistant`), useful for `Exp 2D` hybrid testing.

## Quality Findings

```quality-review
{"decision": "legacy"}
```
- **Major defects caught & scrubbed (`136,174` rows = `47.1%` dropped):**
  - `52,119` DeepSeek-R1 / QwQ-32B **Chinese (`CJK`) `<think>` leaks** inside English rows.
  - `42,133` runaway reasoning traces (`> 48k` chars / `12k` words).
  - `13,328` `SYNTHETIC-2-SFT-Verified` (unspecified license) and `58` `Olmo Identity` rows.
  - `12,167` `Aya` non-English rows and `8,712` `Rep24 >= 3` repetition loops.
- After deterministic scrubbing, 50-row spot-check confirmed clean strict-EN `<think>...</think>` reasoning with non-empty answers.

## Cleaning Recipe
- **Script:** [`scripts/clean/clean_dolci_think_en.py`](../../scripts/clean/clean_dolci_think_en.py)
- **Reproduce (~3m42s CPU, node-local `/tmp` streaming):**
  ```bash
  python3 scripts/clean/clean_dolci_think_en.py --num-shards 20 --seed 42
  ```
- **Expected SHA-256 prefix:** `dolci_think_en_clean_500m`: `dd4edeab`.

## Ablation Evidence
- **Pending — scheduled in Wave 2 (`Exp 2B`, [`experiments/wave2-en-think-backbones.yaml`](../../experiments/wave2-en-think-backbones.yaml)):**
  - Exact 40% / 35% / 25% head-to-head A/B against `Exp 2A` (`silo-sft-v1-en`) on `HumanEval+`, `AIME25`, `EUROPA Rep24`, `IFBench/Multi-IF`, `FLORES+ bpb`, and `WMT24++`.

## Decision Rationale
**Candidate (pure `ODC-BY-1.0` EN `<think>` control & potential hybrid partner).** Clean after scrubbing `47.1%` raw defects; awaits Wave 2 `Exp 2A` vs `Exp 2B` Canary comparison before promotion to `approved`.
