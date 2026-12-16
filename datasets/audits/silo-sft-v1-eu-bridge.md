# Dataset Audit Card: `silo-sft-v1-eu-bridge`

| Field | Value |
|---|---|
| **Registry ID** | `silo-sft-v1-eu-bridge` |
| **Upstream Repo** | `LumiOpen/Silo-SFT-v1` (non-EN EU slice, `train_sft.jsonl` on TensorWave) |
| **Stage / Mode** | `sft` · `think_en_to_eu` |
| **Governance Status** | **`candidate`** *(awaiting Wave 3 Exp 3C Canary ablation)* |
| **License Status** | `approved` (`CC-BY-4.0 / CC-BY-SA-4.0`) |
| **Quality Grade** | `4.2 / 5` after cleaning (50-row spot-check) |
| **Audit Date** | `2026-12-10` |

## License & Provenance
- **License:** `CC-BY-4.0 / CC-BY-SA-4.0` (approved); `100%` of `SYNTHETIC-2-SFT-verified` (`253` rows) scrubbed.
- **Teacher:** `google/gemma-4-31B-it`.

## Scope & Volume
- **Raw EU Slice:** `296,889` rows across all `34/34` non-EN OpenEuroLLM European release languages (`0` `en`/`ru`/`ka`/`zh`/`ar`).
- **Cleaned Release (`silo-sft-v1-eu-bridge-clean-v0.1`):** `230,144` rows kept (`77.5%`) = `499.36M` Prelude 256k tokens (`100%` English `<think>` → native EU answer).
- **Recommended Mixing Cap (`Exp 3C`):** Balanced 12-language subset (`fr, es, pt, de, it, pl, nl, tr, uk, ro, sv, hu`) capped evenly at `~2.5M` tok/lang (`~30M` tok total).

## Quality Findings

```quality-review
{"decision": "pending"}
```
- **Key discovery:** **`93.19%`** of raw EU rows already exhibit our locked **`[EU prompt → English <think> → native EU answer]`** cross-lingual reasoning pattern!
- **Defects scrubbed (`66,745` rows, `22.5%`):**
  - `20,218` non-EN `<think>` traces (ensuring `100%` EN `<think>` in the cleaned release).
  - `12,314` answers that slipped into English (highest in `cs 39%`, `is 39%`, `fi 34%`).
  - Alien-script glitches & non-EU translation prompts (`el 45%`, `es/pt/hu/eu/ga/sk 30–36%`).
  - `2,309` `Rep24 >= 3` loops and `253` `SYNTHETIC-2` rows.
- **Mixing caveats:** Raw tokens are `87.2%` Big-5 (`fr/es/pt/de/it`), and `2/25` spot-checks on `bg`/`sr` showed minor Macedonian (`mk`) bleed — hence the balanced 12-language cap for `Exp 3C`.

## Cleaning Recipe
- **Script:** [`scripts/clean/audit_and_clean_silo_sft_eu.py`](../../scripts/clean/audit_and_clean_silo_sft_eu.py)
- **Reproduce:**
  ```bash
  python3 scripts/clean/audit_and_clean_silo_sft_eu.py --workers 32 --seed 42
  ```
- **Expected SHA-256 prefix:** `silo_eu_bridge_clean`: `deefd1e7`.

## Ablation Evidence
- **Pending — scheduled in Wave 3 (`Exp 3C`, `+6%` / `~30M` tok balanced 12-lang bridge):**
  - Directly measures whether explicit `[EU → EN <think> → EU]` supervision improves `EUROPA /think` (36L) and `OELLM-Hallucination /think` (10L) without hurting `FLORES+ 35L bpb` or `WMT24++`.

## Decision Rationale
**Candidate.** Directly resolves cross-lingual `<think>` switching using clean `CC-BY-4.0` data without reverting to broken translated `<think>` corpora; awaits `Exp 3C` Canary verification before promotion to `approved`.
