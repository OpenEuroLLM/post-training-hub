# Dataset Audit Card: `dolci-think-sft-translated`

| Field | Value |
|---|---|
| **Registry ID** | `dolci-think-sft-translated` |
| **Upstream Repo** | `openeurollm/Dolci-Think-SFT-translated-decontaminated-v0.1` @ `7f95b0b1c0eb` |
| **Stage / Mode** | `sft` · `think_native_eu` |
| **Governance Status** | **`do_not_use`** |
| **License Status** | `approved` (`ODC-BY-1.0` / Gemma-4-31B-it translation) |
| **Quality Grade** | `2.0 / 5` (`2` Grade-1, `8` Grade-2 langs) |
| **Audit Date** | `2026-12-10` |

## License & Provenance
- **License:** `ODC-BY-1.0` upstream (`Dolci-Think-SFT-32B`), translated by `google/gemma-4-31B-it` in two separate API calls (`<think>` and final answer independently).

## Scope & Volume
- **Raw Volume:** `1,829,094` rows / `17.63B` tokens across 12 EU languages (`cs, de, el, es, fi, fr, it, nl, pl, ro, sv, uk`).
- **Historical Exposure:** `10.0%` (`2.5B` tok/ep) of `DPO-AD` SFT parent (`run3`), `6.7%` of `run1`.

## Quality Findings

```quality-review
{"decision": "pending"}
```
Full 432-file scan + `6,000`-row stratified audit (`500`/lang):
- **`35.2%` of all tokens (`6.21B` tok; `56.3%–64.4%` in `cs, de, el, es, fi, fr`) have `filter_pass == False` yet remain shipped in the training parquet shards:** Contrary to the README claim, `23.9%–62.5%` of failed rows are stuck in 24-token `<think>` repetition loops (`62.5%` DE, `55.0%` ES, `49.4%` FR) and `47.2%–84.5%` chop off `<think>` mid-word.
- **Gemma-4 translator disclaimers leak into `1.9%–7.5%` of CLEAN `filter_pass == True` rows (~65k+ poisoned rows):**
  - DE (`correct-python-sft-187k_be8f5586`, `pass=True`): *"Since the provided text is a block of Python code, and according to the guidelines, I must translate the natural language..."*
  - SV (`OpenThoughts3-code_16669`, `pass=True`): *"Här är översättningen av texten till svenska:"*
- **Severe mid-word foreign-script salad even in `filter_pass == True`:**
  - Greek (`30.5%` affected): `'αποτοπικ hóa된'` (Greek+Vietnamese+Korean), `'ပ鈍ογώνιο τρίγωνο'` (Burmese+Chinese+Greek).
  - Czech (`15.9%` affected): `'V diberikaném seznamu slov... anagramy друг druhého'`; `'Vykákejte se do vyčerpávajícího zkoumání'` (mistranslating "dive into").
  - Polish (`pass=True`): `'autorstwa Davida开元棋牌'`.
- **Contradicted language/IF constraints:** Prompts explicitly asking `"auf Englisch und in Kleinschreibung"` (`persona-precise-if_d1277d78`) are paired with Title-Case German answers.

## Cleaning Recipe
- **None (`do_not_use`).** Violates our locked English-`<think>` standardization policy (`docs/prelude-clean-posttrain-roadmap.md`); replaced cleanly by `silo-sft-v1-en` / `dolci-think-sft-en` + `silo-sft-v1-eu-bridge`.

## Ablation Evidence
- **Measured in Leave-One-Out Sweep ([`results/causal_ablation_evals.json`](../../results/causal_ablation_evals.json), [`results/forgetting_trajectory.json`](../../results/forgetting_trajectory.json)):**
  - While removing it in `SFT run2` slightly degraded `bpb` (`1.286 → 1.324`) and exposed a DPO `/no_think` template interaction under `thinking_conditioning=false`, `SFT run2` actually improved `WMT24++` (`55.71 → 56.38 chrF++`). The protective `bpb` role is cleanly superseded by `euromultisynth-instruct-v0.1` + `silo-sft-v1-eu-bridge` without native-`<think>` corruption.

## Decision Rationale
**Do not use.** Dropped on both locked design policy (English `<think>` only) and severe systemic corruption (`35.2%` failed tokens shipped, translator disclaimers, `30.5%` Greek / `15.9%` Czech script salad).
