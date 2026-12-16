# Dataset Audit Card: `openeurollm-model-identity`

| Field | Value |
|---|---|
| **Registry ID** | `openeurollm-model-identity` |
| **Upstream Repo** | `openeurollm/openeurollm-model-identity` @ `2d47c6c9736a` (`v3.1.0-prelude`) |
| **Stage / Mode** | `identity` · `no_think` |
| **Governance Status** | **`candidate`** *(included in Wave 2 pilots)* |
| **License Status** | `approved` (`CC-BY-4.0`) |
| **Quality Grade** | `3.6 / 5` raw → clean after CPU hygiene |
| **Audit Date** | `2026-12-10` |

## License & Provenance
- **License:** `CC-BY-4.0` (OpenEuroLLM project dataset; approved).
- **Teacher:** `google/gemma-4-31B-it` translated across 36 languages.

## Scope & Volume
- **Raw Volume:** `5,508` train rows (`153` rows/lang across 36 languages) + `923` validation rows.
- **Cleaned Release (`openeurollm-model-identity-clean-v0.1`):** `5,329` train / `913` val rows (`179` defective train rows removed with row-level `changelog.jsonl`).

## Quality Findings

```quality-review
{"decision": "pending"}
```
- **Gemma-4 foreign-script injections in `16 / 35` non-EN languages (`87` train / `93` total rows across 11 alien scripts):**
  - `hu` (`9.8%`): `'일부 adatokkal'`, `'önmagam를'`, `'вероятностьa'`.
  - `sr` (`7.8%`): Devanagari `'पोलјски'` + Chinese `'грешке,因此'`.
  - `eu` (`6.5%`), `ga` (`5.9%`), `el` (`5.9%` Ethiopic).
- **Factual inversions (`13` rows):**
  - Hungarian (`024da3e8...`) translates *"strongest"* as **`leggyengyebb` ("weakest")**, training Prelude to tell Hungarian users it is *weakest* in EN/DE/FR/ES.
  - Maltese (`682a05ef...`) sets knowledge cutoff to **"at the end of 2026"**; Basque sets it to **"first seven months of 2026"**.
- **Comical low-resource mistranslations (`15` rows) & pairing bugs (`73` rows):**
  - Basque translates `"Velofix bike repairs"` as `"txikleta konpondoen"` (*"chewing-gum repair shop"*); Maltese translates it as `"riparazzjoni tal-biki"` (*"repair shop of crying"*); Icelandic translates *"introduce yourself"* as *"reproduce yourself"* (`Kynnslóðu þig`).
  - `73` rows (`1.33%`) across all 36 languages pair `"Which company's AI is this?"` with `"No, I'm not ChatGPT..."` (answering an unasked question).

## Cleaning Recipe
- **Script:** [`scripts/clean/clean_model_identity.py`](../../scripts/clean/clean_model_identity.py)
- **Reproduce (~10s CPU):**
  ```bash
  python3 scripts/clean/clean_model_identity.py --seed 42
  ```
- **Outputs:** `train.parquet`, `validation.parquet`, `manifest.json`, and row-level `changelog.jsonl`.

## Ablation Evidence
- **Pending — included in Wave 2 (`Exp 2A`, `Exp 2B`, `Exp 2C`, [`experiments/wave2-en-think-backbones.yaml`](../../experiments/wave2-en-think-backbones.yaml)):**
  - Verified clean through `qwen3.jinja` + `dolci_tool_use` (`200/200 PASS`); promotes to `approved` after Wave 2 Canary completion.

## Decision Rationale
**Candidate.** Essential tiny multilingual identity slice (`<0.1%` of tokens); deterministic 10-second CPU cleaning eliminates all 179 script glitches, factual inversions, and prompt-pairing bugs.
