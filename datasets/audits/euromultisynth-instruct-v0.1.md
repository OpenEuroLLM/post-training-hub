# Dataset Audit Card: `euromultisynth-instruct-v0.1`

| Field | Value |
|---|---|
| **Registry ID** | `euromultisynth-instruct-v0.1` |
| **Upstream Repo** | `openeurollm/EuroMultiSynth-Instruct-decontaminated-v0.1` @ `8c91af8518f6` |
| **Stage / Mode** | `sft` · `no_think` |
| **Governance Status** | **`approved`** *(requires CPU cleaning recipe below)* |
| **License Status** | `approved` (`Apache-2.0`) |
| **Quality Grade** | `3.0 / 5` raw → **clean 33L** after deterministic CPU hygiene |
| **Audit Date** | `2026-12-10` |

## License & Provenance
- **License:** `Apache-2.0` (OpenEuroLLM synthetic corpus; approved).
- **Teachers / Judges:** Both prompt and answer synthesized in one call by `google/gemma-4-31B-it`, scored `0–10` by `Qwen/Qwen3.6-27B` (threshold `>= 7`).
- **Note on `r03`:** Arjun's staged `r03` parquet sampled from the un-decontaminated `4,160,598`-row parent rather than `-decontaminated-v0.1` (`2` of `23` flagged rows entered `r03`; manual check confirmed both were benign false positives).

## Scope & Volume
- **Raw Volume:** `4,160,575` single-turn rows (`~3.49B` tokens) across `35` languages (`484,056` rows / `403M` tok in `r03` at `13,830` rows/lang).
- **Cleaned Release (`r03-euromultisynth-clean-v0.1`):** `1,857,849` rows / `1.312B` tok (`708,941` rows / `500.02M` tok pilot), balanced evenly at `3.79M` tok/lang across `33` clean EU release languages.
- **Language Coverage Notes:** `kat_Geor` (non-release) and `gle_Latn` (quarantined) dropped; `rus_Cyrl` absent; `srp` is `100.0%` Latin (`0` Cyrillic rows).

## Quality Findings

```quality-review
{"decision": "legacy"}
```
- **Bimodal split:** 14 major languages are clean (`de/fr/es/it/pt/pl/tr` `5/5`, `0.0–0.2%` script glitches; `no/sv/da/uk/nl/fi/ro` `4/5`).
- **Gemma-4 intra-word script glitches in 12 Tier-B/C languages:**
  - `el` (`16.1%` raw, `25.1%` in `r03`): `el-103048` `κ<unused30>υττά εστιατόρια` (literal Gemma internal vocab token), `el-122411` `πέρα από το뻔ό` (Hangul), `el-020442` `μεταξύ того πώς` (Cyrillic).
  - `sl` (`8.8%`): `sl-080807` `mobilnega opremщения`; `mt` (`8.4%` Arabic): `mt-059295` `mill-għيش`; `sk`/`hu`/`lt`/`lv`/`cs`/`eu` (`3.9–7.5%`).
- **Irish (`gle_Latn`, Grade `1/5`):** 5/5 random samples unintelligible (`ga-269761`: `"curtha in oord a thábla ... rianlaochraí a d'Céanáil tú"`), and `66.5%` (`9,203 / 13,830`) of `r03` Irish prompts open identically with `"tá mé ag obair"`.
- **Georgian (`kat_Geor`) token-budget bug in `r03`:** Non-release language with `0.48 chars/tok` UTF-8 byte fallback; `88%` rows dropped `>4,096` tok, causing `1.27×` oversampling that burned **`12.14%` (`48.94M` tok)** of `r03`'s entire EU synthetic budget.

## Cleaning Recipe
- **Script:** [`scripts/clean/clean_r03_euromultisynth.py`](../../scripts/clean/clean_r03_euromultisynth.py)
- **Rules:** Drop `kat_Geor` (`13,830`) and `rus_Cyrl`; quarantine `gle_Latn` (`13,830`); apply per-language Unicode script whitelist outside fenced code blocks (`20,096` rows dropped) + strip `<unused\d+>` (`6` rows); balance 33 clean EU languages (`47,762` defective rows dropped total; 50-row human spot-check passed).
- **Reproduce:**
  ```bash
  python3 scripts/clean/clean_r03_euromultisynth.py --workers 32 --seed 42
  ```
- **Expected SHA-256 prefixes:** `r03_clean_full`: `6ad547af`, `r03_clean_500m`: `84b01b68`.

## Ablation Evidence
- **Controlled Leave-One-Out Causal Sweep ([`results/causal_ablation_evals.json`](../../results/causal_ablation_evals.json), [`results/forgetting_trajectory.json`](../../results/forgetting_trajectory.json), [`experiments/forgetting-onset-sweep.yaml`](../../experiments/forgetting-onset-sweep.yaml)):**
  - `SFT all-data` (`1.286` FL35L / `1.475` Tier-C / `55.71` WMT24++ chrF++) vs. `SFT minus-euromultisynth` (`1.647` FL35L / `2.054` Tier-C / `51.66` chrF++): keeping `EuroMultiSynth` **saved `-0.361 bpb` overall, `-0.579 bpb` on Tier-C, and `+4.05 chrF++` on `WMT24++`**.
  - Without `EuroMultiSynth`, Tier-C `bpb` spiked `+0.820` (`0.886 → 1.706`) by `0.25 epochs`.
- **Scheduled Before/After Cleaning Delta:** `Exp 1A` (raw) vs. `Exp 1B` (cleaned) in [`experiments/wave1-r03-and-propella.yaml`](../../experiments/wave1-r03-and-propella.yaml).

## Decision Rationale
**Approved (with mandatory CPU cleaning).** Proven protective against catastrophic multilingual forgetting in controlled ablations; deterministic CPU cleaning eliminates the `ka` token burn, `ga` gibberish, and `20.1k` Gemma-4 alien-script glitches in ~3 minutes with 0 GPU.
