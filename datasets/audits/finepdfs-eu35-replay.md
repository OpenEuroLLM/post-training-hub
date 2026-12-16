# Dataset Audit Card: `finepdfs-eu35-replay`

| Field | Value |
|---|---|
| **Registry ID** | `finepdfs-eu35-replay` |
| **Upstream Repo** | `HuggingFaceFW/finepdfs` @ `c4ff960f` |
| **Stage / Mode** | `replay` · `no_think` |
| **Governance Status** | **`candidate`** *(awaiting Wave 3 Exp 3B Canary ablation)* |
| **License Status** | `approved` (`ODC-BY-1.0`) |
| **Quality Grade** | `4.3 / 5` (native human-authored European prose) |
| **Audit Date** | `2026-12-10` |

## License & Provenance
- **License:** `ODC-BY-1.0` (HuggingFaceFW FinePDFs; approved).
- **Provenance:** Human-authored native European PDF documents (zero synthetic LLM teacher).

## Scope & Volume
- **Marianna Mid-Train Reference:** `midtrain-v1` used `4.05%` (`~182M` tok) across only `23` EU official languages (missing 12 Prelude release languages).
- **Clean SFT Replay Release (`finepdfs_eu35_replay_30m.parquet`):** `23,928` rows / **`29.17M` Prelude 256k tokens** across **`34 / 35` OpenEuroLLM European release languages** (`0` `ka`/`ru`), explicitly including native Irish (`gle_Latn`) and `50/50` Serbian Cyrillic + Latin (`srp_Cyrl` / `srp_Latn`); Estonian (`est_Latn`) logged missing in the sampled split.

## Quality Findings

```quality-review
{"decision": "pending"}
```
- **Audited native prose quality (`4.3 / 5`):** `96.7%–100.0%` exact LID match, `1.000` median LID confidence, `0.0%` CJK leaks across audited languages (`deu_Latn`, `fin_Latn`, `pol_Latn`, `ell_Grek`, `mlt_Latn`).
- **Authentic domain examples:** Real Maltese court rulings and Archdiocese circulars — zero translationese, zero Gemma-4 script slippage.
- **Formatting for SFT:** Formatted as native-language continuation pairs compatible with `assistant_only_loss=True` in `qwen3.jinja`.

## Cleaning Recipe
- **Script:** [`scripts/clean/prepare_finepdfs_eu35_replay.py`](../../scripts/clean/prepare_finepdfs_eu35_replay.py)
- **Reproduce:**
  ```bash
  python3 scripts/clean/prepare_finepdfs_eu35_replay.py --workers 8 --seed 42
  ```
- **Expected SHA-256 prefix:** `finepdfs_eu35_replay_30m`: `026a1f5b`.

## Ablation Evidence
- **Pending — scheduled in Wave 3 (`Exp 3B`, `+5%` native `FinePDFs` EU-34L replay):**
  - Directly tests whether adding `5%` native prose replay on top of the Wave 2 winner lowers `FLORES+ 35L bpb` and Tier-C `bpb` toward `Prelude Base (256k)` (`0.829` / `0.886`) and `Marianna SFT v2` (`0.862` / `0.921`) without hurting chat/IF scores.

## Decision Rationale
**Candidate.** Cleanest available native European prose anchor (especially valuable for `gle_Latn` and `srp_Cyrl`, where `EuroMultiSynth` has gaps); promotes to `approved` if `Exp 3B` confirms positive `bpb`/MT retention without IF regression.
