# Dataset Audit Card: `synth-long-context-sft`

| Field | Value |
|---|---|
| **Registry ID** | `synth-long-context-sft` |
| **Upstream Repo** | `LumiOpen/synth-long-context-SFT` @ `main` |
| **Stage / Mode** | `sft` · `no_think` |
| **Governance Status** | **`candidate`** *(license confirmed Apache-2.0; registry governance status kept `candidate` pending formal promotion review)* |
| **License Status** | **`approved`** *(Apache-2.0 recorded at commit `0b781bb4a7ea97f856737ecb93a9df377bae05ca`, explicitly covering source snapshot `46d15a660ff954cb8d6a6ec388ba11b57937365b`)* |
| **Quality Grade** | `3.3 / 5` raw → clean after excluding RULER overlap & `asst > 8k` echoes |
| **Audit Date** | `2026-12-10` *(license status synced `2026-12-15`)* |

## License & Provenance
- **License:** **Apache-2.0** (`license_status: approved`), declared by LumiOpen in [`LICENSE`](https://huggingface.co/datasets/LumiOpen/synth-long-context-SFT/blob/0b781bb4a7ea97f856737ecb93a9df377bae05ca/LICENSE) and [`README.md`](https://huggingface.co/datasets/LumiOpen/synth-long-context-SFT/blob/0b781bb4a7ea97f856737ecb93a9df377bae05ca/README.md) at commit `0b781bb4a7ea97f856737ecb93a9df377bae05ca`, explicitly covering all data shards at content snapshot `46d15a660ff954cb8d6a6ec388ba11b57937365b`.
- **Provenance:** LumiOpen synthetic long-context SFT pipeline (`112` JSONL shards, `1,039,377` rows).

## Scope & Volume
- **Raw Volume:** `1,039,377` rows (`47%` > 64k tokens, `25.5%` 128k–256k tokens; `100%` 2-turn `/no_think`, `0` tool use).
- **Audited Sample:** `10 / 112` evenly spaced shards (`86,071` rows via [`scripts/clean/audit_synth_long_context.py`](../../scripts/clean/audit_synth_long_context.py)).
- **Staged Ablation Slices (`synth-long-context-clean-v0.1`):** Four paired `50.00M`-token slices (`<= 65,536` tok, `2,634–2,812` rows/arm) for orthogonal Exp 4A–4D testing.

## Quality Findings
- **Catch 1 — Verbatim NVIDIA RULER benchmark overlap (`8.64%` = `7,434` / `86,071` rows):**
  - `variable-tracking` (`100%` of task rows) reproduces RULER `vt`'s exact haystack/question template.
  - `common-words`, `top-k`, `count-occurrences`, and `count-distinct` (`5,957` rows) reproduce RULER `cwe`'s exact prompt template.
- **Catch 2 — Full-document verbatim echoes (`17.45%` have `asst_chars > 8,000`):**
  - `untie-knots-reco` (`14.5%` of dataset) echoes up to **`480k`-char documents verbatim** (`asst/user = 0.994–0.999`), creating `~5,000×` gradient dominance under `assistant_only_loss=True`.
- **Catch 3 — `idk` (`14.56%`) format:** `100%` 1-letter multiple-choice (`A/B/C/D`), not free-text `"I don't know"` calibration. Also `21` rows exceed `256k` tokens. Zero `<unused\d+>` tokens observed.

## Cleaning Recipe
- **Audit Script:** [`scripts/clean/audit_synth_long_context.py`](../../scripts/clean/audit_synth_long_context.py)
- **Cleaning & 4-Arm Ablation Slicer:** [`scripts/clean/prepare_synth_long_context_clean.py`](../../scripts/clean/prepare_synth_long_context_clean.py)
- **Rules (`Exp 4A` clean baseline):** Exclude all 5 RULER-overlapping task types (`8.64%`), cap `asst_chars <= 8,000` (`17.45%` dropped), drop rows `> 65,536` / `256k` tok, and separately ablate `idk` MCQ rows.
- **Reproduce:**
  ```bash
  python3 scripts/clean/prepare_synth_long_context_clean.py --num-shards 12 --seed 42
  ```
- **Expected SHA-256 prefixes:** `4A`: `c5c6472d`, `4B`: `9a15a3b8`, `4C`: `02d6a805`, `4D`: `41c4d40b`.

## Ablation Evidence
- **Pending — scheduled in Wave 3 (`Exp 4A/4B/4C/4D`, 4-arm orthogonal ablation @ 65k pack + Model Factory `RULER 4k→131k` split into `NIAH/QA` vs `CWE/VT`):**
  - `4A` (`lc-clean`): both flags + `idk` excluded.
  - `4B` (`+Flag #1 RULER`): adds `11.7%` RULER-overlap tasks to test non-overlapping `NIAH/QA` transfer vs. `CWE/VT` inflation.
  - `4C` (`+Flag #2 echoes`): adds `23.8%` `asst > 8k` echoes to test short-output regression.
  - `4D` (`+idk MCQ`): keeps `18.0%` `idk` rows to test Hallucination vs. `SimpleQA` abstention.

## Decision Rationale
**Candidate (Apache-2.0 license confirmed at `0b781bb4a7` covering content snapshot `46d15a660f`; governance status remains `candidate` pending formal registry promotion review).** Clean long-context recovery candidate (excluding RULER-overlapping tasks, `asst > 8k` echoes, and `idk` MCQ rows) to preserve `Prelude Base (256k)`'s `RULER` retrieval.
