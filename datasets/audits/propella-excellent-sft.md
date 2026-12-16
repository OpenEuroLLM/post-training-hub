# Dataset Audit Card: `propella-excellent-sft`

| Field | Value |
|---|---|
| **Registry ID** | `propella-excellent-sft` |
| **Upstream Repo** | `openeurollm/Propella-Excellent-SFT` @ `5c507a8543ef` (`OpenEuroLLM-Excellent-SFT` alias; `-langid` @ `24a65eca6e01`) |
| **Stage / Mode** | `sft` · `think_en` |
| **Governance Status** | **`diagnostic_only`** *(Exp 1C control only — NEVER production mixes)* |
| **License Status** | **`rejected_tainted`** *(31/48 sub-sources fail clean hygiene)* |
| **Quality Grade** | `1.8 / 5` (EU) · only **`11.66%`** net usable tokens |
| **Audit Date** | `2026-12-10` |

## License & Provenance
Full 48-subsource audit ([`docs/propella-excellent-sft-brief.md`](../../docs/propella-excellent-sft-brief.md), [`scripts/clean/audit_excellent_sft.py`](../../scripts/clean/audit_excellent_sft.py)):
- **`29.95%` of all rows (`1,853,226` rows, `31 / 48` sub-sources) and `98.30%` of ALL multi-turn dialogues fail clean-licensing hygiene:**
  - `LLAMA_RESTRICTED` (`3.55%` rows / `76.16%` of multi-turn): `smol_magpie_ultra` (`Llama-3.1-405B`), `smoltalk_multilingual8*`, `everyday_convs` (`Llama-3.1-70B`).
  - `PROPRIETARY_TEACHER_OR_UNCLEAR` (`25.20%` rows / `22.14%` of multi-turn): `dolci/train` (`~38.1k` GPT-4.1 WildChat + `~2.6k` OLMo identity), `orca/*` (`429k` OpenAI GPT-4 with literal `"developed by OpenAI"` leaks), `opb/train` (`533k` hashed GPT-4/Claude/Llama-2), `LongAlign` (Claude-2.1).
  - `UNSPECIFIED_LICENSE` (`1.20%` rows): `Mixture_of_Thoughts_science`, `smol_summarize`, `smol_rewrite`.
- `nemotron/*` (`80.25%` tok) stripped NVIDIA's per-row `license` column, making `CC-BY-SA-4.0` StackOverflow rows un-separable.

## Scope & Volume
- **Raw Volume:** `6,187,716` rows / `29.19B` Prelude 256k tokens across 62 shards (`100%` of `Prelude v0.2 SFT`, `80%` of `DPO-AD` SFT parent).
- **Net Usable Fraction:** Only **`11.66%`** of tokens are simultaneously license-clean, non-MT-monoculture, and quality-clean (`77.69%` degraded 5L MT monoculture, `5.70%` license-tainted, `4.95%` defective non-MT).

## Quality Findings

```quality-review
{"decision": "pending"}
```
- **`90.8%` English Token Illusion:** `99.97%–100%` of `<think>` traces inside `nemotron/multilingual_*` are English (`69.6%` of all tokens); `17%–20%` (`~581k` rows) of non-EN final answers are bare Python code with zero EU prose; `97.6%` of `/no_think` tokens are English.
- **Severe 29-language EU starvation vs. `16.2%` non-EU Japanese:** 29 of 35 EU release languages share just `290` rows (`0.0033%` tok; 7 languages literally `0` rows: `et, mt, gl, bs, mk, sq, is`; Latvian has `0` Latvian answers). Non-EU Japanese consumes `4.67B` tokens (`4,900×` all 29 Tier-B/C EU langs combined) with `23.4%` Chinese/Cyrillic corruption.
- **Verbatim translator corruption & EN `<think>` defects:**
  - FR (`nemotron/multilingual_fr`): `Ainsi, la décomposition en fractions部分不符合法语翻译，正确的应该是：`
  - DE/IT Cyrillic splices: `"Elektronenkorrеляtion"`, `"tautомеро"`, `"Palinдромica"`; IT broken LaTeX `\testo{variabili note}`.
  - `OpenThoughts3_1.2M_think` (`13.21%` tok): `39.4k`-char med `<think>`, `10.86%` `Rep24 >= 3`, `20.77%` CJK `<think>` leaks.

## Cleaning Recipe
- **Do NOT clean or salvage for production.**
- **Diagnostic Control Sampler Only:** [`scripts/clean/prepare_propella_500m.py`](../../scripts/clean/prepare_propella_500m.py) builds an exact stratified `500.07M`-token unmodified control (`propella_raw_500m.parquet`, SHA-256 `1c71331d`, `106,014` rows) via node-local `/tmp`:
  ```bash
  python3 scripts/clean/prepare_propella_500m.py --seed 42
  ```

## Ablation Evidence
- **Existing (`LR 8e-5`, [`results/causal_ablation_evals.json`](../../results/causal_ablation_evals.json)):** `Prelude v0.2 SFT` (`100%` Propella, `LR 8e-5 × 2 ep`) degraded `FLORES+ 35L bpb` from `0.829 → 1.348` (`Tier-C 0.886 → 1.507`) and `WMT24++` from `58.99 → 51.04 chrF++`.
- **Scheduled (`LR 2e-5` confounder separation):** `Exp 1C` (`propella-raw-500m`) in [`experiments/wave1-r03-and-propella.yaml`](../../experiments/wave1-r03-and-propella.yaml) directly tests Propella at `LR 2e-5` against `Exp 1A/1B`.

## Decision Rationale
**Diagnostic only.** Disqualified from production mixes on both licensing (`29.95%` tainted rows, `98.3%` tainted multi-turn) and quality (`11.66%` net usable); retained solely for `Exp 1C` to separate `LR 8e-5` from dataset effects.
