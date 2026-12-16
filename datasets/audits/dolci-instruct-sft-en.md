# Dataset Audit Card: `dolci-instruct-sft-en`

| Field | Value |
|---|---|
| **Registry ID** | `dolci-instruct-sft-en` |
| **Upstream Repo** | `allenai/Dolci-Instruct-SFT` (strict-EN pool via `openeurollm/Prelude-SFT-ratio-study-mixes` @ `9b5266a0f318`) |
| **Stage / Mode** | `sft` · `no_think` |
| **Governance Status** | **`candidate`** *(awaiting Wave 1/2 Canary ablation)* |
| **License Status** | `approved` (`ODC-BY-1.0`) |
| **Quality Grade** | `3.8 / 5` |
| **Audit Date** | `2026-12-10` |

## License & Provenance
- **License:** `ODC-BY-1.0` (Ai2 Dolci / Tulu-3 open instruction mix; approved).
- **Provenance:** Strict-EN filtered pool (`pools/dolci_en.parquet` in `r03`, `Aya` non-EN dropped).

## Scope & Volume
- **Volume in `r03`:** `1,452,166` rows / `1.01B` Prelude 256k tokens (`75.0%` of `r03` rows, `71.4%` of tokens).
- **Role:** Primary English `/no_think` instruction-following, multi-turn chat (`WildChat`), and tool-calling (`Dolci Instruct Tool Use`, `~6.55%` of `r03`) backbone.

## Quality Findings

```quality-review
{"decision": "legacy"}
```
- **Text quality:** Clean English instruction-following and multi-turn dialogues (`3.5–4.0 / 5`); no systemic script corruption or looping defects detected.
- **Critical pipeline requirement caught in Gate 1B ([`scripts/validation/gate1b_dolci_tool_use.py`](../../scripts/validation/gate1b_dolci_tool_use.py)):**
  - `6.55%` of `r03` rows (`~127k` rows) store tool calls in `function_calls` / `role="environment"` fields.
  - With `transform: null`, `qwen3.jinja` silently collapses single-turn tool rows into **7-token empty targets** (`<think>\n\n</think>\n\n<|im_end|>`).
  - Setting **`transform: dolci_tool_use`** in `OpenEuroLLM/post-training` restores `1,465 / 1,466` sampled tool rows cleanly.

## Cleaning Recipe
- **Text cleaning:** None required (`cleaning_recipe: null`).
- **Mandatory trainer config:** Must set `transform: dolci_tool_use` in every SFT YAML config referencing this pool (verified in [`configs/pilot-sft/exp1b-r03-clean-500m.yaml`](../../configs/pilot-sft/exp1b-r03-clean-500m.yaml)).

## Ablation Evidence
- **Pending — scheduled in Wave 1 (`Exp 1A`, `Exp 1B`) & Wave 2 (`Exp 2A`, `Exp 2B`, `Exp 2C`):**
  - [`experiments/wave1-r03-and-propella.yaml`](../../experiments/wave1-r03-and-propella.yaml)
  - [`experiments/wave2-en-think-backbones.yaml`](../../experiments/wave2-en-think-backbones.yaml)
- Promotion to `approved` requires checking in the Wave 1/2 Canary Eval results confirming `IFBench >= 25%`, `Multi-IF T3 >= 40%`, and clean tool-call formatting.

## Decision Rationale
**Candidate.** Clean `ODC-BY-1.0` English `/no_think` + multi-turn + tool-use backbone ready for immediate pilot validation once paired with `transform: dolci_tool_use`.
