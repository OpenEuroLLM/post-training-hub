# Dataset Audit Card: `dolci-instruct-sft-translated`

| Field | Value |
|---|---|
| **Registry ID** | `dolci-instruct-sft-translated` |
| **Upstream Repo** | `openeurollm/Dolci-Instruct-SFT-translated-decontaminated-v0.1` @ `0e47ddfa5421` |
| **Stage / Mode** | `sft` · `no_think` |
| **Governance Status** | **`do_not_use`** |
| **License Status** | `approved` (`Apache-2.0`) |
| **Quality Grade** | `2.6 / 5` |
| **Audit Date** | `2026-12-10` |

## License & Provenance
- **License:** `Apache-2.0` (Gemma-4-31B-it translated `Dolci-Instruct-SFT`).

## Scope & Volume
- **Raw Volume:** `5,935,709` rows (`50` shards × `12` EU languages: `cs, de, el, es, fi, fr, it, nl, pl, ro, sv, uk`).
- **Historical Exposure:** Included in `dpo-all-data` (`6.7%`) and `dpo-no-dthink` (`10%`); **already dropped** in `SFT run3` / `DPO-AD`.

## Quality Findings

```quality-review
{"decision": "pending"}
```
- **Mid-word truncated answers (`5.6%–13.0%`, ~500k rows):** Translator hit its token limit and saved half-finished sentences/code (e.g. `cs`: `"> **Objekt se přibližuje k"`; `uk`: `"plt.figure(figsize=(16, 12"`).
- **1-step role inversion on ALL tool-calling dialogues (`olmo-toolu`) in 11 of 12 languages (~65k rows):** Only Dutch (`nl`) used a fixed pipeline; in all other 11 languages, the **system prompt** is labeled `role: "user"`, the **user question** is labeled `role: "assistant"`, and dialogues terminate on `role: "user"`.
- **Silently dropped turns (`1.8%–5.2%` in 11/12 languages, ~170k rows):** Failed turn translations were deleted from `messages`, leaving orphan `('user',)` or `('assistant',)` single-turn rows.
- **Broken translated JSON & IFEval constraints (~475k rows):** Decimal dots converted into European decimal commas (`cs` `dolci_instruct_precise_if_129323`: `{"k": 0,0111, "efficiency_2025": 0,7605}` — invalid JSON!), and required delimiters/enum values translated (`PARAGRAPH 1` → `ODSTAVEC 1`, `"SUPPORT"` → `"SPRZECZNE"`).

## Cleaning Recipe
- **None (`do_not_use`).** Replaced cleanly by strict-EN `dolci-instruct-sft-en` (with `transform: dolci_tool_use`) + cleaned 33L `euromultisynth-instruct-v0.1`.

## Ablation Evidence
- **Measured in Leave-One-Out Sweep ([`results/causal_ablation_evals.json`](../../results/causal_ablation_evals.json)):**
  - Dropping `dolci-instruct-sft-translated` (`SFT run1` → `SFT run3`) improved `WMT24++` (`55.71 → 55.98 chrF++`), improved `SimpleQA EU-8` (`2.12% → 2.56%`), and cut `SimpleQA` abstention by `3×` (`9.72% → 3.28%`), while improving `Multi-IF` & formatting.

## Decision Rationale
**Do not use.** Severe structural corruption (1-step tool-role inversion, dropped turns, `5.6–13%` truncated answers, invalid JSON) confirmed both by audit and by positive leave-one-out removal results.
