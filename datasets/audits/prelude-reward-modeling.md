# Dataset Audit Card: `prelude-reward-modeling`

| Field | Value |
|---|---|
| **Registry ID** | `prelude-reward-modeling` |
| **Upstream Repo** | `openeurollm/prelude-reward-modeling` @ `2c43cdcceda7` (`preferences.jsonl`) |
| **Stage / Mode** | `dpo` · `no_think_stripped_cot` |
| **Governance Status** | **`do_not_use`** |
| **License Status** | **`rejected_tainted`** *(17-model pool includes mixed/restricted generators)* |
| **Quality Grade** | `2.0 / 5` raw (`0` Grade-5, `8` Grade-1 languages) |
| **Audit Date** | `2026-12-10` |

## License & Provenance
- **Generators:** 17-model off-policy pool (`Gemma-4-12B-it`, `Qwen3.5-9B`, `OLMo-7B-0724`, `Mistral-7B-v0.1`, `zephyr-7b-beta`, earlier Prelude checkpoints, etc.) sampled at `temperature = 1.0` with no top-p/top-k cap; judged by 3 LLM judges (`prob_a_better`).
- **License status:** `rejected_tainted` (mixed heterogeneous generator pool + off-policy frontier distillation).

## Scope & Volume
- **Raw Volume:** `127,927` pairs (`107,231` `hard_tau02`; `65,824` MN5 decontam → upsampled `1.87×` to `123,073` pairs = **`48.16%`** of Prelude DPO-AD).
- **Languages:** `38` EU languages (`31%` EN, `69%` non-EN; includes non-release `ka`, `nn`, `ltg`).

## Quality Findings

```quality-review
{"decision": "pending"}
```
Full 127,927-row stream + 4–7 manually read pairs per language across all 38 languages revealed six systemic defects:
1. **Stripped hidden CoT (`24.95%` = `26,754` `chosen` winners):** Generated with mean `5,961`-char (~1.5k tok) `<think>` traces that were deleted before DPO (`thinking_conditioning=false`). Frontier models won `78%–95%` vs. Prelude `18%–26%`.
2. **CJK & Cyrillic leaks inside winning answers (`6.19%` CJK + `5.56%` Cyrillic in non-EN `chosen`; up to `13.8%` in `pl/cs/el/fi/sk/hr/lt/et/is/mt/ka`):**
   - DA (`mlp128k-061085`): `"grænseværdierne 2 og 5根據 Newton-Leibniz sætning"`; EL (`mlp128k-058996`): `"«τοποθέτηση και оплату» προσωπικού"`; EU (`mlp128k-120486`): 100% Chinese winning answer to a Basque prompt.
3. **Forced-choice "both bad" winners (`~19.8%` = `22/111` sampled non-EN hard pairs):** Judges explicitly called both answers *"catastrophic failures"* (`cs` `mlp128k-099165`) yet assigned `p=0.0`/`1.0` (e.g., `bs` `mlp128k-106627`: `"Kao što yell transducer obτηล constructing і ад apтіе..."`).
4. **Verbose Markdown translation essays (`2.68×` length ratio, `37.1%` Markdown headers, `55.2%` 3+ paragraphs):** DA (`mlp128k-018914`) rewards a `770`-char essay for translating 1 word (`stofmisbrug`).
5. **Wrong-language winners (`6.19%` = `4,506` non-EN pairs):** IS (`mlp128k-018021`) unanimously rewards `"I'm sorry, I cannot understand Icelandic."` on an Icelandic prompt.
6. **Epistemic entity denials & benign refusals:** `+43.8%` more *"does not exist"* denials on `information_seeking` queries and `+29.1%` more refusals on `safety_benign` queries.

## Cleaning Recipe
- **None (`do_not_use` in raw form).** Deferred until clean SFT is validated; if conditional Stage-2 DPO is ever needed (`Exp 5`), only a tiny strictly filtered subset (drop stripped-CoT, alien scripts, "both bad", `len_c/r > 1.3`, and epistemic denials) with `thinking_conditioning=true` may be considered.

## Ablation Evidence
- **Direct Before/After DPO Causal Proof ([`results/causal_ablation_evals.json`](../../results/causal_ablation_evals.json)):**
  - `SFT run3` → `DPO no-AD` (48.2% `prelude-reward-modeling` + 48.2% `Dolci-DPO EN` + `thinking_conditioning=false`) caused **`65.1%` of total `WMT24++` collapse** (`55.98 → 49.74 chrF++`, `-11.60 BLEU`, avg tokens `+75%` `80.1 → 140.5`, truncation `25×` `0.18% → 4.57%`) and **`71.5%` of the `SimpleQA` abstention surge** (`3.28% → 28.50%`, collapsing EU-8 recall `2.56% → 0.50%`).

## Decision Rationale
**Do not use.** Empirically proven primary driver of DPO-stage translation collapse, output bloat, and factual over-abstention, compounded by six severe dataset defects.
