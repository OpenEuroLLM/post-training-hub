# Dataset Audit Card: `smoltalk2-multiturn-if`

| Field | Value |
|---|---|
| **Registry ID** | `smoltalk2-multiturn-if` |
| **Upstream Repo** | `HuggingFaceTB/smoltalk2` @ `main` (subset: `multi_turn_reasoning_if_think`) |
| **Stage / Mode** | `sft` · `think_en` |
| **Governance Status** | **`candidate`** *(conditional Wave 3 Exp 3D multi-turn IF boost)* |
| **License Status** | `approved` (`Apache-2.0`, zero Llama) |
| **Quality Grade** | `4.0 / 5` (upstream un-pruned; requires prefix-splitting for `qwen3.jinja`) |
| **Audit Date** | `2026-12-10` |

## License & Provenance
- **License:** `Apache-2.0` (approved).
- **Teacher / Prompt Lineage:** `Qwen/Qwen3-32B` responses on `ODC-BY-1.0` Tulu-3 prompts (**zero Llama**).
- **Strict subset exclusion:** Only `multi_turn_reasoning_if_think` (and optionally `smolagents_toolcalling_traces_think`, `9.1k` rows) is permitted from `smoltalk2`. **`smol_magpie_ultra` (`Llama-3.1-405B`), `smoltalk_multilingual8*`, and `everyday_convs` (`Llama-3.1-70B`) are strictly excluded.**

## Scope & Volume
- **Volume:** `28,200` multi-turn conversations (`6` average turns, `97.6M` tokens) upstream — vs. only `2.7k` rows surviving inside `Propella-Excellent-SFT`.
- **Role:** Addresses the low multi-turn share (`2.7%–3.1%`, mostly tool use) in Wave 1/2 mixes (`Silo-SFT-v1` and `EuroMultiSynth` are `0%` multi-turn).

## Quality Findings

```quality-review
{"decision": "pending"}
```
- **Clean multi-turn instruction-following & reasoning:** High-quality multi-turn constraint adherence without `smol_magpie_ultra`'s Llama-3.1 licensing taint or Magpie self-talk turn glitches.
- **Template supervision catch (`qwen3.jinja`):**
  - `qwen3.jinja` sets `assistant_only_loss=True` **only on turns after the final user query** (`loop.index0 > ns.last_query_index`), masking earlier assistant turns during training.
  - To provide full multi-turn supervision matching inference, 3-turn dialogues must be **prefix-split into `[T1]`, `[T1, T2]`, and `[T1, T2, T3]`** examples before training.

## Cleaning Recipe
- **Text cleaning:** None required (`cleaning_recipe: null`); apply deterministic turn prefix-splitting (`[T1]`, `[T1,T2]`, `[T1,T2,T3]`) when building the `Exp 3D` mix.

## Ablation Evidence
- **Pending — conditional Wave 3 (`Exp 3D`, `+5%–8%` multi-turn IF addendum):**
  - Triggered if Wave 1/2 Canary results show `Multi-IF` Turn-3 `< 40%`; gated on `Multi-IF` (EN/FR T1→T3), `IFBench`, `MultiChallenge`, and full Canary suite.

## Decision Rationale
**Candidate (conditional Wave 3 multi-turn IF boost).** Clean `Apache-2.0`, zero-Llama replacement for Propella's tainted multi-turn splits; awaits `Exp 3D` Canary validation before promotion to `approved`.
