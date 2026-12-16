# Dataset quality review

Keep the six audit-card headings. Under **Quality Findings**, add exactly one
`quality-review` JSON block. Start with `{"decision":"pending"}` inside the block.
Promotion to `approved` requires a completed block, license approval and checked-in
ablation evidence. Four existing approvals use `legacy` only while their entire
registry entries match the original snapshots. Replace that marker on any change.
Never extend the exception list.

## Run the audit

Run on the actual cleaned training population, across all shards in stable order.
Record the command, input manifest or digest, normalization and seed in the card.
Keep source, teacher, license and task metadata when normalizing. Scan the raw
population separately to explain exclusions. Use Python 3.10+ and install
`pyarrow` for Parquet.

```sh
python scripts/clean/audit_dataset.py --dataset demo --revision v1 part-*.parquet > audit.json 2> examples.md
```

JSONL also works. Each record needs a unique scalar `id`, a target `lang` and
`messages` with role and content (or `text` for replay). Normalize preference
pairs into separately identified chosen and rejected conversations. Preserve
function calls. Use the same language code throughout each stratum.
Counts are affected rows per flag, so totals can overlap. Examples give global
one-based row numbers, capped by `--samples` per flag. Keep them local. Duplicate
checking retains distinct IDs in memory. Exit 1 with a report indicates suspected
Llama provenance. Investigate execution errors before using any output.

## Review and sign off

1. Draw a seeded random sample from **each** available language, including English
   and every represented non-English EU language. Also inspect flagged rows and
   length extremes. Record counts for distinct sampled rows, selection method,
   language reviewers, findings and remediation. Reconcile coverage with the
   registry and explain absent strata, including English-only or EU-only pools.
   Check Georgian byte fallback, Irish fluency and translation fidelity, mixed
   script splices, Chinese instructions and broken LaTeX such as `\testo{}`.
2. Inspect duplicate IDs, empty targets and `<unused123>` leaks. With the actual
   training tokenizer and `assistant_only_loss=True`, inspect labeled spans via
   [Gate 1](../scripts/validation/gate1_masking_packing.py). For final-turn-only
   `qwen3.jinja`, verify one prefix ending at each intended assistant turn.
   For Dolci run [Gate 1b](../scripts/validation/gate1b_dolci_tool_use.py)
   with `transform: dolci_tool_use`. Check that transformed tool calls retain
   supervised tokens. Link evidence or explain inapplicability.
3. Inspect unmatched think tags, CJK in English traces, traces over 12,000 words
   and Rep24 (a lowercased 24-word window seen at least three times, using the
   Silo minimum of 72 words). Inspect assistant responses over 8,000 characters,
   document echoes, and NVIDIA RULER VT/CWE templates against benchmark sources.
4. Check OpenAI and OLMo identity claims. Trace upstream teachers and licenses,
   including metadata removed during normalization. Exclude all Llama-derived
   rows. Document CC-BY-SA obligations and proprietary teachers explicitly.
   Rerun after cleaning. Explain any retained flags. Regexes and task names are
   triage aids and cannot establish translation quality, absence of contamination,
   provenance or correct training masks.

Paste the complete stdout object as `audit`. Example only, replace all values
with real evidence. The reviewer owns the decision.

```quality-review
{
  "audit": {"schema":1,"dataset":"demo","revision":"v1","rows":100,"languages":{"en":60,"de":40},"defects":{}},
  "samples": {"en":10,"de":10},
  "findings": "Seed 42, uniform within each language. All 20 translations faithful.",
  "supervision": "Single-turn text only. Gate 1 verified answer spans.",
  "provenance": "Human-authored, CC0. No teacher models.",
  "reviewer": "Example reviewer",
  "decision": "approved"
}
```

Run `python scripts/validate_registry.py` and `PYTHONPATH=. pytest -q`.
The validator checks evidence structure and declared coverage. Reviewers must
verify that the reported population and samples match the actual data.
