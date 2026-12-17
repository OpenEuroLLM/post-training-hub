# Prelude v0.1

This is the backport of the **Prelude SFT v3** campaign that produced Prelude
v0.1. It keeps the actual training settings, data preparation record, merge and
technical-report tables together. To develop a new campaign, start with
[`../next/`](../next/README.md).

```bash
uv run hub campaign check models/prelude/v0.1/campaign.yaml
```

The command verifies the backport's file hashes and stage lineage. It does not
launch the historical jobs. `campaign prepare` currently supports the bounded
single-GPU profile in `next/`; replaying this distributed campaign needs a
qualified native adapter and new local bindings.

## What was trained

| Stage | Context | Observed steps | Parent | Merge weight |
|---|---:|---:|---|---:|
| [Stage 1 trunk](configs/s1-23b-fp5.yaml) | 65,536 | 5,572 | Prelude base | — |
| [Safety cooldown](configs/s2-2s-safe.yaml) | 32,768 | 545 | Stage 1 | 55% |
| [Short-think cooldown](configs/s2-4-short-think.yaml) | 32,768 | 532 | Stage 1 | 25% |
| [Long-context cooldown](configs/s2-lc-specialist.yaml) | 65,536 | 242 | Stage 1 | 20% |

The three cooldowns branch independently from Stage 1. Their linear weight merge
is **S2-Merge-Trio-Safe**, the pre-RL SFT release. Each native config retains the
executed epoch budget, batch size, packing, optimizer and FSDP2 settings from
`OpenEuroLLM/post-training@491f3a4`. The observed step counts are historical
results, not replacements for the epoch-based stopping settings.

## Where to look

- [Data preparation](configs/data.yaml) records the executed cleaners and their
  arguments. [Stage 1's authored mix](configs/stage1-mix.yaml) and
  [realized accounting](reports/stage1-accounting.yaml) are separate: some initial
  pool-size and repetition estimates were wrong.
- [Table 4.1](reports/prelude_v01_tech_report_table41.csv), its
  [cell notes](reports/prelude_v01_tech_report_table41_cell_notes.csv),
  [per-language results](reports/prelude_v01_tech_report_table41_per_language.csv)
  and [evaluation record](configs/evaluation.yaml) preserve the report inputs and
  protocol differences.
- [Execution requirements](execution-requirements.yaml) retain the historical
  resource requests. Local asset paths are unbound; cluster and container
  settings belong in the execution site.
- [Provenance](provenance.yaml) pins each original source and describes exactly
  what changed during the backport.

The published Stage 1 dataset contains **8,089,478 SFT rows**. Historical training
also mixed in **378,875 FinePDFs rows**, which are absent from that published SFT
dataset. Stored token totals and trainer-observed tokens are retained separately.

The record also retains missing container digests, unrecovered download revisions,
historical repetition bugs and unresolved component licensing. It does not turn
shard membership into proof that a row reached an optimizer step. These gaps
matter when planning a replay; copying the old settings alone cannot close them.
