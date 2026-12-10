## Dataset Addition / Status Promotion Checklist

Use this template whenever adding a new post-training dataset, updating a cleaning recipe, or promoting a `candidate` dataset to `approved`.

### Summary
- **Dataset ID (`datasets/registry.yaml`):** `<slug>`
- **Upstream HF Repo & Pinned Revision:** `<org/repo @ sha>`
- **Target Governance Status:** `candidate` | `approved` | `diagnostic_only` | `do_not_use`
- **License & Teacher Provenance:** `<license / teacher models>`

### Mandatory Governance Requirements
- [ ] Added or updated the entry in `datasets/registry.yaml` (all required fields populated).
- [ ] Added or updated the 1-page structured audit card at `datasets/audits/<id>.md` with all 6 required headings:
  - `## License & Provenance`
  - `## Scope & Volume`
  - `## Quality Findings` (including verbatim examples of any defects)
  - `## Cleaning Recipe`
  - `## Ablation Evidence`
  - `## Decision Rationale`
- [ ] Verified licensing hygiene (no unspecified-license datasets, no `SYNTHETIC-2`, no `stack-v3`, no Llama-derived splits).
- [ ] If deterministic cleaning is required, checked in the reproducible CLI script under `scripts/clean/` with pinned `--seed 42`, SHA-256 verification, and 50-row spot-check summary.
- [ ] **If promoting to `approved`:** Checked in the controlled Canary Eval / ablation result under `results/` or `experiments/` and linked it in `ablation_ref` (both in `datasets/registry.yaml` and `datasets/audits/<id>.md`).
- [ ] Ran `python3 scripts/validate_registry.py` locally with **0 errors**.
- [ ] Confirmed zero secrets/tokens and zero large raw `.parquet`/`.jsonl` files are staged.
