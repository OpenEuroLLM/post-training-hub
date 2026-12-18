# Experiment Naming

New authored experiments under `models/prelude/next/` use a UTC date plus a short descriptive slug:

```
<YYYY-MM-DD>-<slug>
```

Example: `2026-12-18-nibble-rl`.

## Directory layout

- **Standalone SFT:** `./sft/<date-slug>/`
- **RL:** `./rl/<date-slug>/`
- **Releases:** `v0.1` remains separate under `../v0.1/`; do not merge release directories into `next/`.

## Rules

- **UTC start/authoring date:** The leading date records when the experiment was authored or started in UTC.
- **Same-day runs:** Distinguish multiple experiments authored on the same UTC date with a descriptive suffix in the slug (e.g., `2026-12-18-nibble-rl-ablation`). Do not use a global counter.
- **New science vs. retries:** Changing the scientific recipe (base weights, data mix, reward, loss, or training method) creates a new run directory. Retries or operational restarts of the same science stay in the same run.
- **Dates do not order ancestry:** Directory dates are chronological labels only. Always record parent checkpoints and export lineage explicitly in the run's configuration or notes.
- **Preserve old names:** Do not bulk-rename existing directories. Keep historical names intact and add explicit aliases when needed.
