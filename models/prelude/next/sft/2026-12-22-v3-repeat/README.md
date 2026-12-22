# 2026-12-22 Prelude v3 repeat

Four independent TRL run directories recover the historical v3 scientific settings
for a new experiment. **All stages are unbound and cannot be launched yet.** Null
`checkpoint.inventory_sha256` pins deliberately fail `sft check` until accepted
local exports are audited and bound. Each directory owns its `run.yaml`,
`train.yaml`, `model.yaml`, and `source.yaml`; this page supplies no overrides or
automation. See [PROVENANCE.json](PROVENANCE.json) for archived config pins and
binding diffs, [NATIVE_INTEGRATION.md](../../../../../docs/NATIVE_INTEGRATION.md)
for handoff/schema-2 pin/epoch-collection/resume contracts, [v0.1](../../../v0.1/README.md)
for the unchanged historical record, and
[prelude-v01-scale](../prelude-v01-scale/README.md) for the separate ZeRO-3 alternative.

## Status: primary repeat vs. prefix controls

- **Primary repeat (`run.yaml` / `train.yaml`) — conditioning implemented:**
  Preserves 1-epoch BF16 FSDP2 settings and enabled conditioning (`0.5` omission).
  The native producer freezes each original occurrence's choice before prefix
  expansion; every prefix inherits that choice. This preserves original-row
  conditioning, while assistant-prefix exposure remains an explicit difference
  from historical full-conversation training. Assets and runtime remain unbound.
- **Prefix controls (`run-prefix-control.yaml` / `train-prefix-control.yaml`) —
  explicit changed experiments:** Identical settings except
  `thinking_conditioning.enable: false`, using the tested assistant-prefix
  contract. They pass native config loading once bound, but are **not** the
  required historical thinking-conditioned repeat.
- **Cooldown checkpoint policy:** Cooldowns explicitly change historical
  `save_strategy: 'no'` to `steps` (`save_steps: 50`) for interruption recovery
  and final checkpoint saving without altering training hyperparameters.
  Final-save and epoch-collection behavior is CPU-tested only; native full-state
  restoration and GPU/FSDP2 runtime qualification remain separate.

## Stages and merge plan

| Run | Required starting weights | Stopping policy | Context | Seed | Merge |
|---|---|---|---:|---:|---:|
| [Stage 1](stage1/run.yaml) | Verified historical base candidate | 1 epoch (hist. 5,572 steps) | 65,536 | 42 | Parent of cooldowns |
| [Safety](safety/run.yaml) | Accepted final Stage 1 export | 1 epoch (hist. 545 steps) | 32,768 | 205 | 55% |
| [Short-think](short-think/run.yaml) | Same final Stage 1 export | 1 epoch (hist. 532 steps) | 32,768 | 204 | 25% |
| [Long-context](long-context/run.yaml) | Same final Stage 1 export | 1 epoch (hist. 242 steps) | 65,536 | 205 | 20% |
| [Trio merge](merge/README.md) | Three accepted final cooldown exports | FP32 accum., BF16 out | — | — | 100% |

## Independent cooldown ordering

1. Run Stage 1, collect it, and complete its tensor/config/tokenizer audit.
2. Branch **Safety**, **Short-think**, and **Long-context** independently from
   that exact same Stage 1 inference export with fresh optimizer state.
3. Never chain cooldowns (Short-think must not start from Safety; Long-context
   must not start from Short-think) and never resolve an implicit "latest"
   checkpoint. Resume applies only within one interrupted stage using unchanged
   inputs and topology.
4. Collect and audit all three final cooldown exports before running the 55/25/20
   [trio merge](merge/README.md).

## Model inventory pin and run commands

No Hugging Face upload or fabricated Git revision is needed for local exports.
Compute the inventory digest against an accepted export directory:

```bash
python -B - /private/accepted-export <<'PY'
import sys
from pathlib import Path
from prelude_hub.campaign import _inventory
from prelude_hub.identity import digest
print(digest(_inventory(Path(sys.argv[1]).resolve())))
PY
```

Copy `sha256:...` into `checkpoint.inventory_sha256` in `model.yaml` and bind the
same directory as `model_path` (all three cooldowns share one Stage 1 digest).
Hashing pins bytes only; it does not establish admission or original ancestry.
`uv run hub sft check models/prelude/next/sft/2026-12-22-v3-repeat/stage1 --json`
intentionally fails while pins are null. Explicit run commands (per stage):

```bash
# Primary repeat (after assets, pins and runtime are qualified)
./hub sft run models/prelude/next/sft/2026-12-22-v3-repeat/stage1/run.yaml \
  --bindings /private/stage1-site.json --allocation JOB_ID

# Explicit prefix-control experiment (no thinking conditioning; once bound)
./hub sft run models/prelude/next/sft/2026-12-22-v3-repeat/stage1/run-prefix-control.yaml \
  --bindings /private/stage1-site.json --allocation JOB_ID
```

## Current blockers

1. **Full source admission:** Native TRL accepts JSONL, single Parquet, or an
   ordered pinned `*.sources.json` manifest. The decoder is CPU-tested; full
   source/schema/length admission and original occurrence order still need
   verification. See [input formats](../../../../../docs/NATIVE_INTEGRATION.md#ordered-parquet-and-jsonl-inputs).
2. **Null parent pins:** Audit and pin the Stage 1 base inventory (preserving the
   [RMSNorm epsilon discrepancy](../../../../../qualification/prime_rl/lumi/PRETRAINING_CONTRACT_20261218.md);
   `90cf5a0` and `prelude-base@d179f87` are not proven original ancestry), then
   pin the accepted Stage 1 export across all three cooldowns.
3. **Retained source manifests:** Retained original Stage 1 (47 shards), FinePDFs,
   and Stage 2 source manifests have been located. Prioritize those retained
   archives—which may recover the FinePDFs prose omitted from published Phase 1—
   and verify immutable content pins, corpus equivalence against
   [realized accounting](../../../v0.1/reports/stage1-accounting.yaml), and each
   stage's `source.yaml`. These policies retain original IDs as metadata and
   identify physical row occurrences, preserving intentional oversampling.
   Missing upstream revisions remain unknown.
4. **Bindings, templates, and runtime qualification:** Supply per-stage schema-2
   site bindings and verified tokenizer/template bytes (see
   [PT-13](../../../../../docs/UPSTREAM_GAPS.md)). Separately qualify FSDP2 64K
   capacity (prior dense 64K evidence used ZeRO-3), per-rank verification cost,
   and native resume restoration.

This page authorizes no download, launch, merge, or release.
