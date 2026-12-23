# Repeat the Prelude SFT engineering workflow

This example packages the native TRL configs used for the completed TensorWave
engineering run: three Stage 1 steps, three independent two-step cooldowns, and
a 55/25/20 merge. It uses eight GPUs, BF16, ZeRO-3 and global batch 8. These are
explicit experiment budgets, not limits imposed on ordinary training.

The [recorded result](../../../../../qualification/tensorwave/trl-cooldowns-merge-readback-eval-20261223.json)
includes recovery, export comparisons, a short merged-model readback and a small
native evaluation. **This package does not bundle data or a runtime.** It does
not reproduce historical v3, qualify a full
campaign, or enable RL. The [historical repeat](../2026-12-22-v3-repeat/README.md)
remains a separate experiment. LUMI execution is currently unavailable.

## Prepare your inputs and site

Start from a Hub checkout and a **new private work directory**. Keep all attempts
and generated artifacts there; do not resume someone else's recorded attempt.

```bash
HUB="$PWD"
WORK=/path/to/new-private-work
mkdir -p "$WORK/recipe" "$WORK/data" "$WORK/bindings" "$WORK/attempts" "$WORK/audits"
cp -R models/prelude/next/sft/2026-12-23-v3-engineering/. "$WORK/recipe/"
```

1. Obtain the four retained subsets from their custodian and place them in
   `$WORK/data`. [data-pins.json](data-pins.json) pins their exact bytes and the
   private selection records: 139 Stage 1 rows and three rows per cooldown.
   Two ambiguous tool rows and the separate FinePDFs diagnostic are excluded.
   Access is required; these pins do not establish quality or licensing admission.
   If you choose different inputs, record a new experiment and its provenance.
2. Follow [cluster setup](../../../../../docs/CLUSTER_SETUP.md) to make four
   private binding files in `$WORK/bindings/`, named `stage1.json`, `safety.json`,
   `short-think.json` and `long-context.json`. Give each a separate `output_root` under
   `$WORK/attempts`. Use one native site config with one node/eight GPUs,
   64 CPUs, 768G host memory and a one-hour per-step budget, as in the recorded
   run; obtain an allocation large enough for the planned work.
3. Bind the Stage 1 model matching `stage1/model.yaml` and the tokenizer/template
   bytes recorded in [PROVENANCE.json](PROVENANCE.json). The used base's original
   historical ancestry remains unknown. Preserve its configuration, including
   epsilon. A different parent or runtime needs its own affected checks.
4. Use Python 3.12+ for this rehearsal's `./hub`; the training container supplies
   the pinned native dependencies. Use a clean `OpenEuroLLM/post-training` checkout at the revision
   in `run.yaml`; Hub preparation applies its packaged integration patch.
   Compare the actual image and package versions with `PROVENANCE.json` and
   perform the affected [environment checks](../../../../../docs/VALIDATION_SCOPE.md).
   The recorded image and dependency stack are not installed by this example.

Verify the retained training files before launch:

```bash
python3 - "$WORK/recipe/data-pins.json" "$WORK/data" <<'PY'
import hashlib, json, sys
from pathlib import Path
manifest, root = Path(sys.argv[1]), Path(sys.argv[2])
for name, expected in json.loads(manifest.read_text())["files"].items():
    path = root / name
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    assert expected == {"bytes": path.stat().st_size, "sha256": "sha256:" + digest}, name
print("Training input pins match")
PY
```

## Train Stage 1, then bind the cooldowns

Run from `$HUB`, after the site and inputs are ready:

```bash
./hub sft run "$WORK/recipe/stage1/run.yaml" \
  --bindings "$WORK/bindings/stage1.json" --data "$WORK/data/stage1.jsonl" \
  --allocation "$SLURM_JOB_ID"
```

Set `STAGE1_ATTEMPT` to the printed attempt path for the successfully completed
attempt (the new attempt if resumed). Use `./hub sft status ATTEMPT`, and use
`./hub sft finish ATTEMPT --allocation "$SLURM_JOB_ID"` if only collection needs
retrying. For an interrupted, collected attempt, use
`./hub sft resume ATTEMPT --allocation "$SLURM_JOB_ID"` with its frozen inputs.
The recorded recovery resumed complete checkpoint 2 to step 3; that deliberately
timed interruption is not automated here. An uninterrupted run does not repeat
the recovery check.

After successful final collection, read its native `run_directory` from the
handoff manifest. This directory is distinct from the Hub attempt directory.
Select its explicit `inference_checkpoints/step-3` export and complete the
configuration/tensor audit before using it as a parent:

```bash
STAGE1_RUN=$(python3 - "$STAGE1_ATTEMPT/handoff/manifest.json" <<'PY'
import json, sys
from pathlib import Path
print(json.loads(Path(sys.argv[1]).read_text())["run_directory"])
PY
)
python -B qualification/megatron/verify_hf_roundtrip.py \
  --source "$STAGE1_RUN/checkpoints/checkpoint-3" \
  --exported "$STAGE1_RUN/inference_checkpoints/step-3" \
  --output "$WORK/audits/stage1-export-comparison.json"
```

Run it in a CPU environment with Torch and safetensors. It reports serialized
tensor/scientific-config correspondence, not model computation. Compute the
accepted export's [complete inventory pin](../2026-12-22-v3-repeat/README.md#model-inventory-pin-and-run-commands).
Set `checkpoint.inventory_sha256` to that **same new pin** in each copied
`$WORK/recipe/<arm>/model.yaml`, for `safety`, `short-think` and `long-context`.
Set `model_path` to that **same export directory** in each corresponding
`$WORK/bindings/<arm>.json`. Their null pins
deliberately prevent an unbound launch. Do not copy the old run's final-parent
pin, chain cooldowns, or add resume settings to these fresh bindings.

For synthetic fixtures or a synthetic Stage 1 parent, set `simulation: true`
in **all three fresh cooldown binding files**. Fresh optimizer state does not
remove synthetic ancestry. Omitting this field leaves classification unknown;
it does not establish real execution.

```bash
./hub sft run "$WORK/recipe/safety/run.yaml" \
  --bindings "$WORK/bindings/safety.json" --data "$WORK/data/safety.jsonl" \
  --allocation "$SLURM_JOB_ID" &&
./hub sft run "$WORK/recipe/short-think/run.yaml" \
  --bindings "$WORK/bindings/short-think.json" --data "$WORK/data/short-think.jsonl" \
  --allocation "$SLURM_JOB_ID" &&
./hub sft run "$WORK/recipe/long-context/run.yaml" \
  --bindings "$WORK/bindings/long-context.json" --data "$WORK/data/long-context.jsonl" \
  --allocation "$SLURM_JOB_ID"
```

The chain stops and returns a nonzero status if an arm fails or is unfinished.
Do not continue to the merge until all three attempts complete and pass their audits.
Collect and audit each `checkpoint-2` against its `inference_checkpoints/step-2`
under that attempt's native `run_directory`, using the same comparator and a
separate output in `$WORK/audits/`. Confirm each collection identifies the selected
Stage 1 parent. The cooldown scheduler's first applied LR is zero, followed by
`4e-6`; the logged LR is the post-step rate for the next step.

## Merge and evaluate

Install the [CPU merger dependencies](../../../../../docs/CHECKPOINT_MERGING.md),
then set each variable to the audited export from its completed attempt:

```bash
./hub merge-checkpoints \
  --component "$SAFETY_EXPORT" 0.55 \
  --component "$SHORT_THINK_EXPORT" 0.25 \
  --component "$LONG_CONTEXT_EXPORT" 0.20 \
  --output "$WORK/merged-cooldowns"
```

Retain the merge manifest and collections. The merger checks compatibility;
the collected parent inventories establish common ancestry. A new merged
export needs a fresh inference load/save/reload check. Use an owned one-GPU
allocation and the supplied native Python environment in the recorded
`primus_v26.2_moefix.sif` base image, whose bytes are pinned in
[PROVENANCE.json](PROVENANCE.json). Expose `$HUB`, `$WORK`, the reference attempt
and its native run, the merged model, output parent and runtime dependencies at
the same absolute paths inside the container. The handoff's absolute paths
must remain valid. From `$HUB` inside that environment, select the completed
Stage 1 attempt as the token reference:

```bash
cd "$HUB"
python -B qualification/lumi/native_interface/postflight.py \
  --attempt "$STAGE1_ATTEMPT" --export "$WORK/merged-cooldowns" \
  --output "$WORK/merged-readback"
```

Keep this fresh output outside all attempts and model directories. The default
probe uses 64 tokens and one logit position. It binds the explicit export's
before/after inventory and preserves the reference attempt's evidence; it does
not establish export ancestry or trainer-logit agreement. The export's
`simulation` stays unclassified (`null`) even with a real reference attempt,
because its ancestry is unknown; a simulated reference propagates `true`.
The public `--export` command at Hub `52cfcd4` has now
[passed this scoped check on TensorWave](../../../../../qualification/tensorwave/public-hf-export-roundtrip-20261223.json)
for the engineering merge: one GPU, 64 tokens, BF16/SDPA and exact final-position
logits after save/reload. Its model inventory, reference tokens and logit digest
match the earlier readback. This covers that checkpoint and runtime; check new
exports and affected runtime changes separately. Add `--resume-step 2` only when
requiring the recorded step-2 recovery checks for an actually resumed reference attempt.

After that check, follow the [ordinary lm_eval recipe](evaluation/README.md).
To continue into the bounded stock RL experiment, use the
[three-update merged-SFT recipe](../../rl/2026-12-23-merged-sft-engineering/README.md).
It retains the observed numerical/shutdown failures and the untested recovery plan.
The original cooldown packs contained only 1,620–3,432 tokens; Stage 1 packed
rows reached 65,532 tokens but individual documents reached 32,429. Neither the
arm names nor configured ceilings establish dense 64K capacity. Keep this
engineering evidence separate from quality, historical replay and release claims.
