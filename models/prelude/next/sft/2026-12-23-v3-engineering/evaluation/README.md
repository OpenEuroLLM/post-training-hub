# Repeat the native evaluation screen

This is the ordinary `lm_eval` command used after the engineering merge:
Belebele EN/FI (zero-shot) and Global MMLU-Lite EN/DE (five-shot), 16 questions
each, seed 464. It measures a small workflow screen, with no comparison model
or promotion decision. It is separate from the broader
[oellm-eval workflow](../../../../../../docs/TASKBOARD_EVALUATION.md).

## Bind the retained inputs

From the Hub checkout, with `WORK` set as in the parent guide:

```bash
EVAL_CASE="$WORK/evaluation"
mkdir -p "$EVAL_CASE/sources"
cp -R "$WORK/recipe/evaluation/tasks" "$EVAL_CASE/tasks"
```

Obtain the six access-controlled test/dev JSONL files named in
[input-pins.json](input-pins.json). Place them under `$EVAL_CASE` at the exact
manifest-relative paths, for example `$EVAL_CASE/sources/belebele-en/test.jsonl`.
Create each source's subdirectory as needed. Each file has 32 rows; ordinary
`--limit 16` selects the first 16 test rows. The MMLU dev files supply five-shot examples. No dataset
payloads or access credentials are included here, and an arbitrary newly
downloaded subset is not a reproduction of the recorded cohort.

```bash
python3 - "$WORK/recipe/evaluation/input-pins.json" "$EVAL_CASE" <<'PY'
import hashlib, json, sys
from pathlib import Path
manifest, root = Path(sys.argv[1]), Path(sys.argv[2])
for name, expected in json.loads(manifest.read_text())["files"].items():
    path = root / name
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    assert expected == {"bytes": path.stat().st_size, "sha256": "sha256:" + digest}, name
print("Evaluation input and task pins match")
PY
```

## Use the qualified evaluation environment

The recorded runtime used `lm_eval 0.4.12`, Transformers `5.2.0`, Torch
`2.10.0a0+git449b176`, and a read-only evaluation overlay. Its identity is in
`input-pins.json`; the [overlay receipt](../../../../../../qualification/tensorwave/readonly-eval-overlay-20261223.json)
records the successful setup. The training interpreter alone lacked `lm_eval`.
Ask the site maintainer to supply that environment or qualify a changed one.
The base image was `primus_v26.2_moefix.sif`, pinned in the parent
[PROVENANCE.json](../PROVENANCE.json). The image, overlay and dependency
environment are not bundled or rebuilt here.

For the Apptainer command below, set `BASE_IMAGE`, `EVAL_OVERLAY`, `EVAL_EXTRA`
and `RUNTIME_ROOT` to the supplied image, read-only overlay, `eval-extra`
directory and native dependency environment. Set `NATIVE_PYTHON` to that
environment's interpreter under `RUNTIME_ROOT`. Use absolute paths and preserve
them inside the container; include additional dependency binds if the supplied
environment needs them. The recorded `PYTHONPATH` order is
`$EVAL_EXTRA:/opt/hub-native-eval`.

As an alternative for scheduler-driven runs, the Hub shared adapter's
[Site overlay field](../../../../../../docs/EXECUTION_ARCHITECTURE.md)
is `container_overlays: ["/absolute/path/to/eval-overlay.squashfs:ro"]`;
native SFT bindings use their existing container interface.

## Run and retain the result

Inside an owned one-GPU allocation, set `MERGED` to the **new** accepted merged
export and `EVAL_OUTPUT` to a fresh
directory under `$WORK` and outside the model. Keep the model immutable throughout
evaluation. Record its complete inventory before and after using the
[inventory pin procedure](../../2026-12-22-v3-repeat/README.md#model-inventory-pin-and-run-commands),
and retain the matching digests outside the model; native `model_revision: main` and an
empty model SHA do not identify local model bytes or prove resident weights.

```bash
cd "$EVAL_CASE"
apptainer exec --rocm --overlay "$EVAL_OVERLAY:ro" \
  --bind "$WORK:$WORK" --bind "$MERGED:$MERGED" \
  --bind "$RUNTIME_ROOT:$RUNTIME_ROOT" --bind "$EVAL_EXTRA:$EVAL_EXTRA" \
  --pwd "$EVAL_CASE" "$BASE_IMAGE" \
  env PYTHONPATH="$EVAL_EXTRA:/opt/hub-native-eval" \
    HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 \
  "$NATIVE_PYTHON" -B -m lm_eval run \
  --model hf \
  --model_args "pretrained=$MERGED,dtype=bfloat16,max_length=8192,attn_implementation=sdpa" \
  --include_path "$EVAL_CASE/tasks" \
  --tasks rehearsal_belebele_en,rehearsal_belebele_fi,rehearsal_global_mmlu_lite_en,rehearsal_global_mmlu_lite_de \
  --device cuda:0 --batch_size 1 --limit 16 --seed 464 \
  --log_samples --output_path "$EVAL_OUTPUT"
```

Retain the exit status, command, native result and four sample JSONL files.
Expect 16 records with doc IDs 0–15 per task and four finite choice likelihoods
per record: 64 questions and 256 scores. Independently recheck those samples:
take the argmax of each question's four raw likelihoods, compare that choice
with its target, and average correctness per task. This is an analyst check
over the retained sample JSONL files; this package supplies no independent
scoring command. The original scores were 14/16 and 13/16 on Belebele EN/FI,
and 12/16 and 11/16 on MMLU EN/DE; they are
observations from the old checkpoint, not required scores for a new run.
The 8,192-token ceiling and this small cohort do not qualify long-context
inference, model quality or a release.
