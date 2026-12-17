# Native evaluation report qualification

## Collect an existing native attempt

`hub campaign collect-eval` imports one local `oellm-eval` attempt after evaluation.
Select a checkpoint listed with `required_files_observed: true` in a native
training collection. Save a separate request with the collection's ID, exact
checkpoint path and the jobs you intended to run:

```json
{
  "schema_version": 1,
  "kind": "native_evaluation_request",
  "owner": {
    "repository": "OpenEuroLLM/oellm-eval",
    "revision": "70a81d6a023750974c416aab27895b1ff89012ce"
  },
  "training_collection_id": "sha256:REPLACE_WITH_COLLECTION_ID",
  "checkpoint": "checkpoints/checkpoint-2",
  "jobs": [
    {
      "model_path": "/path/to/native-run/checkpoints/checkpoint-2",
      "task_path": "hellaswag",
      "n_shot": 0,
      "eval_suite": "lm-eval-harness"
    }
  ],
  "declared_simulation": null
}
```

`model_path` must match the collected run directory plus the checkpoint path.
Declare simulation as `true` for synthetic inference, `false` for a declared real
run, or `null` when unknown. A declaration never verifies the runtime.

```bash
uv run hub campaign collect-eval /path/to/native-training-collection \
  --checkpoint checkpoints/checkpoint-2 \
  --attempt /path/to/oellm-eval-attempt \
  --request /path/to/evaluation-request.json \
  --output /path/to/new-evaluation-evidence
```

The attempt should contain upstream `jobs.csv`, `results/*.json`, matching
`samples_*.jsonl` and the upstream collected `report.csv`. This first importer
supports explicit local lm-eval leaf tasks. Missing results, samples or derived
values stay partial; contradictory jobs or ambiguous files fail collection.
Each retained file is limited to 16 MiB. The collection never establishes runtime
qualification, checkpoint use during inference or canonical policy compliance.

## Reproduce the CPU qualification

This CPU check runs the pinned `OpenEuroLLM/oellm-eval` scheduler, task resolution,
generated Bash launcher and result collector. It replaces only the generated
`python -m lm_eval` process with a visible synthetic harness. The hub then imports
the resulting jobs, raw metrics, saved samples and derived CSV into a new,
immutable evidence directory.

Provide a clean upstream checkout at
`70a81d6a023750974c416aab27895b1ff89012ce` and a separate Python 3.12 environment
with the upstream base dependencies. The measured versions are retained in
[QUALIFICATION.json](QUALIFICATION.json). Run from the hub checkout:

```bash
PYTHONPATH="$PWD/src" /path/to/eval-environment/bin/python \
  qualification/native_eval/qualify.py \
  --upstream /path/to/pinned-oellm-eval \
  --output /path/to/new-private-evidence-directory
```

The script does not install packages, download model/data files or allocate GPUs.
It creates a non-loadable model placeholder and synthetic native-training receipt,
then tests successful output, harness exit 17 and an exit-zero run with no result.
Both failure cases show why upstream's Python return value cannot establish
success: its scheduler logs the subprocess failure and returns normally. The hub
retains both as `partial`, with missing-result and missing-report gaps.

The separate unit suite verifies expected jobs, counts and sample IDs, reconciles
derived values with raw metrics, rejects ambiguous evidence, preserves unknown
runtime facts and tests atomic publication. Run it with:

```bash
uv run --locked pytest tests/test_native_evaluation.py \
  --cov=prelude_hub.native_evaluation --cov-report=term-missing
```

The recorded run passed all three upstream cases and 56 unit cases with 100%
statement and branch coverage. This qualifies the report-import boundary.
Inference, checkpoint loading, dataset population identity, runtime settings,
canonical policy and model quality remain unverified; every qualification case
is permanently marked simulated. Full generated jobs, logs and collections stay
in the private output. The committed record contains only sanitized outcomes,
source hashes and dependency versions.
