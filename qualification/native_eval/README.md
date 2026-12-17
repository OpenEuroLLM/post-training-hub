# Native evaluation report qualification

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
