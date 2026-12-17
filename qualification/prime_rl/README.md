# Prime-RL CPU checks

These Linux x86-64 / Python 3.12 checks prepare the retained Prelude RLVR recipes through Prime-RL's actual
component classes. They also exercise native think-format guards and deterministic
prompt sampling, including the difference between sampler resume and a new run
with prompt exclusions. They load no model weights and contact no inference server.

Use the pinned checkout and explicit patch in
[`integrations/prime-rl/`](../../integrations/prime-rl/README.md). Initialize its
recorded submodules, including Git tags used by their package versioning, then
create a separate CPU environment. From the hub:

```bash
PRIME_CHECKOUT=/path/to/patched/prime-rl
PRIME_CPU_ENV=/path/to/private/prime-cpu
uv venv --python /usr/bin/python3.12 "$PRIME_CPU_ENV"
uv --no-config pip install --python "$PRIME_CPU_ENV/bin/python" \
  -r qualification/prime_rl/requirements.txt \
  "$PRIME_CHECKOUT/deps/pydantic-config" \
  "$PRIME_CHECKOUT/deps/renderers" \
  "$PRIME_CHECKOUT/deps/verifiers" \
  "$PRIME_CHECKOUT/packages/prime-rl-configs"
PYTHONPATH="$PRIME_CHECKOUT/packages/prime-rl-configs/src:$PRIME_CHECKOUT/src" \
  uv run --no-project --python "$PRIME_CPU_ENV/bin/python" python -m pytest \
  qualification/prime_rl/test_recipes.py -q
```

The explicit CPU install avoids Prime-RL's cluster-local ROCm wheels. It is a
separate qualification environment, not the proposed GPU runtime. The pinned
requirements include a hashed CPU Torch wheel for native reward/sampler imports.

The recipes use synthetic local path bindings; configuration validity does not
prove that a checkpoint or dataset exists. Historical source inputs, inference
and judge servers, containers, distributed training and scientific replay remain
separate checks. Native exclusions apply to the first epoch; they do not establish
a permanent never-reuse guarantee.

The new preparer's focused tests live in the native integration patch. Run those
from the Prime-RL checkout with this CPU environment and
`--confcutdir=tests/unit` to avoid loading the GPU-oriented root test setup.
