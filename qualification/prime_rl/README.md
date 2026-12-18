# Prime-RL CPU checks

These Linux x86-64 / Python 3.12 checks prepare the retained Prelude RLVR recipes through Prime-RL's actual
component classes. They also exercise native think-format guards, deterministic
prompt sampling, and all nine historical Run 3d data/reward configurations. They
load no model weights. Judge requests cross a real local HTTP server with explicit
test replies; language identification uses a test double.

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

## Data and rewards

Add the pinned reward dependencies and native environments to the separate CPU
environment, then run the bounded checks from the hub:

```bash
uv --no-config pip install --python "$PRIME_CPU_ENV/bin/python" \
  -r qualification/prime_rl/requirements-rewards.txt \
  "$PRIME_CHECKOUT/envs/dolci_ifeval_env" \
  "$PRIME_CHECKOUT/envs/language_reward" \
  "$PRIME_CHECKOUT/envs/rubric_judge_env"
PYTHONPATH="$PRIME_CHECKOUT/src" \
  uv run --no-project --python "$PRIME_CPU_ENV/bin/python" python -m pytest \
  qualification/prime_rl/test_recipes.py qualification/prime_rl/test_rewards.py -q
```

From the patched Prime-RL checkout, check the preparer and loader fixes:

```bash
PYTHONPATH=src \
  uv run --no-project --python "$PRIME_CPU_ENV/bin/python" python -m pytest \
  tests/unit/test_prepare_components.py \
  tests/unit/test_dolci_ifeval_loading.py \
  tests/unit/test_ifeval_resource_preflight.py --confcutdir=tests/unit -q
```

The fixtures cover Arrow, Parquet and JSONL inputs; native symbolic math and
English/Finnish instruction checks; multi-turn revision/stopping; unfinished
reasoning; language shaping; and judge HTTP rendering, retries and malformed
replies. Tokenizer preflight uses real NLTK with synthetic empty Punkt tables.
These are test resources, not qualified language assets, and no dataset or
tokenizer-model download occurs during the tests.

The shipped patch was applied to a clean `bd555379` tree and checked against its
recorded tree hash. A fresh environment installed those patched packages:
**66 native tests** (48 preparation, 18 data/resource) and **21 Hub cases**
(five recipe/sampler, 16 reward/data) passed. Installed preparer and four loader
modules plus their tokenizer helper byte-match the patched source. Exact pins
and evidence hashes are in [reward-results.json](reward-results.json); the
original configuration coverage and agent-trial records remain separate.

Native symbolic math emits a multiprocessing fork warning in the multithreaded
CPU test process. Actual judge/LID accuracy, complete real-data coverage,
distributed runtime safety and GPU RL execution remain unqualified. In
particular, Finnish sentence counting currently inherits the English tokenizer;
switching it requires a reviewed protocol decision.

## Nibbling adaptation

The [dated Prelude experiment](../../models/prelude/next/rl/2026-12-18-nibble-rl/README.md)
adds two native GRPO teacher configurations and two separate OPD variants. Apply
both [native patches](../../integrations/prime-rl/README.md#distillation-extension), then install
the additional pinned loss-import dependencies in a separate CPU environment:

```bash
uv --no-config pip install --python "$PRIME_CPU_ENV/bin/python" \
  -r qualification/prime_rl/requirements-nibble.txt
PYTHONPATH="$PRIME_CHECKOUT/packages/prime-rl-configs/src:$PRIME_CHECKOUT/src" \
  "$PRIME_CPU_ENV/bin/python" -m pytest qualification/prime_rl/test_nibble.py -q
```

The current cases prepare all four native config pairs, verify fresh-start
semantics, route synthetic student tokens to domain teachers, exercise action
masks and loss/reward properties, and check that malformed teacher scores fail
before reference targets are installed. The native extension's own tests cover
HTTP parsing, configurable loss dispatch and hand-calculated gradients, including
combined cap/mask/penalty behavior. Local HTTP servers return synthetic responses;
neither suite performs model serving or GPU work.

[distillation-results.json](distillation-results.json) records the current
extension's qualification. The initial 31-case result remains preserved in
[nibble-results.json](nibble-results.json): it documents the old parser defects,
the original environment correction and Neon's documentation authorship against
the original producer and recipe hashes. It is historical evidence, not the
qualification of the repaired extension.
