"""Actual native CPU configuration and deterministic orchestration checks."""

import json
import re
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest

from prime_rl.configs.orchestrator import OrchestratorConfig
from prime_rl.configs.trainer import TrainerConfig
from prime_rl.orchestrator.algo.think_format import check_think_format_tokens
from prime_rl.orchestrator.train_source import TrainSource
from prime_rl.utils.prepare_components import prepare


RECIPES = Path(__file__).resolve().parents[2] / "models/prelude/v0.1/rlvr"
CASES = [("run1_j66852", 240, 1e-6), ("run2_j67029", 250, 1e-6), ("run3c_j67483", 150, 4e-7), ("run3d_j67615", 150, 4e-7)]


@pytest.mark.parametrize("run,horizon,lr", CASES)
def test_archived_recipe_actual_native_preparation(run, horizon, lr, tmp_path):
    root = RECIPES / run
    templates = [root / name for name in ("train_config.toml", "orch_config.toml")]
    names = set(re.findall(r"\$\{([A-Z][A-Z0-9_]*)\}", "\n".join(p.read_text() for p in templates)))
    values = {name: str(tmp_path / "synthetic-inputs" / name) for name in names}
    for name in names:
        if "URL" in name:
            values[name] = "http://localhost:8000/v1"
        if "HOST" in name:
            values[name] = "localhost"
    bindings = tmp_path / "bindings.json"
    bindings.write_text(json.dumps(values))
    output = tmp_path / "prepared"
    report = prepare(*templates, bindings, output)
    trainer = TrainerConfig.model_validate(tomllib.loads((output / "trainer.toml").read_text()))
    orch = OrchestratorConfig.model_validate(
        tomllib.loads((output / "orchestrator.toml").read_text())
    )
    assert report["scope"] == "configuration_only" and report["pending"]
    assert not (output / "run").exists()
    assert trainer.max_steps == orch.max_steps == horizon
    assert trainer.output_dir == output / "run"
    assert orch.output_dir == trainer.output_dir / "run_default"
    assert trainer.optim.lr == lr and trainer.model.seq_len == orch.seq_len == 32768
    assert (
        trainer.weight_broadcast.inference_world_size
        == orch.weight_broadcast.inference_world_size
        == 32
    )
    assert len(orch.train.env) == 9
    assert sum(env.ratio for env in orch.train.env) == pytest.approx(1.0)
    assert all(env.group_size == 8 for env in orch.train.env)
    for path, emitted in zip(templates, ["trainer.toml", "orchestrator.toml"], strict=True):
        original = tomllib.loads(path.read_text())
        bound = tomllib.loads((output / emitted).read_text())
        bound.pop("output_dir")

        def restore(value):
            if isinstance(value, dict):
                return {key: restore(item) for key, item in value.items()}
            if isinstance(value, list):
                return [restore(item) for item in value]
            if isinstance(value, str) and value.startswith("${"):
                return values[value[2:-1]]
            return value

        assert bound == restore(original)
    if run == "run1_j66852":
        assert all(env.algo.think_format_penalty is None for env in orch.train.env)
    else:
        assert orch.exclude_tasks_path == Path(values["EXCLUDE_TASKS_PATH"])
        assert (
            not orch.exclude_tasks_path.exists()
        )  # Config validation never claims input availability.
        for env in orch.train.env:
            penalty = env.algo.think_format_penalty
            assert penalty.mode == ("no_think" if "nothink" in env.name else "think")
            tokens = [18, 50, 17, 51, 4] if penalty.mode == "think" else [51, 4]
            settings = dict(
                mode=penalty.mode, think_start_token_id=18, think_end_token_id=17, eos_token_ids={4}
            )
            assert check_think_format_tokens(tokens, **settings).valid
            assert not check_think_format_tokens([51, 17, 51, 4], **settings).valid


def test_native_sampler_resume_and_weights_fork_are_different():
    envs = [
        SimpleNamespace(
            name=name,
            num_tasks=20,
            requires_group_scoring=False,
            config=SimpleNamespace(group_size=8, ratio=ratio),
        )
        for name, ratio in [("math", 0.6), ("if", 0.4)]
    ]
    source = TrainSource(envs, seed=301)
    seen = {env.name: set() for env in envs}
    for _ in range(9):
        row = source.next_example(available_permits=8)
        seen[row["env_name"]].add(row["task_idx"])
    state = source.state_dict()
    expected = [source.next_example(available_permits=8) for _ in range(12)]
    resumed = TrainSource(envs, seed=301)
    resumed.load_state_dict(state)
    assert [resumed.next_example(available_permits=8) for _ in range(12)] == expected
    fork = TrainSource(envs, seed=302, exclude_tasks=seen)
    for _ in range(10):
        row = fork.next_example(available_permits=8)
        assert row["task_idx"] not in seen[row["env_name"]]
    # Native exclusion applies to the first epoch, not permanent consumption.
    observed = [fork.next_example(available_permits=8) for _ in range(100)]
    assert any(row["task_idx"] in seen[row["env_name"]] for row in observed)
