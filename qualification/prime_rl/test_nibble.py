"""Native CPU checks for the dated Prelude adaptation; no teacher/GPU claims."""

import asyncio
import json
import math
from pathlib import Path
import tomllib
from types import SimpleNamespace

import pytest
import torch

from prime_rl.configs.algorithm import GRPOAlgoConfig, OPDAlgoConfig
from prime_rl.configs.orchestrator import OrchestratorConfig
from prime_rl.configs.trainer import TrainerConfig
from prime_rl.orchestrator.algo.grpo import GRPOAlgorithm
from prime_rl.orchestrator.algo.opd import OPDAlgorithm
from prime_rl.orchestrator.algo.routing import stamp_loss_routing
from prime_rl.trainer.rl.loss import LossInputs, ref_kl_loss_fn
from prime_rl.transport import TrainingSample
from prime_rl.utils.client import StaticInferencePool, prefill_logprobs
from prime_rl.utils.prepare_components import prepare


RUN = Path(__file__).resolve().parents[2] / "models/prelude/next/rl/2026-12-18-nibble-rl"


@pytest.mark.parametrize("name", ["math-teacher", "if-teacher", "distill", "distill-beta02"])
def test_native_config_prepares_fresh_run_without_launch(name, tmp_path):
    root = RUN / name
    output = tmp_path / name
    report = prepare(root / "train_config.toml", root / "orch_config.toml", root / "bindings.example.json", output)
    trainer = TrainerConfig.model_validate(tomllib.loads((output / "trainer.toml").read_text()))
    orch = OrchestratorConfig.model_validate(tomllib.loads((output / "orchestrator.toml").read_text()))
    assert report["scope"] == "configuration_only" and report["pending"]
    assert not (output / "run").exists()
    assert trainer.max_steps == orch.max_steps == 50
    assert trainer.model.seq_len == orch.seq_len == 32768
    assert trainer.ckpt.resume_step is orch.ckpt.resume_step is None
    assert trainer.optim.lr == 2e-6 and trainer.scheduler.type == "constant"
    assert trainer.weight_broadcast.type == orch.weight_broadcast.type == "filesystem"
    assert orch.max_off_policy_steps == 1 and orch.batch_size == 128 and orch.group_size == 8
    assert sum(env.ratio for env in orch.train.env) == pytest.approx(1)
    assert not trainer.ckpt.skip_gather_master_weights and trainer.ckpt.weights is not None
    if name.startswith("distill"):
        assert trainer.ref_kl.beta == (0.2 if name == "distill-beta02" else 1.0)
        assert trainer.ref_kl.mismatch_kl_coef == (0.0 if name == "distill-beta02" else 1e-3)
        assert trainer.ref_kl.probability_drop_threshold == (None if name == "distill-beta02" else 0.2)
        assert trainer.ref_kl.importance_ratio_cap is None
        assert len(orch.train.env) == 2
        assert all(env.algo.type == "opd" for env in orch.train.env)
        assert len({env.algo.teacher.name for env in orch.train.env}) == 2
        assert "loss" not in tomllib.loads((root / "train_config.toml").read_text())
    else:
        assert orch.train.env[0].algo.type == "grpo"
        assert orch.train.env[0].algo.length_penalty.think_end_token_id is None
        assert orch.train.env[0].algo.think_format_penalty.mode == "think"
    with pytest.raises(FileExistsError):
        prepare(root / "train_config.toml", root / "orch_config.toml", root / "bindings.example.json", output)


def test_native_per_domain_teachers_score_student_tokens_and_action_masks(monkeypatch):
    seen = []
    class Pool(StaticInferencePool):
        def __init__(self, name):
            self.name = name
        async def score(self, token_ids):
            seen.append((self.name, token_ids))
            return [0.0] + [-0.25 if self.name == "math" else -0.5] * (len(token_ids) - 1)
    async def run():
        samples = []
        for name in ("math", "if"):
            algo = OPDAlgorithm(OPDAlgoConfig(teacher={"name": name, "base_url": ["http://fixture.invalid/v1"]}), None)
            async def connect(config):
                return Pool(config.name)
            monkeypatch.setattr(algo, "connect", connect)
            await algo.setup()
            sample = TrainingSample(token_ids=[4, 7, 8, 9], mask=[False, False, True, True],
                logprobs=[0.0, 0.0, -1.0, -1.0], temperatures=[1.0] * 4, env_name=name)
            await algo.score_rollout(SimpleNamespace(samples=[sample]))
            stamp_loss_routing(sample, algo.action_loss_type)
            samples.append(sample)
        return samples
    samples = asyncio.run(run())
    assert seen == [("math", [4, 7, 8, 9]), ("if", [4, 7, 8, 9])]
    assert samples[0].ref_logprobs != samples[1].ref_logprobs
    for sample in samples:
        assert sample.advantages is None and sample.rl_weights == [0.0] * 4
        assert sample.ref_kl_weights == [0.0, 0.0, 1.0, 1.0]


def test_native_opd_fixed_regularizer_is_not_an_article_beta_setting():
    current = torch.tensor([math.log(0.2)], requires_grad=True)
    inputs = LossInputs(trainer_logprobs=current, inference_logprobs=torch.tensor([math.log(0.4)]),
        ref_logprobs=current.detach().clone(), advantages=torch.tensor([999.0]), loss_mask=torch.tensor([True]))
    result = ref_kl_loss_fn(inputs)
    # Teacher == live student, yet mismatch with the sampler contributes the native fixed term.
    assert result.loss.item() == pytest.approx(1e-3 * math.log(0.5) ** 2)
    result.loss.backward()
    assert current.grad.item() == pytest.approx(2e-3 * math.log(0.5))


def test_native_teacher_rejection_propagates_without_installing_reference_scores():
    class Pool(StaticInferencePool):
        def __init__(self):
            pass
        async def score(self, token_ids):
            raise ValueError("Teacher prompt_logprobs missing requested token")
    algo = OPDAlgorithm(OPDAlgoConfig(teacher={"name": "teacher", "base_url": ["http://fixture.invalid/v1"]}), None)
    algo.teacher_pool = Pool()
    sample = TrainingSample(token_ids=[4, 7], mask=[False, True],
        logprobs=[0.0, -1.0], temperatures=[1.0, 1.0], env_name="math")
    with pytest.raises(ValueError, match="Teacher prompt_logprobs"):
        asyncio.run(algo.finalize_rollout(SimpleNamespace(samples=[sample])))
    assert sample.ref_logprobs is None


def test_native_opd_zero_signal_and_non_action_tokens():
    current = torch.tensor([-1.0, -2.0], requires_grad=True)
    inputs = LossInputs(trainer_logprobs=current, inference_logprobs=current.detach().clone(),
        ref_logprobs=torch.tensor([50.0, -2.0]), advantages=torch.tensor([999.0, 999.0]),
        loss_mask=torch.tensor([False, True]))
    result = ref_kl_loss_fn(inputs)
    assert result.loss.item() == 0
    result.loss.backward()
    assert torch.equal(current.grad, torch.zeros(2))


def test_native_length_penalty_is_group_relative_not_absolute_token_cost():
    algo = GRPOAlgorithm(GRPOAlgoConfig(length_penalty={"type": "linear", "num_output_tokens_weight": 0.05,
                         "num_input_tokens_weight": 0.0, "num_turns_weight": 0.0}), None)
    def score(lengths):
        group = []
        for reward, length in zip([1.0, 0.0], lengths):
            row = SimpleNamespace(reward=reward, num_output_tokens=length, num_total_tokens=length + 3,
                                  num_turns=1, metrics={})
            row.assign_advantages = lambda value, row=row: setattr(row, "assigned", value)
            group.append(row)
        asyncio.run(algo.score_group(group))
        return [row.assigned for row in group]
    assert score([10, 20]) == pytest.approx([0.50625, -0.50625])
    assert score([100, 200]) == pytest.approx(score([10, 20]))


@pytest.mark.parametrize("kind", ["wrong_token", "short", "nonfinite"])
def test_native_teacher_parser_selects_requested_token_and_rejects_invalid_responses(kind):
    """Exercise the repaired producer boundary; actual model inference stays unqualified."""
    response = {"prompt_logprobs": [None, {"999": {"logprob": -0.1}, "7": {"logprob": -2.0}}]}
    if kind == "short":
        response = {"prompt_logprobs": [None]}
    elif kind == "nonfinite":
        response = {"prompt_logprobs": [None, {"7": {"logprob": float("nan")}}]}
    class Client:
        base_url = "http://teacher.invalid/v1"
        async def post(self, url, *, cast_to, body):
            assert url == "http://teacher.invalid/inference/v1/generate"
            assert body["token_ids"] == [4, 7] and body["sampling_params"]["prompt_logprobs"] == 1
            return SimpleNamespace(content=json.dumps(response))
    if kind == "wrong_token":
        assert asyncio.run(prefill_logprobs(Client(), "teacher", [4, 7])) == [0.0, -2.0]
    else:
        with pytest.raises(ValueError, match="Teacher"):
            asyncio.run(prefill_logprobs(Client(), "teacher", [4, 7]))
