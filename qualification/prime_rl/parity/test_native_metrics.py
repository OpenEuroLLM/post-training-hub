"""Optional native CPU integration; requires the explicit qualified Prime checkout/env."""
import importlib
import math
import os
from pathlib import Path

import pytest

from qualification.prime_rl.parity import check
from qualification.prime_rl.parity.test_check import fixture


@pytest.fixture
def native(monkeypatch):
    source = Path(os.environ["PRIME_CHECKOUT"]).resolve()
    monkeypatch.syspath_prepend(str(source / "packages/prime-rl-configs/src"))
    monkeypatch.syspath_prepend(str(source / "src"))
    loss = importlib.import_module("prime_rl.trainer.rl.loss")
    exporter = importlib.import_module("prime_rl.trainer.rl.token_export")
    assert Path(loss.__file__).resolve() == source / "src/prime_rl/trainer/rl/loss.py"
    assert Path(exporter.__file__).resolve() == source / "src/prime_rl/trainer/rl/token_export.py"
    return loss, exporter


def test_diagnostic_algebra_matches_native_with_explicit_float64_inputs(native):
    import torch

    loss, _ = native
    trainer = torch.tensor([-1.7, -1.1, -1.0, -.9, -.3], dtype=torch.float64)
    sampler = torch.tensor([-1.] * 5, dtype=torch.float64)
    delta, ratio, k3 = loss.compute_importance_ratio_and_mismatch_kl(trainer, sampler)
    assert delta.tolist() == pytest.approx([-.7, -.1, 0, .1, .7])
    assert ratio.tolist() == pytest.approx([math.exp(x) for x in delta.tolist()])
    assert k3.tolist() == pytest.approx([math.expm1(x) - x for x in delta.tolist()], abs=1e-15)
    # Native fp32 cancellation is NOT the same numerical computation as fp64.
    _, _, native_small = loss.compute_importance_ratio_and_mismatch_kl(
        torch.tensor([-.9999], dtype=torch.float32), torch.tensor([-1.], dtype=torch.float32))
    assert native_small.item() != math.expm1(.0001) - .0001


@pytest.mark.parametrize("nonfinite", [False, True])
def test_real_native_token_export_can_be_checked_without_using_grpo_mask(native, nonfinite):
    import torch
    from prime_rl.configs.trainer import DefaultLossConfig

    _, exporter = native
    trainer, sampler, probes, tolerance = fixture()
    row = trainer["records"][0]
    probabilities = torch.tensor([[0., -.2, -.5, -1.]], dtype=torch.float64)
    trainer_probabilities = probabilities.clone()
    if nonfinite:
        trainer_probabilities[0, 2] = float("nan")
    columns = exporter._export_columns({
        "input_ids": torch.tensor([row["token_ids"]]), "position_ids": torch.tensor([row["position_ids"]]),
        "loss_mask": torch.tensor([row["loss_mask"]]), "advantages": torch.ones((1, 4)),
        "inference_logprobs": probabilities, "env_names": ["fixture"] * 4},
        {"logprobs": trainer_probabilities, "entropy": torch.ones((1, 4))}, DefaultLossConfig())
    bridged = check.trainer_record_from_prime_export(columns,
        sampling_logprob_cast="float32",
        **{key: row[key] for key in ("case_id", "engine_id", "scoring", "generation", "weight_context")})
    trainer["records"][0] = bridged
    assert "is_masked" not in bridged
    if nonfinite:
        assert bridged["logprobs"][2] is None
        with pytest.raises(check.ParityError, match="nonfinite"):
            check.compare(trainer, sampler, probes, tolerance)
    else:
        assert check.compare(trainer, sampler, probes, tolerance)["status"] == "passed"
