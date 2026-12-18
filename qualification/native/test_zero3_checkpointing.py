"""Model the observed fetch/release ordering on CPU; this is not a DeepSpeed test."""

import torch
from torch.utils.checkpoint import checkpoint

from test_campaign_native import ROOT, upstream as upstream


def checkpoint_probe(early_stop):
    layer = torch.nn.Linear(12, 4, bias=False)
    retained = torch.arange(48, dtype=torch.float32).reshape(4, 12) / 100
    events = []

    def gather(tag):
        events.append(tag)
        layer.weight.data = retained.clone()

    def before(module, args):
        gather("pre_forward_fetch")

    def after(module, args, output):
        events.append("post_forward_release")
        layer.weight.data = torch.empty(0)

    class PreBackward(torch.autograd.Function):
        @staticmethod
        def forward(ctx, value):
            return value.detach()

        @staticmethod
        def backward(ctx, gradient):
            gather("pre_backward_fetch")
            return gradient

    layer.register_forward_pre_hook(before)
    layer.register_forward_hook(after)
    layer.register_forward_hook(lambda module, args, output: PreBackward.apply(output))
    value = torch.arange(36, dtype=torch.float32).reshape(3, 12).requires_grad_()
    output = layer(value) if early_stop is None else checkpoint(
        layer, value, use_reentrant=False, early_stop=early_stop,
    )
    try:
        output.sum().backward()
    except RuntimeError as error:
        return {"error": str(error), "events": events, "shape": list(layer.weight.shape)}
    return {"error": None, "events": events, "shape": list(layer.weight.shape),
            "output": output.detach(), "input_gradient": value.grad,
            "weight_gradient": layer.weight.grad}


def test_full_recomputation_releases_parameter_before_gradient_accumulation():
    ordinary, full, early = (checkpoint_probe(setting) for setting in (None, False, True))
    assert full["error"] == (
        "The size of tensor a (0) must match the size of tensor b (12) at non-singleton dimension 1"
    )
    assert full["shape"] == [0]
    assert full["events"] == ["pre_forward_fetch", "post_forward_release", "pre_backward_fetch",
                              "pre_forward_fetch", "post_forward_release"]
    assert early["events"] == full["events"][:-1]
    assert ordinary["error"] is early["error"] is None
    assert ordinary["shape"] == early["shape"] == [4, 12]
    for key in ("output", "input_gradient", "weight_gradient"):
        assert torch.equal(ordinary[key], early[key])


def test_scale_candidates_pass_early_stop_through_actual_native_config(upstream):
    from post_training.config import PostTrainingConfig
    from post_training.methods.common import build_gradient_checkpointing_kwargs

    root = ROOT / "models/prelude/next/sft/prelude-v01-scale"
    for name in ("startup.train.yaml", "capacity.train.yaml", "distributed.train.yaml", "train.yaml"):
        config = PostTrainingConfig.load(root / name)
        assert config.deepspeed["zero_optimization"]["stage"] == 3 and config.fsdp is None
        assert config.training.gradient_checkpointing
        forwarded = build_gradient_checkpointing_kwargs(config)
        assert forwarded["use_reentrant"] is False and forwarded["early_stop"] is True
        assert "selective" not in forwarded and "selective_save_modules" not in forwarded
