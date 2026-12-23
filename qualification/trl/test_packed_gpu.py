"""CPU checks for diagnostic interpretation; no simulated GPU qualification."""

import json
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from qualification.trl import packed_gpu
from qualification.trl.packed_gpu import (
    assess,
    difference,
    tensor_summary,
    validate_dispatch,
)


@pytest.mark.parametrize(
    "profile,torch_version,hip_version",
    [
        ("lumi-rocm724", "2.9.1+rocm7.2", "7.2.26015"),
        ("tensorwave-primus262", "2.10.0a0+git449b176", "7.2.26015"),
    ],
)
def test_runtime_profile_keeps_exact_package_and_hardware_constraints(
    profile, torch_version, hip_version
):
    packages = dict(packed_gpu.RUNTIME_PROFILES[profile]["packages"])

    def check(**changes):
        packed_gpu.validate_runtime_profile(
            profile,
            changes.get("packages", packages),
            torch_version=changes.get("torch_version", torch_version),
            hip_version=changes.get("hip_version", hip_version),
        )

    check()
    for package in packages:
        with pytest.raises(ValueError, match=package):
            check(packages=packages | {package: "unrecognized"})
        missing = packages.copy()
        del missing[package]
        with pytest.raises(ValueError, match=package):
            check(packages=missing)
    for version in ("2.10.0a0+other-build", "2.9.2", "2.10.0+cpu"):
        with pytest.raises(ValueError, match="Torch"):
            check(torch_version=version)
    for version in (None, "", "7.1.26015", "7.3.0"):
        with pytest.raises(ValueError, match="HIP"):
            check(hip_version=version)
    if profile == "tensorwave-primus262":
        with pytest.raises(ValueError, match="HIP"):
            check(hip_version="7.2.26016")


def test_unknown_runtime_profile_is_rejected():
    with pytest.raises(ValueError, match="Unknown"):
        packed_gpu.validate_runtime_profile("unqualified", {}, torch_version="", hip_version=None)


def evidence():
    measurements = {
        family: {"activations": {"embedding_output": {"A": {"gradient": {"abs_max": maximum}}}}}
        for family, maximum in (
            ("isolated_baseline_0", 0.0),
            ("isolated_changed_0", 0.0),
            ("merged_baseline_0", 0.01),
            ("merged_changed_0", 0.02),
        )
    }
    comparisons = [
        {
            "kind": kind,
            "loss_abs": delta,
            "tensors": {
                "embedding_output.B.gradient": {"relative_l2": delta},
                "parameter.probe": {"relative_l2": delta},
            },
        }
        for kind, delta in (("repeat", 0.0), ("isolated_change", 0.0), ("merged_change", 0.1))
    ]
    return measurements, comparisons


def test_assessment_requires_stability_and_negative_sensitivity():
    measurements, comparisons = evidence()
    result = assess(measurements, comparisons, atol=1e-6, rtol=1e-6, sensitivity_factor=10)
    assert result["fixture_isolation_test_passed"]
    for fault in ("leak", "unstable", "insensitive", "no_A_gradient", "noisy_repeats"):
        changed, rows = deepcopy(measurements), deepcopy(comparisons)
        if fault == "leak":
            changed["isolated_changed_0"]["activations"]["embedding_output"]["A"]["gradient"][
                "abs_max"
            ] = 1e-20
        elif fault == "unstable":
            rows[1]["tensors"]["parameter.probe"]["relative_l2"] = 0.01
        elif fault == "insensitive":
            rows[2]["loss_abs"] = 0
            rows[2]["tensors"]["embedding_output.B.gradient"]["relative_l2"] = 0
        elif fault == "no_A_gradient":
            changed["merged_baseline_0"]["activations"]["embedding_output"]["A"]["gradient"][
                "abs_max"
            ] = 0
        else:
            rows[0]["loss_abs"] = 0.001
        assert not assess(changed, rows, atol=1e-6, rtol=1e-6, sensitivity_factor=10)[
            "fixture_isolation_test_passed"
        ], fault


def test_tensor_comparison_preserves_extreme_finite_scale():
    value = torch.tensor([1e18, -1e18])
    summary = tensor_summary(value)
    assert summary["finite"] and summary["l2"] > 1e18
    assert difference(value, value)["relative_l2"] == 0.0
    assert difference(value, value * 2)["relative_l2"] == 1.0
    assert not tensor_summary(torch.tensor([float("nan")]))["finite"]


@pytest.mark.parametrize("kind", ["loss", "gradient"])
def test_repeat_noise_never_widens_isolation_caps(kind):
    measurements, rows = evidence()
    if kind == "loss":
        rows[0]["loss_abs"] = 5e-7
        rows[1]["loss_abs"] = 2e-6
    else:
        rows[0]["tensors"]["embedding_output.B.gradient"]["relative_l2"] = 0.005
        rows[1]["tensors"]["embedding_output.B.gradient"]["relative_l2"] = 0.02
    result = assess(measurements, rows, atol=1e-6, rtol=0.01, sensitivity_factor=10)
    assert result["repeat_noise_within_prespecified_limits"]
    assert result["merged_perturbation_sensitive"]
    assert not result["isolated_B_and_selected_parameter_stability"]
    assert not result["fixture_isolation_test_passed"]


def test_default_algorithm_rejects_inherited_deterministic_environment(monkeypatch):
    monkeypatch.setenv("FLASH_ATTENTION_DETERMINISTIC", "1")
    with pytest.raises(ValueError, match="cannot inherit deterministic"):
        packed_gpu.execute(SimpleNamespace(deterministic=False), {})


def test_actual_dispatch_must_match_requested_geometry():
    call = {
        "kind": "varlen",
        "causal": True,
        "cu_seqlens_q": [0, 4, 8],
        "cu_seqlens_k": [0, 4, 8],
        "max_seqlen_q": 4,
        "max_seqlen_k": 4,
        "dropout_p": 0.0,
        "deterministic": False,
        "callable_module": "flash_attn.flash_attn_interface",
    }
    validate_dispatch([call], [0, 4, 8], 1)
    for key, value in (
        ("kind", "dense"),
        ("causal", False),
        ("cu_seqlens_q", [0, 8]),
        ("max_seqlen_k", 8),
        ("dropout_p", 0.1),
        ("deterministic", True),
        ("callable_module", "other_backend"),
    ):
        with pytest.raises(ValueError):
            validate_dispatch([call | {key: value}], [0, 4, 8], 1)
    with pytest.raises(ValueError):
        validate_dispatch([], [0, 4, 8], 1)
    validate_dispatch([call | {"deterministic": True}], [0, 4, 8], 1, deterministic=True)


@pytest.mark.parametrize("deterministic,rtol", [(False, 1e-2), (True, 1e-6)])
def test_startup_failure_is_retained_and_algorithm_scope_explicit(
    tmp_path, monkeypatch, deterministic, rtol
):
    def fail(args, result):
        assert args.deterministic is deterministic and args.gradient_rtol == rtol
        raise RuntimeError("startup source pin mismatch")

    monkeypatch.setattr(packed_gpu, "execute", fail)
    args = [
        "--runtime-profile", "lumi-rocm724",
        "--cpu-report",
        "cpu",
        "--cases",
        "cases",
        "--tokenizer",
        "tokens",
        "--model",
        "model",
        "--model-config-sha256",
        "sha",
        "--runtime-inventory",
        "runtime",
        "--output",
        str(tmp_path / "attempt"),
    ]
    if deterministic:
        args.append("--deterministic")
    with pytest.raises(RuntimeError, match="source pin"):
        packed_gpu.main(args)
    report = json.loads((tmp_path / "attempt/result.json").read_text())
    assert report["status"] == "failed"
    assert report["gpu_execution_attempted"] is False
    assert report["gpu_executed"] is None
    assert report["arguments"]["deterministic"] is deterministic


def test_observer_normalizes_scalars_and_passes_through_original_arguments(monkeypatch):
    flash = pytest.importorskip("transformers.modeling_flash_attention_utils")
    received = []

    def function(*args, **kwargs):
        received.append((args, kwargs))
        return args[0]

    monkeypatch.setattr(
        flash,
        "lazy_import_flash_attention",
        lambda *args, **kwargs: ((function, function, None, None), None),
    )
    q = torch.ones(8, 2, 4)
    options = {
        "cu_seqlens_q": torch.tensor([0, 4, 8]),
        "cu_seqlens_k": torch.tensor([0, 4, 8]),
        "max_seqlen_q": torch.tensor(4),
        "max_seqlen_k": torch.tensor(4),
        "causal": torch.tensor(True),
        "dropout_p": torch.tensor(0.0),
        "deterministic": torch.tensor(False),
    }
    with packed_gpu.observe_flash_calls() as calls:
        functions, _ = flash.lazy_import_flash_attention("flash_attention_2")
        assert functions[1](q, q, q, **options) is q
    assert received[0][1]["max_seqlen_q"] is options["max_seqlen_q"]
    assert json.loads(json.dumps(calls))[0]["max_seqlen_q"] == 4
    assert calls[0]["causal"] is True and calls[0]["deterministic"] is False


def test_liger_binding_rejects_module_spoof_wrong_instance_and_wrappers():
    from functools import wraps
    from types import MethodType

    def expected(self):
        pass

    expected.__module__ = "liger_kernel.transformers.model.qwen3"
    model, other = SimpleNamespace(), SimpleNamespace()
    model.forward = MethodType(expected, model)
    packed_gpu.validate_liger_binding(model, expected)

    def impostor(self):
        pass

    impostor.__module__ = expected.__module__

    @wraps(expected)
    def wrapper(*args, **kwargs):
        return expected(*args, **kwargs)

    for forward in (
        MethodType(impostor, model),
        MethodType(expected, other),
        MethodType(wrapper, model),
        expected,
    ):
        model.forward = forward
        with pytest.raises(ValueError, match="exact Liger Qwen3 function bound"):
            packed_gpu.validate_liger_binding(model, expected)


def test_direct_loss_setup_uses_selected_trainer_liger_api_without_forward(tmp_path, monkeypatch):
    """Actual selected APIs on a tiny unused CPU model; no GPU qualification."""
    import importlib.metadata

    pytest.importorskip("liger_kernel")
    pytest.importorskip("triton")
    import transformers
    from datasets import Dataset
    from liger_kernel.transformers.model.qwen3 import lce_forward
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM
    from transformers.models.qwen3 import modeling_qwen3
    from trl import SFTConfig, SFTTrainer

    assert transformers.__version__ in {"5.2.0", "5.3.0"}
    assert importlib.metadata.version("trl") == "0.29.0"
    assert importlib.metadata.version("liger-kernel") == "0.7.0"
    # Undo the official patcher's global class/function changes after this test.
    for name in ("Qwen3RMSNorm", "Qwen3MLP", "apply_rotary_pos_emb"):
        monkeypatch.setattr(modeling_qwen3, name, getattr(modeling_qwen3, name))
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({"<pad>": 0, "<unk>": 1, "a": 2, "b": 3})),
        pad_token="<pad>",
        unk_token="<unk>",
    )
    model = Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=8,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            attn_implementation="eager",
        )
    )

    def forbid_forward(*args, **kwargs):
        pytest.fail("Liger setup unexpectedly executed model.forward")

    model.register_forward_pre_hook(forbid_forward)
    trainer = SFTTrainer(
        model=model,
        args=SFTConfig(
            output_dir=str(tmp_path),
            use_cpu=True,
            bf16=False,
            report_to="none",
            use_liger_kernel=True,
            dataset_num_proc=None,
            gradient_checkpointing=False,
            max_length=8,
        ),
        processing_class=tokenizer,
        train_dataset=Dataset.from_list([{"input_ids": [2, 3]}]),
    )
    assert trainer.model is model
    deferred = transformers.__version__ == "5.3.0"
    if deferred:
        with pytest.raises(ValueError, match="exact Liger Qwen3 function bound"):
            packed_gpu.validate_liger_binding(model, lce_forward)
    else:
        packed_gpu.validate_liger_binding(model, lce_forward)
    from transformers.integrations import liger

    calls = []
    original = liger.apply_liger_kernel

    def record_apply(*args, **kwargs):
        calls.append((args, kwargs))
        return original(*args, **kwargs)

    monkeypatch.setattr(liger, "apply_liger_kernel", record_apply)
    record = {}
    packed_gpu.initialize_liger_for_direct_loss(trainer, record)
    packed_gpu.validate_liger_binding(model, lce_forward)
    assert record["liger_lifecycle"]["verified_exact_binding"]
    assert record["liger_lifecycle"]["after"]["raw"]["module"] == lce_forward.__module__
    assert record["liger_lifecycle"]["already_bound_by_trainer"] is not deferred
    assert (record["liger_lifecycle"]["before"] != record["liger_lifecycle"]["after"]) is deferred
    assert len(calls) == int(deferred)
    packed_gpu.initialize_liger_for_direct_loss(trainer, {})
    assert len(calls) == int(deferred)
    assert all(parameter.device.type == "cpu" for parameter in model.parameters())
    assert trainer.optimizer is None
