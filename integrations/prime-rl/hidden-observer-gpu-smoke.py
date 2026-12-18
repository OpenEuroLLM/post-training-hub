"""Tiny actual-GPU hook equivalence; no 9B or trainer/sampler parity claim."""

import argparse
import hashlib
import inspect
import json
from pathlib import Path

import torch
import transformers
import vllm
from prime_rl.utils import hidden_observer
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, Qwen3Config
from vllm import ir
from vllm.kernels import vllm_c


def capture(root):
    assert len(list(root.glob("forward-*.json"))) == 1
    record = json.loads((root / "forward-000001.json").read_text())
    tensor_path = root / record["tensor_file"]
    assert (
        hashlib.sha256(tensor_path.read_bytes()).hexdigest() == record["tensor_sha256"]
    )
    assert record["forward_completed"] is True
    return load_file(tensor_path)


def rng():
    return [
        torch.get_rng_state().clone(),
        *[state.clone() for state in torch.cuda.get_rng_state_all()],
    ]


def assert_rng_equal(before):
    after = rng()
    assert all(torch.equal(a, b) for a, b in zip(before, after))


def set_rng(states):
    torch.set_rng_state(states[0])
    torch.cuda.set_rng_state_all(states[1:])


class ExplicitNativeNorm(torch.nn.Module):
    def __init__(self, hidden_size, eps):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden, residual):
        return vllm_c.fused_add_rms_norm.impl_fn(
            hidden, residual, self.weight, self.variance_epsilon
        )


class SamplerNorm(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = torch.nn.Embedding(257, 64)
        self.model = torch.nn.Module()
        self.model.norm = ExplicitNativeNorm(64, eps=1e-6)

    def forward(self, input_ids, positions):
        hidden = self.embed(input_ids)
        residual = hidden * 0.125
        output, returned_residual = self.model.norm(hidden, residual)
        assert output is hidden and returned_residual is residual
        return output, returned_residual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assert torch.cuda.is_available() and torch.version.hip, "Actual ROCm GPU required"
    args.output.mkdir(parents=True, exist_ok=False)
    native_source = Path(inspect.getsourcefile(vllm_c))
    assert (
        hashlib.sha256(native_source.read_bytes()).hexdigest()
        == "0378b09036a3d544b264a52a4951e87539b593f176fe3a1a672ffd1370404a3e"
    )
    assert vllm_c.IS_ROCM
    native_impl = ir.ops.fused_add_rms_norm.impls["vllm_c"]
    assert native_impl is vllm_c.fused_add_rms_norm
    assert (
        native_impl.provider == "vllm_c"
        and native_impl.supported
        and native_impl.inplace
    )
    assert (
        Path(inspect.getsourcefile(native_impl.impl_fn)).resolve()
        == native_source.resolve()
    )
    assert native_impl.impl_fn.__qualname__ == "fused_add_rms_norm"
    torch.manual_seed(19267)
    torch.set_float32_matmul_precision("highest")
    ids = torch.tensor([[1, 4, 27, 104, 256, 18, 42, 7]], device="cuda")
    positions = torch.arange(ids.shape[1], device="cuda").unsqueeze(0) + 1090
    config = Qwen3Config(
        vocab_size=257,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        rms_norm_eps=1e-6,
        rope_parameters={"rope_type": "default", "rope_theta": 20000000},
        attention_dropout=0.0,
        use_cache=False,
    )
    config._attn_implementation = "eager"
    model = AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16).to(
        device="cuda"
    )
    assert model.config._attn_implementation == "eager"
    expected_inv_freq = 1.0 / (
        20000000 ** (torch.arange(0, 16, 2, dtype=torch.float32) / 16)
    )
    torch.testing.assert_close(
        model.model.rotary_emb.inv_freq, expected_inv_freq.to("cuda"), rtol=0, atol=0
    )
    initial_rng = rng()
    baseline_output = model(ids, position_ids=positions, output_hidden_states=True)
    baseline = baseline_output.logits
    baseline_normalized = baseline_output.hidden_states[-1].detach().cpu().clone()
    baseline.float().square().mean().backward()
    baseline_rng = rng()
    gradients = {
        name: value.grad.detach().clone() for name, value in model.named_parameters()
    }
    model.zero_grad(set_to_none=True)
    set_rng(initial_rng)
    repeated = model(ids, position_ids=positions, output_hidden_states=True).logits
    repeated.float().square().mean().backward()
    assert torch.equal(baseline, repeated), "Unhooked HF logits are nondeterministic"
    assert all(
        torch.equal(value.grad, gradients[name])
        for name, value in model.named_parameters()
    ), "Unhooked HF gradients are nondeterministic"
    assert_rng_equal(baseline_rng)
    model.zero_grad(set_to_none=True)
    observer = hidden_observer.HiddenObserver(
        model, args.output / "hf", {"probe": "tiny-hf"}
    )
    set_rng(initial_rng)
    actual = model(ids, position_ids=positions, output_hidden_states=True).logits
    actual.float().square().mean().backward()
    assert_rng_equal(baseline_rng)
    assert torch.equal(baseline, actual), "HF logits changed with hooks"
    assert all(
        torch.equal(value.grad, gradients[name])
        for name, value in model.named_parameters()
    ), "HF gradients changed with hooks"
    observer.close()
    tensors = capture(args.output / "hf")
    assert torch.equal(tensors["input_ids"], ids.cpu())
    assert torch.equal(tensors["positions"], positions.cpu())
    assert torch.equal(tensors["norm_output"], baseline_normalized)

    sampler = SamplerNorm().to(device="cuda", dtype=torch.bfloat16)
    sampler_ids, sampler_positions = ids.flatten(), positions.flatten() + 1024
    with torch.no_grad():
        sampler_baseline = tuple(
            value.clone() for value in sampler(sampler_ids, sampler_positions)
        )
        raw_hidden = sampler.embed(sampler_ids).cpu()
        observer = hidden_observer.HiddenObserver(
            sampler,
            args.output / "vllm",
            {"probe": "tiny-vllm-native-norm"},
            sampler=True,
        )
        before = rng()
        sampler_actual = sampler(sampler_ids, sampler_positions)
        assert_rng_equal(before)
        assert all(
            torch.equal(a, b) for a, b in zip(sampler_baseline, sampler_actual)
        ), "Native vLLM norm output/residual changed with hooks"
        observer.close()
        tensors = capture(args.output / "vllm")
        assert torch.equal(tensors["norm_input"], raw_hidden)
        assert torch.equal(tensors["norm_residual"], raw_hidden * 0.125)
        assert torch.equal(tensors["norm_output"], sampler_actual[0].cpu())
        assert torch.equal(tensors["norm_output_residual"], sampler_actual[1].cpu())
        assert torch.equal(tensors["positions"], sampler_positions.cpu())
    record = {
        "schema_version": 1,
        "status": "passed",
        "actual_gpu_execution": True,
        "simulation": True,
        "input_origin": "authored_synthetic",
        "execution_simulation": False,
        "runtime_qualified": False,
        "scope": "Tiny synthetic HF Qwen3 logits/gradients and explicit vllm_c fused norm hook equivalence; provider forced only in probe; not full9B observation, runtime provider-selection, parity or training qualification",
        "torch": torch.__version__,
        "rocm": torch.version.hip,
        "transformers": transformers.__version__,
        "vllm": vllm.__version__,
        "native_provider": "vllm.kernels.vllm_c.fused_add_rms_norm; explicit probe dispatch, in-place aliases checked",
        "native_source_sha256": hashlib.sha256(native_source.read_bytes()).hexdigest(),
        "device": torch.cuda.get_device_name(0),
        "observer_sha256": hashlib.sha256(
            Path(hidden_observer.__file__).read_bytes()
        ).hexdigest(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "hf_logits_exact": True,
        "hf_gradients_exact": True,
        "unhooked_baselines_exact": True,
        "hf_normalized_hidden_capture_exact": True,
        "vllm_norm_outputs_exact": True,
        "vllm_prenorm_inputs_exact": True,
        "cpu_and_gpu_rng_exact": True,
    }
    (args.output / "result.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
