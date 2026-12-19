"""Actual CPU forwards and fault injection for optional activation observations."""
import functools
import json

import pytest
import torch
from safetensors.torch import load_file
from transformers import Qwen3Config, Qwen3ForCausalLM

import activation_trace as trace


ROW = {"id": "test", "source_case": "single", "tokens": [1, 2, 3, 262144, 262144, 262144],
       "loss_mask": [0, 0, 1, 0, 0, 0], "cu_seqlens": [0, 5], "cu_seqlens_padded": [0, 5]}
IDS = torch.tensor([ROW["tokens"][:-1]])


@pytest.fixture
def hf():
    torch.manual_seed(7)
    config = Qwen3Config(vocab_size=262145, hidden_size=16, intermediate_size=32,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=4)
    model = Qwen3ForCausalLM(config).to(torch.bfloat16).eval()
    model.set_attn_implementation("sdpa")
    return model


def read(root, framework="hf", pass_name="logits"):
    path = root / f"{framework}-row-00-{pass_name}"
    return json.loads((path / "manifest.json").read_text()), load_file(str(path / "activations.safetensors"))


def assert_clean(model, original):
    assert torch.nn.functional.scaled_dot_product_attention is original
    assert all(not item._forward_hooks and not item._forward_pre_hooks for item in model.modules())


def test_actual_hf_forward_is_exact_and_sources_and_positions_are_retained(hf, tmp_path):
    original = torch.nn.functional.scaled_dot_product_attention
    with torch.no_grad():
        before = hf(IDS, use_cache=False).logits
        with trace.activation_trace(tmp_path, "hf", hf, ROW, 0, expected_layers=2):
            observed = hf(IDS, use_cache=False).logits
        after = hf(IDS, use_cache=False).logits
    assert torch.equal(before, observed) and torch.equal(before, after)
    assert_clean(hf, original)
    report, tensors = read(tmp_path)
    assert report["status"] == "completed" and not report["missing_boundaries"]
    assert report["selection"]["positions"] == [0, 1, 2]
    assert report["full_input_ids"] == ROW["tokens"][:-1]
    assert report["full_shifted_loss_mask"] == ROW["loss_mask"][1:]
    assert report["gpu_kernel_dispatch"] == "not observed"
    assert len(report["invoked_attention_components"]) == 2
    assert tensors["embedding"].shape == (1, 3, 16)
    assert tensors["layer.0.q_norm"].shape == (1, 3, 4, 4)
    assert tensors["layer.0.attention.q"].shape == (1, 4, 3, 4)
    assert all(value.dtype == torch.bfloat16 for value in tensors.values())
    assert report["observed_callables"]["embedding"][0]["source"]["sha256"]
    assert report["observed_callables"]["torch.nn.functional.scaled_dot_product_attention"][0]["source"] is None


class NativeEmbedding(torch.nn.Embedding):
    def forward(self, ids):
        return super().forward(ids).transpose(0, 1)


class UnfusedDotProductAttention(torch.nn.Module):
    def forward(self, query, key, value):
        output = torch.nn.functional.scaled_dot_product_attention(
            query.permute(1, 2, 0, 3), key.permute(1, 2, 0, 3), value.permute(1, 2, 0, 3), is_causal=True)
        return output.permute(2, 0, 1, 3).flatten(2)


class NativeCore(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.unfused_attention = UnfusedDotProductAttention()

    def forward(self, query, key, value, attention_mask, attn_mask_type):
        assert attn_mask_type == "causal"
        return self.unfused_attention(query, key, value)


class NativeAttention(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear_qkv = torch.nn.Linear(8, 24, bias=False)
        self.q_layernorm, self.k_layernorm = torch.nn.Identity(), torch.nn.Identity()
        self.core_attention = NativeCore()

    def forward(self, hidden_states):
        q, k, v = [value.unsqueeze(2) for value in self.linear_qkv(hidden_states).chunk(3, -1)]
        q, k = self.q_layernorm(q), self.k_layernorm(k)
        return self.core_attention(q, k, v, attention_mask=None, attn_mask_type="causal"), None


class NativeLayer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attention = NativeAttention()
        self.mlp = torch.nn.Linear(8, 8)

    def forward(self, hidden_states):
        output = hidden_states + self.self_attention(hidden_states)[0]
        return output + self.mlp(output), None


class Native(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = NativeEmbedding(262145, 8)
        self.decoder = torch.nn.Module()
        self.decoder.layers = torch.nn.ModuleList([NativeLayer(), NativeLayer()])
        self.decoder.final_layernorm = torch.nn.Identity()

    def forward(self, ids):
        value = self.embedding(ids)
        for layer in self.decoder.layers:
            value = layer(hidden_states=value)[0]
        return self.decoder.final_layernorm(value)


def test_native_raw_layout_calls_and_separate_passes(tmp_path):
    model = Native().eval()
    original = torch.nn.functional.scaled_dot_product_attention
    with torch.no_grad():
        before = model(IDS)
        for pass_name in ("logits", "loss"):
            with trace.activation_trace(tmp_path, "megatron", model, ROW, 0, pass_name, expected_layers=2):
                result = model(IDS)
            assert torch.equal(before, result)
            report, values = read(tmp_path, "megatron", pass_name)
            assert report["status"] == "completed" and report["pass"] == pass_name
            assert values["embedding"].shape == (3, 1, 8)
            assert values["layer.0.qkv"].shape == (3, 1, 24)
            assert values["layer.0.attention.q"].shape == (3, 1, 1, 8)
            assert len(report["invoked_attention_components"]) == 4
            assert any("unfused_attention" in call["boundary"] for call in report["invoked_attention_components"])
    assert_clean(model, original)


def test_failed_forward_preserves_evidence_and_restores_hooks(hf, tmp_path):
    original = torch.nn.functional.scaled_dot_product_attention
    with pytest.raises(RuntimeError, match="model failed"):
        with trace.activation_trace(tmp_path, "hf", hf, ROW, 0, expected_layers=2):
            hf.model.embed_tokens(IDS)
            raise RuntimeError("model failed")
    assert_clean(hf, original)
    report, values = read(tmp_path)
    assert report["status"] == "failed" and report["missing_boundaries"]
    assert report["error"]["message"] == "model failed" and list(values) == ["embedding"]


def test_missing_and_repeated_forward_boundaries_fail(hf, tmp_path):
    with pytest.raises(ValueError, match="Missing activation"):
        with trace.activation_trace(tmp_path / "missing", "hf", hf, ROW, 0, expected_layers=2):
            pass
    with pytest.raises(ValueError, match="Repeated activation"):
        with trace.activation_trace(tmp_path / "repeat", "hf", hf, ROW, 0, expected_layers=2):
            hf.model.embed_tokens(IDS)
            hf.model.embed_tokens(IDS)


def test_snapshots_detach_clone_and_preserve_dtype(tmp_path):
    recorder = trace.Trace(tmp_path, "hf", ROW, 0, "logits")
    value = torch.arange(5.0).reshape(1, 5, 1).requires_grad_()
    recorder.capture("value", (value, None), 1, "BSH")
    with torch.no_grad():
        value.add_(100)
    recorder.persist()
    _, tensors = read(tmp_path)
    assert torch.equal(tensors["value"].flatten(), torch.tensor([0., 1., 2.]))
    assert not recorder.tensors["value"].requires_grad


@pytest.mark.parametrize("fault", ["nonfinite", "axis", "not_tensor", "duplicate"])
def test_invalid_observations_fail(tmp_path, fault):
    recorder = trace.Trace(tmp_path, "hf", ROW, 0, "logits")
    value = torch.ones(1, 5, 1)
    if fault == "nonfinite":
        value[0, 0, 0] = float("nan")
    elif fault == "axis":
        value = value[:, :2]
    elif fault == "not_tensor":
        value = None
    else:
        recorder.capture("value", value, 1, "BSH")
    with pytest.raises(ValueError):
        recorder.capture("value", value, 1, "BSH")


def test_wrapper_identity_records_outer_and_underlying_sources():
    def original():
        return None
    @functools.wraps(original)
    def wrapper():
        return original()
    files = {}
    assert len(trace.callable_identity(wrapper, files)) == 2 and len(files) == 1
    wrapper.__wrapped__ = wrapper
    with pytest.raises(ValueError, match="Cyclic"):
        trace.callable_identity(wrapper, files)


def test_disabled_trace_does_not_inspect_model_or_create_files(tmp_path):
    with trace.activation_trace(None, "irrelevant", object(), {}, 0) as recorder:
        assert recorder is None
    assert not list(tmp_path.iterdir())


def test_wrong_layer_count_and_fresh_output_required(hf, tmp_path):
    original = torch.nn.functional.scaled_dot_product_attention
    with pytest.raises(ValueError, match="layer count"):
        with trace.activation_trace(tmp_path, "hf", hf, ROW, 0):
            pass
    assert_clean(hf, original)
    with pytest.raises(FileExistsError):
        trace.Trace(tmp_path, "hf", ROW, 0, "logits")


def test_failure_during_retention_cannot_hide_original_error(hf, tmp_path, monkeypatch):
    def fail(*args):
        raise OSError("disk full")
    monkeypatch.setattr(trace, "save_file", fail)
    with pytest.raises(RuntimeError, match="primary"):
        with trace.activation_trace(tmp_path, "hf", hf, ROW, 0, expected_layers=2):
            raise RuntimeError("primary")


@pytest.mark.parametrize("framework,pass_name", [("unknown", "logits"), ("hf", "unknown")])
def test_unknown_identity_fails(tmp_path, framework, pass_name):
    with pytest.raises(ValueError, match="Unknown"):
        trace.Trace(tmp_path, framework, ROW, 0, pass_name)


@pytest.mark.parametrize("change", ["all_pad", "supervised_pad"])
def test_invalid_selection_fails(tmp_path, change):
    row = dict(ROW)
    if change == "all_pad":
        row["tokens"] = [262144] * 6
        row["loss_mask"] = [0] * 6
    else:
        row["loss_mask"] = [0, 0, 1, 1, 0, 0]
    with pytest.raises(ValueError, match="selection"):
        trace.Trace(tmp_path, "hf", row, 0, "logits")


def test_hf_explicit_mask_is_retained(hf, tmp_path):
    mask = torch.ones(1, 1, 5, 5, dtype=torch.bool).tril()
    with torch.no_grad(), trace.activation_trace(tmp_path, "hf", hf, ROW, 0, expected_layers=2):
        hf(IDS, attention_mask=mask, use_cache=False)
    report, tensors = read(tmp_path)
    assert torch.equal(tensors["layer.0.attention.mask"], mask)
    assert not report["invoked_attention_components"][0]["mask_is_none"]


def test_native_explicit_mask_is_retained(tmp_path):
    model = Native()
    core = model.decoder.layers[0].self_attention.core_attention
    mask = torch.ones(1, 1, 5, 5, dtype=torch.bool).tril()
    with pytest.raises(ValueError, match="Missing activation"):
        with trace.activation_trace(tmp_path, "megatron", model, ROW, 0, expected_layers=2):
            q = torch.ones(5, 1, 1, 8)
            core(q, q, q, mask, "causal")
    _, tensors = read(tmp_path, "megatron")
    assert torch.equal(tensors["layer.0.attention.mask"], mask)


def test_unattributed_and_nested_attention_calls_fail(hf, tmp_path):
    with pytest.raises(ValueError, match="without an identified"):
        with trace.activation_trace(tmp_path / "unattributed", "hf", hf, ROW, 0, expected_layers=2):
            q = torch.ones(1, 1, 5, 4)
            torch.nn.functional.scaled_dot_product_attention(q, q, q)
    with pytest.raises(ValueError, match="Nested"):
        with trace.activation_trace(tmp_path / "nested", "hf", hf, ROW, 0, expected_layers=2) as recorder:
            recorder.active_layer = 0
            hf.model.layers[0].self_attn(torch.ones(1, 5, 16))
