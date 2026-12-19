"""Optional observations of existing forwards; never replace model computation.

Raw layouts and selected positions are retained for independent comparison.
Python attention calls do not establish the actual GPU kernel.
"""
from __future__ import annotations

from contextlib import contextmanager
import functools
import hashlib
import inspect
import json
from pathlib import Path

import torch
from safetensors.torch import save_file


def tensor_output(value):
    if isinstance(value, (tuple, list)):
        value = value[0]
    if not isinstance(value, torch.Tensor):
        raise ValueError("Expected a tensor at the declared activation boundary.")
    return value


def callable_identity(function, files):
    """Retain the actual wrapper and every wrapped implementation underneath."""
    chain, seen = [], set()
    while True:
        if id(function) in seen:
            raise ValueError("Cyclic callable wrapper chain.")
        seen.add(id(function))
        path = inspect.getsourcefile(function) if not inspect.isbuiltin(function) else None
        entry = {"module": function.__module__, "qualname": function.__qualname__,
                 "source": None, "source_scope": "Python source" if path else "builtin; binary not identified"}
        if path:
            path = str(Path(path).resolve())
            if path not in files:
                data = Path(path).read_bytes()
                files[path] = {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
            entry["source"] = {"path": path, **files[path]}
        chain.append(entry)
        if not hasattr(function, "__wrapped__"):
            return chain
        function = function.__wrapped__


class Trace:
    def __init__(self, output, framework, row, row_index, pass_name):
        if framework not in ("hf", "megatron") or pass_name not in ("logits", "loss"):
            raise ValueError("Unknown activation framework or forward pass.")
        self.directory = Path(output) / f"{framework}-row-{row_index:02d}-{pass_name}"
        self.directory.mkdir(parents=True, exist_ok=False)
        self.tokens = row["tokens"][:-1]
        self.positions = [index for index, token in enumerate(self.tokens) if token != 262144]
        if not self.positions or any(row["loss_mask"][index] for index, token in enumerate(row["tokens"]) if token == 262144):
            raise ValueError("Activation selection needs real inputs and unsupervised PAD positions.")
        self.tensors, self.entries, self.sources, self.files = {}, {}, {}, {}
        self.required, self.attention_calls = set(), []
        self.active_layer = None
        self.report = {"schema_version": 1, "kind": "immutable_forward_activation_trace",
            "observer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "framework": framework, "row_index": row_index, "row_id": row["id"], "pass": pass_name,
            "source_case": row["source_case"], "full_input_ids": self.tokens,
            "full_targets": row["tokens"][1:], "full_shifted_loss_mask": row["loss_mask"][1:],
            "full_position_ids": list(range(len(self.tokens))),
            "selection": {"policy": "all input positions whose token is not PAD262144",
                "positions": self.positions, "input_ids": [self.tokens[index] for index in self.positions]},
            "boundary": {"cu_seqlens": row["cu_seqlens"], "cu_seqlens_padded": row["cu_seqlens_padded"],
                "padding_remains_in_full_causal_span": True, "packed_seq_params_supplied": False},
            "numerical_parity_qualified": False, "gradient_parity_qualified": False,
            "timing_qualified": False, "gpu_kernel_dispatch": "not observed",
            "tensors": self.entries, "observed_callables": self.sources,
            "invoked_attention_components": self.attention_calls}

    def source(self, name, function):
        self.sources[name] = callable_identity(function, self.files)

    def capture(self, name, value, axis, layout):
        if name in self.entries:
            raise ValueError(f"Repeated activation boundary: {name}")
        value = tensor_output(value)
        original_shape = list(value.shape)
        if axis is not None:
            if value.shape[axis] != len(self.tokens):
                raise ValueError(f"Sequence axis does not match the actual full input: {name}")
            indices = torch.tensor(self.positions, device=value.device)
            value = value.index_select(axis, indices)
        saved = value.detach().to(device="cpu").clone().contiguous()
        if not torch.isfinite(saved).all():
            raise ValueError(f"Nonfinite activation: {name}")
        self.tensors[name] = saved
        self.entries[name] = {"original_shape": original_shape, "retained_shape": list(saved.shape),
            "dtype": str(saved.dtype), "sequence_axis": axis, "layout": layout,
            "selection": "declared input positions" if axis is not None else "entire tensor"}

    def persist(self, error=None):
        missing = sorted(self.required - self.entries.keys())
        self.report.update(status="failed" if error or missing else "completed", missing_boundaries=missing)
        if error:
            self.report["error"] = {"type": type(error).__name__, "message": str(error)}
        path = self.directory / "activations.safetensors"
        save_file(self.tensors, str(path))
        self.report["tensor_file"] = {"path": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                                     "bytes": path.stat().st_size}
        (self.directory / "manifest.json").write_text(json.dumps(self.report, indent=2, allow_nan=False) + "\n")
        if missing and error is None:
            raise ValueError(f"Missing activation boundaries: {missing}")


def argument(args, kwargs, name, index):
    return kwargs[name] if name in kwargs else args[index]


@contextmanager
def activation_trace(output, framework, model, row, row_index, pass_name="logits", *, expected_layers=36):
    """Install observations for exactly one existing forward; restore on failure."""
    if output is None:
        yield None
        return
    trace = Trace(output, framework, row, row_index, pass_name)
    handles = []
    original_sdpa = torch.nn.functional.scaled_dot_product_attention
    failure = None

    def output_hook(module, name, axis, layout):
        trace.required.add(name)
        trace.source(name, module.forward)
        handles.append(module.register_forward_hook(
            lambda _module, _args, value: trace.capture(name, value, axis, layout)))

    def input_hook(module, name, axis, layout):
        trace.required.add(name)
        handles.append(module.register_forward_pre_hook(
            lambda _module, args, kwargs: trace.capture(name, argument(args, kwargs, "hidden_states", 0), axis, layout),
            with_kwargs=True))

    try:
        if framework == "hf":
            base = model.model
            layers, axis, layout = base.layers, 1, "BSH"
            output_hook(base.embed_tokens, "embedding", axis, layout)
            output_hook(base.norm, "final_norm", axis, layout)
        else:
            base = getattr(model, "module", model)
            layers, axis, layout = base.decoder.layers, 0, "SBH"
            output_hook(base.embedding, "embedding", axis, layout)
            output_hook(base.decoder.final_layernorm, "final_norm", axis, layout)
        trace.report["layer_count"] = len(layers)
        if len(layers) != expected_layers:
            raise ValueError("Activation layer count differs from the declared model.")
        for index, layer in enumerate(layers):
            prefix = f"layer.{index}"
            input_hook(layer, prefix + ".input", axis, layout)
            output_hook(layer, prefix + ".output", axis, layout)
            if framework == "hf":
                attention = layer.self_attn
                output_hook(layer.input_layernorm, prefix + ".input_norm", axis, layout)
                output_hook(layer.post_attention_layernorm, prefix + ".mlp_norm", axis, layout)
                for role in ("q_proj", "k_proj", "v_proj", "q_norm", "k_norm"):
                    output_hook(getattr(attention, role), prefix + "." + role, 1,
                                "BSHD" if role.endswith("norm") else "BS(H*D)")

                def enter(_module, _args, _kwargs, index=index):
                    if trace.active_layer is not None:
                        raise ValueError("Nested/ambiguous HF attention layer.")
                    trace.active_layer = index

                def leave(_module, _args, _output):
                    trace.active_layer = None

                handles.append(attention.register_forward_pre_hook(enter, with_kwargs=True))
                handles.append(attention.register_forward_hook(leave))
                for role in ("q", "k", "v", "output"):
                    trace.required.add(prefix + ".attention." + role)
            else:
                attention = layer.self_attention
                output_hook(attention.linear_qkv, prefix + ".qkv", 0, "SB(group*(Q_per_group+K+V)*D)")
                output_hook(attention.q_layernorm, prefix + ".q_norm", 0, "SBHD")
                output_hook(attention.k_layernorm, prefix + ".k_norm", 0, "SBHD")
                core = attention.core_attention
                output_hook(core, prefix + ".attention.output", 0, "SB(H*D)")
                trace.source(prefix + ".attention.entry", core.forward)
                for role in ("q", "k", "v"):
                    trace.required.add(prefix + ".attention." + role)

                def native_entry(module, args, kwargs, prefix=prefix):
                    for offset, role in enumerate(("query", "key", "value")):
                        trace.capture(prefix + ".attention." + role[0], argument(args, kwargs, role, offset), 0, "SBHD")
                    mask = argument(args, kwargs, "attention_mask", 3)
                    if mask is not None:
                        trace.capture(prefix + ".attention.mask", mask, None, "native supplied mask")
                    kind = argument(args, kwargs, "attn_mask_type", 4)
                    trace.attention_calls.append({"boundary": prefix + ".core_attention", "mask_type": str(kind),
                        "mask_is_none": mask is None, "scope": "Python module invocation; GPU kernel unknown"})
                handles.append(core.register_forward_pre_hook(native_entry, with_kwargs=True))
                for child_name, child in core.named_modules():
                    if child_name and "Attention" in type(child).__name__:
                        name = prefix + ".core_attention." + child_name
                        trace.source(name, child.forward)
                        def invoked(module, _args, _kwargs, name=name):
                            trace.attention_calls.append({"boundary": name, "class": type(module).__name__,
                                "scope": "Python child module invocation; GPU kernel unknown"})
                        handles.append(child.register_forward_pre_hook(invoked, with_kwargs=True))

            output_hook(attention, prefix + ".attention_projected", axis, layout)
            output_hook(layer.mlp, prefix + ".mlp_output", axis, layout)

        if framework == "hf":
            trace.source("torch.nn.functional.scaled_dot_product_attention", original_sdpa)
            @functools.wraps(original_sdpa)
            def observed_sdpa(*args, **kwargs):
                if trace.active_layer is None:
                    raise ValueError("SDPA called without an identified HF attention layer.")
                prefix = f"layer.{trace.active_layer}.attention"
                for offset, role in enumerate(("query", "key", "value")):
                    trace.capture(prefix + "." + role[0], argument(args, kwargs, role, offset), 2, "BHSD")
                mask = kwargs.get("attn_mask", args[3] if len(args) > 3 else None)
                if mask is not None:
                    trace.capture(prefix + ".mask", mask, None, "SDPA supplied mask")
                trace.attention_calls.append({"boundary": prefix + ".sdpa", "scope": "actual PyTorch SDPA API call; GPU kernel unknown",
                    "mask_is_none": mask is None, "dropout_p": kwargs.get("dropout_p", args[4] if len(args) > 4 else 0.0),
                    "is_causal": kwargs.get("is_causal", args[5] if len(args) > 5 else False),
                    "scale": kwargs.get("scale"), "enable_gqa": kwargs.get("enable_gqa", False)})
                value = original_sdpa(*args, **kwargs)
                trace.capture(prefix + ".output", value, 2, "BHSD")
                return value
            torch.nn.functional.scaled_dot_product_attention = observed_sdpa
        yield trace
    except BaseException as error:
        failure = error
        raise
    finally:
        torch.nn.functional.scaled_dot_product_attention = original_sdpa
        for handle in handles:
            handle.remove()
        try:
            trace.persist(failure)
        except BaseException:
            if failure is None:
                raise
