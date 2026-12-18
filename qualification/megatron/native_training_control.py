"""Run the native Megatron entrypoint with bounded observation, never replace training.

Four engineering-control updates: two instrumented setup updates, two measured
updates. This is not a numerical-equivalence or model-quality qualification.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import inspect
import json
import os
from pathlib import Path
import runpy
import sys
import time


def bound_loss_mask(loss_fn):
    if not isinstance(loss_fn, functools.partial):
        raise RuntimeError("Native loss is no longer an inspectable partial")
    bound = inspect.signature(loss_fn.func).bind_partial(*loss_fn.args, **(loss_fn.keywords or {}))
    if "loss_mask" not in bound.arguments:
        raise RuntimeError("Native loss partial does not bind loss_mask")
    return bound.arguments["loss_mask"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--checkpoint-receipt", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    rank = int(os.environ["RANK"])
    receipt = json.loads(a.checkpoint_receipt.read_text())
    assert (
        receipt["passed"] and Path(receipt["checkpoint_path"]).resolve() == a.checkpoint.resolve()
    )
    assert receipt["source_weight_shards"] == {
        "model.safetensors": "58b1ea3c382caf88d02f01a3165b65cd01196c6726fc3c486e89b9da207b0847"
    }
    if rank == 0:
        for relative, identity in receipt["native_checkpoint_files"].items():
            digest = hashlib.sha256()
            with (a.checkpoint / relative).open("rb") as stream:
                for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                    digest.update(chunk)
            assert digest.hexdigest() == identity["sha256"], relative
    a.output.mkdir(parents=True, exist_ok=True)
    rows_sha = hashlib.sha256((a.root / "common-rows-released.jsonl").read_bytes()).hexdigest()
    control = json.loads((a.root / "proposed-control.json").read_text())
    assert rows_sha == control["common_rows_sha256"]
    rows = [json.loads(line) for line in (a.root / control["common_rows"]).read_text().splitlines()]
    for row in rows:
        assert row["loss_mask"][0] == row["loss_mask"][-1] == 0
        assert row["cu_seqlens"] == row["cu_seqlens_padded"] == [0, 512]
    native_args = control["megatron_args"].copy()
    replacements = {
        "TOKENIZER_DIRECTORY": str(a.root / "tokenizer-released"),
        "FROZEN_COMMON_ROWS_JSONL": str(a.root / control["common_rows"]),
        "IDENTIFIED_CONVERTED_CHECKPOINT": str(a.checkpoint),
    }
    native_args = [replacements.get(value, value) for value in native_args]
    native_args[native_args.index("--train-iters") + 1] = "4"
    native_args += [
        "--num-workers",
        "0",
        "--no-barrier-with-level-1-timing",
        "--eval-interval",
        "4",
        "--eval-iters",
        "0",
        "--log-interval",
        "1",
        "--timing-log-level",
        "1",
        "--transformer-impl",
        "transformer_engine",
        "--ckpt-format",
        "torch_dist",
        "--save",
        str(a.output / "native-final"),
        "--save-interval",
        "4",
        "--no-save-optim",
        "--no-save-rng",
        "--data-cache-path",
        str(a.output / "data-cache"),
    ]
    sys.argv = ["pretrain_gpt.py", *native_args]
    sys.path[:0] = [str(a.root / "megatron-native"), str(a.root / "megatron-bridge/src")]
    import torch
    import megatron.training.training as training
    from megatron.core.models.gpt import GPTModel
    from megatron.core.distributed.distributed_data_parallel import DistributedDataParallel
    from megatron.core.optimizer.optimizer import MegatronOptimizer, ChainedOptimizer
    import megatron.training as training_package
    from megatron.training.datasets.data_samplers import MegatronPretrainingSampler

    state = {"step": 0, "norm_records": 0, "pending_norm_records": []}
    path = a.output / f"rank-{rank}.jsonl"
    path.touch(exist_ok=False)

    def write(value):
        with path.open("a") as stream:
            stream.write(json.dumps(value, default=str) + "\n")

    write(
        {
            "kind": "launch",
            "probe_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "rank": rank,
            "argv": sys.argv,
            "rows_sha256": rows_sha,
            "checkpoint": str(a.checkpoint),
            "checkpoint_source_receipt": str(a.checkpoint_receipt),
            "checkpoint_receipt_sha256": hashlib.sha256(
                a.checkpoint_receipt.read_bytes()
            ).hexdigest(),
            "numerical_parity_qualified": False,
            "scope": "four native updates; first two instrumented, last two timing; kernel differences unresolved",
        }
    )
    # Failure-only backend observation: keep the actual TE operation unchanged.
    import transformer_engine.pytorch.module.linear as te_linear

    original_gemm = te_linear.general_gemm
    fallback = None
    if os.environ.get("NVTE_ROCM_BF16_WGRAD", "0") == "1":
        from transformer_engine.pytorch.cpp_extensions import rocm_bf16_wgrad as fallback
        import transformer_engine_torch
        write({
            "kind": "te-wgrad-source-binding",
            "helper_sha256": hashlib.sha256(Path(fallback.__file__).read_bytes()).hexdigest(),
            "gemm_source_sha256": hashlib.sha256(Path(inspect.getsourcefile(original_gemm)).read_bytes()).hexdigest(),
            "extension_path": transformer_engine_torch.__file__,
            "extension_sha256": hashlib.sha256(Path(transformer_engine_torch.__file__).read_bytes()).hexdigest(),
            "requested_environment": {key: value for key, value in os.environ.items()
                                      if key.startswith("NVTE_ROCM_BF16_WGRAD") or key == "ROCBLAS_TENSILE_LIBPATH"},
            "initial_native_state": fallback.bf16_wgrad_state(),
        })

    def describe(value):
        if isinstance(value, torch.Tensor):
            return {
                "shape": list(value.shape),
                "dtype": str(value.dtype),
                "stride": list(value.stride()),
                "device": str(value.device),
            }
        if isinstance(value, (str, int, float, bool)) or value is None:
            return value
        return str(value)

    def observed_gemm(*args, **kwargs):
        try:
            return original_gemm(*args, **kwargs)
        except RuntimeError as exc:
            write(
                {
                    "kind": "te-gemm-failure",
                    "step": state["step"],
                    "error": str(exc),
                    "args": [describe(x) for x in args],
                    "kwargs": {key: describe(value) for key, value in kwargs.items()},
                }
            )
            raise

    te_linear.general_gemm = observed_gemm

    original_scale = DistributedDataParallel.scale_gradients

    @functools.wraps(original_scale)
    def observed_scale(self, scaling_factor):
        if state["step"] < 2:
            write({"kind": "actual-gradient-scaling", "step": state["step"],
                   "scaling_factor": float(scaling_factor),
                   "factor_dtype": str(getattr(scaling_factor, "dtype", type(scaling_factor))),
                   "grad_reduce_in_fp32": self.ddp_config.grad_reduce_in_fp32,
                   "average_in_collective": self.ddp_config.average_in_collective,
                   "calculate_per_token_loss": self.config.calculate_per_token_loss})
        return original_scale(self, scaling_factor)

    DistributedDataParallel.scale_gradients = observed_scale
    original_forward = GPTModel.forward
    signature = inspect.signature(original_forward)

    @functools.wraps(original_forward)
    def forward(self, *args, **kwargs):
        if state["step"] < 2:
            if not state.get("model_configuration_observed"):
                norms = {name: {"class": type(module).__name__, "eps": float(module.eps)}
                         for name, module in self.named_modules() if hasattr(module, "eps")
                         and ("norm" in name or "norm" in type(module).__name__.lower() or hasattr(module, "layer_norm_weight"))}
                if not norms or any(value["eps"] != 1e-6 for value in norms.values()):
                    raise RuntimeError("Native normalization differs from the released checkpoint control")
                write({"kind": "actual-native-model-configuration", "norm_modules": norms,
                       "parameter_dtypes": sorted({str(parameter.dtype) for parameter in self.parameters()}),
                       "layernorm_epsilon": self.config.layernorm_epsilon})
                state["model_configuration_observed"] = True
            bound = signature.bind(self, *args, **kwargs).arguments
            evidence = {}
            for key in ["input_ids", "position_ids", "labels"]:
                value = bound.get(key)
                evidence[key] = value.detach().cpu().tolist() if value is not None else None
            packed = bound.get("packed_seq_params")
            evidence["packed_seq_params_present"] = packed is not None
            mask = bound.get("attention_mask")
            evidence["attention_mask_shape"] = list(mask.shape) if mask is not None else None
            if packed is not None:
                evidence["boundaries"] = packed.cu_seqlens_q.detach().cpu().tolist()
                assert evidence["boundaries"] == [0, 512]
            write({"kind": "actual-model-input", "step": state["step"], **evidence})
        return original_forward(self, *args, **kwargs)

    GPTModel.forward = forward
    original_iter = MegatronPretrainingSampler.__iter__

    def sample(self):
        for ordinal, indices in enumerate(original_iter(self)):
            actual = [i % len(rows) for i in indices]
            expected = [(ordinal * 2 + self.data_parallel_rank) % len(rows)]
            assert actual == expected, (actual, expected)
            if state["step"] < 2:
                write(
                    {
                        "kind": "dataset-indices",
                        "ordinal": ordinal,
                        "step": ordinal // 4,
                        "indices": indices,
                        "row_indices": actual,
                    }
                )
            yield indices

    MegatronPretrainingSampler.__iter__ = sample

    def wrap_norm(original):
        def norm(self, *args, **kwargs):
            if state["step"] < 2:
                groups = [{"settings": {key: value for key, value in group.items() if key != "params"},
                           "parameter_count": len(group["params"]),
                           "parameter_dtypes": sorted({str(parameter.dtype) for parameter in group["params"]}),
                           "gradient_dtypes": sorted({str(parameter.grad.dtype) for parameter in group["params"] if parameter.grad is not None})}
                          for group in self.param_groups]
                write({"kind": "actual-optimizer-groups", "step": state["step"],
                       "wrapper": type(self).__name__,
                       "base_optimizer": type(getattr(self, "optimizer", self)).__module__ + "." + type(getattr(self, "optimizer", self)).__name__,
                       "groups": groups})
                shards = [
                    {
                        "ordinal": i,
                        "shape": list(param.shape),
                        "dtype": str(param.dtype),
                        "grad_dtype": str(param.grad.dtype),
                        "first16": param.grad.flatten()[:16].detach().cpu().tolist(),
                    }
                    for i, param in enumerate(self.get_parameters())
                    if param.grad is not None
                ][:8]
                write(
                    {
                        "kind": "pre-clip-gradient-shards",
                        "step": state["step"],
                        "optimizer": type(self).__name__,
                        "shards": shards,
                        "scope": "local optimizer shard samples, not reconstructed HF gradients",
                    }
                )
            value = original(self, *args, **kwargs)
            state["norm_records"] += 1
            entry = {
                "kind": "global-pre-clip-norm",
                "step": state["step"],
                "value": value,
                "optimizer": type(self).__name__,
            }
            if state["step"] < 2:
                write({**entry, "value": float(value)})
            else:
                state["pending_norm_records"].append(entry)
            return value

        return norm

    # The ordinary optimizer clip path computes its norm directly; chained
    # optimizers may call get_grad_norm instead. Observe both native routes.
    MegatronOptimizer.clip_grad_norm = wrap_norm(MegatronOptimizer.clip_grad_norm)
    MegatronOptimizer.get_grad_norm = wrap_norm(MegatronOptimizer.get_grad_norm)
    ChainedOptimizer.get_grad_norm = wrap_norm(ChainedOptimizer.get_grad_norm)
    original_pretrain = training_package.pretrain

    def observed_pretrain(*args, **kwargs):
        positional = list(args)
        actual_forward = positional[3] if len(positional) > 3 else kwargs["forward_step_func"]

        def observed_forward(*fargs, **fkwargs):
            output, loss_fn = actual_forward(*fargs, **fkwargs)

            def observed_loss(*largs, **lkwargs):
                if state["step"] < 2:
                    actual_mask = bound_loss_mask(loss_fn)
                    if actual_mask is None:
                        raise RuntimeError("Applied native loss has no loss mask")
                    write({"kind": "actual-applied-loss-mask", "step": state["step"],
                           "shape": list(actual_mask.shape), "dtype": str(actual_mask.dtype),
                           "mask": actual_mask.detach().cpu().tolist()})
                values = loss_fn(*largs, **lkwargs)
                if state["step"] < 2:
                    write(
                        {
                            "kind": "actual-native-loss",
                            "step": state["step"],
                            "supervised_tokens": int(values[1]),
                            "loss_sum": float(values[0].detach()),
                        }
                    )
                return values

            return output, observed_loss

        if len(positional) > 3:
            positional[3] = observed_forward
        else:
            kwargs["forward_step_func"] = observed_forward
        return original_pretrain(*positional, **kwargs)

    training_package.pretrain = observed_pretrain
    original_step = training.train_step

    @functools.wraps(original_step)
    def step(*args, **kwargs):
        torch.cuda.synchronize()
        if state["step"] >= 2:
            torch.cuda.reset_peak_memory_stats()
        before_norms = state["norm_records"]
        state["pending_norm_records"] = []
        start = time.monotonic()
        value = original_step(*args, **kwargs)
        torch.cuda.synchronize()
        elapsed = time.monotonic() - start
        for entry in state["pending_norm_records"]:
            write({**entry, "value": float(entry["value"]), "written_after_timer": True})
        assert state["norm_records"] > before_norms, "Pre-clip norm observation did not execute"
        write(
            {
                "kind": "step-complete",
                "step": state["step"],
                "elapsed_seconds": elapsed,
                "measured": state["step"] >= 2,
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                "native_result": value,
            }
        )
        state["step"] += 1
        return value

    training.train_step = step
    try:
        runpy.run_path(str(a.root / "megatron-native/pretrain_gpt.py"), run_name="__main__")
    finally:
        if fallback is not None:
            primary = sys.exception()
            try:
                write({"kind": "te-wgrad-final-state", "completed_steps": state["step"],
                       "native_state": fallback.bf16_wgrad_state()})
                fallback.close_bf16_wgrad()
                write({"kind": "te-wgrad-cleanup", "native_state": fallback.bf16_wgrad_state()})
            except Exception as exc:
                write({"kind": "te-wgrad-cleanup-error", "error": str(exc)})
                if primary is None:
                    raise
                primary.add_note(f"Additional native wgrad cleanup failure: {exc}")


if __name__ == "__main__":
    main()
