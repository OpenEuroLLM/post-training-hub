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
    from megatron.core.optimizer.optimizer import MegatronOptimizer, ChainedOptimizer
    import megatron.training as training_package
    from megatron.training.datasets.data_samplers import MegatronPretrainingSampler

    state = {"step": 0, "norm_records": 0}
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

    original_forward = GPTModel.forward
    signature = inspect.signature(original_forward)

    @functools.wraps(original_forward)
    def forward(self, *args, **kwargs):
        if state["step"] < 2:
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
            write(
                {
                    "kind": "global-pre-clip-norm",
                    "step": state["step"],
                    "value": float(value),
                    "optimizer": type(self).__name__,
                }
            )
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
        start = time.monotonic()
        value = original_step(*args, **kwargs)
        torch.cuda.synchronize()
        assert state["norm_records"] > before_norms, "Pre-clip norm observation did not execute"
        write(
            {
                "kind": "step-complete",
                "step": state["step"],
                "elapsed_seconds": time.monotonic() - start,
                "measured": state["step"] >= 2,
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                "native_result": value,
            }
        )
        state["step"] += 1
        return value

    training.train_step = step
    runpy.run_path(str(a.root / "megatron-native/pretrain_gpt.py"), run_name="__main__")


if __name__ == "__main__":
    main()
