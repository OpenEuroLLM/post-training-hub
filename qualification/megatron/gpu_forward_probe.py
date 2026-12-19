"""Single-GCD immutable-weight HF/Megatron forward diagnostic; allocation only.

Native Bridge owns conversion and model execution. Exact serialized tensor checks
and forward differences answer separate questions; neither qualifies throughput.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
        return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--megatron", type=Path, required=True)
    parser.add_argument("--bridge", type=Path, required=True)
    parser.add_argument("--hf-model", type=Path, required=True)
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--row-count", type=int, default=6)
    parser.add_argument("--activation-trace", action="store_true",
                        help="Retain baseline activation tensors; no extra forward passes or kernel changes.")
    args = parser.parse_args()
    if args.row_count < 6:
        parser.error("--row-count must cover all six authored conversation cases")
    sys.path[:0] = [str(args.megatron.resolve()), str((args.bridge / "src").resolve())]
    import torch
    import transformers

    if sys.flags.optimize:
        raise RuntimeError("Assertions must remain enabled for this qualification probe.")
    from safetensors import safe_open
    from safetensors.torch import save_file
    from transformers import AutoModelForCausalLM
    from megatron.bridge import AutoBridge
    from verify_hf_roundtrip import weight_map
    from activation_trace import activation_trace

    if os.environ.get("WORLD_SIZE") != "1" or torch.cuda.device_count() != 1:
        raise RuntimeError("Launch with torchrun, exactly one process and allocated visible GCD.")
    args.output.mkdir(parents=True, exist_ok=False)
    trace_output = args.output / "activation-traces" if args.activation_trace else None
    rows = [json.loads(line) for line in args.rows.read_text().splitlines()][: args.row_count]
    if len(rows) != args.row_count or len({r["source_case"] for r in rows}) != 6:
        raise ValueError("Requested frozen rows must cover all six conversation cases.")
    source_map = weight_map(args.hf_model)
    for name, shard in source_map.items():
        with safe_open(args.hf_model / shard, framework="pt", device="cpu") as checkpoint:
            if checkpoint.get_slice(name).get_dtype() != "BF16":
                raise ValueError(f"The exact BF16 control cannot cast source tensor {name}.")
    started = time.monotonic()
    result = {
        "scope": "single-GCD conversion and forward diagnostic; no update or throughput",
        "numerical_parity_qualified": False,
        "script_sha256": file_hash(Path(__file__)),
        "rows_sha256": file_hash(args.rows),
        "model_config_sha256": file_hash(args.hf_model / "config.json"),
        "source_weight_shards": {
            name: file_hash(args.hf_model / name) for name in sorted(set(source_map.values()))
        },
        "environment": {
            k: v
            for k, v in os.environ.items()
            if k.startswith(("NVTE_", "ROCR_", "HIP_", "CUDA_", "NCCL_", "SLURM_"))
        },
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "scored_tokens": sum(sum(r["loss_mask"]) for r in rows),
        "torch_hip": torch.version.hip,
        "conversion": [],
        "forwards": [],
        "native_checkpoint_readback_executed": False,
        "activation_trace": bool(args.activation_trace),
    }

    def record(stage):
        result["stage"] = stage
        result["elapsed_seconds"] = time.monotonic() - started
        (args.output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        print(stage, flush=True)

    def inputs(row):
        length = len(row["tokens"]) - 1
        if row["cu_seqlens"] != [0, length] or row["cu_seqlens_padded"] != [0, length]:
            raise ValueError("Only one explicit conversation span per row is supported.")
        ids = torch.tensor([row["tokens"][:-1]], device="cuda", dtype=torch.long)
        targets = torch.tensor([row["tokens"][1:]], device="cuda", dtype=torch.long)
        mask = torch.tensor([row["loss_mask"][1:]], device="cuda", dtype=torch.bool)
        if row["loss_mask"][0] or row["loss_mask"][-1] or not mask.any():
            raise ValueError("Frozen row violates masked shift-slot/nonempty objective contract.")
        labels = ids.clone()
        labels[~torch.tensor([row["loss_mask"][:-1]], device="cuda", dtype=torch.bool)] = -100
        positions = torch.arange(ids.shape[1], device="cuda")[None, :]
        return ids, targets, mask, labels, positions

    def selected(logits, targets, mask):
        if logits.shape[-1] != 262145:
            raise ValueError(f"Unexpected physical softmax vocabulary: {logits.shape[-1]}")
        values = logits[mask].float()
        labels = targets[mask]
        logp = values.log_softmax(-1).gather(-1, labels[:, None]).squeeze(-1)
        if not torch.isfinite(values).all() or not torch.isfinite(logp).all():
            raise ValueError("Nonfinite scored logits or log probabilities.")
        return values.cpu(), logp.cpu()

    record("immutable-inputs-identified")
    hf = (
        AutoModelForCausalLM.from_pretrained(
            args.hf_model, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        .cuda()
        .eval()
    )
    assert (
        hf.get_input_embeddings().weight.shape
        == hf.get_output_embeddings().weight.shape
        == (262145, hf.config.hidden_size)
    )
    assert all(param.dtype == torch.bfloat16 for param in hf.parameters())
    result["hf_attention_implementation"] = hf.config._attn_implementation
    result["hf_norm_modules"] = {
        name: float(module.variance_epsilon)
        for name, module in hf.named_modules()
        if hasattr(module, "variance_epsilon")
    }
    assert len(result["hf_norm_modules"]) == 4 * hf.config.num_hidden_layers + 1
    assert set(result["hf_norm_modules"].values()) == {1e-6}
    hf_results = []
    with torch.no_grad():
        for index, row in enumerate(rows):
            ids, targets, mask, labels, positions = inputs(row)
            with activation_trace(trace_output, "hf", hf, row, index):
                out = hf(input_ids=ids, position_ids=positions, labels=labels, use_cache=False)
            values, logp = selected(out.logits, targets, mask)
            hf_results.append((values, logp, float(out.loss)))
            torch.save(
                {"logits": values, "logp": logp, "model_loss": float(out.loss)},
                args.output / f"hf-row-{index:02d}.pt",
            )
            record(f"hf-forward-{index}")
    result["hf_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
    del hf, out
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    bridge = AutoBridge.from_hf_pretrained(
        args.hf_model, torch_dtype=torch.bfloat16, trust_remote_code=False
    )
    provider = bridge.to_megatron_provider(load_weights=True)
    provider.tensor_model_parallel_size = provider.pipeline_model_parallel_size = (
        provider.context_parallel_size
    ) = 1
    provider.params_dtype = provider.pipeline_dtype = torch.bfloat16
    provider.bf16 = True
    provider.should_pad_vocab = False
    provider.make_vocab_size_divisible_by = 1
    provider.finalize()
    assert provider.layernorm_epsilon == 1e-6 and provider.rotary_base == 20000000
    result["native_attention_backend_config"] = str(provider.attention_backend)
    provider.initialize_model_parallel(seed=0)
    models = provider.provide_distributed_model(wrap_with_ddp=False)
    assert len(models) == 1
    native = models[0].eval()
    assert all(param.dtype == torch.bfloat16 for param in native.parameters())
    embeddings = {
        name: list(value.shape)
        for name, value in native.named_parameters()
        if name.endswith(("word_embeddings.weight", "output_layer.weight"))
    }
    assert len(embeddings) == 2 and all(shape[0] == 262145 for shape in embeddings.values())
    result["physical_vocab_weights"] = embeddings
    result["native_norm_modules"] = {
        name: {"class": type(module).__name__, "eps": float(module.eps)}
        for name, module in native.named_modules()
        if hasattr(module, "eps")
        and (
            "norm" in name
            or "norm" in type(module).__name__.lower()
            or hasattr(module, "layer_norm_weight")
        )
    }
    assert result["native_norm_modules"] and all(
        v["eps"] == 1e-6 for v in result["native_norm_modules"].values()
    )
    record("native-model-loaded-and-runtime-assertions-passed")
    converted_dir = args.output / "hf-converted-tensors"
    converted_dir.mkdir()
    converted_map = {}
    for index, (name, value) in enumerate(
        bridge.export_hf_weights(models, cpu=True, show_progress=False)
    ):
        if name not in source_map or name in converted_map:
            raise ValueError(f"Unexpected or repeated converted tensor: {name}")
        with safe_open(
            args.hf_model / source_map[name], framework="pt", device="cpu"
        ) as checkpoint:
            original = checkpoint.get_tensor(name)
        same = (
            value.dtype == original.dtype
            and value.shape == original.shape
            and torch.equal(
                value.cpu().contiguous().reshape(-1).view(torch.uint8),
                original.contiguous().reshape(-1).view(torch.uint8),
            )
        )
        filename = f"tensor-{index:04d}.safetensors"
        save_file({name: value.contiguous().cpu()}, converted_dir / filename)
        with safe_open(converted_dir / filename, framework="pt", device="cpu") as saved:
            reloaded = saved.get_tensor(name)
            serialized_exact = (
                reloaded.dtype == original.dtype
                and reloaded.shape == original.shape
                and torch.equal(
                    reloaded.contiguous().reshape(-1).view(torch.uint8),
                    original.contiguous().reshape(-1).view(torch.uint8),
                )
            )
        converted_map[name] = filename
        result["conversion"].append(
            {
                "name": name,
                "source_shape": list(original.shape),
                "exported_shape": list(value.shape),
                "source_dtype": str(original.dtype),
                "exported_dtype": str(value.dtype),
                "exact": same,
                "serialized_exact": serialized_exact,
                "source_sha256": hashlib.sha256(
                    original.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
                ).hexdigest(),
                "exported_file_sha256": file_hash(converted_dir / filename),
            }
        )
        if not same or not serialized_exact:
            record("conversion-failed")
            raise ValueError(f"Conversion changed on-disk {name}.")
    assert set(converted_map) == set(source_map)
    (converted_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": converted_map}, indent=2) + "\n"
    )
    record("exact-conversion-and-hf-tensor-disk-readback-passed")
    with torch.no_grad():
        for index, row in enumerate(rows):
            ids, targets, mask, labels, positions = inputs(row)
            with activation_trace(trace_output, "megatron", native, row, index):
                logits = native(input_ids=ids, position_ids=positions, attention_mask=None)
            values, logp = selected(logits, targets, mask)
            with activation_trace(trace_output, "megatron", native, row, index, "loss"):
                native_losses = native(
                    input_ids=ids, position_ids=positions, attention_mask=None, labels=targets
                )
            assert native_losses.shape == mask.shape
            native_loss = float((native_losses.float() * mask).sum() / mask.sum())
            hf_values, hf_logp, hf_loss = hf_results[index]
            delta = (logp - hf_logp).abs()
            torch.save(
                {
                    "hf_logits": hf_values,
                    "megatron_logits": values,
                    "hf_logp": hf_logp,
                    "megatron_logp": logp,
                    "scored_positions": mask.cpu(),
                    "targets": targets.cpu(),
                },
                args.output / f"row-{index:02d}.pt",
            )
            result["forwards"].append(
                {
                    "id": row["id"],
                    "supervised_tokens": int(mask.sum()),
                    "hf_model_loss": hf_loss,
                    "hf_loss_from_logits": float(-hf_logp.mean()),
                    "native_model_loss": native_loss,
                    "native_loss_from_logits": float(-logp.mean()),
                    "mean_abs_logp_delta": float(delta.mean()),
                    "max_abs_logp_delta": float(delta.max()),
                    "max_abs_logit_delta": float((values - hf_values).abs().max()),
                }
            )
            record(f"native-forward-{index}")
    result["native_attention_modules"] = {
        name: {
            "class": type(module).__name__,
            **{
                k: str(getattr(module, k))
                for k in (
                    "attention_backend",
                    "use_flash_attention",
                    "use_fused_attention",
                    "use_unfused_attention",
                    "backend",
                )
                if hasattr(module, k)
            },
        }
        for name, module in native.named_modules()
        if "DotProductAttention" in type(module).__name__
    }
    result["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
    if trace_output is not None:
        result["activation_trace_manifests"] = {
            str(path.relative_to(args.output)): file_hash(path)
            for path in sorted(trace_output.glob("*/manifest.json"))
        }
        if len(result["activation_trace_manifests"]) != len(rows) * 3:
            raise ValueError("Each row needs HF logits, native logits and native loss activation traces.")
    result["completed"] = True
    record("forward-diagnostic-complete")
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    try:
        main()
    except BaseException as exc:
        if "--output" in sys.argv:
            output = Path(sys.argv[sys.argv.index("--output") + 1])
            if output.is_dir():
                (output / "failure.json").write_text(
                    json.dumps(
                        {
                            "completed": False,
                            "exception": type(exc).__name__,
                            "message": str(exc),
                            "traceback": traceback.format_exc(),
                        },
                        indent=2,
                    )
                    + "\n"
                )
        raise
