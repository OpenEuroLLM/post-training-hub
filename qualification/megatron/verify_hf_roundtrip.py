"""Compare every tensor in two HF safetensors checkpoints exactly on CPU."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def weight_map(directory: Path) -> dict[str, str]:
    from safetensors import safe_open

    index = directory / "model.safetensors.index.json"
    if index.is_file():
        return json.loads(index.read_text())["weight_map"]
    with safe_open(directory / "model.safetensors", framework="pt", device="cpu") as source:
        return dict.fromkeys(source.keys(), "model.safetensors")


def compare(source: Path, exported: Path) -> dict:
    import torch
    from safetensors import safe_open

    torch.set_num_threads(4)
    original, converted = weight_map(source), weight_map(exported)
    source_config = json.loads((source / "config.json").read_text())
    exported_config = json.loads((exported / "config.json").read_text())
    scientific_fields = [
        "model_type",
        "vocab_size",
        "hidden_size",
        "intermediate_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "hidden_act",
        "rms_norm_eps",
        "rope_theta",
        "rope_scaling",
        "rope_parameters",
        "max_position_embeddings",
        "tie_word_embeddings",
        "attention_bias",
        "attention_dropout",
        "sliding_window",
        "use_sliding_window",
    ]
    config_differences = {
        key: {"source": source_config.get(key), "exported": exported_config.get(key)}
        for key in scientific_fields
        if source_config.get(key) != exported_config.get(key)
    }
    source_dtype = source_config.get("dtype", source_config.get("torch_dtype"))
    exported_dtype = exported_config.get("dtype", exported_config.get("torch_dtype"))
    if source_dtype != exported_dtype:
        config_differences["dtype"] = {"source": source_dtype, "exported": exported_dtype}
    result = {
        "config_differences": config_differences,
        "scope": "exact serialized HF tensor roundtrip; no model-computation claim",
        "missing_keys": sorted(original.keys() - converted.keys()),
        "unexpected_keys": sorted(converted.keys() - original.keys()),
        "tensors": [],
    }
    for name in sorted(original.keys() & converted.keys()):
        with safe_open(source / original[name], framework="pt", device="cpu") as left:
            with safe_open(exported / converted[name], framework="pt", device="cpu") as right:
                a, b = left.get_tensor(name), right.get_tensor(name)
                result["tensors"].append(
                    {
                        "name": name,
                        "source_shape": list(a.shape),
                        "exported_shape": list(b.shape),
                        "source_dtype": str(a.dtype),
                        "exported_dtype": str(b.dtype),
                        "exact": a.dtype == b.dtype
                        and a.shape == b.shape
                        and torch.equal(
                            a.contiguous().reshape(-1).view(torch.uint8),
                            b.contiguous().reshape(-1).view(torch.uint8),
                        ),
                        "source_sha256": hashlib.sha256(
                            a.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
                        ).hexdigest(),
                        "exported_sha256": hashlib.sha256(
                            b.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
                        ).hexdigest(),
                    }
                )
    result["passed"] = (
        bool(result["tensors"])
        and not result["config_differences"]
        and not result["missing_keys"]
        and not result["unexpected_keys"]
        and all(x["exact"] for x in result["tensors"])
    )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--exported", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = compare(args.source, args.exported)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"passed": result["passed"], "tensors": len(result["tensors"])}))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
