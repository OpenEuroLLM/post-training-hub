"""Fault-injection checks for serialized HF weight and config verification."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import tempfile


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    import torch
    from safetensors.torch import save_file
    from verify_hf_roundtrip import compare

    results = {}
    with tempfile.TemporaryDirectory() as scratch:
        source, exported = Path(scratch) / "source", Path(scratch) / "exported"
        source.mkdir()
        exported.mkdir()
        config = {
            "model_type": "qwen3",
            "rms_norm_eps": 1e-6,
            "rope_theta": 20000000,
            "torch_dtype": "bfloat16",
        }
        weights = {
            "weight": torch.tensor([0.0, 1.0], dtype=torch.bfloat16),
            "scalar": torch.tensor(1.0, dtype=torch.bfloat16),
        }
        for directory in [source, exported]:
            (directory / "config.json").write_text(json.dumps(config))
            save_file(weights, directory / "model.safetensors")
        assert compare(source, exported)["passed"]
        results["exact_scalar_and_vector"] = True
        faults = {
            "changed_weight": {
                "weight": torch.tensor([0.0, 1.0078125], dtype=torch.bfloat16),
                "scalar": weights["scalar"],
            },
            "changed_dtype": {"weight": weights["weight"].float(), "scalar": weights["scalar"]},
            "missing_key": {"weight": weights["weight"]},
            "unexpected_key": {**weights, "extra": torch.tensor(1.0)},
            "negative_zero": {
                "weight": torch.tensor([-0.0, 1.0], dtype=torch.bfloat16),
                "scalar": weights["scalar"],
            },
        }
        for name, changed in faults.items():
            save_file(changed, exported / "model.safetensors")
            assert not compare(source, exported)["passed"], name
            results[name + "_rejected"] = True
        save_file(weights, exported / "model.safetensors")
        (exported / "config.json").write_text(json.dumps({**config, "rms_norm_eps": 1e-5}))
        assert not compare(source, exported)["passed"]
        results["epsilon_drift_rejected"] = True
        (exported / "config.json").write_text(json.dumps(config))
        (exported / "model.safetensors").unlink()
        for name, value in weights.items():
            save_file({name: value}, exported / f"{name}.safetensors")
        (exported / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {name: f"{name}.safetensors" for name in weights}})
        )
        assert compare(source, exported)["passed"]
        results["single_to_sharded_exact"] = True
    report = {
        "scope": "CPU serialized checkpoint verifier fault injection; no model execution",
        "passed": all(results.values()),
        "cases": results,
        "torch": torch.__version__,
        "probe_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "verifier_sha256": hashlib.sha256(
            Path(__file__).with_name("verify_hf_roundtrip.py").read_bytes()
        ).hexdigest(),
    }
    with args.output.open("x") as stream:
        stream.write(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
