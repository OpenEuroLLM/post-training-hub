"""Capture native role/provider observations inside the intended GPU runtime."""

import argparse
import json
import os
from pathlib import Path


def capture(role, provider_sha256, interface_sha256):
    # The sampler entrypoint makes this selection before importing vLLM/torch.
    if any(
        name.startswith("PRIME_RL_NATIVE_BF16_") or name == "PRIME_RL_PARITY_PLAN"
        for name in os.environ
    ):
        raise ValueError(
            "Use a fresh ordinary role process without inherited native/parity markers"
        )
    if role == "sampler":
        os.environ["VLLM_ROCM_USE_SKINNY_GEMM"] = "0"
    import torch
    from prime_rl.inference.shared_fa2 import compiled_provider_receipt
    from prime_rl.utils.attention_observer import runtime_pin

    torch.set_float32_matmul_precision("highest")
    return {
        "runtime": runtime_pin(),
        "provider": compiled_provider_receipt(provider_sha256, interface_sha256),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", required=True, choices=("trainer", "sampler"))
    parser.add_argument("--provider-sha256", required=True)
    parser.add_argument("--interface-sha256", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        raise FileExistsError("Use a fresh role receipt path")
    receipt = capture(args.role, args.provider_sha256, args.interface_sha256)
    with args.output.open("x") as stream:
        json.dump(receipt, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
