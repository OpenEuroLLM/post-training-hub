"""Export one explicit native Megatron iteration using the pinned Bridge loader.

Run in a fresh process with exactly one allocated visible GPU. Frameworks own
checkpoint loading and conversion; this entrypoint only selects their inputs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


def export(args):
    sys.path[:0] = [str(args.megatron), str(args.bridge / "src")]
    import torch
    import megatron.core
    from megatron.bridge import AutoBridge
    from megatron.bridge.training import model_load_save

    if torch.cuda.device_count() != 1:
        raise ValueError("Exactly one allocated visible GPU is required for native readback.")
    origins = {
        "megatron_core": Path(megatron.core.__file__).resolve(),
        "bridge_loader": Path(model_load_save.__file__).resolve(),
    }
    for name, root in (("megatron_core", args.megatron), ("bridge_loader", args.bridge)):
        if not origins[name].is_relative_to(root.resolve()):
            raise ValueError(f"Unexpected {name} module origin: {origins[name]}")
    bridge = AutoBridge.from_hf_pretrained(
        args.hf_model, torch_dtype=torch.bfloat16, trust_remote_code=False
    )
    # AutoBridge.load_megatron_model chooses latest and omits model_type. Native
    # pretrain_gpt checkpoints require the lower-level loader with model_type=gpt.
    with model_load_save.temporary_distributed_context(backend="nccl"):
        models = model_load_save.load_megatron_model(
            str(args.checkpoint),
            model_type="gpt",
            skip_temp_dist_context=True,
            mp_overrides={
                "tensor_model_parallel_size": 1,
                "pipeline_model_parallel_size": 1,
                "context_parallel_size": 1,
                "params_dtype": torch.bfloat16,
                "pipeline_dtype": torch.bfloat16,
            },
        )
        bridge.save_hf_pretrained(models, args.output, strict=True)
    (args.output / "native-export.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "simulation": args.simulation,
                "checkpoint": str(args.checkpoint.resolve()),
                "module_origins": {name: str(path) for name, path in origins.items()},
            },
            indent=2,
        )
        + "\n"
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("megatron", "bridge", "hf-model", "checkpoint", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--simulation", action="store_true")
    args = parser.parse_args(argv)
    if args.output.exists():
        raise ValueError("Native export output must be new.")
    export(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
