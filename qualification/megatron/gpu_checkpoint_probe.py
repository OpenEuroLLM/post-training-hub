"""Native Bridge checkpoint save/reload with exact HF export verification."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import gc
import traceback


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--megatron", type=Path, required=True)
    p.add_argument("--bridge", type=Path, required=True)
    p.add_argument("--hf-model", type=Path, required=True)
    p.add_argument("--load-existing", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    sys.path[:0] = [str(args.megatron), str(args.bridge / "src")]
    import torch
    from megatron.bridge import AutoBridge
    from verify_hf_roundtrip import compare

    if torch.cuda.device_count() != 1:
        raise ValueError("Exactly one allocated visible GCD required.")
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
    provider.initialize_model_parallel(seed=0)
    checkpoint = args.load_existing
    if checkpoint is None:
        models = provider.provide_distributed_model(wrap_with_ddp=False)
        print("saving native Megatron checkpoint", flush=True)
        checkpoint = args.output / "native"
        bridge.save_megatron_model(models, checkpoint)
        del models
        gc.collect()
        torch.cuda.empty_cache()
    print("reloading native Megatron checkpoint", flush=True)
    reloaded = bridge.load_megatron_model(
        checkpoint,
        mp_overrides={
            "tensor_model_parallel_size": 1,
            "pipeline_model_parallel_size": 1,
            "pipeline_dtype": torch.bfloat16,
            "params_dtype": torch.bfloat16,
        },
        wrap_with_ddp=False,
    )
    print("exporting reloaded weights to HF", flush=True)
    bridge.save_hf_pretrained(reloaded, args.output / "hf-reloaded", strict=True)
    result = compare(args.hf_model, args.output / "hf-reloaded")

    def file_hash(path):
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    result["probe_sha256"] = file_hash(Path(__file__))
    result["checkpoint_path"] = str(checkpoint.resolve())
    result["native_checkpoint_files"] = {
        str(path.relative_to(checkpoint)): {"sha256": file_hash(path), "bytes": path.stat().st_size}
        for path in sorted(checkpoint.rglob("*"))
        if path.is_file()
    }
    result["source_weight_shards"] = {
        path.name: file_hash(path) for path in sorted(args.hf_model.glob("*.safetensors"))
    }
    result["scope"] = (
        "native Megatron checkpoint save/reload and HF export; exact tensors/scientific config; no optimizer or forward parity claim"
    )
    (args.output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                "passed": result["passed"],
                "tensors": len(result["tensors"]),
                "config_differences": result["config_differences"],
            }
        ),
        flush=True,
    )
    torch.distributed.destroy_process_group()
    if not result["passed"]:
        raise ValueError("Native checkpoint readback differs from the identified source.")


if __name__ == "__main__":
    try:
        main()
    except BaseException as exc:
        if "--output" in sys.argv:
            out = Path(sys.argv[sys.argv.index("--output") + 1])
            if out.is_dir():
                (out / "failure.json").write_text(
                    json.dumps(
                        {
                            "exception": type(exc).__name__,
                            "message": str(exc),
                            "traceback": traceback.format_exc(),
                        },
                        indent=2,
                    )
                    + "\n"
                )
        raise
