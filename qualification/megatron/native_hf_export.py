"""Export one explicit native Megatron iteration using the pinned Bridge loader.

Run in a fresh process with exactly one allocated visible GPU. Frameworks own
checkpoint loading and conversion; this entrypoint only selects their inputs.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path
import sys

from trained_checkpoint_readback import file_hash, inventory


def tokenizer_inputs(loader, checkpoint):
    """Observe the same native args/config API used by Bridge's MLM loader."""
    from megatron.bridge.training.mlm_compat.arguments import _tokenizer_config_from_args

    _, native_args = loader.load_model_config(str(checkpoint))
    if native_args is None:
        raise ValueError("Expected native Megatron saved args for tokenizer identification.")
    config = _tokenizer_config_from_args(native_args)
    settings = json.loads(json.dumps(dataclasses.asdict(config), default=str))
    files = {}
    for name in ("tokenizer_model", "vocab_file", "merge_file"):
        value = getattr(config, name, None)
        if value is not None:
            path = Path(value).resolve(strict=True)
            files[name] = {
                "path": str(path),
                "files": inventory(path)
                if path.is_dir()
                else {path.name: {"sha256": file_hash(path), "bytes": path.stat().st_size}},
            }
    if not files:
        raise ValueError("Native tokenizer must have identified local assets.")
    return {"config": settings, "inputs": files}


def bind_embedding_sharing(loader, checkpoint, hf_model, bridge, models):
    """Supply Bridge's missing export metadata only after native/HF agreement.

    The pinned MLM loader puts sharing on GPTModel, but its TransformerConfig
    lacks the field read by Bridge's conversion task builder. This bridges that
    metadata gap; it never reties weights or changes the model's own setting.
    """
    from megatron.core.utils import unwrap_model

    saved_config, native_args = loader.load_model_config(str(checkpoint))
    untied = getattr(native_args, "untie_embeddings_and_output_weights", None)
    expected = json.loads((hf_model / "config.json").read_text()).get("tie_word_embeddings")
    bridge_expected = getattr(bridge.hf_pretrained.config, "tie_word_embeddings", None)
    if type(untied) is not bool or type(expected) is not bool or type(bridge_expected) is not bool:
        raise ValueError("Native checkpoint and HF embedding sharing must be explicit booleans.")
    if (not untied) is not expected or bridge_expected is not expected:
        raise ValueError("Native checkpoint and HF embedding sharing disagree.")
    field = "share_embeddings_and_output_weights"
    if hasattr(saved_config, field) and getattr(saved_config, field) is not expected:
        raise ValueError("Saved native config embedding sharing disagrees.")
    unwrapped = unwrap_model(models)
    if not isinstance(unwrapped, list) or not unwrapped:
        raise ValueError("Native loader must return a nonempty list of model chunks.")
    chunks = []
    for model in unwrapped:
        config = getattr(model, "config", None)
        if config is None or getattr(model, field, None) is not expected:
            raise ValueError("Loaded native model embedding sharing is missing or disagrees.")
        present = hasattr(config, field)
        if present and getattr(config, field) is not expected:
            raise ValueError("Loaded native config embedding sharing disagrees.")
        chunks.append({"model_shares_embeddings": expected, "config_field_was_present": present})
    # Validate every chunk before supplying any missing metadata.
    for model in unwrapped:
        if not hasattr(model.config, field):
            setattr(model.config, field, expected)
    return {
        "checkpoint_untie_embeddings_and_output_weights": untied,
        "hf_tie_word_embeddings": expected,
        "bridge_tie_word_embeddings": bridge_expected,
        "share_embeddings_and_output_weights": expected,
        "chunks": chunks,
        "scope": "Validated export metadata only; no weight tying or model-setting changes.",
    }


def export(args):
    sys.path[:0] = [str(args.megatron), str(args.bridge / "src")]
    import torch
    import megatron.core
    from megatron.bridge import AutoBridge
    from megatron.bridge.training import model_load_save

    if torch.cuda.device_count() != 1:
        raise ValueError("Exactly one allocated visible GPU is required for native readback.")
    torch_origin = Path(torch.__file__).resolve()
    shadowed = any(
        torch_origin.is_relative_to(root.resolve()) for root in (args.megatron, args.bridge)
    )
    if shadowed and not args.simulation:
        raise ValueError("Torch is shadowed by a native source tree; explicit simulation required.")
    runtime = {
        "torch_origin": str(torch_origin),
        "torch_version": torch.__version__,
        "hip": torch.version.hip,
        "cuda": torch.version.cuda,
        "device_name": torch.cuda.get_device_name(0),
        "source_shadowed_torch": shadowed,
    }
    if not args.simulation and not (runtime["hip"] or runtime["cuda"]):
        raise ValueError("Real export requires a GPU-enabled Torch runtime.")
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
        tokenizer = tokenizer_inputs(model_load_save, args.checkpoint)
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
        embedding_sharing = bind_embedding_sharing(
            model_load_save, args.checkpoint, args.hf_model, bridge, models
        )
        bridge.save_hf_pretrained(models, args.output, strict=True)
        if tokenizer_inputs(model_load_save, args.checkpoint) != tokenizer:
            raise ValueError("Native tokenizer inputs changed during export.")
    (args.output / "native-export.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "simulation": args.simulation,
                "checkpoint": str(args.checkpoint.resolve()),
                "module_origins": {name: str(path) for name, path in origins.items()},
                "runtime": runtime,
                "tokenizer": tokenizer,
                "embedding_sharing": embedding_sharing,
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
