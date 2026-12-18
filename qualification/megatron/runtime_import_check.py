"""Report native Megatron/Bridge import readiness without running a model.

Run under the selected cluster container with the selected source directories
bound. Import success is not a GPU kernel or training qualification.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata
import json
from pathlib import Path
import sys


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--megatron", type=Path, required=True)
    parser.add_argument("--bridge", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    # The selected native sources must take precedence over image MCore.
    sys.path[:0] = [str(args.megatron.resolve()), str((args.bridge / "src").resolve())]
    result = {
        "scope": "Native imports only; no model execution or training",
        "python": sys.version,
        "packages": {},
        "imports": {},
        "source_files": {},
    }
    for name in [
        "torch",
        "transformers",
        "megatron-core",
        "transformer-engine",
        "flash-attn",
        "apex",
    ]:
        try:
            result["packages"][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result["packages"][name] = None
    for relative in [
        "pretrain_gpt.py",
        "megatron/core/tokenizers/text/libraries/sft_tokenizer.py",
        "megatron/training/datasets/packed_sft_dataset.py",
    ]:
        path = args.megatron / relative
        result["source_files"][relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    modules = [
        "torch",
        "transformer_engine.pytorch",
        "megatron.core",
        "megatron.training.datasets.packed_sft_dataset",
        "megatron.core.tokenizers.text.libraries.sft_tokenizer",
        "megatron.bridge.models.qwen.qwen3_bridge",
    ]
    for name in modules:
        try:
            module = importlib.import_module(name)
            result["imports"][name] = {"ok": True, "file": getattr(module, "__file__", None)}
        except Exception as error:
            result["imports"][name] = {"ok": False, "error": f"{type(error).__name__}: {error}"}
    result["team_te_recipe_imports_ready"] = all(item["ok"] for item in result["imports"].values())
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if result["team_te_recipe_imports_ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
