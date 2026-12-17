"""Prepare local GPU adapter bindings without torch, downloads or scheduler jobs."""
from __future__ import annotations

import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

import yaml

from prelude_hub.config import load_config
from prelude_hub.consumer import bind_prelude
from prelude_hub.errors import HubError
from prelude_hub.gpu_training import runtime_identity
from prelude_hub.identity import canonical_json, digest
from prelude_hub.pinned_files import verify_files
from prelude_hub.preparation import build_tokenizer
from prelude_hub.store import _file_metadata, _read_regular
from prelude_hub.wp3 import UPSTREAM_REVISION


def _need(condition, message):
    if not condition:
        raise HubError("GPU_CONFIGURE", message, hint="Use pinned local inputs and a new output directory; no downloads or site setup happen here.")


def _manifest(directory: Path) -> dict:
    _need(directory.is_dir() and not directory.is_symlink(), "Tokenizer must be a regular local directory.")
    result = {}
    for path in sorted(directory.rglob("*")):
        _need(not path.is_symlink(), "Tokenizer directories cannot contain symlinks.")
        if path.is_dir():
            continue
        entry = _file_metadata(path)
        _need(entry["size"] > 0, "Tokenizer files must be nonempty regular files.")
        result[path.relative_to(directory).as_posix()] = {"sha256": entry["sha256"], "bytes": entry["size"]}
    _need(bool(result), "Tokenizer directory is empty.")
    return result


def _command(argv: list[str], *, cwd: Path | None = None, env=None) -> str:
    try:
        return subprocess.run(argv, cwd=cwd, env=env, text=True, capture_output=True, check=True, timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError) as exc:
        raise HubError("GPU_CONFIGURE_PACKER", "Could not inspect the pinned local packer runtime.", argv[0],
                       "Provide its installed Python and clean source checkout; configuration never installs packages.") from exc


def _packer(python: Path, source: Path) -> tuple[dict, dict]:
    source = source.resolve()
    _need(_command(["git", "rev-parse", "HEAD"], cwd=source) == UPSTREAM_REVISION,
          "Packer source must match the qualified upstream revision.")
    _need(not _command(["git", "status", "--porcelain"], cwd=source), "Packer source must be clean.")
    code = ("import importlib.metadata,json,sys,training_data_packer; "
            "print(json.dumps({'python':sys.version,'module_file':training_data_packer.__file__,"
            "'packages':{d.metadata['Name'].lower():d.version for d in importlib.metadata.distributions()}}))")
    environment = {"PATH": os.defpath, "LANG": "C.UTF-8", "CUDA_VISIBLE_DEVICES": "", "ROCR_VISIBLE_DEVICES": "",
                   "HIP_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    runtime = json.loads(_command([str(python.absolute()), "-B", "-c", code], env=environment))
    _need(isinstance(runtime, dict) and set(runtime) == {"python", "module_file", "packages"}
          and isinstance(runtime["python"], str) and runtime["python"].startswith("3.14.")
          and isinstance(runtime["module_file"], str) and Path(runtime["module_file"]).resolve() == source / "training_data_packer/__init__.py"
          and isinstance(runtime["packages"], dict), "Packer Python must load the pinned source in its qualified Python 3.14 environment.")
    _need(not any(name in {"torch", "triton", "megatron-core"} or name.startswith(("nvidia-", "cuda-")) for name in runtime["packages"]),
          "Use the independent CPU packer environment.")
    del runtime["module_file"]
    runtime.update(upstream_revision=UPSTREAM_REVISION, lock_digest=_file_metadata(source / "uv.lock")["sha256"],
                   source_location_verified=True, producer_authenticated=False)
    return {"command": [str(python.absolute()), "-B", "-m", "training_data_packer.package"],
            "runtime_identity": digest(runtime)}, runtime


def configure(args) -> dict:
    output = args.output.absolute()
    _need(not output.exists() and not output.is_symlink(), "Output must be a new directory; existing bindings are never overwritten.")
    _need(bool(args.tokenizer) == bool(args.prelude_template), "Provide --tokenizer and --prelude-template together, or omit both for the reference tokenizer.")
    _need(bool(args.packer_python) == bool(args.packer_source), "Provide --packer-python and --packer-source together.")
    _need(isinstance(args.python, str) and re.fullmatch(r"[A-Za-z0-9_.-]+", args.python),
          "Use a bare worker executable such as python3; choose interpreter paths through the site environment.")
    runtime = load_config(args.model_runtime)
    identity = runtime_identity(runtime)
    _need("packages" in runtime, "Model runtime must pin exact worker torch, transformers and accelerate package versions.")
    if runtime["model"]["kind"] == "local_pretrained":
        runtime["model"]["path"] = str((args.model_runtime.resolve().parent / runtime["model"]["path"]).resolve())
        if args.verify_model_files:
            verify_files(Path(runtime["model"]["path"]), runtime["model"]["files"])
    if args.tokenizer:
        _need(not output.resolve().is_relative_to(args.tokenizer.resolve()), "Keep generated bindings outside the tokenizer input directory.")
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".gpu-configure-", dir=output.parent))
    try:
        if args.tokenizer:
            from transformers import AutoTokenizer
            tokenizer_path = args.tokenizer.absolute()
            manifest = _manifest(tokenizer_path)
            tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_path), local_files_only=True, trust_remote_code=False)
            template = _read_regular(args.prelude_template).decode("utf-8")
            bind_prelude(tokenizer, template)
            verify_files(tokenizer_path, manifest)
            (stage / "upstream-template.jinja").write_text(template)
            preparation = {"implementation": "prelude-consumer-preparation@1", "tokenizer": str(tokenizer_path),
                           "tokenizer_manifest": "tokenizer-manifest.json", "template": "upstream-template.jinja", "max_tokens": 1024}
            tokenizer_locator = str(tokenizer_path)
        else:
            tokenizer = build_tokenizer()
            tokenizer.save_pretrained(stage / "tokenizer")
            manifest = _manifest(stage / "tokenizer")
            preparation = {"implementation": "reference-gpu-preparation@1"}
            tokenizer_locator = "tokenizer"
        _need(runtime["model"]["kind"] != "synthetic_gpt2" or runtime["model"]["vocab_size"] >= len(tokenizer),
              "Synthetic model vocabulary is smaller than the actual tokenizer.")
        (stage / "effective-template.jinja").write_text(tokenizer.chat_template)
        (stage / "tokenizer-manifest.json").write_bytes(canonical_json(manifest))
        (stage / "runtime.yaml").write_text(yaml.safe_dump(runtime, sort_keys=False))
        adapters = {"schema_version": 1,
            "training": {"implementation": "transformers-single-gpu@1", "simulation": False,
                         "command": [args.python, "-m", "prelude_hub.gpu_worker", "train"], "runtime": "runtime.yaml"},
            "evaluation": {"implementation": "transformers-greedy-screen@1", "simulation": False,
                           "command": [args.python, "-m", "prelude_hub.gpu_worker", "evaluate"], "tokenizer": tokenizer_locator,
                           "tokenizer_manifest": "tokenizer-manifest.json", "template": "effective-template.jinja"},
            "preparation": preparation}
        if args.packer_python:
            adapters["packaging"], packer_runtime = _packer(args.packer_python, args.packer_source)
            (stage / "packer-runtime.json").write_bytes(canonical_json(packer_runtime))
        (stage / "adapters.yaml").write_text(yaml.safe_dump(adapters, sort_keys=False))
        worker_revision = digest(runtime["packages"])
        (stage / "runtime-revision.txt").write_text(worker_revision + "\n")
        result = {"schema_version": 1, "adapters": str(output / "adapters.yaml"), "runtime_revision": worker_revision,
                  "runtime_identity": digest(identity), "runtime_revision_basis": "declared_exact_worker_package_pins",
                  "model_files_reverified": bool(args.verify_model_files and runtime["model"]["kind"] == "local_pretrained"),
                  "tokenizer": digest(tokenizer.backend_tokenizer.to_str()), "template": digest(tokenizer.chat_template),
                  "tokenizer_files": manifest, "preparation": preparation["implementation"],
                  "controller_packages": {name: version(name) for name in ("transformers", "tokenizers")}}
        (stage / "configured.json").write_bytes(canonical_json(result))
        os.rename(stage, output)
        return result
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--output", type=Path, required=True, help="New directory for generated adapter bindings")
    result.add_argument("--model-runtime", type=Path, required=True, help="Pinned model/dtype/exact-worker-packages YAML")
    result.add_argument("--tokenizer", type=Path, help="Retained Prelude tokenizer directory; requires --prelude-template")
    result.add_argument("--prelude-template", type=Path, help="Pinned upstream template; the effective evaluation template is generated separately")
    result.add_argument("--python", default="python3", help="Bare worker executable resolved by site PATH/modules/container")
    result.add_argument("--packer-python", type=Path)
    result.add_argument("--packer-source", type=Path)
    result.add_argument("--verify-model-files", action="store_true", help="Stream and recheck base-weight bytes now; workers always recheck before use")
    return result


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        print(json.dumps(configure(args), indent=2))
    except (HubError, OSError, ValueError) as exc:
        error = exc.as_dict() if isinstance(exc, HubError) else {"code": "GPU_CONFIGURE_INPUT", "message": str(exc)}
        print(json.dumps({"ok": False, "error": error}))
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
