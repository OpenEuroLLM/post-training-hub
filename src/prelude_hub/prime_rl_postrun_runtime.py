"""Pinned, stateless container adapter for the native postrun owner commands.

The outer process owns fresh scratch directories and forwards scheduler bindings.
The inner bootstrap verifies the actual interpreter and owner source before the
native command runs. This module is deliberately usable with plain ``python -S``.
"""
import argparse
import hashlib
import importlib.machinery
import importlib.util
import json
import os
from pathlib import Path
import re
import runpy
import subprocess
import sys
import tomllib

_SELECTORS = ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL")
_CACHE_NAMES = {"HF_HOME": "huggingface", "XDG_CACHE_HOME": "xdg", "TORCH_HOME": "torch", "TORCH_EXTENSIONS_DIR": "torch-extensions",
                "TRITON_CACHE_DIR": "triton", "VLLM_CACHE_ROOT": "vllm", "MIOPEN_USER_DB_PATH": "miopen",
                "MIOPEN_CUSTOM_CACHE_DIR": "miopen", "AMD_COMGR_CACHE_DIR": "comgr", "UV_CACHE_DIR": "uv",
                "HF_HUB_CACHE": "huggingface/hub", "HUGGINGFACE_HUB_CACHE": "huggingface/hub", "HF_DATASETS_CACHE": "huggingface/datasets"}


def _need(condition, message):
    if not condition:
        raise ValueError("Native postrun runtime: " + message)


def _sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _save(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("audit", "readback", "evaluation"), required=True)
    parser.add_argument("--stage-directory", required=True)
    parser.add_argument("--interpreter", required=True)
    parser.add_argument("--interpreter-sha256", required=True)
    parser.add_argument("--inside", action="store_true")
    parser.add_argument("argv", nargs=argparse.REMAINDER)
    return parser


def deferred_interpreter(prefix, stage):
    """Identify only this known adapter's explicitly deferred container namespace."""
    scripts = [index for index, token in enumerate(prefix) if Path(token).name == Path(__file__).name]
    if not scripts:
        return None
    _need(len(scripts) == 1 and _sha(prefix[scripts[0]]) == _sha(__file__), "Use the pinned shipped runtime adapter.")
    args = _parser().parse_args(prefix[scripts[0] + 1:])
    _need(args.stage == stage and args.stage_directory == "{stage_directory}" and not args.inside,
          "Runtime stage and fresh stage-directory placeholder must match the assembled job.")
    _need(Path(args.interpreter).is_absolute() and re.fullmatch(r"(?:sha256:)?[0-9a-f]{64}", args.interpreter_sha256),
          "Declare an absolute container interpreter and its reviewed SHA256.")
    return args.interpreter


def _owned(path, manifest):
    path = Path(path).resolve()
    expected = manifest["pins"].get(str(path))
    for root, files in manifest["source_roots"].items():
        if path.is_relative_to(Path(root)):
            expected = files.get(path.relative_to(Path(root)).as_posix(), expected)
    _need(isinstance(expected, dict) and expected.get("sha256") == "sha256:" + _sha(path)
          and expected.get("bytes") == path.stat().st_size, "Executed runtime/source file lacks its exact retained pin: " + str(path))
    return {"path": str(path), "sha256": expected["sha256"], "bytes": expected["bytes"]}


def _split(stage, argv):
    if stage == "evaluation":
        candidates = [index for index in range(len(argv) - 2) if argv[index:index + 3] == ["-m", "oellm.posttrain_retention", "evaluate"]]
    else:
        suffix = "/scripts/parity_diagnostics/" + ("checkpoint_audit/audit_tensors.py" if stage == "audit" else "sampler_readback.py")
        candidates = [index for index, token in enumerate(argv) if token.endswith(suffix)]
    _need(len(candidates) == 1, "Exactly one native owner command must follow the runtime prefix.")
    return argv[:candidates[0]], argv[candidates[0]:]


def _runtime_files(prefix, interpreter, manifest, stage_directory):
    _need(prefix and Path(prefix[0]).is_absolute(), "Runtime command needs an explicit executable.")
    _owned(prefix[0], manifest)
    tail = prefix[:-1] if prefix[-1:] == ["-B"] else prefix
    _need(tail[-1:] == [interpreter], "Runtime prefix must end at the declared Python interpreter, optionally followed by -B.")
    for token in prefix:
        assignment = token.lstrip("-").split("=", 1)[0]
        _need(not (assignment in _SELECTORS or assignment.startswith(("SLURM_", "APPTAINERENV_", "SINGULARITYENV_"))),
              "Runtime argv cannot replace inherited scheduler/device bindings.")
        if token != interpreter and Path(token).is_absolute() and Path(token).is_file():
            _owned(token, manifest)
    for index, token in enumerate(prefix):
        if "=" not in token and Path(token).name == "env":
            cursor = index + 1
            while cursor < len(prefix) and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*=.*", prefix[cursor]):
                cursor += 1
            _need(cursor < len(prefix) and Path(prefix[cursor]).is_absolute(),
                  "The env wrapper supports explicit NAME=value arguments followed by an absolute executable; no env options or shell text.")
    binds = []
    if Path(prefix[0]).name in {"apptainer", "singularity"}:
        _need(prefix[1:2] == ["exec"], "Use the container exec command.")
        index = 2
        while index < len(prefix) and prefix[index].startswith("--"):
            option, equal, value = prefix[index].partition("=")
            if option in {"--cleanenv", "--rocm", "--nv"}:
                _need(not equal, "Flag does not take a value: " + option)
            else:
                _need(option in {"--overlay", "--pwd", "--bind", "--home"}, "Unsupported container option: " + option)
                if not equal:
                    index += 1
                    _need(index < len(prefix), "Missing container option value.")
                    value = prefix[index]
                if option == "--overlay":
                    overlay, separator, mode = value.partition(":")
                    _need(separator and mode == "ro" and Path(overlay).is_absolute(), "Use a pinned absolute read-only overlay.")
                    _owned(overlay, manifest)
                elif option in {"--bind", "--home"}:
                    for binding in value.split(","):
                        paths = binding.split(":")
                        _need(1 <= len(paths) <= 3 and all(Path(path).is_absolute() for path in paths[:2]), "Use absolute container bind paths.")
                        binds.append((Path(paths[1] if len(paths) > 1 else paths[0]), Path(paths[0])))
            index += 1
        _need(index < len(prefix) and Path(prefix[index]).is_absolute(), "Container image needs an explicit absolute path.")
        _owned(prefix[index], manifest)
    _cache_assignments(prefix, stage_directory, binds)
    fresh = Path(stage_directory) / "runtime"
    defaults = [*[key + "=" + str(fresh / "cache" / name) for key, name in _CACHE_NAMES.items()],
                "HOME=" + str(fresh / "home"), "TMPDIR=" + str(fresh / "tmp")]
    _cache_assignments(defaults, stage_directory, binds)


def _cache_assignments(prefix, stage_directory, binds):
    directory = Path(stage_directory) / "runtime"
    for token in prefix:
        key, equal, value = token.partition("=")
        if equal and key in {*_CACHE_NAMES, "HOME", "TMPDIR", "VLLM_RPC_BASE_PATH"}:
            _need(Path(value).is_absolute(), "Cache/home/tmp overrides must use explicit absolute paths.")
            if key == "UV_CACHE_DIR" and "--offline" in prefix:
                continue  # Explicit shared dependency cache; this is not an immutable-cache claim.
            path = Path(value)
            for target, source in sorted(binds, key=lambda pair: len(str(pair[0])), reverse=True):
                if path.is_relative_to(target):
                    path = source / path.relative_to(target)
                    break
            expected = directory / ("home" if key == "HOME" else "tmp" if key in {"TMPDIR", "VLLM_RPC_BASE_PATH"} else "cache")
            _need(path.resolve().is_relative_to(expected.resolve()), "Runtime cache/home/tmp override escapes this fresh stage: " + key)


def _environment(stage, directory, inherited, simulation):
    assigned = inherited.get("SLURM_STEP_GPUS", "")
    selectors = {key: inherited[key] for key in _SELECTORS if key in inherited}
    scheduled = inherited.get("SLURM_JOB_ID") is not None
    _need(scheduled or simulation is True, "Real runtime execution needs a scheduler-owned step.")
    if scheduled:
        _need(inherited["SLURM_JOB_ID"].isdigit() and inherited.get("SLURM_STEP_ID", "").isdigit(), "Invalid scheduler identity.")
        _need(len([value for value in assigned.split(",") if value]) == (0 if stage == "audit" else 1),
              "Audit uses zero GPUs; readback and evaluation require one assigned GPU.")
        _need(stage == "audit" or any(selectors.values()), "GPU stage lacks inherited scheduler visibility.")
    for key in inherited:
        _need(not any(key == prefix + name for prefix in ("APPTAINERENV_", "SINGULARITYENV_") for name in (*_SELECTORS, "SLURM_JOB_ID", "SLURM_STEP_ID")),
              "Preconfigured container variables cannot replace scheduler visibility.")
    environment = dict(inherited)
    dynamic = {key: value for key, value in inherited.items() if key.startswith("SLURM_") or key in _SELECTORS}
    if stage == "audit":
        dynamic.update({key: "" for key in _SELECTORS})
    dynamic.update({key: str(directory / "cache" / name) for key, name in _CACHE_NAMES.items()})
    dynamic.update(HOME=str(directory / "home"), TMPDIR=str(directory / "tmp"), PYTHONDONTWRITEBYTECODE="1", HUB_POSTRUN_INPUTS_SHA256=inherited["HUB_POSTRUN_INPUTS_SHA256"])
    environment.update(dynamic)
    for key, value in dynamic.items():
        for prefix in ("APPTAINERENV_", "SINGULARITYENV_"):
            environment[prefix + key] = value
    return environment, {"scheduler": {key: value for key, value in dynamic.items() if key.startswith("SLURM_")},
                         "inherited_selectors": selectors, "forwarded_selectors": {key: dynamic.get(key) for key in _SELECTORS},
                         "device_identity_verified": False}


def verify_import_chain(chain, manifest):
    _need(isinstance(chain, dict) and chain, "Retain the actual owner import chain.")
    for record in chain.values():
        if "namespace" in record:
            _need(set(record) == {"namespace"} and record["namespace"], "Retain complete namespace package paths.")
            for value in record["namespace"]:
                path = Path(value).resolve()
                _need(path.is_dir() and any(path.is_relative_to(Path(root)) for root in manifest["source_roots"]),
                      "Namespace package path lies outside the completely pinned source roots.")
        else:
            _need(_owned(record["path"], manifest) == record, "Package source differs from its retained import origin.")


def _module_origin(name, manifest):
    search, chain, spec = None, {}, None
    for index, part in enumerate(name.split(".")):
        fullname = ".".join(name.split(".")[:index + 1])
        spec = importlib.machinery.PathFinder.find_spec(part, search)
        _need(spec is not None, "Native module is unavailable: " + fullname)
        search = list(spec.submodule_search_locations) if spec.submodule_search_locations is not None else None
        chain[fullname] = _owned(spec.origin, manifest) if spec.origin is not None else {"namespace": search}
    verify_import_chain(chain, manifest)
    _need(spec.origin is not None, "Native owner needs a regular source module: " + name)
    actual = importlib.util.find_spec(name)
    _need(actual is not None and actual.origin == spec.origin, "Package initialization changed the selected native owner module.")
    return spec.origin, chain


def _inside(args, owner, manifest, directory):
    interpreter = Path(sys.executable).resolve()
    _need(_sha(interpreter) == args.interpreter_sha256.removeprefix("sha256:")
          and interpreter == Path(args.interpreter).resolve(), "Actual container interpreter differs from the reviewed pin.")
    launch = json.loads((directory / "launch.json").read_text())
    binding = launch["binding"]
    _need(all(os.environ.get(key) == value for key, value in binding["forwarded_selectors"].items())
          and all(os.environ.get(key) == value for key, value in binding["scheduler"].items()),
          "Container runtime changed an inherited scheduler/device binding.")
    origins = {}
    if args.stage == "evaluation":
        origin, chain = _module_origin("oellm.posttrain_retention", manifest)
        origins["oellm.posttrain_retention"] = _owned(origin, manifest)
    else:
        origins["script"] = _owned(owner[0], manifest)
        sys.path.insert(0, str(Path(owner[0]).parent))
        name = "prime_rl.utils.sampler_readback" if args.stage == "readback" else "inspect_optimizer"
        origin, chain = _module_origin(name, manifest)
        origins[name] = _owned(origin, manifest)
    configured = {}
    if args.stage == "readback":
        config = Path(owner[owner.index("--config") + 1])
        _owned(config, manifest)
        configured = {key: value for key, value in tomllib.loads(config.read_text()).get("env_vars", {}).items() if key in _SELECTORS}
        if "ROCR_VISIBLE_DEVICES" in configured:
            _need(configured["ROCR_VISIBLE_DEVICES"] == os.environ.get("ROCR_VISIBLE_DEVICES"),
                  "Native configuration cannot replace the scheduler's physical ROCr visibility mask.")
    _save(directory / "runtime.json", {"simulation": manifest["simulation"], "interpreter": str(interpreter), "declared_interpreter": args.interpreter, "interpreter_sha256": _sha(interpreter),
         "owner_origins": origins, "import_chain": chain, "cache_environment": {key: os.environ.get(key) for key in (*_CACHE_NAMES, "HOME", "TMPDIR", "VLLM_RPC_BASE_PATH")}, "inherited_selectors": {key: os.environ[key] for key in _SELECTORS if key in os.environ},
         "native_configured_selectors": configured, "device_identity_verified": False})
    if args.stage == "evaluation":
        sys.argv = owner[1:]
        runpy.run_module("oellm.posttrain_retention", run_name="__main__", alter_sys=True)
    else:
        sys.argv = owner
        runpy.run_path(owner[0], run_name="__main__")
    return 0


def execute(args):
    stage = Path(args.stage_directory).resolve()
    _need((args.inside or stage == Path.cwd().resolve()) and stage.name == args.stage and stage.parent.name == "execution", "Run within the fresh assembled stage directory.")
    inputs = stage.parent.parent / "inputs.json"
    _need(os.environ.get("HUB_POSTRUN_INPUTS_SHA256") == "sha256:" + _sha(inputs), "Generated runtime input manifest changed.")
    manifest = json.loads(inputs.read_text())
    directory = stage / "runtime"
    argv = args.argv[1:] if args.argv[:1] == ["--"] else args.argv
    if args.inside:
        return _inside(args, argv, manifest, directory)
    runtime, owner = _split(args.stage, argv)
    _runtime_files(runtime, args.interpreter, manifest, stage)
    directory.mkdir()
    for name in ("home", "cache", "tmp"):
        (directory / name).mkdir()
    environment, binding = _environment(args.stage, directory, os.environ, manifest["simulation"])
    bootstrap = [str(Path(__file__).resolve()), "--inside", "--stage", args.stage, "--stage-directory", str(stage),
                 "--interpreter", args.interpreter, "--interpreter-sha256", args.interpreter_sha256, "--", *owner]
    argv = [*runtime, *bootstrap]
    _save(directory / "launch.json", {"argv": argv, "binding": binding, "simulation": manifest["simulation"]})
    completed = subprocess.run(argv, env=environment, check=False)
    _save(directory / "exit.json", {"exit_code": completed.returncode, "simulation": manifest["simulation"]})
    return completed.returncode


def main(argv=None):
    args = _parser().parse_args(argv)
    try:
        return execute(args)
    except (OSError, ValueError, KeyError, IndexError) as exc:
        print(str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
