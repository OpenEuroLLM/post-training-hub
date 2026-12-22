"""Reconstruct only the separately pinned native communication workers."""

from pathlib import Path
import os
import subprocess

from .errors import HubError
from .native_config_io import load_mapping
from .sft_execution import _file_pin, _need, _read, _write

ROOT = Path(__file__).with_name("integration_patches")
PIN = ROOT / "megatron-prelude-communication.json"


def verify_files(root, files):
    for name, expected in files.items():
        relative = Path(name)
        path = root / relative
        _need(not relative.is_absolute() and ".." not in relative.parts
              and path.resolve().is_relative_to(root.resolve())
              and not any(p.is_symlink() for p in (path, *path.parents) if p.is_relative_to(root)),
              "Unsafe retained communication input.", path)
        _need(_file_pin(path) == expected, "Retained communication input changed.", path)


def verify_preparation_files(root, expected):
    """Native inventory contract: confined Megatron links, excluding mutable run."""
    actual = {}
    for directory_name, directories, filenames in os.walk(root, followlinks=False):
        directory = Path(directory_name)
        if directory == root:
            directories[:] = [name for name in directories if name != "run"]
            filenames = [name for name in filenames if name not in {"run", "preparation.json"}]
        # os.walk lists directory symlinks in directories without traversing them.
        links = [name for name in directories if (directory / name).is_symlink()]
        for name in [*filenames, *links]:
            path = directory / name
            relative = path.relative_to(root)
            if path.is_symlink():
                try:
                    target = path.resolve(strict=True)
                except (OSError, RuntimeError) as exc:
                    raise HubError("SFT_EXECUTION", "Native source symlink cannot be resolved.", str(path)) from exc
                _need(relative.parts[0] == "megatron"
                      and target.is_relative_to(root / "megatron"),
                      "Only confined native-source symlinks are supported.", path)
                actual[relative.as_posix()] = {"symlink": os.readlink(path)}
            else:
                pin = _file_pin(path)
                actual[relative.as_posix()] = {**pin, "sha256": pin["sha256"][7:]}
    _need(actual == expected, "Native preparation inventory changed.", root)


def reconstruct(handoff, output):
    pins = load_mapping(PIN)
    patch = ROOT / pins["patch"]["name"]
    _need(_file_pin(patch) == {key: pins["patch"][key] for key in ("sha256", "bytes")},
          "Communication reconstruction patch changed.", patch)
    _write(output / "native-source.json", pins)
    _write(output / patch.name, _read(patch))
    source = output / "probe-source"
    workers = source / "workflows/components/workers"
    for name in pins["copied_from_handoff"]:
        original = handoff / "producer/workflows/components/workers" / name
        _need(_file_pin(original) == pins["files"][name], "Original native helper differs from the communication source pin.", name)
        _write(workers / name, _read(original))
    try:
        subprocess.run(["git", "apply", str(output / patch.name)], cwd=source,
                       check=True, capture_output=True,
                       env={**{key: value for key, value in os.environ.items() if not key.startswith("GIT_")},
                            "GIT_CEILING_DIRECTORIES": str(source.parent)})
    except subprocess.CalledProcessError as exc:
        _write(output / "source-reconstruction-error.json", {"argv": exc.cmd, "exit_code": exc.returncode,
               "stderr": (exc.stderr or b"").decode("utf-8", errors="replace")})
        raise HubError("COMMUNICATION_SOURCE", "Cannot reconstruct the pinned communication source.", str(source)) from exc
    verify_files(workers, pins["files"])
    _need({p.name for p in workers.iterdir()} == set(pins["files"]), "Unexpected communication source members.")
    return pins
