"""Slurm-owned live logs; finalized evidence is separate from process completion."""

import hashlib
import os
from pathlib import Path
import stat

from .errors import HubError


def _need(condition, message):
    if not condition:
        raise HubError("execution_logs", message, "execution.logs")


def owned_path(root, value):
    """Allow the trusted root alias, but no symlink within its owned subtree."""
    _need(isinstance(value, (str, Path)) and bool(str(value)), "Supply an explicit owned path.")
    root = Path(root).resolve()
    _need(
        not any(c in str(value) for c in ("%", "\n", "\x00")),
        "Owned paths cannot contain scheduler substitutions or control characters.",
    )
    raw = Path(value).absolute()
    target = raw.resolve()
    _need(
        target != root and target.is_relative_to(root), "Path must be inside the site's work_root."
    )
    current = raw
    while current.resolve() != root:
        _need(not current.is_symlink(), "Owned paths cannot traverse symlinks.")
        current = current.parent
    return target


def fresh_directory(root, value):
    path = owned_path(root, value)
    _need(
        path.parent.is_dir() and not path.exists(), "Use a fresh directory with an existing parent."
    )
    try:
        path.mkdir()
    except OSError as exc:
        raise HubError(
            "execution_logs", "Could not reserve the fresh owned directory.", str(path)
        ) from exc
    return path


def log_paths(directory):
    return {
        "directory": str(directory),
        "stdout_pattern": str(directory / "stdout-%N-%t.log"),
        "stderr_pattern": str(directory / "stderr-%N-%t.log"),
        "finalized": False,
    }


def validate_log_arguments(metadata, argv):
    """Bind retained log attribution to the actual submitted Slurm arguments."""
    _need(
        isinstance(metadata, dict)
        and all(isinstance(metadata.get(key), str) for key in ("stdout_pattern", "stderr_pattern"))
        and isinstance(argv, list)
        and all(isinstance(arg, str) for arg in argv),
        "Retain log patterns and the executed Slurm arguments.",
    )
    _need(
        [arg for arg in argv if arg.startswith(("--output=", "--error="))]
        == ["--output=" + metadata["stdout_pattern"], "--error=" + metadata["stderr_pattern"]],
        "Log metadata differs from the executed Slurm arguments.",
    )


def retain_logs(root, metadata, step):
    """Called only after terminal scheduler validation; never follows log links."""
    _need(
        isinstance(metadata, dict) and isinstance(metadata.get("directory"), str),
        "Invalid log metadata.",
    )
    directory = owned_path(root, metadata["directory"])
    _need(
        metadata == log_paths(directory) and directory.is_dir(),
        "Log paths differ from the submitted directory.",
    )
    nodes = step.get("nodes", [{"node_id": 0, "node_name": step["node_list"]}])
    expected = {
        f"{channel}-{node['node_name']}-{node['node_id']}.log"
        for node in nodes
        for channel in ("stdout", "stderr")
    }
    actual = {path.name for path in directory.iterdir()}
    _need(actual <= expected, "Unlisted files appeared in the worker log directory.")
    files = {}
    for name in sorted(actual):
        path = directory / name
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        try:
            before = os.fstat(descriptor)
            _need(stat.S_ISREG(before.st_mode), "Worker logs must be regular files.")
            digest, count, tail = hashlib.sha256(), 0, b""
            while chunk := os.read(descriptor, 1024 * 1024):
                digest.update(chunk)
                count += len(chunk)
                tail = (tail + chunk)[-8192:]
            after = os.fstat(descriptor)
            current = path.lstat()

            def stamp(value):
                return (
                    value.st_dev,
                    value.st_ino,
                    value.st_size,
                    value.st_mtime_ns,
                    value.st_ctime_ns,
                )

            _need(
                stamp(before) == stamp(after) == stamp(current) and count == before.st_size,
                "Worker log changed while finalizing; retain it and retry observation.",
            )
            files[name] = {
                "bytes": count,
                "sha256": "sha256:" + digest.hexdigest(),
                "tail": tail.decode("utf-8", errors="replace"),
            }
        finally:
            os.close(descriptor)
    return {
        "directory": str(directory),
        "finalized": True,
        "complete": actual == expected,
        "missing": sorted(expected - actual),
        "files": files,
    }
