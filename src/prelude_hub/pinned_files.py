"""Bounded verification of pinned local files, independent of training and sites.

Legacy error identifiers are retained for compatibility with checkpoint readers.
"""
import hashlib
from pathlib import Path
import re
from .errors import HubError


def file_entry(path: Path) -> dict:
    checksum = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            checksum.update(chunk)
            size += len(chunk)
    return {"sha256": "sha256:" + checksum.hexdigest(), "bytes": size}


def _safe_name(name: str) -> bool:
    return (isinstance(name, str) and name not in {"", "."} and "\\" not in name
            and not Path(name).is_absolute() and ".." not in Path(name).parts and str(Path(name)) == name)


def verify_files(directory: Path, manifest: dict, *, exact: bool = True) -> None:
    """Verify a complete file set, streaming large tensors instead of buffering them."""
    root = Path(directory)
    if not root.is_dir() or root.is_symlink() or not isinstance(manifest, dict) or not manifest:
        raise HubError("GPU_CHECKPOINT_FILES", "A retained directory and nonempty file manifest are required.", str(root))
    for name, entry in manifest.items():
        if (not _safe_name(name) or not isinstance(entry, dict) or set(entry) != {"sha256", "bytes"}
                or not isinstance(entry["sha256"], str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", entry["sha256"])
                or type(entry["bytes"]) is not int or entry["bytes"] <= 0):
            raise HubError("GPU_CHECKPOINT_FILES", "Each retained file needs a safe name, SHA256 and positive byte count.", str(name))
        path = root / name
        if (not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(root.resolve())
                or any(parent.is_symlink() for parent in path.parents if parent != root and parent.is_relative_to(root))
                or file_entry(path) != entry):
            raise HubError("GPU_CHECKPOINT_DIGEST", "Retained file is missing, unsafe or differs from its content pin.", str(path))
    if exact and {p.relative_to(root).as_posix() for p in root.rglob("*") if not p.is_dir()} != set(manifest):
        raise HubError("GPU_CHECKPOINT_FILES", "The retained directory contains unlisted files.", str(root))


