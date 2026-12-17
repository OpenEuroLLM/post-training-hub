"""Bounded verification of pinned local files, independent of training and sites.

Legacy error identifiers are retained for compatibility with checkpoint readers.
"""
from pathlib import Path
import re
from .errors import HubError
from .store import _file_metadata


def file_entry(path: Path) -> dict:
    # Site paths may have symlinked ancestors; the file itself must be regular.
    return _entry(path.parent.resolve() / path.name)


def _entry(path: Path) -> dict:
    metadata = _file_metadata(path)
    return {"sha256": metadata["sha256"], "bytes": metadata["size"]}


def _safe_name(name: str) -> bool:
    return (isinstance(name, str) and name not in {"", "."} and "\\" not in name
            and not Path(name).is_absolute() and ".." not in Path(name).parts and str(Path(name)) == name)


def verify_files(directory: Path, manifest: dict, *, exact: bool = True) -> None:
    """Verify a complete file set, streaming large tensors instead of buffering them."""
    root = Path(directory)
    if not root.is_dir() or root.is_symlink() or not isinstance(manifest, dict) or not manifest:
        raise HubError("GPU_CHECKPOINT_FILES", "A retained directory and nonempty file manifest are required.", str(root))
    root = root.resolve()
    for name, entry in manifest.items():
        if (not _safe_name(name) or not isinstance(entry, dict) or set(entry) != {"sha256", "bytes"}
                or not isinstance(entry["sha256"], str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", entry["sha256"])
                or type(entry["bytes"]) is not int or entry["bytes"] <= 0):
            raise HubError("GPU_CHECKPOINT_FILES", "Each retained file needs a safe name, SHA256 and positive byte count.", str(name))
        path = root / name
        if (not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(root.resolve())
                or any(parent.is_symlink() for parent in path.parents if parent != root and parent.is_relative_to(root))):
            raise HubError("GPU_CHECKPOINT_DIGEST", "Retained file is missing, unsafe or differs from its content pin.", str(path))
        try:
            # The root is resolved; reject links introduced inside it even if
            # a writer swaps a directory after the preceding membership checks.
            actual = _entry(path)
        except HubError as exc:
            raise HubError("GPU_CHECKPOINT_DIGEST", "Retained file is missing, unsafe or differs from its content pin.", str(path)) from exc
        if actual != entry:
            raise HubError("GPU_CHECKPOINT_DIGEST", "Retained file is missing, unsafe or differs from its content pin.", str(path))
    if exact and {p.relative_to(root).as_posix() for p in root.rglob("*") if not p.is_dir()} != set(manifest):
        raise HubError("GPU_CHECKPOINT_FILES", "The retained directory contains unlisted files.", str(root))


