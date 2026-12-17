"""Verified filesystem repository with atomic artifact and decision publication.

The unit of work is one immutable directory rename. Recommendation updates use
a short POSIX lock and compare-and-swap; long jobs never hold a repository lock.
"""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
import fcntl
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import tempfile
import time
from uuid import uuid4
from typing import Iterator

from .errors import HubError
from .identity import bytes_digest, canonical_json, digest
from .verification import verified_files


def _safe_name(name: str) -> str:
    path = PurePosixPath(name)
    if (
        not name
        or path.is_absolute()
        or ".." in path.parts
        or "\\" in name
        or str(path) != name
        or name == "manifest.json"
    ):
        raise HubError("UNSAFE_PATH", "Artifact file must be a normalized relative path.", name)
    return name


def _sync(directory: Path) -> None:
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def _read_regular(path: Path) -> bytes:
    # NONBLOCK avoids waiting on a named pipe, NOFOLLOW closes the final-path
    # symlink race, and fstat checks the opened object rather than a prior path.
    descriptor = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise HubError("UNSAFE_PATH", "Evidence must be a regular file.", str(path))
        with os.fdopen(descriptor, "rb", closefd=False) as stream:
            return stream.read()
    finally:
        os.close(descriptor)


_COPY_CHUNK_BYTES = 1024 * 1024


@contextmanager
def _regular_descriptor(path: Path) -> Iterator[int]:
    """Open every path component without following links, including parent links."""
    path = path.absolute()
    directory = os.open(path.anchor, os.O_RDONLY | os.O_DIRECTORY)
    try:
        for component in path.parts[1:-1]:
            child = os.open(component, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory)
            os.close(directory)
            directory = child
        descriptor = os.open(path.name, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW, dir_fd=directory)
    finally:
        os.close(directory)
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise HubError("UNSAFE_PATH", "Evidence must be a regular file.", str(path))
        yield descriptor
    finally:
        os.close(descriptor)


def _file_metadata(path: Path, destination: Path | None = None) -> dict:
    """Hash and optionally copy a stable regular file with bounded memory."""
    started_ns = time.time_ns()
    try:
        with _regular_descriptor(path) as descriptor:
            before = os.fstat(descriptor)
            fields = ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")
            signature = tuple(getattr(before, key) for key in fields)
            cache = verified_files() if destination is None else None
            key = path.absolute()
            cached = cache.get(key) if cache is not None else None
            if cached is not None and cached[0] == signature:
                metadata = dict(cached[1])
                size = metadata["size"]
            else:
                hasher, size = hashlib.sha256(), 0
                if destination is not None:
                    destination.parent.mkdir(parents=True, exist_ok=True)
                with destination.open("xb") if destination is not None else nullcontext() as output:
                    while chunk := os.read(descriptor, _COPY_CHUNK_BYTES):
                        hasher.update(chunk)
                        size += len(chunk)
                        if size > before.st_size:
                            break
                        if output is not None:
                            output.write(chunk)
                    if output is not None:
                        output.flush()
                        os.fsync(output.fileno())
                metadata = {"sha256": "sha256:" + hasher.hexdigest(), "size": size}
            after = os.fstat(descriptor)
            retained = path.stat(follow_symlinks=False)
            if (any(getattr(before, key) != getattr(after, key) or getattr(before, key) != getattr(retained, key) for key in fields)
                    or size != before.st_size):
                raise HubError("FILE_CHANGED", "File changed during copying or verification.", str(path),
                               "Finish writing the source checkpoint before retrying publication.")
            # Coarse timestamps can hide a same-size rewrite in the same clock
            # tick. Never retain hashes from the recent-write window (2 seconds).
            if cache is not None and max(before.st_mtime_ns, before.st_ctime_ns) < started_ns - 2_000_000_000:
                cache[key] = (signature, dict(metadata))
            return metadata
    except OSError as exc:
        raise HubError("INVALID_FILE", "Could not read or retain a regular file without following links.", str(path),
                       "Use a completed regular file and check source/destination permissions and storage.") from exc


class ArtifactStore:
    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()
        self.objects = self.root / "objects"
        self.objects.mkdir(parents=True, exist_ok=True)

    def path(self, artifact_id: str) -> Path:
        if not isinstance(artifact_id, str) or not re.fullmatch(
            r"sha256:[0-9a-f]{64}", artifact_id
        ):
            raise HubError("INVALID_ID", "Expected a full sha256 artifact ID.", str(artifact_id))
        return self.objects / artifact_id[7:]

    def _payload(self, kind: str, payload: dict, files: dict | None) -> dict:
        if (
            not isinstance(kind, str)
            or not kind
            or not isinstance(payload, dict)
            or not isinstance(payload.get("inputs", []), list)
            or ("simulation" in payload and type(payload["simulation"]) is not bool)
            or (files is not None and not isinstance(files, dict))
        ):
            raise HubError(
                "INVALID_MANIFEST", "Artifact kind, payload, inputs or files have invalid types."
            )
        parents = [self.get(parent) for parent in payload.get("inputs", [])]
        tainted = any(parent["payload"].get("simulation", True) for parent in parents)
        if tainted and payload.get("simulation") is False:
            raise HubError(
                "SIMULATION_LAUNDERING", "A descendant cannot remove its inputs' simulation status."
            )
        if tainted or "simulation" not in payload:
            payload = {**payload, "simulation": True}
        if (
            kind in {"checkpoint", "evaluation", "comparison", "run"}
            and payload.get("simulation") is False
        ):
            raise HubError(
                "UNQUALIFIED_PRODUCER",
                "No real execution producer is qualified in this CPU reference store.",
                kind,
                "Retain external evidence as an unverified diagnostic until its adapter is qualified.",
            )
        return payload

    def put(self, kind: str, payload: dict, files: dict[str, bytes] | None = None) -> str:
        payload = self._payload(kind, payload, files)
        files = files or {}
        entries = {}
        for name, data in files.items():
            if not isinstance(name, str) or not isinstance(data, bytes):
                raise HubError("INVALID_FILE", "Files map relative path strings to bytes.")
            _safe_name(name)
            entries[name] = {"sha256": bytes_digest(data), "size": len(data)}
        manifest = {"schema_version": 1, "kind": kind, "payload": payload, "files": entries}
        artifact_id = digest(manifest)
        target = self.path(artifact_id)
        if target.exists():
            self.get(artifact_id)
            return artifact_id
        stage = Path(tempfile.mkdtemp(prefix=".pending-", dir=self.objects))
        try:
            for name, data in files.items():
                _write(stage / name, data)
            self._publish(stage, manifest, artifact_id)
        finally:
            if stage.exists():
                shutil.rmtree(stage)
        return artifact_id

    def put_paths(self, kind: str, payload: dict, files: dict[str, Path]) -> str:
        """Retain completed files without loading checkpoint weights into memory.

        Bytes and paths produce exactly the same content identity. Files are
        copied into an isolated stage, checked for concurrent source changes,
        re-hashed from that stage, and published with the usual atomic rename.
        """
        payload = self._payload(kind, payload, files)
        if files is None:
            raise HubError("INVALID_FILE", "Files must map relative path strings to Path objects.")
        for name, path in files.items():
            if not isinstance(name, str) or not isinstance(path, Path):
                raise HubError("INVALID_FILE", "Files must map relative path strings to Path objects.")
            _safe_name(name)
        stage = Path(tempfile.mkdtemp(prefix=".pending-", dir=self.objects))
        try:
            entries = {name: _file_metadata(path, stage / name) for name, path in files.items()}
            for name, expected in entries.items():
                if _file_metadata(stage / name) != expected:
                    raise HubError("CORRUPT_ARTIFACT", "Staged file differs from the copied source.", name)
            manifest = {"schema_version": 1, "kind": kind, "payload": payload, "files": entries}
            artifact_id = digest(manifest)
            if self.path(artifact_id).exists():
                self.get(artifact_id)
            else:
                self._publish(stage, manifest, artifact_id)
            return artifact_id
        finally:
            if stage.exists():
                shutil.rmtree(stage)

    def _publish(self, stage: Path, manifest: dict, artifact_id: str) -> None:
        _write(stage / "manifest.json", canonical_json(manifest))
        for directory in sorted((p for p in stage.rglob("*") if p.is_dir()), reverse=True):
            _sync(directory)
        _sync(stage)
        target = self.path(artifact_id)
        try:
            os.rename(stage, target)
        except OSError:
            if not target.is_dir():
                raise
            self.get(artifact_id)
        _sync(self.objects)

    def get(self, artifact_id: str, *, verify_files: bool = True) -> dict:
        directory = self.path(artifact_id)
        try:
            if directory.is_symlink() or (directory / "manifest.json").is_symlink():
                raise HubError("UNSAFE_PATH", "Artifact paths cannot be symlinks.", artifact_id)
            manifest = json.loads(_read_regular(directory / "manifest.json"))
        except (OSError, ValueError) as exc:
            raise HubError(
                "MISSING_ARTIFACT",
                "Artifact manifest is missing or invalid.",
                artifact_id,
                "Restore the exact artifact from retained storage; do not reconstruct evidence.",
            ) from exc
        if digest(manifest) != artifact_id:
            raise HubError(
                "CORRUPT_ARTIFACT", "Manifest hash differs from its identity.", artifact_id
            )
        if (
            not isinstance(manifest, dict)
            or set(manifest) != {"schema_version", "kind", "payload", "files"}
            or type(manifest["schema_version"]) is not int
            or manifest["schema_version"] != 1
            or not isinstance(manifest["files"], dict)
            or not isinstance(manifest["payload"], dict)
            or not isinstance(manifest["kind"], str)
            or not manifest["kind"]
            or (
                "simulation" in manifest["payload"]
                and type(manifest["payload"]["simulation"]) is not bool
            )
            or not isinstance(manifest["payload"].get("inputs", []), list)
        ):
            raise HubError("INVALID_MANIFEST", "Unsupported artifact manifest schema.", artifact_id)
        if manifest["kind"] in {"checkpoint", "evaluation", "comparison", "run"} and manifest["payload"].get("simulation") is False:
            raise HubError("UNQUALIFIED_PRODUCER", "A real execution artifact has no qualified producer in this CPU reference.",
                           artifact_id, "Import it as an unverified diagnostic until the producing adapter is qualified.")
        if not verify_files:
            return manifest
        found = set()
        for path in directory.rglob("*"):
            if path.is_symlink() or not (path.is_file() or path.is_dir()):
                raise HubError("UNSAFE_PATH", "Artifact paths must be regular files or directories, never links or devices.", str(path))
            if path.is_file():
                found.add(path.relative_to(directory).as_posix())
        expected = {"manifest.json", *manifest["files"]}
        if found != expected:
            raise HubError(
                "INCOMPLETE_ARTIFACT",
                "Listed files differ from retained files.",
                artifact_id,
                f"Missing: {sorted(expected - found)}; unexpected: {sorted(found - expected)}",
            )
        for name, metadata in manifest["files"].items():
            _safe_name(name)
            if metadata != _file_metadata(directory / name):
                raise HubError("CORRUPT_ARTIFACT", "File size or hash mismatch.", name)
        return manifest

    def read_file(self, artifact_id: str, name: str, *, max_bytes: int | None = None) -> bytes:
        if max_bytes is not None and (type(max_bytes) is not int or max_bytes < 1):
            raise HubError("FILE_READ_LIMIT", "The file read limit must be a positive integer.")
        manifest = self.get(artifact_id)
        if name not in manifest["files"]:
            raise HubError("UNLISTED_FILE", "Readers may only load manifest-listed files.", name)
        path = self.path(artifact_id) / name
        if max_bytes is None:
            data = _read_regular(path)
        else:
            hint = "Inspect the file inventory; retain large or binary files for their consuming adapter."
            if manifest["files"][name]["size"] > max_bytes:
                raise HubError("FILE_TOO_LARGE", f"File exceeds the {max_bytes}-byte inspection limit.", name, hint)
            try:
                with _regular_descriptor(path) as descriptor:
                    if os.fstat(descriptor).st_size > max_bytes:
                        raise HubError("FILE_TOO_LARGE", f"File exceeds the {max_bytes}-byte inspection limit.", name, hint)
                    with os.fdopen(descriptor, "rb", closefd=False) as stream:
                        data = stream.read(max_bytes + 1)
            except OSError as exc:
                raise HubError("INVALID_FILE", "Retained file became unreadable or unsafe during inspection.", name,
                               "Restore the exact retained file and retry.") from exc
            if len(data) > max_bytes:
                raise HubError("FILE_TOO_LARGE", f"File exceeds the {max_bytes}-byte inspection limit.", name, hint)
        if manifest["files"][name] != {"sha256": bytes_digest(data), "size": len(data)}:
            raise HubError("CORRUPT_ARTIFACT", "File changed during read.", name)
        return data

    def verify(self, artifact_id: str) -> list[str]:
        visited: set[str] = set()
        active: set[str] = set()

        def visit(current: str) -> None:
            if current in active:
                raise HubError("LINEAGE_CYCLE", "Artifact inputs contain a cycle.", current)
            if current in visited:
                return
            active.add(current)
            manifest = self.get(current)
            for parent in manifest["payload"].get("inputs", []):
                visit(parent)
            active.remove(current)
            visited.add(current)

        visit(artifact_id)
        return sorted(visited)

    def list(self, kind: str | None = None) -> list[dict]:
        result = []
        for path in sorted(self.objects.iterdir()):
            if path.name.startswith("."):
                continue
            artifact_id = "sha256:" + path.name
            try:
                manifest = self.get(artifact_id, verify_files=False)
            except HubError as exc:
                if kind is None:
                    result.append(
                        {"id": artifact_id, "kind": "corrupt", "payload": {"error": exc.as_dict()}}
                    )
                continue
            if kind is None or manifest["kind"] == kind:
                result.append({"id": artifact_id, **manifest})
        return result

    @contextmanager
    def transaction(self) -> Iterator[None]:
        with (self.root / ".decisions.lock").open("a") as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(stream, fcntl.LOCK_UN)

    def recommendation(self, scope: str) -> dict | None:
        path = self.root / "recommendations" / (digest(scope)[7:] + ".json")
        if not path.exists():
            return None
        pointer = json.loads(_read_regular(path))
        return {"decision_id": pointer["id"], **self.get(pointer["id"])["payload"]}

    def decide(
        self,
        scope: str,
        target: str,
        evidence: list[str],
        rationale: str,
        *,
        expected: str | None = None,
        action: str = "promote",
    ) -> str:
        if (
            not scope
            or not rationale.strip()
            or action not in {"promote", "retain", "defer", "supersede"}
        ):
            raise HubError(
                "INVALID_DECISION", "Supply scope, rationale and a supported decision action."
            )
        target_manifest = self.get(target)
        if not evidence:
            raise HubError("MISSING_EVIDENCE", "A recommendation requires comparison evidence.")
        if target_manifest["payload"].get("simulation", True) and not scope.startswith("simulation/"):
            raise HubError("SIMULATION_ONLY", "Simulated or unverified builds require a simulation/ scope.", scope)
        for item in evidence:
            result = self.get(item)
            if result["kind"] != "comparison" or not result["payload"].get("eligible"):
                raise HubError(
                    "INELIGIBLE_EVIDENCE", "Recommendation needs an eligible comparison.", item
                )
            candidates = result["payload"].get("candidates", [])
            if (result["payload"].get("schema_version") == 2 and target_manifest["kind"] == "selection"
                    and "data_build" not in result["payload"].get("realized_changes", {})):
                raise HubError("AMBIGUOUS_DECISION_TARGET", "Both arms share this data build; choose the winning lock or checkpoint.", target)
            if (target not in result["payload"].get("data_builds", [])
                    and not any(target in (c["lock"], c["checkpoint"]) for c in candidates)):
                raise HubError(
                    "UNRELATED_EVIDENCE", "Comparison does not assess the proposed build, lock or checkpoint.", item
                )
            if result["payload"].get("simulation") and not scope.startswith("simulation/"):
                raise HubError(
                    "SIMULATION_ONLY", "Simulated evidence requires a simulation/ scope.", scope
                )
        with self.transaction():
            previous = self.recommendation(scope)
            current = previous["decision_id"] if previous else None
            if current != expected:
                raise HubError(
                    "STALE_RECOMMENDATION",
                    "Another user updated this recommendation.",
                    scope,
                    "Inspect the local_proposal from hub recommendation; use that ID for recommend --expected. The Git record ID is for decision export --expected.",
                )
            selected = (
                target if action in {"promote", "supersede"} else (previous or {}).get("target")
            )
            decision = {
                "scope": scope,
                "target": selected,
                "candidate": target,
                "evidence": evidence,
                "rationale": rationale,
                "action": action,
                "previous": current,
                "inputs": [target, *evidence, *([current] if current else [])],
            }
            candidate_arm = None
            if target_manifest["kind"] in {"lock", "checkpoint"}:
                choices = [c for ref in evidence for c in self.get(ref)["payload"].get("candidates", [])
                           if target in (c["lock"], c["checkpoint"])]
                candidate_arm = choices[0]
            selected_arm = candidate_arm if action in {"promote", "supersede"} else (previous or {}).get("selected_arm")
            if candidate_arm is not None or selected_arm is not None:
                decision.update(schema_version=2, candidate_arm=candidate_arm, selected_arm=selected_arm)
            decision_id = self.put("decision", decision)
            directory = self.root / "recommendations"
            directory.mkdir(exist_ok=True)
            temporary = directory / (decision_id[7:] + "." + uuid4().hex + ".pending")
            try:
                _write(temporary, canonical_json({"id": decision_id}))
                os.replace(temporary, directory / (digest(scope)[7:] + ".json"))
            finally:
                temporary.unlink(missing_ok=True)
            _sync(directory)
            return decision_id
