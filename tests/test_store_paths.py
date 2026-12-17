"""Streaming checkpoint retention preserves the immutable bytes-store contract."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import time

import pytest

from prelude_hub import store as storage
from prelude_hub.errors import HubError
from prelude_hub.identity import bytes_digest
from prelude_hub.store import ArtifactStore, _file_metadata


@pytest.fixture
def store(tmp_path):
    return ArtifactStore(tmp_path / "artifacts")


@pytest.fixture
def source(tmp_path):
    path = tmp_path / "checkpoint.bin"
    path.write_bytes(b"bounded-checkpoint-fixture" * 100000)
    return path


def test_paths_and_bytes_have_identical_identity_and_files(store, source, tmp_path):
    empty = tmp_path / "empty"
    empty.touch()
    payload = {"producer": {"simulation": False}, "simulation": True}
    files = {"weights/model.bin": source, "empty": empty}
    identity = store.put_paths("checkpoint", payload, files)
    byte_store = ArtifactStore(tmp_path / "byte-store")
    assert byte_store.put("checkpoint", payload, {name: path.read_bytes() for name, path in files.items()}) == identity
    assert store.put_paths("checkpoint", payload, files) == identity
    assert store.read_file(identity, "weights/model.bin") == source.read_bytes()
    assert store.get(identity)["files"] == {
        "weights/model.bin": {"sha256": bytes_digest(source.read_bytes()), "size": source.stat().st_size},
        "empty": {"sha256": bytes_digest(b""), "size": 0},
    }
    assert store.put_paths("source", {}, {}) == store.put("source", {})
    source.write_bytes(b"new producer output")
    assert store.get(identity)["files"]["weights/model.bin"]["size"] > source.stat().st_size
    assert not list(store.objects.glob(".pending-*"))


def test_copy_and_get_hash_in_bounded_chunks(store, source, monkeypatch):
    sizes = []
    original = os.read
    def bounded(descriptor, size):
        assert 0 < size <= storage._COPY_CHUNK_BYTES
        sizes.append(size)
        return original(descriptor, size)
    original_read = storage._read_regular
    def only_manifest(path):
        assert path.name == "manifest.json", "get() must never load whole checkpoint payloads"
        return original_read(path)
    monkeypatch.setattr(storage.os, "read", bounded)
    monkeypatch.setattr(storage, "_read_regular", only_manifest)
    identity = store.put_paths("checkpoint", {}, {"weights": source})
    before = len(sizes)
    store.get(identity)
    assert len(sizes) > before > 2


@pytest.mark.parametrize("files", [None, [], {"weights": "path"}, {"weights": b"bytes"}, {1: Path("file")}])
def test_path_mapping_types_are_explicit(store, files):
    with pytest.raises(HubError, match="INVALID_FILE|INVALID_MANIFEST"):
        store.put_paths("checkpoint", {}, files)
    assert not list(store.objects.iterdir())


@pytest.mark.parametrize("name", ["../escape", "/absolute", "a//b", "manifest.json", "a\\b", ""])
def test_manifest_paths_cannot_escape_or_shadow(store, source, name):
    with pytest.raises(HubError, match="UNSAFE_PATH"):
        store.put_paths("checkpoint", {}, {name: source})
    assert not list(store.objects.iterdir())


@pytest.mark.parametrize("kind", ["file_link", "directory_link", "fifo", "directory", "missing"])
def test_sources_reject_links_pipes_directories_and_missing_files(store, source, tmp_path, kind):
    path = tmp_path / "untrusted"
    if kind == "file_link":
        path.symlink_to(source)
    elif kind == "directory_link":
        path.symlink_to(tmp_path, target_is_directory=True)
        path = path / source.name
    elif kind == "fifo":
        os.mkfifo(path)
    elif kind == "directory":
        path.mkdir()
    before = time.monotonic()
    with pytest.raises(HubError, match="UNSAFE_PATH|INVALID_FILE"):
        store.put_paths("checkpoint", {}, {"weights": path})
    assert time.monotonic() - before < 1
    assert not list(store.objects.iterdir())


@pytest.mark.parametrize("change", ["append", "replace", "truncate", "delete", "link"])
def test_source_mutations_during_copy_abort_without_publication(store, source, tmp_path, monkeypatch, change):
    original = os.read
    changed = []
    def mutate(descriptor, size):
        block = original(descriptor, size)
        if not changed:
            changed.append(True)
            if change == "append":
                with source.open("ab") as stream:
                    stream.write(b"unexpected growth")
            elif change == "replace":
                new = tmp_path / "new-checkpoint"
                new.write_bytes(source.read_bytes())
                os.replace(new, source)
            elif change == "truncate":
                source.write_bytes(b"truncated")
            elif change == "delete":
                source.unlink()
            else:
                other = tmp_path / "other-checkpoint"
                other.write_bytes(source.read_bytes())
                source.unlink()
                source.symlink_to(other)
        return block
    monkeypatch.setattr(storage.os, "read", mutate)
    with pytest.raises(HubError, match="FILE_CHANGED|INVALID_FILE"):
        store.put_paths("checkpoint", {}, {"weights": source})
    assert not list(store.objects.iterdir())


def test_streams_close_descriptors_on_validation_and_io_failure(tmp_path, source, monkeypatch):
    baseline = len(list(Path("/proc/self/fd").iterdir()))
    for _ in range(10):
        with pytest.raises(HubError, match="regular file"):
            _file_metadata(tmp_path)
    assert len(list(Path("/proc/self/fd").iterdir())) == baseline
    def failed_read(*args):
        raise OSError("storage failed during read")
    monkeypatch.setattr(storage.os, "read", failed_read)
    with pytest.raises(HubError, match="INVALID_FILE"):
        _file_metadata(source)
    assert len(list(Path("/proc/self/fd").iterdir())) == baseline


def test_stage_is_rehashed_and_corruption_cannot_publish(store, source, monkeypatch):
    original = storage._file_metadata
    def corrupt_stage(path, destination=None):
        metadata = original(path, destination)
        if destination is not None:
            destination.write_bytes(b"corrupt copy")
        return metadata
    monkeypatch.setattr(storage, "_file_metadata", corrupt_stage)
    with pytest.raises(HubError, match="Staged file differs"):
        store.put_paths("checkpoint", {}, {"weights": source})
    assert not list(store.objects.iterdir())


def test_atomic_failure_preserves_prior_artifact_and_cleans_stage(store, source, monkeypatch):
    prior = store.put_paths("checkpoint", {}, {"weights": source})
    previous = store.get(prior)
    source.write_bytes(b"next checkpoint")
    def interrupted(*args):
        raise OSError("interrupted atomic publication")
    monkeypatch.setattr(storage.os, "rename", interrupted)
    with pytest.raises(OSError, match="interrupted atomic"):
        store.put_paths("checkpoint", {}, {"weights": source})
    assert store.get(prior) == previous
    assert not list(store.objects.glob(".pending-*"))


def test_concurrent_path_publication_converges_and_cleans_stages(store, source):
    with ThreadPoolExecutor(max_workers=4) as pool:
        identities = list(pool.map(lambda _: store.put_paths("checkpoint", {}, {"nested/weights": source}), range(8)))
    assert len(set(identities)) == 1
    assert store.read_file(identities[0], "nested/weights") == source.read_bytes()
    assert not list(store.objects.glob(".pending-*"))


def test_existing_corruption_is_not_overwritten_by_streamed_copy(store, source):
    identity = store.put_paths("checkpoint", {}, {"weights": source})
    (store.path(identity) / "weights").write_bytes(b"corrupt existing")
    with pytest.raises(HubError, match="CORRUPT_ARTIFACT"):
        store.put_paths("checkpoint", {}, {"weights": source})
    assert (store.path(identity) / "weights").read_bytes() == b"corrupt existing"
    assert not list(store.objects.glob(".pending-*"))


def test_streamed_checkpoints_keep_qualification_and_ancestry_guards(store, source):
    parent = store.put("source", {"simulation": True})
    with pytest.raises(HubError, match="SIMULATION_LAUNDERING"):
        store.put_paths("checkpoint", {"inputs": [parent], "simulation": False}, {"weights": source})
    with pytest.raises(HubError, match="UNQUALIFIED_PRODUCER"):
        store.put_paths("checkpoint", {"simulation": False}, {"weights": source})
    identity = store.put_paths("checkpoint", {"inputs": [parent]}, {"weights": source})
    assert store.get(identity)["payload"]["simulation"] is True
    assert store.verify(identity) == sorted([identity, parent])
