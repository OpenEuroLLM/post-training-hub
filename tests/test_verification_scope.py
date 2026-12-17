"""Digest reuse never substitutes for current bytes, paths or native semantics."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
import os
from threading import Barrier, get_ident
from uuid import uuid4

import pytest

from prelude_hub import store as storage
from prelude_hub.errors import HubError
from prelude_hub.pinned_files import file_entry, verify_files
from prelude_hub.reporting import build_report
from prelude_hub.store import ArtifactStore, _file_metadata
from prelude_hub.verification import verification_operation, verification_scope, verified_files
from test_gpu_service import campaign as campaign


@pytest.fixture
def report_campaign(campaign, monkeypatch):
    # The adapter fixture deliberately fabricates execution. Add the explicit
    # reporting fields at that same producer boundary; no validator is bypassed.
    import test_gpu_service
    original = test_gpu_service.fake_execution

    def execution(site, inputs):
        return {**original(site, inputs), "job_id": str(uuid4()), "backend": "fixture",
                "started_at": "2026-01-01T00:00:00+00:00", "finished_at": "2026-01-01T00:00:01+00:00",
                "resource_enforcement": "fixture", "resources": {"cpus": 1, "gpus": 1, "memory_mb": 1}}

    monkeypatch.setattr(test_gpu_service, "fake_execution", execution)
    return campaign


@pytest.fixture
def retained(tmp_path):
    store = ArtifactStore(tmp_path / "state")
    artifact = store.put("fixture", {}, {"native/weights": b"original tensor bytes"})
    return store, artifact, store.path(artifact) / "native/weights"


@pytest.fixture
def reads(monkeypatch):
    counts = Counter()
    original = os.read

    def counted(descriptor, size):
        path = os.readlink(f"/proc/self/fd/{descriptor}")
        data = original(descriptor, size)
        counts[(get_ident(), path)] += len(data)
        return data

    monkeypatch.setattr(storage.os, "read", counted)
    return counts


def test_nested_validators_hash_each_file_once_then_start_fresh(retained, reads):
    store, artifact, path = retained
    native = {"weights": file_entry(path)}
    reads.clear()
    with verification_scope():
        store.get(artifact)
        with verification_scope():
            verify_files(path.parent, native)
            metadata = _file_metadata(path)
            metadata["sha256"] = "caller mutation must not poison the cache"
        store.get(artifact)
        assert reads[(get_ident(), str(path))] == path.stat().st_size
    assert verified_files() is None
    with verification_scope():
        store.get(artifact)
    assert reads[(get_ident(), str(path))] == 2 * path.stat().st_size
    store.get(artifact)
    store.get(artifact)
    assert reads[(get_ident(), str(path))] == 4 * path.stat().st_size


def test_failure_discards_the_operation_cache(retained, reads):
    store, artifact, path = retained

    @verification_operation
    def failing():
        store.get(artifact)
        raise RuntimeError("failed after reading evidence")

    with pytest.raises(RuntimeError):
        failing()
    assert verified_files() is None
    with verification_scope():
        store.get(artifact)
    assert reads[(get_ident(), str(path))] == 2 * path.stat().st_size


@pytest.mark.parametrize("damage", ["same_size_restored_mtime", "replacement_inode", "growth", "missing", "extra", "file_link", "parent_link"])
def test_mutation_after_verification_is_rejected_in_the_same_operation(retained, tmp_path, damage):
    store, artifact, path = retained
    with verification_scope():
        store.get(artifact)
        before = path.stat()
        if damage == "same_size_restored_mtime":
            path.write_bytes(b"x" * before.st_size)
            os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
            assert path.stat().st_ctime_ns != before.st_ctime_ns
        elif damage == "replacement_inode":
            other = tmp_path / "replacement"
            other.write_bytes(b"x" * before.st_size)
            os.utime(other, ns=(before.st_atime_ns, before.st_mtime_ns))
            os.replace(other, path)
        elif damage == "growth":
            with path.open("ab") as stream:
                stream.write(b"changed")
        elif damage == "missing":
            path.unlink()
        elif damage == "extra":
            (path.parent / "unlisted").write_bytes(b"extra")
        elif damage == "file_link":
            other = tmp_path / "other"
            other.write_bytes(path.read_bytes())
            path.unlink()
            path.symlink_to(other)
        else:
            other = tmp_path / "other-directory"
            path.parent.rename(other)
            path.parent.symlink_to(other, target_is_directory=True)
        with pytest.raises(HubError):
            store.get(artifact)


@pytest.mark.parametrize("mutation", ["rewrite", "replace"])
def test_cache_hit_rechecks_descriptor_and_retained_path(retained, monkeypatch, tmp_path, mutation):
    store, artifact, path = retained
    with verification_scope():
        store.get(artifact)
        original = os.fstat
        calls = 0

        def changed_after_stat(descriptor):
            nonlocal calls
            result = original(descriptor)
            calls += 1
            if calls == 2:
                if mutation == "rewrite":
                    path.write_bytes(b"x" * result.st_size)
                else:
                    replacement = tmp_path / "replaced-after-open"
                    replacement.write_bytes(path.read_bytes())
                    os.replace(replacement, path)
            return result

        monkeypatch.setattr(storage.os, "fstat", changed_after_stat)
        with pytest.raises(HubError, match="FILE_CHANGED"):
            _file_metadata(path)


def test_copy_always_reads_and_rehashes_its_own_stage(retained, reads, tmp_path):
    _, _, path = retained
    with verification_scope():
        expected = _file_metadata(path)
        destination = tmp_path / "copy"
        assert _file_metadata(path, destination) == expected
        assert _file_metadata(destination) == expected
    assert reads[(get_ident(), str(path))] == 2 * path.stat().st_size
    assert reads[(get_ident(), str(destination))] == path.stat().st_size


def test_concurrent_operations_have_independent_caches(retained, reads):
    store, artifact, path = retained
    barrier = Barrier(2)

    @verification_operation
    def operation():
        store.get(artifact)
        barrier.wait(timeout=5)
        store.get(artifact)
        return get_ident()

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(operation) for _ in range(2)]
        threads = [future.result() for future in futures]
    assert len(set(threads)) == 2
    assert all(reads[(thread, str(path))] == path.stat().st_size for thread in threads)
    assert verified_files() is None


def test_explicitly_inherited_context_does_not_share_a_threads_cache(retained, reads):
    store, artifact, path = retained

    @verification_operation
    def operation():
        store.get(artifact)
        store.get(artifact)
        return get_ident()

    with verification_scope():
        store.get(artifact)
        context = copy_context()
        with ThreadPoolExecutor(max_workers=1) as executor:
            thread = executor.submit(context.run, operation).result()
        store.get(artifact)
        assert reads[(get_ident(), str(path))] == path.stat().st_size
        assert reads[(thread, str(path))] == path.stat().st_size


def test_compare_and_report_hash_each_native_file_once_per_operation(report_campaign, reads):
    hub, spec, _, _ = report_campaign
    locks = hub.freeze(spec)["locks"]
    partial = hub.run(locks["baseline"], stop_after_steps=1)
    baseline = hub.run(locks["baseline"], parent=partial["checkpoint"], continuation="resume")
    treatment = hub.run(locks["treatment"])
    checkpoints = [partial, baseline, treatment]
    paths = [path for result in checkpoints for path in (hub.store.path(result["checkpoint"]) / "native").iterdir()]
    reads.clear()
    comparison = hub.compare(baseline["evaluation"], treatment["evaluation"])
    assert all(reads[(get_ident(), str(path))] == path.stat().st_size for path in paths)
    reads.clear()
    report = build_report(hub, comparison["comparison"])
    assert report["comparisons"][0]["comparison_id"] == comparison["comparison"]
    assert all(reads[(get_ident(), str(path))] == path.stat().st_size for path in paths)
    assert verified_files() is None


@pytest.mark.parametrize("operation", ["compare", "report"])
def test_next_public_operation_rejects_changed_checkpoint(report_campaign, operation):
    hub, spec, _, _ = report_campaign
    locks = hub.freeze(spec)["locks"]
    runs = [hub.run(locks[arm]) for arm in ("baseline", "treatment")]
    inputs = [run["evaluation"] for run in runs]
    comparison = hub.compare(*inputs)
    if operation == "report":
        build_report(hub, comparison["comparison"])
    path = hub.store.path(runs[0]["checkpoint"]) / "native/model.safetensors"
    before = path.stat()
    path.write_bytes(b"x" * before.st_size)
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    with pytest.raises(HubError, match="CORRUPT_ARTIFACT"):
        if operation == "compare":
            hub.compare(*inputs)
        else:
            build_report(hub, comparison["comparison"])
    assert verified_files() is None
