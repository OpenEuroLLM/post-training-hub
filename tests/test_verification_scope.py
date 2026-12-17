"""Digest reuse never substitutes for current bytes, paths or native semantics."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
import os
from pathlib import Path
from threading import Barrier, get_ident
from uuid import uuid4

import pytest

from prelude_hub import store as storage
from prelude_hub import pinned_files
from prelude_hub.errors import HubError
from prelude_hub.pinned_files import file_entry, verify_files
from prelude_hub.reporting import build_report
from prelude_hub.store import ArtifactStore, _file_metadata
from prelude_hub.verification import verification_operation, verification_scope, verified_files
from test_gpu_service import campaign as campaign


@pytest.fixture(autouse=True)
def mature_verification_clock(monkeypatch):
    """Model retained files older than the guard without slowing tests by sleeping."""
    original = storage.time.time_ns
    monkeypatch.setattr(storage.time, "time_ns", lambda: original() + 3_000_000_000)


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
    if not Path("/proc/self/fd").is_dir():
        pytest.skip("Read-byte instrumentation requires Linux /proc/self/fd")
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
def test_mutation_after_verification_is_rejected_in_the_same_operation(retained, tmp_path, damage, monkeypatch):
    store, artifact, path = retained
    if damage == "same_size_restored_mtime":
        recent = path.stat().st_ctime_ns + 1_000_000_000
        monkeypatch.setattr(storage.time, "time_ns", lambda: recent)
    with verification_scope():
        store.get(artifact)
        before = path.stat()
        if damage == "same_size_restored_mtime":
            path.write_bytes(b"x" * before.st_size)
            os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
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
                    os.utime(path, ns=(result.st_atime_ns, result.st_mtime_ns + 10_000_000))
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


@pytest.mark.parametrize("failure", [False, True])
def test_escaped_context_is_inactive_and_empty_after_exit(retained, reads, failure):
    store, artifact, path = retained
    try:
        with verification_scope():
            store.get(artifact)
            cache = verified_files()
            context = copy_context()
            if failure:
                raise RuntimeError("exit the owner operation")
    except RuntimeError:
        pass
    assert cache == {}
    assert context.run(verified_files) is None
    context.run(store.get, artifact)
    context.run(store.get, artifact)
    assert reads[(get_ident(), str(path))] == 3 * path.stat().st_size
    assert cache == {}


def test_fork_cannot_inherit_parent_verification(retained, reads):
    store, artifact, path = retained
    with verification_scope():
        store.get(artifact)
        descriptor, output = os.pipe()
        child = os.fork()
        if child == 0:
            os.close(descriptor)
            valid = verified_files() is None
            with verification_scope():
                store.get(artifact)
                store.get(artifact)
                valid &= reads[(get_ident(), str(path))] == 2 * path.stat().st_size
            os.write(output, b"passed" if valid else b"failed")
            os.close(output)
            os._exit(0)
        os.close(output)
        observed = os.read(descriptor, 32)
        os.close(descriptor)
        _, status = os.waitpid(child, 0)
        assert status == 0 and observed == b"passed"
        store.get(artifact)
        assert reads[(get_ident(), str(path))] == path.stat().st_size


def test_recent_coarse_timestamp_rewrite_is_rehashed(retained, reads, monkeypatch):
    store, artifact, path = retained
    before = path.stat()
    original_fstat, original_stat = os.fstat, Path.stat
    monkeypatch.setattr(storage.time, "time_ns", lambda: max(before.st_mtime_ns, before.st_ctime_ns) + 1_000_000_000)
    monkeypatch.setattr(storage.os, "fstat", lambda fd: before if os.readlink(f"/proc/self/fd/{fd}") == str(path) else original_fstat(fd))
    monkeypatch.setattr(Path, "stat", lambda p, **kw: before if p == path else original_stat(p, **kw))
    with verification_scope():
        store.get(artifact)
        assert verified_files() == {}
        path.write_bytes(b"x" * before.st_size)
        with pytest.raises(HubError, match="CORRUPT_ARTIFACT"):
            store.get(artifact)
    assert reads[(get_ident(), str(path))] == 2 * before.st_size


def test_native_file_roots_allow_site_ancestor_links_but_not_internal_links(tmp_path):
    real = tmp_path / "real" / "checkpoint"
    real.mkdir(parents=True)
    path = real / "weights"
    path.write_bytes(b"native tensor bytes")
    alias = tmp_path / "site"
    alias.symlink_to(real.parent, target_is_directory=True)
    manifest = {"weights": file_entry(path)}
    assert file_entry(alias / "checkpoint/weights") == manifest["weights"]
    verify_files(alias / "checkpoint", manifest)
    path.write_bytes(b"corrupt")
    with pytest.raises(HubError, match="GPU_CHECKPOINT_DIGEST"):
        verify_files(alias / "checkpoint", manifest)
    internal = real / "linked"
    internal.symlink_to(real.parent, target_is_directory=True)
    with pytest.raises(HubError, match="GPU_CHECKPOINT_DIGEST"):
        verify_files(real, {"linked/checkpoint/weights": file_entry(path)})
    with pytest.raises(HubError, match="GPU_CHECKPOINT_FILES"):
        verify_files(internal, manifest)


@pytest.mark.parametrize("code", ["FILE_CHANGED", "INVALID_FILE"])
def test_native_verification_retains_legacy_error_codes(retained, monkeypatch, code):
    _, _, path = retained
    manifest = {"weights": file_entry(path)}
    def failed(_):
        raise HubError(code, "failed stable read")
    monkeypatch.setattr(pinned_files, "_file_metadata", failed)
    with pytest.raises(HubError, match="GPU_CHECKPOINT_DIGEST") as caught:
        verify_files(path.parent, manifest)
    assert caught.value.__cause__.code == code


def test_native_verification_rejects_a_parent_swapped_after_inventory(retained, monkeypatch, tmp_path):
    _, _, path = retained
    manifest = {"weights": file_entry(path)}
    original = pinned_files._entry
    def swapped(candidate):
        replacement = tmp_path / "moved-native"
        path.parent.rename(replacement)
        path.parent.symlink_to(replacement, target_is_directory=True)
        return original(candidate)
    monkeypatch.setattr(pinned_files, "_entry", swapped)
    with pytest.raises(HubError, match="GPU_CHECKPOINT_DIGEST"):
        verify_files(path.parent, manifest)


def test_run_rechecks_parent_bytes_after_external_adapter(report_campaign, reads, monkeypatch):
    hub, spec, _, _ = report_campaign
    lock = hub.freeze(spec)["locks"]["baseline"]
    partial = hub.run(lock, stop_after_steps=1)
    path = hub.store.path(partial["checkpoint"]) / "native/model.safetensors"
    original = hub.trainer.run
    observed = []
    def external(*args, **kwargs):
        assert verified_files() is None
        observed.append(reads[(get_ident(), str(path))])
        result = original(*args, **kwargs)
        observed.append(reads[(get_ident(), str(path))])
        return result
    monkeypatch.setattr(hub.trainer, "run", external)
    reads.clear()
    hub.run(lock, parent=partial["checkpoint"], continuation="resume")
    assert observed[0] > 0
    assert reads[(get_ident(), str(path))] > observed[1]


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
