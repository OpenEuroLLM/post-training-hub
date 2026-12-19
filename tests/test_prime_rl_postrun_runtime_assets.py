"""Content checks are deduplicated only within one runtime-path declaration set."""

from collections import Counter
import os
from pathlib import Path

import pytest

from prelude_hub import prime_rl_postrun_runtime as runtime
from prelude_hub.pinned_files import file_entry


@pytest.fixture
def assets(tmp_path):
    paths = {name: tmp_path / name for name in ("apptainer", "uv", "image.sif", "overlay.squashfs")}
    for name, path in paths.items():
        path.write_text("synthetic " + name)
    stage = tmp_path / "stage"
    interpreter = "/container/python"
    prefix = [str(paths["apptainer"]), "exec", "--cleanenv", "--overlay",
              str(paths["overlay.squashfs"]) + ":ro", "--home",
              str(stage / "runtime/home") + ":/home/runtime", str(paths["image.sif"]),
              "env", "PYTHONNOUSERSITE=1", str(paths["uv"]), "run", "--offline",
              "--python", interpreter, interpreter, "-B"]
    manifest = {"pins": {str(path): file_entry(path) for path in paths.values()}, "source_roots": {}}
    return paths, prefix, interpreter, manifest, stage


def record_reads(monkeypatch):
    reads = Counter()
    original = runtime._sha

    def observed(path):
        reads[Path(path)] += 1
        return original(path)

    monkeypatch.setattr(runtime, "_sha", observed)
    return reads


@pytest.mark.parametrize("equal_overlay", [False, True])
@pytest.mark.parametrize("deferred_worker", [False, True])
def test_each_declared_asset_is_hashed_once_per_invocation(assets, monkeypatch, equal_overlay, deferred_worker):
    paths, prefix, interpreter, manifest, stage = assets
    if equal_overlay:
        index = prefix.index("--overlay")
        prefix[index:index + 2] = ["--overlay=" + prefix[index + 1]]
    launcher = None
    expected = set(paths.values())
    if deferred_worker:
        pin = manifest["pins"].pop(str(paths["apptainer"]))
        launcher = runtime.worker_launcher_binding(prefix, pin["sha256"])
        expected.remove(paths["apptainer"])
    reads = record_reads(monkeypatch)
    result = runtime._runtime_files(prefix, interpreter, manifest, stage, worker_launcher=launcher)
    assert result["HOME"] == "/home/runtime"
    assert reads == Counter({path: 1 for path in expected})
    runtime._runtime_files(prefix, interpreter, manifest, stage, worker_launcher=launcher)
    assert reads == Counter({path: 2 for path in expected})


@pytest.mark.parametrize("name", ["apptainer", "uv", "image.sif", "overlay.squashfs"])
@pytest.mark.parametrize("fault", ["missing_pin", "wrong_pin"])
def test_unique_asset_still_requires_its_exact_pin(assets, name, fault):
    paths, prefix, interpreter, manifest, stage = assets
    if fault == "missing_pin":
        del manifest["pins"][str(paths[name])]
    else:
        manifest["pins"][str(paths[name])]["sha256"] = "sha256:" + "0" * 64
    with pytest.raises(ValueError, match="lacks its exact retained pin"):
        runtime._runtime_files(prefix, interpreter, manifest, stage)


@pytest.mark.parametrize("name", ["apptainer", "uv", "image.sif", "overlay.squashfs"])
def test_later_invocation_detects_same_size_restored_mtime_mutation(assets, name):
    paths, prefix, interpreter, manifest, stage = assets
    runtime._runtime_files(prefix, interpreter, manifest, stage)
    path = paths[name]
    before = path.stat()
    raw = path.read_bytes()
    path.write_bytes(b"X" + raw[1:])
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert path.stat().st_size == before.st_size
    assert path.stat().st_mtime_ns == before.st_mtime_ns
    with pytest.raises(ValueError, match="lacks its exact retained pin"):
        runtime._runtime_files(prefix, interpreter, manifest, stage)


def test_complete_source_inventory_can_own_assets(assets, monkeypatch):
    paths, prefix, interpreter, manifest, stage = assets
    manifest["source_roots"] = {str(stage.parent): {path.name: manifest["pins"][str(path)]
                                                   for path in paths.values()}}
    manifest["pins"] = {}
    reads = record_reads(monkeypatch)
    runtime._runtime_files(prefix, interpreter, manifest, stage)
    assert reads == Counter({path: 1 for path in paths.values()})


@pytest.mark.parametrize("name", ["apptainer", "uv", "image.sif", "overlay.squashfs"])
def test_disagreeing_source_inventory_is_not_hidden_by_a_direct_pin(assets, name):
    paths, prefix, interpreter, manifest, stage = assets
    path = paths[name]
    manifest["source_roots"] = {str(path.parent): {path.name: {
        **manifest["pins"][str(path)], "sha256": "sha256:" + "0" * 64}}}
    with pytest.raises(ValueError, match="lacks its exact retained pin"):
        runtime._runtime_files(prefix, interpreter, manifest, stage)


def test_distinct_aliases_keep_their_own_resolution_and_ownership_check(assets, monkeypatch):
    paths, prefix, interpreter, manifest, stage = assets
    alias = stage.parent / "image-alias"
    alias.symlink_to(paths["image.sif"])
    # A separately declared absolute file still needs its own ownership check.
    prefix.insert(prefix.index(str(paths["uv"])), str(alias))
    reads = record_reads(monkeypatch)
    runtime._runtime_files(prefix, interpreter, manifest, stage)
    assert reads[paths["image.sif"]] == 2
    other = stage.parent / "unowned-image"
    other.write_bytes(paths["image.sif"].read_bytes())
    alias.unlink()
    alias.symlink_to(other)
    with pytest.raises(ValueError, match="lacks its exact retained pin"):
        runtime._runtime_files(prefix, interpreter, manifest, stage)


def test_identical_bytes_do_not_merge_distinct_declared_paths(assets, monkeypatch):
    paths, prefix, interpreter, manifest, stage = assets
    paths["uv"].write_bytes(paths["image.sif"].read_bytes())
    manifest["pins"][str(paths["uv"])] = file_entry(paths["uv"])
    reads = record_reads(monkeypatch)
    runtime._runtime_files(prefix, interpreter, manifest, stage)
    assert reads == Counter({path: 1 for path in paths.values()})
    del manifest["pins"][str(paths["uv"])]
    with pytest.raises(ValueError, match="lacks its exact retained pin"):
        runtime._runtime_files(prefix, interpreter, manifest, stage)


@pytest.mark.parametrize("fault, message", [
    ("writable_overlay", "read-only overlay"),
    ("missing_overlay_value", "Missing container option value"),
    ("selector", "cannot replace inherited scheduler"),
    ("nested_launcher", "Nested container launchers"),
])
def test_asset_collection_keeps_existing_runtime_rejections(assets, fault, message):
    paths, prefix, interpreter, manifest, stage = assets
    if fault == "writable_overlay":
        prefix[prefix.index("--overlay") + 1] = str(paths["overlay.squashfs"]) + ":rw"
    elif fault == "missing_overlay_value":
        prefix = [str(paths["apptainer"]), "exec", "--overlay"]
        interpreter = "--overlay"
    elif fault == "selector":
        prefix.insert(prefix.index(str(paths["uv"])), "ROCR_VISIBLE_DEVICES=9")
    else:
        prefix.insert(prefix.index(str(paths["uv"])), "/other/apptainer")
    with pytest.raises(ValueError, match=message):
        runtime._runtime_files(prefix, interpreter, manifest, stage)
