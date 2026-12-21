"""Authenticate collected bytes before loading the native multi-node validator."""

import hashlib
import importlib
import importlib.machinery
import importlib.util
from pathlib import Path
import re
import stat
import sys

from qualification.prime_rl.parity import check

_IMPORTED_SOURCE = None


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def members(root):
    paths = list(root.rglob("*"))
    check.need(all(stat.S_ISREG(path.lstat().st_mode) or stat.S_ISDIR(path.lstat().st_mode)
                   for path in paths), "Collection/source contains a symlink or special file")
    return {path.relative_to(root).as_posix() for path in paths if path.is_file()}


def verify_files(root, files):
    check.need(isinstance(files, dict) and files, "A nonempty file inventory is required")
    for name, expected in files.items():
        path = Path(name)
        check.need(isinstance(name, str) and path.as_posix() == name and not path.is_absolute()
                   and all(part not in (".", "..") for part in path.parts)
                   and (root / path).resolve().is_relative_to(root), "Inventory path escapes its root")
        check.fields(expected, ("sha256", "bytes"), "file pin")
        check.need(type(expected["bytes"]) is int and expected["bytes"] >= 0
                   and isinstance(expected["sha256"], str), "Invalid file pin")
        pin = expected["sha256"].removeprefix("sha256:")
        target = root / path
        check.need(re.fullmatch("[a-f0-9]{64}", pin) and target.is_file()
                   and not target.is_symlink() and target.stat().st_size == expected["bytes"]
                   and file_sha(target) == pin, "Collected/source bytes changed: " + name)


def authenticate(plan, capture_root, manifest_path, manifest_sha256, native_source):
    """Root's externally accepted manifest authenticates plan, preparation and source."""
    manifest_path, capture_root, native_source = (Path(value).resolve()
                                                 for value in (manifest_path, capture_root, native_source))
    check.need(isinstance(manifest_sha256, str) and re.fullmatch("[a-f0-9]{64}", manifest_sha256)
               and file_sha(manifest_path) == manifest_sha256, "Externally trusted collection manifest hash required")
    manifest, _ = check.read_json(manifest_path)
    check.fields(manifest, ("schema_version", "files", "qualification"), "collection manifest")
    check.need(type(manifest["schema_version"]) is int and manifest["schema_version"] == 1
               and manifest["qualification"] is False, "Unsupported collection manifest")
    collection_root = manifest_path.parent
    check.need(capture_root.is_relative_to(collection_root), "Capture must belong to the authenticated collection")
    check.need(members(collection_root) == set(manifest["files"]) | {manifest_path.name},
               "Collected regular file set differs from the trusted manifest")
    check.need(manifest_path.name not in manifest["files"], "Manifest cannot inventory itself")
    verify_files(collection_root, manifest["files"])
    collected_plan, _ = check.read_json(capture_root / "plan.json")
    check.need(collected_plan == plan, "Requested plan differs from the authenticated collected plan")
    sealed, _ = check.read_json(capture_root / "worker-inputs.json")
    source = sealed["source"]
    check.need(source["submodules"] == {} and source["content_sha256"]
               == check.digest({"files": source["files"], "submodules": {}}).removeprefix("sha256:"),
               "Invalid native source inventory")
    # Match the owner's inventory scope without importing any owner module.
    actual = {"pyproject.toml", "uv.lock"}
    for directory in ("src", "packages"):
        names = members(native_source / directory)
        check.need(not any(Path(name).suffix == ".pyc" for name in names),
                   "Use an authenticated source copy without cached Python bytecode")
        actual.update(directory + "/" + name for name in names if "__pycache__" not in Path(name).parts)
    check.need(actual == set(source["files"]), "Native source file set differs from the executed owner")
    verify_files(native_source, source["files"])
    check.need(_IMPORTED_SOURCE == (native_source, source["content_sha256"])
               or not any(name == "prime_rl" or name.startswith("prime_rl.") for name in sys.modules),
               "Native modules were imported before source authentication; use a fresh collector process")
    validate_imports(native_source)
    return {"collection_manifest_sha256": "sha256:" + manifest_sha256,
            "plan_sha256": check.digest(plan), "worker_inputs_sha256": "sha256:" + file_sha(capture_root / "worker-inputs.json"),
            "source_content_sha256": source["content_sha256"]}


def namespace_roots(native_source):
    return [native_source / "src/prime_rl", *sorted((native_source / "packages").glob("*/src/prime_rl"))]


def validate_imports(native_source):
    roots = namespace_roots(native_source)
    for name, module in tuple(sys.modules.items()):
        if name == "prime_rl" or name.startswith("prime_rl."):
            paths = list(getattr(module, "__path__", []))
            if getattr(module, "__file__", None) is not None:
                paths.append(module.__file__)
            check.need(paths and all(any(Path(path).resolve().is_relative_to(root) for root in roots)
                                     for path in paths), "Previously imported native module belongs to another source: " + name)


def validate(plan, capture_root, *, collection_manifest, collection_manifest_sha256, native_source):
    global _IMPORTED_SOURCE
    capture_root, native_source = Path(capture_root).resolve(), Path(native_source).resolve()
    binding = authenticate(plan, capture_root, collection_manifest, collection_manifest_sha256, native_source)
    # Keep this source selected for the owner's BLAS/shared-FA2 pure receipt validators.
    sys.path.insert(0, str(native_source / "src"))
    importlib.invalidate_caches()
    _IMPORTED_SOURCE = (native_source, binding["source_content_sha256"])
    if "prime_rl" not in sys.modules:
        # Prime-RL is a namespace package. Restrict its search path so an editable
        # install elsewhere cannot silently contribute owner modules.
        spec = importlib.machinery.ModuleSpec("prime_rl", loader=None, is_package=True)
        spec.submodule_search_locations = [str(root) for root in namespace_roots(native_source)]
        sys.modules["prime_rl"] = importlib.util.module_from_spec(spec)
    owner = importlib.import_module("prime_rl.utils.parity_multinode_receipts")
    validate_imports(native_source)
    report = owner.validate_collected(plan, capture_root)
    check.need(report["schema_version"] == 1 and report["kind"] == "prime_rl_replicated_parity_gate"
               and all(report[key] == binding[key] for key in ("plan_sha256", "worker_inputs_sha256", "source_content_sha256"))
               and report["actual_runtime_sha256"] == check.digest(plan["runtime"])
               and report["cohort"] == plan["cohort"] and report["readback"] == plan["readback"],
               "Native gate does not bind the authenticated full runtime")
    expected = {f"journals/{phase}.{role}.{engine}.jsonl"
                for phase in ("fixed", "reloaded", "rollout")
                for role, engines in (("trainer", [f"trainer-{rank}" for rank in range(8)]), ("sampler", ["sampler-0"]))
                for engine in engines}
    check.need(set(report["journal_sha256"]) == expected
               and all(pin == "sha256:" + file_sha(capture_root / name)
                       for name, pin in report["journal_sha256"].items()), "Native gate must validate all 27 original journals")
    return {**report, "collection_manifest_sha256": binding["collection_manifest_sha256"]}
