"""Test trusted-file/import boundaries with an explicitly synthetic owner port."""

import json
from pathlib import Path
import sys
from types import ModuleType

import pytest

from qualification.prime_rl.parity import check, replicated_receipts as receipts


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def pins(root):
    return {name: {"sha256": receipts.file_sha(root / name), "bytes": (root / name).stat().st_size}
            for name in receipts.members(root)}


@pytest.fixture
def collection(tmp_path, monkeypatch):
    for name in tuple(sys.modules):
        if name == "prime_rl" or name.startswith("prime_rl."):
            monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr(receipts, "_IMPORTED_SOURCE", None)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    native = tmp_path / "native"
    for name in ("pyproject.toml", "uv.lock"):
        write(native / name, {})
    module = native / "src/prime_rl/utils/parity_multinode_receipts.py"
    module.parent.mkdir(parents=True)
    module.write_text('import json\nfrom prime_rl.configs.input import FIXTURE\ndef validate_collected(plan, capture_root):\n    return json.loads((capture_root / "synthetic-gate.json").read_text()) if FIXTURE else {}\n')
    config = native / "packages/fixture-configs/src/prime_rl/configs/input.py"
    config.parent.mkdir(parents=True)
    config.write_text("FIXTURE = True\n")
    files = pins(native)
    source = {"files": files, "submodules": {},
              "content_sha256": check.digest({"files": files, "submodules": {}}).removeprefix("sha256:")}
    capture = tmp_path / "collection/capture"
    plan = {"simulation": True, "runtime": {"actual_world_size": 8}, "cohort": {"unique_case_count": 4},
            "readback": {"checkpoint": "B"}}
    write(capture / "plan.json", plan)
    write(capture / "worker-inputs.json", {"source": source})
    journals = {}
    for phase in ("fixed", "reloaded", "rollout"):
        for role, engines in (("trainer", [f"trainer-{rank}" for rank in range(8)]), ("sampler", ["sampler-0"])):
            for engine in engines:
                name = f"journals/{phase}.{role}.{engine}.jsonl"
                write(capture / name, {"simulation": True, "synthetic_port_fixture": True})
                journals[name] = "sha256:" + receipts.file_sha(capture / name)
    gate = {"schema_version": 1, "kind": "prime_rl_replicated_parity_gate", "plan_sha256": check.digest(plan),
            "actual_runtime_sha256": check.digest(plan["runtime"]), "cohort": plan["cohort"], "readback": plan["readback"],
            "worker_inputs_sha256": "sha256:" + receipts.file_sha(capture / "worker-inputs.json"),
            "source_content_sha256": source["content_sha256"], "journal_sha256": journals}
    write(capture / "synthetic-gate.json", gate)
    manifest = capture.parent / "manifest.json"
    write(manifest, {"schema_version": 1, "qualification": False, "files": pins(capture.parent)})
    yield plan, capture, native, manifest, gate
    for name in tuple(sys.modules):
        if name == "prime_rl" or name.startswith("prime_rl."):
            del sys.modules[name]


def validate(collection):
    plan, capture, native, manifest, _ = collection
    return receipts.validate(plan, capture, collection_manifest=manifest,
                             collection_manifest_sha256=receipts.file_sha(manifest), native_source=native)


def reseal(collection):
    _, capture, _, manifest, _ = collection
    files = pins(capture.parent)
    files.pop(manifest.name)
    write(manifest, {"schema_version": 1, "qualification": False, "files": files})


def test_native_import_happens_only_after_authenticated_collection_and_source(collection):
    report = validate(collection)
    assert report["kind"] == "prime_rl_replicated_parity_gate"
    assert len(report["journal_sha256"]) == 27
    assert report["collection_manifest_sha256"] == "sha256:" + receipts.file_sha(collection[3])
    assert validate(collection) == report


@pytest.mark.parametrize("fault", ["source_changed", "source_extra", "source_missing", "bytecode", "collection_extra",
                                    "missing_rank", "changed_rank", "symlink", "wrong_plan", "stale_import", "source_pin",
                                    "manifest_version", "qualification", "self_inventory", "path_escape", "wrong_size",
                                    "wrong_hash", "invalid_size", "empty", "wrong_member_set"])
def test_evidence_or_source_fault_rejected_before_native_import(collection, monkeypatch, fault):
    plan, capture, native, manifest, gate = collection
    value, _ = check.read_json(manifest)
    if fault == "source_changed":
        (native / "uv.lock").write_text("changed")
    elif fault == "source_extra":
        write(native / "src/extra.py", {})
    elif fault == "source_missing":
        (native / "uv.lock").unlink()
    elif fault == "bytecode":
        write(native / "src/__pycache__/extra.pyc", {})
    elif fault == "collection_extra":
        write(capture / "extra.json", {})
    elif fault == "missing_rank":
        (capture / next(iter(gate["journal_sha256"]))).unlink()
    elif fault == "changed_rank":
        (capture / next(iter(gate["journal_sha256"]))).write_text("changed")
    elif fault == "symlink":
        (capture / "linked").symlink_to(native / "uv.lock")
    elif fault == "wrong_plan":
        plan["simulation"] = False
    elif fault == "stale_import":
        monkeypatch.setitem(sys.modules, "prime_rl", ModuleType("prime_rl"))
    elif fault == "source_pin":
        sealed, _ = check.read_json(capture / "worker-inputs.json")
        sealed["source"]["content_sha256"] = check.digest("wrong")
        write(capture / "worker-inputs.json", sealed)
        reseal(collection)
    else:
        if fault == "manifest_version":
            value["schema_version"] = True
        elif fault == "qualification":
            value["qualification"] = True
        elif fault == "self_inventory":
            value["files"]["manifest.json"] = {"bytes": 1, "sha256": "0" * 64}
        elif fault == "path_escape":
            value["files"]["../elsewhere"] = {"bytes": 1, "sha256": "0" * 64}
        elif fault == "wrong_size":
            value["files"]["capture/plan.json"]["bytes"] += 1
        elif fault == "wrong_hash":
            value["files"]["capture/plan.json"]["sha256"] = "0" * 64
        elif fault == "invalid_size":
            value["files"]["capture/plan.json"]["bytes"] = True
        elif fault == "empty":
            value["files"] = {}
        else:
            value["files"].pop("capture/plan.json")
        write(manifest, value)
    def forbidden(*args):
        pytest.fail("Imported native code before authenticating source/evidence")
    monkeypatch.setattr(receipts.importlib, "import_module", forbidden)
    with pytest.raises(check.ParityError):
        validate(collection)


@pytest.mark.parametrize("fault", ["runtime", "checkpoint", "plan", "source", "worker_inputs", "missing_journal", "journal_hash"])
def test_native_gate_must_bind_all_original_evidence(collection, fault):
    plan, capture, native, manifest, gate = collection
    if fault == "runtime":
        gate["actual_runtime_sha256"] = check.digest("wrong")
    elif fault == "checkpoint":
        gate["readback"] = {"checkpoint": "A"}
    elif fault in ("plan", "source", "worker_inputs"):
        gate[{"plan": "plan_sha256", "source": "source_content_sha256", "worker_inputs": "worker_inputs_sha256"}[fault]] = check.digest("wrong")
    elif fault == "missing_journal":
        gate["journal_sha256"].pop(next(iter(gate["journal_sha256"])))
    else:
        gate["journal_sha256"][next(iter(gate["journal_sha256"]))] = check.digest("wrong")
    write(capture / "synthetic-gate.json", gate)
    reseal(collection)
    with pytest.raises(check.ParityError):
        validate(collection)


@pytest.mark.parametrize("pin", [None, "", "0" * 64, "G" * 64])
def test_external_manifest_pin_required(collection, pin):
    plan, capture, native, manifest, _ = collection
    with pytest.raises(check.ParityError, match="Externally trusted"):
        receipts.authenticate(plan, capture, manifest, pin, native)


def test_confined_canonical_inventory_paths(collection):
    _, capture, native, _, _ = collection
    for name in ("../escape", "/absolute", "a/../escape", "./plan.json", "a//b"):
        with pytest.raises(check.ParityError, match="Inventory path"):
            receipts.verify_files(capture, {name: {"bytes": 0, "sha256": "0" * 64}})
    with pytest.raises(check.ParityError, match="nonempty"):
        receipts.verify_files(capture, {})


def test_imported_owner_paths_are_checked(collection, monkeypatch):
    _, _, native, _, _ = collection
    module = ModuleType("prime_rl.foreign")
    module.__file__ = "/untrusted/prime_rl/foreign.py"
    monkeypatch.setitem(sys.modules, module.__name__, module)
    with pytest.raises(check.ParityError, match="another source"):
        receipts.validate_imports(native)
