"""Worker launcher namespaces exercised through actual CPU child processes."""
import hashlib
import json
from pathlib import Path
import sys

import pytest

from prelude_hub import prime_rl_postrun_entrypoint as entry
from prelude_hub import prime_rl_postrun_runtime as runtime
from prelude_hub.errors import HubError
from prelude_hub.pinned_files import file_entry
from test_prime_rl_postrun import save
from test_prime_rl_postrun_entrypoint import configure_cluster, repin, run
from test_prime_rl_postrun_runtime import assembled as assembled, bound_runtime as bound_runtime, fake_container, stage_case


@pytest.fixture
def worker_case(bound_runtime, tmp_path, monkeypatch):
    tools = tmp_path / "runtime-tools"
    tools.mkdir()
    launcher, _, image, _ = fake_container(bound_runtime, tools)
    worker = launcher.read_bytes()
    controller = f"#!{sys.executable}\nraise RuntimeError('controller namespace launcher must never run')\n".encode()
    launcher.write_bytes(controller)
    bound_runtime["profile"]["pinned_files"].pop(str(launcher))
    for spec in bound_runtime["profile"]["stages"].values():
        prefix = spec["argv_prefix"]
        boundary = prefix.index("--")
        spec["argv_prefix"] = [*prefix[:boundary], "--worker-launcher-sha256", hashlib.sha256(worker).hexdigest(),
                              "--", str(launcher), "exec", "--cleanenv", "--home",
                              "{stage_directory}/runtime/home:/home/fixture", str(image), "env",
                              "PYTHONPATH=" + str(bound_runtime["native"]), sys.executable, "-B"]
    save(bound_runtime["bindings"], bound_runtime["profile"])
    bound_runtime.update(launcher=launcher, worker_bytes=worker, controller_bytes=controller, worker_calls=[])
    original = entry.LocalBackend.run

    def worker_namespace(self, job):
        bound_runtime["worker_calls"].append(job.cwd.name)
        launcher.write_bytes(bound_runtime["worker_bytes"])
        try:
            result = original(self, job)
            if job.cwd.name == "audit" and "mutate_proof" in bound_runtime:
                bound_runtime["mutate_proof"](job.cwd)
            return result
        finally:
            launcher.unlink(missing_ok=True)
            launcher.write_bytes(controller)
            launcher.chmod(0o755)

    monkeypatch.setattr(entry.LocalBackend, "run", worker_namespace)
    return bound_runtime


def binding(case):
    return {"path": str(case["launcher"]), "sha256": "sha256:" + hashlib.sha256(case["worker_bytes"]).hexdigest()}


def test_worker_hash_is_verified_in_worker_namespace_and_bound_through_final_result(worker_case, monkeypatch):
    original = runtime._sha

    def no_controller_launcher_hash(path):
        assert Path(path) != worker_case["launcher"], "controller must not hash the worker-only launcher"
        return original(path)

    monkeypatch.setattr(runtime, "_sha", no_controller_launcher_hash)
    result = run(worker_case)
    assert result["simulation"] is True and result["runtime_provenance_verified"] is True
    assert worker_case["launcher"].read_bytes() == worker_case["controller_bytes"]
    assert worker_case["worker_calls"] == ["audit", "readback", "evaluation"]
    manifest = json.loads((worker_case["output"] / "inputs.json").read_text())
    assert manifest["worker_launchers"] == {role: binding(worker_case) for role in entry._ROLES}
    for role in entry._ROLES:
        directory = worker_case["output"] / "execution" / role / "runtime"
        launch = json.loads((directory / "launch.json").read_text())
        completed = json.loads((directory / "exit.json").read_text())
        proof = launch["worker_launcher"]
        assert proof == completed["worker_launcher"]
        assert proof == {**binding(worker_case), "namespace": "worker", "resolved_path": str(worker_case["launcher"]), "bytes": len(worker_case["worker_bytes"])}
        assert result["runtime_proofs"][role][str(directory / "launch.json")] == file_entry(directory / "launch.json")
        assert result["runtime_proofs"][role][str(directory / "exit.json")] == file_entry(directory / "exit.json")


@pytest.mark.parametrize("conflict", ["pin", "root"])
def test_worker_binding_cannot_also_claim_a_controller_or_shared_identity(worker_case, conflict):
    launcher = worker_case["launcher"]
    if conflict == "pin":
        worker_case["profile"]["pinned_files"][str(launcher)] = file_entry(launcher)
    else:
        worker_case["profile"]["source_roots"][str(launcher.parent)] = entry._inventory(launcher.parent)
    save(worker_case["bindings"], worker_case["profile"])
    with pytest.raises(HubError, match="omit that pin.*login observation"):
        run(worker_case)
    assert not worker_case["output"].exists() and not worker_case["worker_calls"]


@pytest.mark.parametrize("fault", ["unknown", "duplicate", "abbreviated_duplicate", "missing_value", "noncontainer", "noncanonical"])
def test_invalid_worker_launcher_declarations_fail_before_output(worker_case, fault):
    prefix = worker_case["profile"]["stages"]["audit"]["argv_prefix"]
    index = prefix.index("--worker-launcher-sha256")
    if fault == "unknown":
        prefix[index + 1] = "unknown"
    elif fault == "duplicate":
        prefix[index:index] = ["--worker-launcher-sha256", "a" * 64]
    elif fault == "abbreviated_duplicate":
        prefix[index:index] = ["--worker-launcher-sha", "a" * 64]
    elif fault == "missing_value":
        del prefix[index + 1]
    elif fault == "noncontainer":
        prefix[prefix.index("--") + 1] = sys.executable
    else:
        prefix[prefix.index("--") + 1] = "/alias/../apptainer"
    save(worker_case["bindings"], worker_case["profile"])
    with pytest.raises(HubError):
        run(worker_case)
    assert not worker_case["output"].exists()


def test_wrong_worker_bytes_fail_before_native_execution(worker_case):
    worker_case["worker_bytes"] += b"# unexpected worker upgrade\n"
    with pytest.raises(HubError, match="exited"):
        run(worker_case)
    assert not (worker_case["output"] / "postrun/audit/report.json").exists()
    assert not (worker_case["output"] / "execution/audit/runtime/launch.json").exists()


@pytest.mark.parametrize("conflict", ["pin", "root"])
def test_resolved_worker_launcher_alias_cannot_hide_a_shared_identity(tmp_path, conflict):
    target = tmp_path / "shared" / "binary"
    target.parent.mkdir()
    target.write_text("binary bytes")
    alias = tmp_path / "apptainer"
    alias.symlink_to(target)
    manifest = {"pins": {}, "source_roots": {}}
    if conflict == "pin":
        manifest["pins"][str(target)] = file_entry(target)
    else:
        manifest["source_roots"][str(target.parent)] = {"binary": file_entry(target)}
    with pytest.raises(ValueError, match="conflicts"):
        runtime.observe_worker_launcher({"path": str(alias), "sha256": file_entry(target)["sha256"]}, manifest)


@pytest.mark.parametrize("fault", ["missing", "hash", "path", "namespace", "bytes", "resolved", "extra"])
def test_collector_rejects_missing_or_conflicting_worker_proof(worker_case, fault):
    def mutate(directory):
        path = directory / "runtime/exit.json"
        value = json.loads(path.read_text())
        if fault == "missing":
            value.pop("worker_launcher")
        else:
            key, item = {"hash": ("sha256", "sha256:" + "a" * 64), "path": ("path", "/different/apptainer"),
                         "namespace": ("namespace", "controller"), "bytes": ("bytes", 0),
                         "resolved": ("resolved_path", "//ambiguous/apptainer"), "extra": ("unknown", True)}[fault]
            value["worker_launcher"][key] = item
        path.write_text(json.dumps(value))
    worker_case["mutate_proof"] = mutate
    with pytest.raises(HubError):
        run(worker_case)
    assert (worker_case["output"] / "execution/audit/failure.json").is_file()
    assert not (worker_case["output"] / "result.json").exists()


@pytest.mark.parametrize("fault", ["drift", "removed"])
def test_worker_launcher_change_retains_native_exit_and_slurm_terminal(worker_case, tmp_path, monkeypatch, fault):
    configure_cluster(worker_case, tmp_path, monkeypatch)
    mutation = "p.write_bytes(p.read_bytes()+b'\\n#changed')" if fault == "drift" else "p.unlink()"
    worker_case["worker_bytes"] = worker_case["worker_bytes"].replace(
        b"import os,sys", ("import os,sys,pathlib\np=pathlib.Path(__file__)\n" + mutation).encode())
    digest = hashlib.sha256(worker_case["worker_bytes"]).hexdigest()
    for spec in worker_case["profile"]["stages"].values():
        prefix = spec["argv_prefix"]
        prefix[prefix.index("--worker-launcher-sha256") + 1] = digest
    save(worker_case["bindings"], worker_case["profile"])
    with pytest.raises(HubError, match="exited"):
        run(worker_case, allocation="42")
    stage = worker_case["output"] / "execution/audit"
    completed = json.loads((stage / "runtime/exit.json").read_text())
    assert completed["exit_code"] == 0
    assert (stage / "receipt.json").is_file() and (stage / "terminal.json").is_file()
    assert (stage / "failure.json").is_file()
    assert not (worker_case["output"] / "result.json").exists()


def test_legacy_binding_helper_and_worker_binding_mismatch_remain_explicit(tmp_path):
    assert runtime.deferred_interpreter([sys.executable], "audit") is None
    with pytest.raises(ValueError, match="differs from the first"):
        runtime._runtime_files(["/worker/apptainer", "exec", "/image", "/python"], "/python",
                               {"pins": {}, "source_roots": {}}, tmp_path,
                               worker_launcher={"path": "/other/apptainer", "sha256": "sha256:" + "a" * 64})
    with pytest.raises(ValueError, match="Unexpected"):
        runtime.verify_worker_launcher({"namespace": "worker"}, None)


@pytest.mark.parametrize("fault", ["none", "drift", "removed", "native_and_drift", "native_and_removed", "argument"])
def test_direct_worker_runtime_preserves_native_failure_precedence(worker_case, tmp_path, monkeypatch, fault):
    native_failure = fault.startswith("native_and_")
    if native_failure:
        script = worker_case["native"] / "scripts/parity_diagnostics/checkpoint_audit/audit_tensors.py"
        script.write_text("raise KeyError('original-native-error')\n")
        repin(worker_case)
    worker = worker_case["worker_bytes"]
    if fault.endswith("drift") or fault.endswith("removed"):
        mutation = "p.write_bytes(p.read_bytes()+b'\\n#changed')" if fault.endswith("drift") else "p.unlink()"
        worker = worker.replace(b"import os,sys", ("import os,sys,pathlib\np=pathlib.Path(__file__)\n" + mutation).encode())
    worker_case["launcher"].write_bytes(worker)
    args, manifest, directory = stage_case(worker_case, "audit", tmp_path, monkeypatch)
    worker_binding = {"path": str(worker_case["launcher"]), "sha256": "sha256:" + hashlib.sha256(worker).hexdigest()}
    manifest["worker_launchers"] = {"audit": worker_binding}
    input_path = directory.parent.parent / "inputs.json"
    input_path.write_text(json.dumps(manifest))
    monkeypatch.setenv("HUB_POSTRUN_INPUTS_SHA256", file_entry(input_path)["sha256"])
    (directory / "runtime/launch.json").unlink()
    (directory / "runtime").rmdir()
    prefix = worker_case["profile"]["stages"]["audit"]["argv_prefix"]
    args.argv = ["--", *[value.replace("{stage_directory}", str(directory)) for value in prefix[prefix.index("--") + 1:]], *args.argv[1:]]
    args.inside = False
    args.worker_launcher_sha256 = worker_binding["sha256"]
    if fault == "argument":
        args.worker_launcher_sha256 = "a" * 64
        with pytest.raises(ValueError, match="immutable stage binding"):
            runtime.execute(args)
        return
    if fault in {"drift", "removed"}:
        with pytest.raises((ValueError, OSError)):
            runtime.execute(args)
    else:
        assert runtime.execute(args) == (1 if native_failure else 0)
    completed = json.loads((directory / "runtime/exit.json").read_text())
    assert completed["exit_code"] == (1 if native_failure else 0)
    if fault != "none":
        assert completed["worker_launcher_error"]


@pytest.mark.parametrize("fault", ["declared", "resolved", "runtime_argv"])
def test_collector_checks_authored_binding_and_actual_runtime_executable(worker_case, fault):
    def mutate(directory):
        path = directory / "runtime/launch.json"
        value = json.loads(path.read_text())
        if fault == "resolved":
            value["worker_launcher"]["resolved_path"] = str(worker_case["native"] / "prime_rl/__init__.py")
            completed_path = directory / "runtime/exit.json"
            completed = json.loads(completed_path.read_text())
            completed["worker_launcher"] = value["worker_launcher"]
            completed_path.write_text(json.dumps(completed))
        elif fault == "runtime_argv":
            value["argv"][0] = "/different/apptainer"
        path.write_text(json.dumps(value))
    if fault == "declared":
        run(worker_case)
        directory = worker_case["output"] / "execution/audit"
        with pytest.raises(HubError, match="binding changed"):
            entry._verify_runtime(directory, "audit", sys.executable, runtime._sha(sys.executable), True, {**binding(worker_case), "sha256": "sha256:" + "b" * 64})
    else:
        worker_case["mutate_proof"] = mutate
        with pytest.raises(HubError):
            run(worker_case)
