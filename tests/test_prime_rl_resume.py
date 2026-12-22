"""Public resume delegates through actual CPU subprocess/runtime boundaries.

Native modules below are explicit synthetic shims. Real checkpoint compatibility
is a separate opt-in qualification; these tests never claim training recovery.
"""

from copy import deepcopy
import json
from pathlib import Path
import sys

import pytest

from prelude_hub import native_cli, prime_rl_resume as resume, prime_rl_postrun_entrypoint as entry
from prelude_hub import prime_rl_postrun_runtime as runtime
from prelude_hub.prime_rl_status import status_prepared
from prelude_hub.pinned_files import file_entry
from prelude_hub.errors import HubError
from prepared_rl_fixture import digest, pin, save
from test_prime_rl_component_completion import case as case


@pytest.fixture
def recovery_case(case, tmp_path):
    prepared, handoff = case["prepared"], case["handoff"]
    for name in handoff["files"]:
        (prepared / name).write_text(
            "{}" if name.endswith(".json") else "# synthetic configuration\n"
        )
    parent = tmp_path / "parent"
    parent.mkdir()
    (parent / "fixture").write_bytes(b"synthetic parent")
    save(
        prepared / "parent.json",
        {"directory": str(parent), "files": {"fixture": pin(parent / "fixture")}},
    )
    document = {"schema_version": 1, "inputs": {}, "restore": None}
    save(prepared / "recovery.json", document)
    handoff["files"]["recovery.json"] = ""
    handoff["plan"]["recovery"] = {"sha256": digest(document), "resume_step": None}
    handoff["files"] = {name: pin(prepared / name)["sha256"] for name in handoff["files"]}
    save(prepared / "handoff.json", handoff)
    native = tmp_path / "native"
    owner = native / "src/prime_rl/utils"
    config = native / "packages/prime-rl-configs/src/prime_rl/utils"
    owner.mkdir(parents=True)
    config.mkdir(parents=True)
    (native / "pyproject.toml").write_text(
        '[tool.uv.sources]\nprime-rl-configs={path="packages/prime-rl-configs",editable=true}\n[tool.hatch.build.targets.wheel]\npackages=["src/prime_rl"]\n'
    )
    (native / "packages/prime-rl-configs/pyproject.toml").write_text(
        '[project]\nname="prime-rl-configs"\n[tool.hatch.build.targets.wheel]\npackages=["src/prime_rl"]\n'
    )
    (owner / "run_prepared.py").write_text(
        "# Native run owner origin, not executed by the recovery shim\n"
    )
    (owner / "checkpoint_recovery.py").write_text("""import json,os
from pathlib import Path
def seal(source, step, output):
    if os.environ.get('RECOVERY_FIXTURE_FAIL'): raise ValueError('synthetic incomplete checkpoint')
    value={'schema_version':1,'inputs':{},'restore':{'step':step}}
    with output.open('x') as stream: json.dump(value,stream)
""")
    (config / "prepare_components.py").write_text("""import json,hashlib,shutil
from pathlib import Path
def prepare(*, trainer, orchestrator, inference, deployment, judge, bindings, output, pin_parent, recovery):
    assert pin_parent is True and judge is None
    source=trainer.parent
    output.mkdir()
    handoff=json.loads((source/'handoff.json').read_text())
    for name in handoff['files']: shutil.copyfile(source/name,output/name)
    shutil.copyfile(bindings,output/'bindings.json')
    shutil.copyfile(recovery,output/'recovery.json')
    document=json.loads(recovery.read_text())
    handoff['run_dir']=str(output/'run')
    handoff['plan']['recovery']={'sha256':hashlib.sha256(json.dumps(document,sort_keys=True,separators=(',',':')).encode()).hexdigest(),'resume_step':document['restore']['step']}
    handoff['files']={name:hashlib.sha256((output/name).read_bytes()).hexdigest() for name in handoff['files']}
    (output/'handoff.json').write_text(json.dumps(handoff))
""")
    python = str(Path(sys.executable).resolve())
    spec = {
        "argv_prefix": [python, "-B"],
        "resources": {"nodes": 1, "gpus": 0, "cpus": 1, "memory_mb": 128},
        "timeout_seconds": 30,
    }
    profile = {
        "schema_version": 1,
        "site": {
            "schema_version": 1,
            "name": "recovery-cpu-shim",
            "scheduler": "local",
            "work_root": str(tmp_path),
            "storage_root": str(tmp_path),
            "environment": {
                "PYTHONPATH": f"{native / 'src'}:{native / 'packages/prime-rl-configs/src'}"
            },
        },
        "controller_environment": {},
        "pinned_files": {python: file_entry(Path(python))},
        "source_roots": {str(native): entry._inventory(native)},
        "stages": {"recovery": deepcopy(spec), "training": {**spec, "native_timeout_seconds": 20}},
    }
    profile_path = tmp_path / "profile.json"
    save(profile_path, profile)
    return {
        **case,
        "native": native,
        "profile": profile,
        "bindings": profile_path,
        "output": tmp_path / "new",
    }


def with_runtime(case):
    python = str(Path(sys.executable).resolve())
    case["profile"]["stages"]["recovery"]["argv_prefix"] = [
        python,
        "-B",
        str(Path(runtime.__file__).resolve()),
        "--stage",
        "recovery",
        "--stage-directory",
        "{stage_directory}",
        "--interpreter",
        python,
        "--interpreter-sha256",
        runtime._sha(python),
        "--",
        python,
        "-B",
    ]
    save(case["bindings"], case["profile"])


def prepare(case, **changes):
    kwargs = {
        "prepared": case["prepared"],
        "step": 2,
        "output": case["output"],
        "bindings": case["bindings"],
        "allocation": None,
        **changes,
    }
    return resume._prepare(**kwargs)


@pytest.mark.parametrize("verified", [False, True])
def test_actual_subprocess_prepares_fresh_output_and_retains_runtime_proof(recovery_case, verified):
    if verified:
        with_runtime(recovery_case)
    original = {
        path: path.read_bytes() for path in recovery_case["prepared"].glob("*") if path.is_file()
    }
    operation = prepare(recovery_case)
    result = json.loads((operation / "result.json").read_text())
    assert result["status"] == "prepared" and result["simulation"] is True
    assert bool(result["runtime_proofs"]) is verified
    assert all(path.read_bytes() == value for path, value in original.items())
    assert not (recovery_case["output"] / "execution").exists()
    assert not (recovery_case["output"] / "run").exists()
    with pytest.raises(HubError, match="fresh output"):
        prepare(recovery_case)


def test_explicit_new_host_placement_is_pinned_and_sent_to_native(recovery_case, tmp_path):
    placement = tmp_path / "placement.json"
    save(placement, {"TRAINER_HOST": "new-host"})
    operation = prepare(recovery_case, placement=placement)
    manifest = json.loads((operation / "inputs.json").read_text())
    assert manifest["pins"][str(placement)] == file_entry(placement)
    assert json.loads((recovery_case["output"] / "bindings.json").read_text()) == {
        "TRAINER_HOST": "new-host"
    }


def test_normal_resume_calls_unchanged_run_after_preparation(recovery_case, monkeypatch):
    from prelude_hub import prime_rl_run

    calls = []

    def run(path, **kwargs):
        assert (path / "handoff.json").is_file()
        calls.append((path, kwargs))
        return {"kind": "native_prime_run", "status": "completed"}

    monkeypatch.setattr(prime_rl_run, "run_prepared", run)
    result = resume.resume_prepared(
        recovery_case["prepared"],
        step=2,
        output=recovery_case["output"],
        bindings=recovery_case["bindings"],
    )
    assert result["status"] == "completed"
    assert calls == [
        (recovery_case["output"], {"bindings": recovery_case["bindings"], "allocation": None})
    ]


def test_run_failure_retains_successful_preparation_and_distinct_failure(
    recovery_case, monkeypatch
):
    from prelude_hub import prime_rl_run

    def fail(*args, **kwargs):
        raise HubError("TEST", "synthetic run refusal")

    monkeypatch.setattr(prime_rl_run, "run_prepared", fail)
    with pytest.raises(HubError, match="run refusal"):
        resume.resume_prepared(
            recovery_case["prepared"],
            step=2,
            output=recovery_case["output"],
            bindings=recovery_case["bindings"],
        )
    operation = recovery_case["output"].with_name("new.recovery")
    assert (operation / "result.json").is_file()
    assert json.loads((operation / "run-failure.json").read_text())["stage"] == "training"


def test_native_prepare_failure_is_retained_and_offline_status_reports_it(recovery_case):
    recovery_case["profile"]["site"]["environment"]["RECOVERY_FIXTURE_FAIL"] = "1"
    save(recovery_case["bindings"], recovery_case["profile"])
    with pytest.raises(HubError):
        prepare(recovery_case)
    status = status_prepared(recovery_case["output"])
    assert status["status"] == "failed" and status["liveness"] == "unknown"
    assert "Recovery preparation: failed" in native_cli.summary(status).replace(
        "recovery", "Recovery"
    )
    assert (
        recovery_case["output"].with_name("new.recovery") / "execution/recovery/receipt.json"
    ).is_file()


@pytest.mark.parametrize(
    "fault",
    [
        "step",
        "parent_path",
        "source",
        "missing_stage",
        "allocation",
        "missing_file",
        "nodes",
        "gpus",
    ],
)
def test_preflight_refusal_leaves_no_claim(recovery_case, fault):
    kwargs = {}
    if fault == "step":
        kwargs["step"] = True
    elif fault == "parent_path":
        kwargs["output"] = recovery_case["prepared"] / "new"
    elif fault == "source":
        kwargs["output"] = recovery_case["native"] / "new"
    elif fault == "missing_stage":
        del recovery_case["profile"]["stages"]["recovery"]
    elif fault == "allocation":
        kwargs["allocation"] = "123"
    elif fault == "missing_file":
        (recovery_case["prepared"] / "recovery.json").unlink()
    else:
        recovery_case["profile"]["stages"]["recovery"]["resources"][fault] = 2
    save(recovery_case["bindings"], recovery_case["profile"])
    with pytest.raises((HubError, FileNotFoundError)):
        prepare(recovery_case, **kwargs)
    assert not recovery_case["output"].with_name("new.recovery").exists()


def test_input_errors_get_resume_specific_context(tmp_path):
    with pytest.raises(HubError, match="Cannot prepare native recovery"):
        resume.resume_prepared(
            tmp_path / "missing", step=2, output=tmp_path / "new", bindings=tmp_path / "profile"
        )


@pytest.mark.parametrize("placement", [None, "placement.json"])
def test_public_cli_requires_explicit_step_output_and_dispatches(
    tmp_path, monkeypatch, capsys, placement
):
    calls = []

    def run(path, **kwargs):
        calls.append((path, kwargs))
        return {
            "kind": "native_prime_run",
            "status": "completed",
            "prepared": str(kwargs["output"]),
            "execution": "/execution",
            "qualification": "unassessed",
            "simulation": True,
        }

    monkeypatch.setattr(resume, "resume_prepared", run)
    argv = [
        "--workspace",
        str(tmp_path),
        "prime-rl",
        "resume",
        "old",
        "--step",
        "2",
        "--output",
        "new",
        "--bindings",
        "profile",
        "--allocation",
        "123",
        "--json",
    ]
    if placement:
        argv += ["--placement", placement]
    assert native_cli.main(argv) == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True
    assert calls == [
        (
            tmp_path / "old",
            {
                "step": 2,
                "output": tmp_path / "new",
                "bindings": tmp_path / "profile",
                "allocation": "123",
                "placement": tmp_path / placement if placement else None,
            },
        )
    ]


@pytest.mark.parametrize("judge", [False, True])
def test_worker_only_delegates_native_calls_and_preserves_explicit_placement(
    tmp_path, monkeypatch, judge
):
    import runpy
    from types import SimpleNamespace
    from prelude_hub import prime_rl_recovery_worker as worker

    calls = []
    monkeypatch.setitem(
        sys.modules,
        "prime_rl.utils.checkpoint_recovery",
        SimpleNamespace(seal=lambda *args: calls.append(("seal", args))),
    )
    monkeypatch.setitem(
        sys.modules,
        "prime_rl.utils.prepare_components",
        SimpleNamespace(prepare=lambda **kwargs: calls.append(("prepare", kwargs))),
    )
    request = tmp_path / "request.json"
    save(
        request,
        {
            "prepared": str(tmp_path / "old"),
            "output": str(tmp_path / "new"),
            "step": 3,
            "judge": judge,
            "placement": str(tmp_path / "placement.json"),
        },
    )
    if judge:
        monkeypatch.setattr(sys, "argv", [worker.__file__, str(request)])
        runpy.run_path(worker.__file__, run_name="__main__")
    else:
        worker.execute(request)
    assert calls[0] == ("seal", (tmp_path / "old", 3, tmp_path / "recovery.json"))
    assert calls[1][1]["bindings"] == tmp_path / "placement.json"
    assert calls[1][1]["judge"] == (tmp_path / "old/judge.template.toml" if judge else None)
    assert calls[1][1]["pin_parent"] is True


@pytest.mark.parametrize("gpus", [0, 1])
def test_recovery_runtime_preserves_explicit_gpu_assignment(tmp_path, gpus):
    environment = {
        "SLURM_JOB_ID": "42",
        "SLURM_STEP_ID": "7",
        "SLURM_STEP_GPUS": "2" if gpus else "",
        "ROCR_VISIBLE_DEVICES": "2" if gpus else "",
        "HUB_POSTRUN_INPUTS_SHA256": "sha256:" + "a" * 64,
    }
    resolved, proof = runtime._environment(
        "recovery", tmp_path, environment, False, expected_resources={"gpus": gpus}
    )
    assert (
        proof["forwarded_selectors"]["ROCR_VISIBLE_DEVICES"] == environment["ROCR_VISIBLE_DEVICES"]
    )
    assert resolved["APPTAINERENV_ROCR_VISIBLE_DEVICES"] == environment["ROCR_VISIBLE_DEVICES"]
    with pytest.raises(ValueError, match="Recovery needs"):
        runtime._environment(
            "recovery", tmp_path, environment, False, expected_resources={"gpus": 1 - gpus}
        )


def test_recovery_offline_status_preserves_incomplete_and_rejects_wrong_output(tmp_path):
    root = tmp_path / "new"
    request = tmp_path / "new.recovery/request.json"
    save(request, {"output": str(root)})
    assert status_prepared(root)["status"] == "incomplete"
    save(request, {"output": "/elsewhere"})
    with pytest.raises(HubError, match="another output"):
        status_prepared(root)


def test_recovery_enabled_failed_status_explains_explicit_resume(recovery_case):
    save(recovery_case["prepared"] / "execution/failure.json", {"error": "synthetic failure"})
    status = status_prepared(recovery_case["prepared"])
    assert status["status"] == "failed"
    assert f"hub prime-rl resume {recovery_case['prepared']} --step N" in status["next"]
    assert "stopped-task record" in status["next"]


def test_runtime_observes_both_native_owner_origins_in_process(recovery_case, monkeypatch, request):
    from types import SimpleNamespace

    with_runtime(recovery_case)
    saved_modules = {
        name: module
        for name, module in sys.modules.items()
        if name == "prime_rl" or name.startswith("prime_rl.")
    }
    for name in saved_modules:
        sys.modules.pop(name)

    def restore_modules():
        for name in list(sys.modules):
            if name == "prime_rl" or name.startswith("prime_rl."):
                sys.modules.pop(name)
        sys.modules.update(saved_modules)

    request.addfinalizer(restore_modules)
    operation = prepare(recovery_case)
    directory = operation / "execution/recovery/runtime"
    manifest = json.loads((operation / "inputs.json").read_text())
    launch = json.loads((directory / "launch.json").read_text())
    before = json.loads((directory / "runtime.json").read_text())
    (directory / "runtime.json").unlink()
    monkeypatch.setattr(runtime.site, "ENABLE_USER_SITE", False)
    monkeypatch.setattr(sys, "path", list(sys.path))
    for key, value in {
        **launch["binding"]["expected_cache_environment"],
        **launch["binding"]["forwarded_selectors"],
        **launch["binding"]["scheduler"],
        "PYTHONNOUSERSITE": "1",
    }.items():
        if value is None:
            monkeypatch.delenv(key, raising=False)
        else:
            monkeypatch.setenv(key, value)
    monkeypatch.syspath_prepend(str(recovery_case["native"] / "src"))
    monkeypatch.syspath_prepend(str(recovery_case["native"] / "packages/prime-rl-configs/src"))
    sys.path.insert(0, str(operation))  # Real Python reserves argv-script position zero.
    args = SimpleNamespace(
        stage="recovery",
        interpreter=before["declared_interpreter"],
        interpreter_sha256=before["interpreter_sha256"],
    )
    worker = str(Path(resume.__file__).with_name("prime_rl_recovery_worker.py"))
    runtime._inside(args, [worker, str(operation / "request.json")], manifest, directory)
    assert (
        json.loads((directory / "runtime.json").read_text())["owner_origins"]
        == before["owner_origins"]
    )
    assert runtime._split("recovery", ["/python", "-B", worker, "/request"]) == (
        ["/python", "-B"],
        [worker, "/request"],
    )


def test_worker_launcher_deferral_is_not_a_controller_file_pin(recovery_case, monkeypatch):
    with_runtime(recovery_case)
    prefix = recovery_case["profile"]["stages"]["recovery"]["argv_prefix"]
    boundary = prefix.index("--")
    prefix[boundary:] = [
        "--worker-launcher-sha256",
        "a" * 64,
        "--",
        "/worker/apptainer",
        "exec",
        "/runtime.sif",
        sys.executable,
    ]
    save(recovery_case["bindings"], recovery_case["profile"])

    def stop(*args, **kwargs):
        assert kwargs["worker_launcher"]["path"] == "/worker/apptainer"
        raise HubError("TEST", "Reached deferred worker preflight")

    monkeypatch.setattr(runtime, "preflight_prefix", stop)
    with pytest.raises(HubError, match="Reached deferred"):
        prepare(recovery_case)
    assert not recovery_case["output"].with_name("new.recovery").exists()


def test_recovery_host_is_explicit_without_mutating_training_site(recovery_case):
    from dataclasses import replace
    from prelude_hub.execution import Site, _bound, JobSpec

    profile = recovery_case["profile"]
    site = Site.from_dict(
        {**profile["site"], "scheduler": "slurm", "node_names": ["node3", "node1", "node2"]},
        base=recovery_case["bindings"].parent,
    )
    selected = resume._recovery_site(site, {"node_names": ["node2"]})
    assert selected.node_names == ("node2",) and site.node_names == ("node1", "node2", "node3")
    job = JobSpec(
        ("/bin/true",),
        site.work_root,
        resources={"nodes": 1, "gpus": 0, "cpus": 1, "memory_mb": 128},
    )
    assert _bound(job, selected)[1]["nodes"] == 1
    assert _bound(replace(job, resources={**job.resources, "nodes": 3}), site)[1]["nodes"] == 3
    assert resume._recovery_site(
        replace(site, node_names=None), {"node_names": ["node4"]}
    ).node_names == ("node4",)
    for spec in (
        {},
        {"node_names": []},
        {"node_names": ["node1", "node2"]},
        {"node_names": ["other"]},
        {"node_names": ["bad host"]},
    ):
        with pytest.raises(HubError, match="recovery.node_names"):
            resume._recovery_site(site, spec)
    with pytest.raises(HubError):
        resume._recovery_site(replace(site, scheduler="local"), {"node_names": ["node1"]})


def test_hub_rejection_after_native_handoff_blocks_status_and_ordinary_run(
    recovery_case, monkeypatch
):
    from prelude_hub.prime_rl_run import run_prepared

    original = entry._CheckedBackend.run

    def reject_after_native(checked, job):
        original(checked, job)
        assert (recovery_case["output"] / "handoff.json").is_file()
        raise HubError("TEST", "Synthetic post-native provenance rejection")

    monkeypatch.setattr(entry._CheckedBackend, "run", reject_after_native)
    with pytest.raises(HubError, match="post-native"):
        prepare(recovery_case)
    status = status_prepared(recovery_case["output"])
    assert status["kind"] == "native_prime_recovery_status" and status["status"] == "failed"
    with pytest.raises(HubError, match="Hub rejected this recovery preparation"):
        run_prepared(recovery_case["output"], bindings=recovery_case["bindings"])
    assert not (recovery_case["output"] / "execution").exists()


@pytest.mark.parametrize("fault", [None, "handoff", "missing_result"])
def test_accepted_recovery_is_bound_before_run_or_status(recovery_case, fault):
    from prelude_hub.prime_rl_recovery_evidence import accepted_preparation

    operation = prepare(recovery_case)
    root = recovery_case["output"]
    result = operation / "result.json"
    if fault == "handoff":
        (root / "handoff.json").write_text((root / "handoff.json").read_text() + "\n")
    elif fault == "missing_result":
        result.unlink()
    if fault:
        with pytest.raises((HubError, FileNotFoundError)):
            accepted_preparation(root, file_entry(root / "handoff.json"))
        assert status_prepared(root)["status"] == "incomplete"
    else:
        assert str(result) in accepted_preparation(root, file_entry(root / "handoff.json"))
        assert status_prepared(root)["status"] == "prepared"


@pytest.mark.parametrize("worker", ["matching", "wrong", "missing"])
def test_shared_adapter_uses_its_pinned_worker_before_claim(recovery_case, tmp_path, worker):
    import shutil

    with_runtime(recovery_case)
    shared = tmp_path / "immutable-hub"
    shared.mkdir()
    adapter = shared / "prime_rl_postrun_runtime.py"
    target = shared / "prime_rl_recovery_worker.py"
    shutil.copyfile(runtime.__file__, adapter)
    if worker == "matching":
        shutil.copyfile(Path(resume.__file__).with_name(target.name), target)
    elif worker == "wrong":
        target.write_text("# stale worker\n")
    profile = recovery_case["profile"]
    profile["source_roots"][str(shared)] = entry._inventory(shared)
    prefix = profile["stages"]["recovery"]["argv_prefix"]
    prefix[prefix.index(str(Path(runtime.__file__).resolve()))] = str(adapter)
    save(recovery_case["bindings"], profile)
    if worker == "matching":
        operation = prepare(recovery_case)
        proof = json.loads((operation / "execution/recovery/runtime/runtime.json").read_text())
        assert proof["owner_origins"]["script"]["path"] == str(target)
        assert str(target) in json.loads((operation / "job.json").read_text())["argv"]
    else:
        with pytest.raises((HubError, FileNotFoundError)):
            prepare(recovery_case)
        assert not recovery_case["output"].with_name("new.recovery").exists()


def test_preclaim_allocation_budget_covers_preparation_and_training(recovery_case, monkeypatch):
    checks = []
    monkeypatch.setattr(
        entry, "_check_allocation_time", lambda backend, job: checks.append(job.timeout_seconds)
    )
    prepare(recovery_case)
    assert checks == [60, 30]


def test_status_summary_accepts_older_metadata_without_recovery_fields(recovery_case):
    status = status_prepared(recovery_case['prepared'])
    status.pop('recovery_capture')
    status.pop('recovery')
    rendered = native_cli.summary(status)
    assert 'Current liveness: unknown' in rendered
    assert 'Recovery capture:' not in rendered
