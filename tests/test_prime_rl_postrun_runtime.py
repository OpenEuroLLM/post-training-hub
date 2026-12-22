"""CPU qualification of exact runtime/interpreter/source boundaries; never GPU proof."""

import json
import os
import site
from pathlib import Path
import sys

import pytest

from prelude_hub import prime_rl_postrun_entrypoint as entry
from prelude_hub import prime_rl_postrun_runtime as runtime
from prelude_hub.errors import HubError
from prelude_hub.pinned_files import file_entry
from test_prime_rl_postrun_entrypoint import (
    assembled as assembled_fixture,
    run,
    repin,
    configure_cluster,
)
from test_prime_rl_postrun import save


@pytest.fixture
def assembled(tmp_path):
    return assembled_fixture.__wrapped__(tmp_path)


@pytest.fixture
def bound_runtime(assembled):
    native = assembled["native"]
    (native / "scripts/parity_diagnostics/checkpoint_audit/inspect_optimizer.py").write_text(
        "# synthetic inspector origin\n"
    )
    module = native / "prime_rl/utils/sampler_readback.py"
    module.parent.mkdir(parents=True)
    module.write_text("# synthetic sampler origin\n")
    (module.parent / "run_prepared.py").write_text(
        "import json,sys\nfrom pathlib import Path\n"
        "if __name__ == '__main__':\n"
        "    assert sys.argv[2:] == ['--timeout-seconds', '30']\n"
        "    Path(sys.argv[1], 'native-started.json').write_text(json.dumps({'simulation': True}))\n"
        "    raise SystemExit(0)\n"
    )
    # Keep installed owner packages out of these synthetic import chains.
    for package in (native / "prime_rl", native / "prime_rl/utils", native / "oellm"):
        (package / "__init__.py").write_text("")
    wrapper = Path(runtime.__file__).resolve()
    assembled["profile"]["pinned_files"][str(wrapper)] = file_entry(wrapper)
    interpreter = str(Path(sys.executable))
    for role, spec in assembled["profile"]["stages"].items():
        spec["argv_prefix"] = [
            sys.executable,
            str(wrapper),
            "--stage",
            role,
            "--stage-directory",
            "{stage_directory}",
            "--interpreter",
            interpreter,
            "--interpreter-sha256",
            runtime._sha(Path(interpreter).resolve()),
            "--",
            interpreter,
            "-B",
        ]
    repin(assembled)
    return assembled


@pytest.mark.parametrize("host_bytecode_flag", [False, True])
def test_real_cpu_bootstrap_records_and_requires_interpreter_and_owner_source_proof(bound_runtime, host_bytecode_flag):
    if host_bytecode_flag:
        for spec in bound_runtime["profile"]["stages"].values():
            spec["argv_prefix"].insert(1, "-B")
        save(bound_runtime["bindings"], bound_runtime["profile"])
    result = run(bound_runtime)
    assert result["status"] == "complete" and result["simulation"] is True
    for role in entry._ROLES:
        directory = bound_runtime["output"] / "execution" / role
        report = json.loads((directory / "runtime/runtime.json").read_text())
        assert report["device_identity_verified"] is False
        assert report["interpreter_sha256"] == runtime._sha(Path(sys.executable).resolve())
        assert (
            json.loads((directory / "runtime-verification.json").read_text())[
                "interpreter_source_verified"
            ]
            is True
        )
        assert all((directory / "runtime" / name).is_dir() for name in ("home", "cache", "tmp"))


def test_fake_slurm_gpu_ordinals_are_forwarded_without_comparing_index_spaces(
    bound_runtime, tmp_path, monkeypatch
):
    configure_cluster(bound_runtime, tmp_path, monkeypatch)
    for role in ("readback", "evaluation"):
        bound_runtime["profile"]["stages"][role]["resources"]["gpus"] = 1
    save(bound_runtime["bindings"], bound_runtime["profile"])
    mode = {
        "environment": {
            "ROCR_VISIBLE_DEVICES": "5",
            "HIP_VISIBLE_DEVICES": "0",
            "GPU_DEVICE_ORDINAL": "0",
        }
    }
    save(tmp_path / "mode.json", mode)
    bound_runtime["inference"].write_text(
        '[env_vars]\nHIP_VISIBLE_DEVICES="0"\nGPU_DEVICE_ORDINAL="0"\nROCR_VISIBLE_DEVICES="5"\n'
    )
    result = run(bound_runtime, allocation="42")
    assert result["simulation"] is True
    directory = bound_runtime["output"] / "execution/readback/runtime"
    report = json.loads((directory / "runtime.json").read_text())
    assert report["inherited_selectors"]["ROCR_VISIBLE_DEVICES"] == "5"
    assert report["native_configured_selectors"]["HIP_VISIBLE_DEVICES"] == "0"
    assert report["device_identity_verified"] is False
    audit = json.loads(
        (bound_runtime["output"] / "execution/audit/runtime/runtime.json").read_text()
    )
    assert not any(audit["inherited_selectors"].values())


@pytest.mark.parametrize("fault", ["hash", "missing-origin", "unowned-origin", "physical-selector"])
def test_bootstrap_blocks_wrong_interpreter_or_unretained_owner_before_native_work(
    bound_runtime, fault, monkeypatch
):
    if fault == "hash":
        prefix = bound_runtime["profile"]["stages"]["audit"]["argv_prefix"]
        prefix[prefix.index("--interpreter-sha256") + 1] = "a" * 64
    elif fault == "missing-origin":
        (
            bound_runtime["native"]
            / "scripts/parity_diagnostics/checkpoint_audit/inspect_optimizer.py"
        ).unlink()
    elif fault == "unowned-origin":
        external = bound_runtime["attempt"] / "external-modules"
        (external / "oellm").mkdir(parents=True)
        (external / "oellm/__init__.py").write_text("")
        (external / "oellm/posttrain_retention.py").write_text(
            "raise RuntimeError('must never execute')"
        )
        bound_runtime["profile"]["site"]["environment"]["PYTHONPATH"] = (
            str(external) + ":" + str(bound_runtime["native"])
        )
    else:
        bound_runtime["inference"].write_text('[env_vars]\nROCR_VISIBLE_DEVICES="other"\n')
    repin(bound_runtime)
    with pytest.raises(HubError):
        run(bound_runtime)
    assert not (bound_runtime["output"] / "postrun/result.json").exists()
    role = (
        "evaluation"
        if fault == "unowned-origin"
        else "readback"
        if fault == "physical-selector"
        else "audit"
    )
    assert not (bound_runtime["output"] / "postrun" / role / "report.json").exists()


def test_runtime_prefix_declares_namespace_and_rejects_double_container_owner(bound_runtime):
    prefix = bound_runtime["profile"]["stages"]["audit"]["argv_prefix"]
    assert runtime.deferred_interpreter(prefix, "audit") == sys.executable
    bad = list(prefix)
    bad[bad.index("--stage-directory") + 1] = "/shared/fixed-cache"
    with pytest.raises(ValueError, match="fresh"):
        runtime.deferred_interpreter(bad, "audit")
    bound_runtime["profile"]["site"].update(scheduler="slurm", container="/image.sif")
    save(bound_runtime["bindings"], bound_runtime["profile"])
    with pytest.raises(HubError, match="ownership"):
        run(bound_runtime, allocation="42")
    assert not bound_runtime["output"].exists()


@pytest.mark.parametrize("host", [
    ["/usr/bin/env", "ROCR_VISIBLE_DEVICES=3", sys.executable],
    ["/usr/bin/env", "-u", "ROCR_VISIBLE_DEVICES", sys.executable],
    [sys.executable, "-I"],
    ["/usr/bin/env"],
    ["python"],
    [],
])
def test_host_wrappers_are_rejected_before_assembly_or_selector_capture(bound_runtime, host):
    prefix = bound_runtime["profile"]["stages"]["audit"]["argv_prefix"]
    changed = [*host, *prefix[1:]]
    with pytest.raises(ValueError, match="absolute Python"):
        runtime.deferred_interpreter(changed, "audit")
    bound_runtime["profile"]["stages"]["audit"]["argv_prefix"] = changed
    save(bound_runtime["bindings"], bound_runtime["profile"])
    with pytest.raises(HubError):
        run(bound_runtime)
    assert not bound_runtime["output"].exists()


def stage_case(case, role, tmp_path, monkeypatch):
    from types import SimpleNamespace

    directory = tmp_path / "manual" / "execution" / role
    directory.mkdir(parents=True)
    (directory / "runtime").mkdir()
    expected_cache = runtime._cache_environment(directory / "runtime")
    for key, value in expected_cache.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("PYTHONNOUSERSITE", "1")
    monkeypatch.setattr(site, "ENABLE_USER_SITE", False)
    save(
        directory / "runtime/launch.json",
        {
            "simulation": True,
            "binding": {
                "expected_cache_environment": expected_cache,
                "forwarded_selectors": {key: os.environ.get(key) for key in runtime._SELECTORS},
                "scheduler": {
                    key: value for key, value in os.environ.items() if key.startswith("SLURM_")
                },
            },
        },
    )
    manifest = {
        "pins": {
            **case["profile"]["pinned_files"],
            str(case["inference"]): file_entry(case["inference"]),
        },
        "source_roots": case["profile"]["source_roots"],
        "simulation": True,
        "native_source_root": str(case["native"]),
        "owner_roots": entry._owner_roots(
            case["native"], case["profile"]["source_roots"], entry._ROLES
        ),
    }
    if role == "training":
        manifest["owner_roots"] = {"training": str(case["native"])}
        manifest["bindings"] = {"stages": {"training": {"resources": {"gpus": 0}}}}
        manifest["kind"] = "native_prime_run_inputs"
        manifest["attempt"] = str(directory.parent.parent)
        handoff = directory.parent.parent / "handoff.json"
        save(handoff, {"schema_version": 1, "kind": "prime_rl_preparation"})
        manifest["pins"][str(handoff)] = file_entry(handoff)
    save(directory.parent.parent / "inputs.json", manifest)
    monkeypatch.setenv(
        "HUB_POSTRUN_INPUTS_SHA256", file_entry(directory.parent.parent / "inputs.json")["sha256"]
    )
    monkeypatch.chdir(directory)
    monkeypatch.syspath_prepend(str(case["native"]))
    monkeypatch.syspath_prepend(str(Path(runtime.__file__).parent))
    for name in list(sys.modules):
        if name.startswith(("oellm", "prime_rl", "inspect_optimizer")):
            monkeypatch.delitem(sys.modules, name)
    output = directory.parent.parent / "postrun" / role
    if role == "training":
        owner = ["-m", "prime_rl.utils.run_prepared", str(directory.parent.parent), "--timeout-seconds", "30"]
    elif role == "evaluation":
        owner = ["-m", "oellm.posttrain_retention", "evaluate", "--output", str(output)]
    elif role == "readback":
        owner = [
            str(case["native"] / "scripts/parity_diagnostics/sampler_readback.py"),
            "--config",
            str(case["inference"]),
            "--export",
            str(case["case"]["export"]),
            "--step",
            "7",
            "--output",
            str(output),
        ]
        output.parent.mkdir()
    else:
        owner = [
            str(case["native"] / "scripts/parity_diagnostics/checkpoint_audit/audit_tensors.py"),
            "--output",
            str(output),
        ]
    args = SimpleNamespace(
        stage=role,
        stage_directory=str(directory),
        inside=True,
        argv=["--", *owner],
        interpreter=sys.executable,
        interpreter_sha256=runtime._sha(Path(sys.executable).resolve()),
        worker_launcher_sha256=None,
    )
    return args, manifest, directory


@pytest.mark.parametrize("role", ["training", "audit", "readback", "evaluation"])
def test_inner_bootstrap_directly_executes_pinned_owner_source(
    bound_runtime, tmp_path, monkeypatch, role
):
    args, _, directory = stage_case(bound_runtime, role, tmp_path, monkeypatch)
    original_argv = list(sys.argv)
    try:
        if role == "readback":
            assert runtime.execute(args) == 0
        else:
            with pytest.raises(SystemExit) as stopped:
                runtime.execute(args)
            assert stopped.value.code == 0
    finally:
        sys.argv = original_argv
    assert (directory / "runtime/runtime.json").is_file()


@pytest.mark.parametrize("package", ["regular", "namespace"])
def test_import_chain_rejects_unpinned_parent_before_package_code_runs(
    bound_runtime, tmp_path, monkeypatch, package
):
    if package == "namespace":
        (bound_runtime["native"] / "oellm/__init__.py").unlink()
        repin(bound_runtime)
    _, manifest, _ = stage_case(bound_runtime, "evaluation", tmp_path, monkeypatch)
    outside = tmp_path / "outside"
    (outside / "oellm").mkdir(parents=True)
    marker = outside / "executed"
    if package == "regular":
        (outside / "oellm/__init__.py").write_text(
            f"from pathlib import Path\nPath({str(marker)!r}).touch()\n"
        )
    (outside / "oellm/posttrain_retention.py").symlink_to(
        bound_runtime["native"] / "oellm/posttrain_retention.py"
    )
    monkeypatch.syspath_prepend(str(outside))
    if package == "namespace":
        # This intentional namespace case excludes unrelated installed packages.
        monkeypatch.setattr(sys, "path", [str(outside), str(bound_runtime["native"])])
    with pytest.raises(ValueError, match="pin|source roots"):
        runtime._module_origin("oellm.posttrain_retention", manifest)
    assert not marker.exists()


def test_pinned_package_cannot_redirect_owner_to_an_unretained_module(
    bound_runtime, tmp_path, monkeypatch
):
    outside = tmp_path / "redirect"
    outside.mkdir()
    (outside / "posttrain_retention.py").write_text("raise RuntimeError('must not run')")
    (bound_runtime["native"] / "oellm/__init__.py").write_text(f"__path__ = [{str(outside)!r}]\n")
    repin(bound_runtime)
    _, manifest, _ = stage_case(bound_runtime, "evaluation", tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="initialization changed"):
        runtime._module_origin("oellm.posttrain_retention", manifest)


def fake_container(case, tmp_path):
    container = tmp_path / "apptainer"
    container.write_text(f"""#!{sys.executable}
import os,sys
args=sys.argv[1:]
assert args.pop(0)=='exec'
cwd=None
home=None
while args[0].startswith('--'):
 token=args.pop(0)
 if token in ('--cleanenv','--rocm','--nv'): continue
 option,sep,value=token.partition('=')
 if not sep: value=args.pop(0)
 if option=='--pwd': cwd=value
 if option=='--home': home=value.split(':')[1]
image=args.pop(0)
env={{'PATH':'/usr/bin:/bin','LANG':'C.UTF-8','HOME':home}}
for key,value in os.environ.items():
 if key.startswith('APPTAINERENV_'): env[key[len('APPTAINERENV_'):]]=value
if cwd: os.chdir(cwd)
os.execvpe(args[0],args,env)
""")
    container.chmod(0o755)
    uv = tmp_path / "uv"
    uv.write_text(f"""#!{sys.executable}
import os,sys
index=sys.argv.index('--python')+2
os.execv(sys.argv[index],sys.argv[index:])
""")
    uv.chmod(0o755)
    image, overlay = tmp_path / "image.sif", tmp_path / "overlay.squashfs"
    image.write_text("synthetic container")
    overlay.write_text("synthetic readonly dependencies")
    for path in (container, uv, image, overlay):
        case["profile"]["pinned_files"][str(path)] = file_entry(path)
    return container, uv, image, overlay


def test_actual_fake_container_supports_short_tmp_and_offline_shared_uv_cache(
    bound_runtime, tmp_path
):
    container, uv, image, overlay = fake_container(bound_runtime, tmp_path)
    shared = tmp_path / "shared-offline-uv"
    shared.mkdir()
    for spec in bound_runtime["profile"]["stages"].values():
        prefix = spec["argv_prefix"]
        boundary = prefix.index("--")
        spec["argv_prefix"] = [
            *prefix[: boundary + 1],
            str(container),
            "exec",
            "--cleanenv",
            "--rocm",
            "--pwd",
            str(tmp_path),
            "--overlay=" + str(overlay) + ":ro",
            "--bind",
            "{stage_directory}/runtime/tmp:/hub-tmp",
            "--home",
            "{stage_directory}/runtime/home:/home/fixture",
            str(image),
            "env",
            "PYTHONPATH=" + str(bound_runtime["native"]),
            "TMPDIR=/hub-tmp",
            "VLLM_RPC_BASE_PATH=/hub-tmp",
            "HOME=/home/fixture",
            "UV_CACHE_DIR=" + str(shared),
            str(uv),
            "run",
            "--no-project",
            "--offline",
            "--python",
            sys.executable,
            sys.executable,
            "-B",
        ]
    save(bound_runtime["bindings"], bound_runtime["profile"])
    result = run(bound_runtime, output=tmp_path / ("long-name-" * 20))
    assert result["status"] == "complete"
    report = json.loads(
        (Path(result["output"]) / "execution/evaluation/runtime/runtime.json").read_text()
    )
    assert (
        report["cache_environment"]["TMPDIR"]
        == report["cache_environment"]["VLLM_RPC_BASE_PATH"]
        == "/hub-tmp"
    )
    assert report["cache_environment"]["UV_CACHE_DIR"] == str(shared)


@pytest.mark.parametrize(
    "key",
    [
        "HOME",
        "TMPDIR",
        "VLLM_RPC_BASE_PATH",
        "HF_HOME",
        "HF_HUB_CACHE",
        "HF_DATASETS_CACHE",
        "HUGGINGFACE_HUB_CACHE",
        "UV_CACHE_DIR",
    ],
)
def test_cache_override_cannot_escape_fresh_stage(tmp_path, key):
    with pytest.raises(ValueError, match="escapes"):
        runtime._cache_assignments([key + "=/old/cache"], tmp_path, [])
    with pytest.raises(ValueError, match="absolute"):
        runtime._cache_assignments([key + "=relative"], tmp_path, [])


@pytest.mark.parametrize("key", [*runtime._CACHE_NAMES, "HOME", "TMPDIR", "VLLM_RPC_BASE_PATH"])
def test_cache_overrides_cannot_cross_mount_roots_with_parent_components(tmp_path, key):
    bucket = "home" if key == "HOME" else "tmp" if key in {"TMPDIR", "VLLM_RPC_BASE_PATH"} else "cache"
    binds = [(Path("/fresh-alias"), tmp_path / "runtime" / bucket / "nested")]
    with pytest.raises(ValueError, match="canonical absolute"):
        runtime._cache_assignments([key + "=/fresh-alias/../scratch/shared"], tmp_path, binds)
    runtime._cache_assignments([key + "=/fresh-alias/items"], tmp_path, binds)


def test_reviewed_cache_parent_counterexample_is_rejected_by_full_runtime_parser(bound_runtime, tmp_path):
    container, _, image, _ = fake_container(bound_runtime, tmp_path)
    directory = tmp_path / "stage"
    prefix = [str(container), "exec", "--home", f"{directory / 'runtime/home'}:/home/u",
              "--bind", f"{directory / 'runtime/cache/huggingface'}:/hf", "--bind", "/scratch:/scratch",
              str(image), "env", "HF_HOME=/hf/../scratch/shared", sys.executable]
    manifest = {"pins": bound_runtime["profile"]["pinned_files"], "source_roots": bound_runtime["profile"]["source_roots"]}
    with pytest.raises(ValueError, match="canonical absolute"):
        runtime._runtime_files(prefix, sys.executable, manifest, directory)


@pytest.mark.parametrize(
    "change",
    [
        {},
        {"SLURM_JOB_ID": "bad", "SLURM_STEP_ID": "2"},
        {"SLURM_JOB_ID": "42", "SLURM_STEP_ID": "2"},
        {"SLURM_JOB_ID": "42", "SLURM_STEP_ID": "2", "SLURM_STEP_GPUS": "5"},
        {"APPTAINERENV_HIP_VISIBLE_DEVICES": "9"},
    ],
)
def test_missing_or_overridden_scheduler_bindings_do_not_become_real_runtime(change, tmp_path):
    with pytest.raises(ValueError):
        runtime._environment(
            "readback",
            tmp_path,
            {"HUB_POSTRUN_INPUTS_SHA256": "sha256:" + "a" * 64, **change},
            False,
        )


def test_parser_error_does_not_start_runtime(tmp_path, capsys):
    assert (
        runtime.main(
            [
                "--stage",
                "audit",
                "--stage-directory",
                str(tmp_path),
                "--interpreter",
                sys.executable,
                "--interpreter-sha256",
                "a" * 64,
                "--",
                sys.executable,
            ]
        )
        == 2
    )
    assert "fresh assembled" in capsys.readouterr().err


@pytest.mark.parametrize("role", ["training", "audit", "readback", "evaluation"])
def test_outer_runtime_can_be_executed_with_plain_python_and_fresh_inputs(
    bound_runtime, tmp_path, monkeypatch, role
):
    args, _, directory = stage_case(bound_runtime, role, tmp_path, monkeypatch)
    (directory / "runtime/launch.json").unlink()
    (directory / "runtime").rmdir()
    monkeypatch.setenv("PYTHONPATH", str(bound_runtime["native"]))
    args.inside = False
    args.argv = ["--", sys.executable, "-B", *args.argv[1:]]
    assert runtime.execute(args) == 0
    assert json.loads((directory / "runtime/exit.json").read_text())["exit_code"] == 0
    with pytest.raises(FileExistsError):
        runtime.execute(args)


@pytest.mark.parametrize("failure", [False, True])
def test_training_bootstrap_preserves_multigpu_scheduler_and_native_failure(
    bound_runtime, tmp_path, monkeypatch, failure
):
    if failure:
        module = bound_runtime["native"] / "prime_rl/utils/run_prepared.py"
        module.write_text("raise RuntimeError('retained native training failure')\n")
        repin(bound_runtime)
    args, manifest, directory = stage_case(bound_runtime, "training", tmp_path, monkeypatch)
    (directory / "runtime/launch.json").unlink()
    (directory / "runtime").rmdir()
    manifest["bindings"]["stages"]["training"]["resources"]["gpus"] = 5
    inputs = directory.parent.parent / "inputs.json"
    save(inputs, manifest)
    monkeypatch.setenv("HUB_POSTRUN_INPUTS_SHA256", file_entry(inputs)["sha256"])
    monkeypatch.setenv("PYTHONPATH", str(bound_runtime["native"]))
    monkeypatch.setenv("SLURM_JOB_ID", "42")
    monkeypatch.setenv("SLURM_STEP_ID", "3")
    monkeypatch.setenv("SLURM_STEP_GPUS", "2,3,4,5,6")
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "2,3,4,5,6")
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "0,1,2,3,4")
    args.inside = False
    args.argv = ["--", sys.executable, "-B", *args.argv[1:]]
    assert runtime.execute(args) == (1 if failure else 0)
    observed = json.loads((directory / "runtime/runtime.json").read_text())
    assert observed["inherited_selectors"]["ROCR_VISIBLE_DEVICES"] == "2,3,4,5,6"
    assert observed["inherited_selectors"]["HIP_VISIBLE_DEVICES"] == "0,1,2,3,4"
    assert set(observed["owner_origins"]) == {"prime_rl.utils.run_prepared"}
    assert observed["device_identity_verified"] is False
    assert json.loads((directory / "runtime/exit.json").read_text())["exit_code"] == (1 if failure else 0)
    assert (directory.parent.parent / "native-started.json").exists() is not failure


@pytest.mark.parametrize("resources, assigned", [
    (None, "2,3"), ({"gpus": True}, "2"), ({"gpus": 0}, ""),
    ({"gpus": 2}, "2"), ({"gpus": 2}, "2,2"), ({"gpus": 2}, "2,"),
])
def test_training_requires_distinct_gpu_assignment_matching_retained_resources(tmp_path, resources, assigned):
    with pytest.raises(ValueError, match="Training"):
        runtime._environment("training", tmp_path, {
            "SLURM_JOB_ID": "42", "SLURM_STEP_ID": "3", "SLURM_STEP_GPUS": assigned,
            "ROCR_VISIBLE_DEVICES": assigned, "HUB_POSTRUN_INPUTS_SHA256": "sha256:" + "a" * 64,
        }, False, expected_resources=resources)


def test_training_inner_refuses_module_switch_before_import(bound_runtime, tmp_path, monkeypatch):
    args, _, directory = stage_case(bound_runtime, "training", tmp_path, monkeypatch)
    args.argv[2] = "prime_rl.utils.sampler_readback"
    with pytest.raises(ValueError, match="selected stage owner"):
        runtime.execute(args)
    assert not (directory / "runtime/runtime.json").exists()
    assert not (directory.parent.parent / "native-started.json").exists()


@pytest.mark.parametrize("foreign", [False, True])
def test_training_accepts_only_selected_declared_config_namespace(bound_runtime, tmp_path, monkeypatch, foreign):
    from test_prime_rl_postrun_namespaces import PRIMARY, COMPANION

    native = bound_runtime["native"]
    for package in (native / "prime_rl", native / "prime_rl/utils"):
        (package / "__init__.py").unlink()
    companion = native / "packages/prime-rl-configs"
    (companion / "src/prime_rl/utils").mkdir(parents=True)
    (native / "pyproject.toml").write_text(PRIMARY.replace('src/prime_rl', 'prime_rl'))
    (companion / "pyproject.toml").write_text(COMPANION)
    repin(bound_runtime)
    args, manifest, directory = stage_case(bound_runtime, "training", tmp_path, monkeypatch)
    paths = [str(directory), str(native), str(companion / "src")]
    if foreign:
        outside = tmp_path / "foreign"
        (outside / "prime_rl/utils").mkdir(parents=True)
        (outside / "prime_rl/utils/extra.py").write_text("# unrelated pinned source\n")
        manifest["source_roots"][str(outside)] = entry._inventory(outside)
        paths.append(str(outside))
        inputs = directory.parent.parent / "inputs.json"
        save(inputs, manifest)
        monkeypatch.setenv("HUB_POSTRUN_INPUTS_SHA256", file_entry(inputs)["sha256"])
    monkeypatch.setattr(sys, "path", paths)
    if foreign:
        with pytest.raises(ValueError, match="Native namespace differs"):
            runtime.execute(args, dispatch=False)
        assert not (directory.parent.parent / "native-started.json").exists()
    else:
        assert runtime.execute(args, dispatch=False) == args.argv[1:]
        observed = json.loads((directory / "runtime/runtime.json").read_text())
        assert len(observed["import_chain"]["prime_rl"]["namespace"]) == 2


@pytest.mark.parametrize("key", [
    "APPTAINER_BIND", "APPTAINER_BINDPATH", "APPTAINER_HOME", "APPTAINER_MOUNT",
    "SINGULARITY_BIND", "SINGULARITY_BINDPATH", "SINGULARITY_HOME", "SINGULARITY_MOUNT",
    "APPTAINERENV_HOME", "SINGULARITYENV_HOME",
    *(prefix + suffix for prefix in ("APPTAINER_", "SINGULARITY_") for suffix in (
        "FUSESPEC", "OVERLAY", "NO_HOME", "NO_MOUNT", "SCRATCH", "WORKDIR", "CONTAIN", "CONTAINALL", "ENV_FILE", "UNKNOWN_FUTURE_KNOB")),
    *(prefix + suffix for prefix in ("APPTAINERENV_", "SINGULARITYENV_") for suffix in (
        "PATH", "PREPEND_PATH", "APPEND_PATH", "LD_PRELOAD", "PYTHONPATH", "SLURM_STEP_GPUS", "FUSESPEC")),
])
@pytest.mark.parametrize("value", ["", "/shared:/home"])
def test_inherited_container_mount_settings_fail_before_runtime_execution(bound_runtime, tmp_path, monkeypatch, key, value):
    args, _, directory = stage_case(bound_runtime, "audit", tmp_path, monkeypatch)
    (directory / "runtime/launch.json").unlink()
    (directory / "runtime").rmdir()
    args.inside = False
    args.argv = ["--", sys.executable, "-B", *args.argv[1:]]
    monkeypatch.setenv(key, value)
    monkeypatch.setattr(runtime.subprocess, "run", lambda *args, **kwargs: pytest.fail("runtime must not launch"))
    with pytest.raises(ValueError, match="Unsupported inherited container") as failure:
        runtime.execute(args)
    assert key in str(failure.value) and "runtime profile" in str(failure.value)
    assert not (directory / "runtime/launch.json").exists()


@pytest.mark.parametrize("prefix", ["APPTAINER_", "SINGULARITY_"])
@pytest.mark.parametrize("name", ["CACHEDIR", "TMPDIR"])
def test_container_image_cache_and_temp_are_host_settings_only(tmp_path, prefix, name):
    key = prefix + name
    inherited = {"HUB_POSTRUN_INPUTS_SHA256": "sha256:" + "a" * 64, key: "/shared/image-tool-state"}
    environment, report = runtime._environment("audit", tmp_path, inherited, True)
    assert environment[key] == "/shared/image-tool-state"
    assert environment["TMPDIR"] == str(tmp_path / "tmp")
    assert environment["APPTAINERENV_HF_HOME"] == str(tmp_path / "cache/huggingface")
    assert "/shared/image-tool-state" not in report["expected_cache_environment"].values()
    inherited[key] = "relative/image-cache"
    with pytest.raises(ValueError, match="paths must be absolute"):
        runtime._environment("audit", tmp_path, inherited, True)


@pytest.mark.parametrize("prefix", ["APPTAINERENV_", "SINGULARITYENV_"])
@pytest.mark.parametrize("name", [*runtime._CACHE_NAMES, "TMPDIR", "VLLM_RPC_BASE_PATH", "PYTHONDONTWRITEBYTECODE", "PYTHONNOUSERSITE", "HUB_POSTRUN_INPUTS_SHA256"])
def test_only_adapter_controlled_forwarding_is_inherited_and_overwritten(tmp_path, prefix, name):
    inherited = {"SLURM_JOB_ID": "42", "SLURM_STEP_ID": "2", "SLURM_STEP_GPUS": "5",
                 "ROCR_VISIBLE_DEVICES": "5", "HIP_VISIBLE_DEVICES": "0", "HUB_POSTRUN_INPUTS_SHA256": "sha256:" + "a" * 64,
                 prefix + name: "stale-value-must-not-reach-inner-runtime"}
    environment, report = runtime._environment("readback", tmp_path, inherited, False)
    assert environment[prefix + name] == environment[name] != "stale-value-must-not-reach-inner-runtime"
    assert environment[prefix + "ROCR_VISIBLE_DEVICES"] == "5"
    assert environment[prefix + "HIP_VISIBLE_DEVICES"] == "0"
    assert report["device_identity_verified"] is False


def test_standalone_runtime_main_keeps_native_nonzero_exit(bound_runtime, tmp_path, monkeypatch):
    import runpy

    args, _, directory = stage_case(bound_runtime, "audit", tmp_path, monkeypatch)
    (directory / "runtime/launch.json").unlink()
    (directory / "runtime").rmdir()
    monkeypatch.setenv("PYTHONPATH", str(bound_runtime["native"]))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            runtime.__file__,
            "--stage",
            "audit",
            "--stage-directory",
            str(directory),
            "--interpreter",
            sys.executable,
            "--interpreter-sha256",
            args.interpreter_sha256,
            "--",
            sys.executable,
            "-B",
            *args.argv[1:],
        ],
    )
    with pytest.raises(SystemExit) as stopped:
        runpy.run_path(runtime.__file__, run_name="__main__")
    assert stopped.value.code == 0


def test_environment_keeps_hip_logical_zero_and_blanks_audit(tmp_path):
    original = {
        "HUB_POSTRUN_INPUTS_SHA256": "sha256:" + "a" * 64,
        "SLURM_JOB_ID": "42",
        "SLURM_STEP_ID": "3",
        "SLURM_STEP_GPUS": "5",
        "ROCR_VISIBLE_DEVICES": "5",
        "HIP_VISIBLE_DEVICES": "0",
    }
    environment, report = runtime._environment("readback", tmp_path, original, False)
    assert environment["APPTAINERENV_ROCR_VISIBLE_DEVICES"] == "5"
    assert environment["SINGULARITYENV_HIP_VISIBLE_DEVICES"] == "0"
    assert report["device_identity_verified"] is False
    environment, _ = runtime._environment(
        "audit", tmp_path, {**original, "SLURM_STEP_GPUS": ""}, False
    )
    assert all(environment[key] == "" for key in runtime._SELECTORS)


def test_missing_or_ambiguous_native_suffix_and_bad_adapter_are_rejected(bound_runtime):
    with pytest.raises(ValueError, match="Exactly one"):
        runtime._split("readback", [sys.executable])
    prefix = bound_runtime["profile"]["stages"]["audit"]["argv_prefix"]
    prefix[prefix.index("--stage") + 1] = "evaluation"
    save(bound_runtime["bindings"], bound_runtime["profile"])
    with pytest.raises(HubError, match="Invalid pinned"):
        run(bound_runtime)


def test_later_stage_cannot_rewrite_an_earlier_runtime_proof(bound_runtime):
    path = bound_runtime["native"] / "oellm/posttrain_retention.py"
    text = path.read_text().replace("sys.exit(payload.get('exit_code',0))", "")
    path.write_text(
        text + "\n(root.parents[1]/'execution/audit/runtime/runtime.json').write_text('{}')\n"
    )
    repin(bound_runtime)
    with pytest.raises(HubError, match="Pinned input changed"):
        run(bound_runtime)
    assert not (bound_runtime["output"] / "postrun/result.json").exists()
    assert (bound_runtime["output"] / "postrun/evaluation-execution.json").is_file()


def test_failed_native_owner_retains_scheduler_terminal_and_actual_exit(
    bound_runtime, tmp_path, monkeypatch
):
    configure_cluster(bound_runtime, tmp_path, monkeypatch)
    payload = bound_runtime["native"] / "audit-payload.json"
    value = json.loads(payload.read_text())
    value["exit_code"] = 19
    save(payload, value)
    repin(bound_runtime)
    with pytest.raises(HubError, match="audit exited 19"):
        run(bound_runtime, allocation="42")
    output = bound_runtime["output"]
    assert json.loads((output / "execution/audit/receipt.json").read_text())["exit_code"] == 19
    assert (output / "execution/audit/terminal.json").is_file()
    assert (output / "postrun/audit-execution.json").is_file()
    assert (output / "postrun/audit-terminal.json").is_file()
    assert not (output / "postrun/result.json").exists()


def test_readback_config_preserves_the_same_physical_rocr_mask(
    bound_runtime, tmp_path, monkeypatch
):
    bound_runtime["inference"].write_text(
        '[env_vars]\nROCR_VISIBLE_DEVICES="5"\nHIP_VISIBLE_DEVICES="0"\n'
    )
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "5")
    args, _, directory = stage_case(bound_runtime, "readback", tmp_path, monkeypatch)
    assert runtime.execute(args) == 0
    value = json.loads((directory / "runtime/runtime.json").read_text())
    assert value["native_configured_selectors"]["HIP_VISIBLE_DEVICES"] == "0"


def test_container_cannot_mount_shared_storage_over_automatic_fresh_cache(bound_runtime, tmp_path):
    container, _, image, _ = fake_container(bound_runtime, tmp_path)
    directory = tmp_path / "fresh" / "execution" / "evaluation"
    prefix = [
        str(container),
        "exec",
        "--cleanenv",
        "--home",
        str(directory / "runtime/home") + ":/home/fixture",
        "--bind",
        str(tmp_path / "shared") + ":" + str(directory / "runtime/cache"),
        str(image),
        sys.executable,
    ]
    manifest = {
        "pins": bound_runtime["profile"]["pinned_files"],
        "source_roots": bound_runtime["profile"]["source_roots"],
    }
    with pytest.raises(ValueError, match="escapes"):
        runtime._runtime_files(prefix, sys.executable, manifest, directory)


@pytest.mark.parametrize("launcher", ["apptainer", "singularity"])
def test_env_cannot_hide_nested_container_home_bind_or_overlay_options(bound_runtime, tmp_path, launcher):
    container, _, image, overlay = fake_container(bound_runtime, tmp_path)
    nested = container.with_name(launcher)
    if nested != container:
        nested.write_bytes(container.read_bytes())
    env = Path("/usr/bin/env").resolve()
    pins = bound_runtime["profile"]["pinned_files"]
    pins[str(env)] = file_entry(env)
    pins[str(nested)] = file_entry(nested)
    directory = tmp_path / "stage"
    prefix = [str(env), "PROFILE=retained", str(nested), "exec",
              "--home", "/shared/home:" + str(directory / "runtime/home"),
              "--bind", "/shared/cache:" + str(directory / "runtime/cache"),
              "--overlay", str(overlay) + ":rw", str(image), sys.executable]
    manifest = {"pins": pins, "source_roots": bound_runtime["profile"]["source_roots"]}
    with pytest.raises(ValueError, match="Nested container"):
        runtime._runtime_files(prefix, sys.executable, manifest, directory)


@pytest.mark.parametrize("target", [
    "runtime/home/.config/vendor", "runtime/cache/unknown/nested", "runtime/tmp/work",
    "alias/home/.config/vendor", "alias/cache/unknown/nested", "alias/tmp/work",
    "alias/parent/runtime/cache/unknown/nested", "alias/parent/runtime/tmp/work",
    "alias/tmp/../home/.config/vendor",
])
def test_descendant_mounts_cannot_replace_fresh_state_with_shared_directories(bound_runtime, tmp_path, target):
    container, _, image, _ = fake_container(bound_runtime, tmp_path)
    directory = tmp_path / "stage"
    fresh = directory / "runtime"
    aliases = tmp_path / "alias"
    destination = tmp_path / target if target.startswith("alias/") else directory / target
    binds = [f"{fresh / 'home'}:{aliases / 'home'}", f"{fresh / 'cache'}:{aliases / 'cache'}",
             f"{fresh / 'tmp'}:{aliases / 'tmp'}", f"{directory}:{aliases / 'parent'}",
             f"{tmp_path / 'shared'}:{destination}"]
    prefix = [str(container), "exec", "--home", f"{fresh / 'home'}:{aliases / 'home'}",
              "--bind", ",".join(binds), str(image), sys.executable]
    manifest = {"pins": bound_runtime["profile"]["pinned_files"], "source_roots": bound_runtime["profile"]["source_roots"]}
    with pytest.raises(ValueError, match="canonical absolute" if ".." in target else "bind escapes"):
        runtime._runtime_files(prefix, sys.executable, manifest, directory)


def test_parent_mounts_fresh_child_mounts_and_assignment_paths_stay_supported(bound_runtime, tmp_path):
    container, _, image, _ = fake_container(bound_runtime, tmp_path)
    directory = tmp_path / "shared_silo/fresh-stage"
    fresh = directory / "runtime"
    prefix = [str(container), "exec", "--home", f"{fresh / 'home'}:/home/fixture",
              "--bind", ",".join([
                  f"{tmp_path / 'shared_silo'}:{tmp_path / 'shared_silo'}",
                  f"{fresh / 'tmp'}:/hub-tmp", f"{fresh / 'tmp/worker'}:/hub-tmp/worker",
                  f"{fresh / 'cache/huggingface/data'}:{fresh / 'cache/huggingface/data'}",
              ]), str(image), "env", "TMPDIR=/hub-tmp", "DATA=/some/apptainer",
              "OTHER=/some/singularity", sys.executable]
    manifest = {"pins": bound_runtime["profile"]["pinned_files"], "source_roots": bound_runtime["profile"]["source_roots"]}
    expected = runtime._runtime_files(prefix, sys.executable, manifest, directory)
    assert expected["TMPDIR"] == "/hub-tmp" and expected["HOME"] == "/home/fixture"


@pytest.mark.parametrize("alias", ["home", "cache", "tmp"])
@pytest.mark.parametrize("consistent", [False, True])
@pytest.mark.parametrize("normalized", [False, True])
def test_ancestor_mounts_must_preserve_the_corresponding_fresh_host_path(bound_runtime, tmp_path, alias, consistent, normalized):
    container, _, image, _ = fake_container(bound_runtime, tmp_path)
    directory = tmp_path / "stage"
    fresh = directory / "runtime"
    parent = tmp_path / "container-alias"
    target = parent / "padding/.." if normalized else parent
    parent_source = fresh if consistent else tmp_path / "shared"
    home_target = parent / "home" if alias == "home" else tmp_path / "separate-home-alias"
    prefix = [str(container), "exec", "--home", f"{fresh / 'home'}:{home_target}",
              "--bind", f"{fresh / alias}:{parent / alias},{parent_source}:{target}",
              str(image), sys.executable]
    manifest = {"pins": bound_runtime["profile"]["pinned_files"], "source_roots": bound_runtime["profile"]["source_roots"]}
    if normalized:
        with pytest.raises(ValueError, match="canonical absolute"):
            runtime._runtime_files(prefix, sys.executable, manifest, directory)
    elif consistent:
        assert runtime._runtime_files(prefix, sys.executable, manifest, directory)["HOME"] == str(home_target)
    else:
        with pytest.raises(ValueError, match="ancestor bind shadows"):
            runtime._runtime_files(prefix, sys.executable, manifest, directory)


def test_nonfresh_parent_alias_is_allowed_only_when_its_mapping_is_truthful(bound_runtime, tmp_path):
    container, _, image, _ = fake_container(bound_runtime, tmp_path)
    directory = tmp_path / "stage"
    fresh = directory / "runtime"
    parent = tmp_path / "container-alias"
    prefix = [str(container), "exec", "--home", f"{fresh / 'home'}:{parent / 'runtime/home'}",
              "--bind", f"{fresh / 'cache'}:{parent / 'runtime/cache'},{directory}:{parent}",
              str(image), sys.executable]
    manifest = {"pins": bound_runtime["profile"]["pinned_files"], "source_roots": bound_runtime["profile"]["source_roots"]}
    assert runtime._runtime_files(prefix, sys.executable, manifest, directory)["HOME"] == str(parent / "runtime/home")


@pytest.mark.parametrize("option", ["--bind", "--home", "--pwd"])
@pytest.mark.parametrize("target", ["//home", "/home/../home", "/home/./u", "/home//u", "/home/u/"])
def test_noncanonical_container_destinations_fail_before_mount_mapping(bound_runtime, tmp_path, option, target):
    container, _, image, _ = fake_container(bound_runtime, tmp_path)
    directory = tmp_path / "stage"
    prefix = [str(container), "exec"]
    if option != "--home":
        prefix += ["--home", f"{directory / 'runtime/home'}:/home/u"]
    value = f"{directory / 'runtime/home'}:{target}" if option == "--home" else f"/shared:{target}" if option == "--bind" else target
    prefix += [option, value, str(image), sys.executable]
    manifest = {"pins": bound_runtime["profile"]["pinned_files"], "source_roots": bound_runtime["profile"]["source_roots"]}
    with pytest.raises(ValueError, match="canonical absolute"):
        runtime._runtime_files(prefix, sys.executable, manifest, directory)


def test_combined_result_explicitly_binds_every_runtime_proof(bound_runtime):
    result = run(bound_runtime)
    assert Path(result["result_path"]) == bound_runtime["output"] / "result.json"
    assert (
        result["runtime_provenance_verified"] is True
        and result["device_identity_verified"] is False
    )
    assert (
        result["native_result"]["sha256"]
        == file_entry(Path(result["native_result"]["path"]))["sha256"]
    )
    for pins in result["runtime_proofs"].values():
        assert len(pins) == 4
        for path, pin in pins.items():
            assert file_entry(Path(path)) == pin


def test_env_split_string_selector_override_is_rejected_before_execution(bound_runtime):
    spec = bound_runtime["profile"]["stages"]["audit"]
    prefix = spec["argv_prefix"]
    boundary = prefix.index("--")
    spec["argv_prefix"] = [
        *prefix[: boundary + 1],
        "/usr/bin/env",
        "--split-string=ROCR_VISIBLE_DEVICES=999",
        sys.executable,
        "-B",
    ]
    env = Path("/usr/bin/env").resolve()
    bound_runtime["profile"]["pinned_files"][str(env)] = file_entry(env)
    save(bound_runtime["bindings"], bound_runtime["profile"])
    with pytest.raises(HubError, match="env wrapper"):
        run(bound_runtime)
    assert not bound_runtime["output"].exists()


def test_inner_runtime_rejects_changed_same_variable_selector(bound_runtime, tmp_path, monkeypatch):
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "5")
    args, _, directory = stage_case(bound_runtime, "evaluation", tmp_path, monkeypatch)
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "999")
    with pytest.raises(ValueError, match="changed an inherited"):
        runtime.execute(args)
    assert not (directory / "runtime/runtime.json").exists()


def test_final_wrapper_publication_rechecks_pins_after_native_service_returns(
    bound_runtime, monkeypatch
):
    original = entry.service.run_postrun

    def changed(**kwargs):
        result = original(**kwargs)
        (bound_runtime["output"] / "execution/audit/runtime/runtime.json").write_text("{}")
        return result

    monkeypatch.setattr(entry.service, "run_postrun", changed)
    with pytest.raises(HubError, match="Pinned input changed"):
        run(bound_runtime)
    assert (bound_runtime["output"] / "postrun/result.json").is_file()
    assert not (bound_runtime["output"] / "result.json").exists()


def test_pinned_namespace_owner_remains_supported_in_an_isolated_import_path(
    bound_runtime, tmp_path, monkeypatch
):
    (bound_runtime["native"] / "oellm/__init__.py").unlink()
    repin(bound_runtime)
    _, manifest, _ = stage_case(bound_runtime, "evaluation", tmp_path, monkeypatch)
    monkeypatch.setattr(sys, "path", [str(bound_runtime["native"])])
    origin, chain = runtime._module_origin("oellm.posttrain_retention", manifest)
    assert Path(origin) == bound_runtime["native"] / "oellm/posttrain_retention.py"
    assert chain["oellm"] == {"namespace": [str(bound_runtime["native"] / "oellm")]}


@pytest.mark.parametrize("home", [None, "/shared/home", "/shared/home:/home/fixture"])
def test_container_home_must_be_explicitly_bound_to_this_fresh_stage(bound_runtime, tmp_path, home):
    container, _, image, _ = fake_container(bound_runtime, tmp_path)
    prefix = [str(container), "exec", "--cleanenv"]
    if home is not None:
        prefix += ["--home", home]
    prefix += [str(image), sys.executable]
    manifest = {
        "pins": bound_runtime["profile"]["pinned_files"],
        "source_roots": bound_runtime["profile"]["source_roots"],
    }
    with pytest.raises(ValueError, match="fresh.*home|home.*fresh"):
        runtime._runtime_files(prefix, sys.executable, manifest, tmp_path / "stage")


@pytest.mark.parametrize("key", [*runtime._CACHE_NAMES, "HOME", "TMPDIR", "VLLM_RPC_BASE_PATH"])
def test_inner_runtime_rejects_each_effective_cache_or_home_mismatch(
    bound_runtime, tmp_path, monkeypatch, key
):
    args, _, directory = stage_case(bound_runtime, "evaluation", tmp_path, monkeypatch)
    monkeypatch.setenv(key, "/shared/wrong-state")
    with pytest.raises(ValueError, match="Actual inner HOME/cache/tmp"):
        runtime.execute(args)
    assert not (directory / "runtime/runtime.json").exists()


@pytest.mark.parametrize("enabled", [True, False])
def test_user_site_must_be_disabled_by_environment_before_native_start(
    bound_runtime, tmp_path, monkeypatch, enabled
):
    args, _, _ = stage_case(bound_runtime, "evaluation", tmp_path, monkeypatch)
    if enabled:
        monkeypatch.setattr(site, "ENABLE_USER_SITE", True)
    else:
        monkeypatch.setenv("PYTHONNOUSERSITE", "0")
    with pytest.raises(ValueError, match="disable user site"):
        runtime.execute(args)


@pytest.mark.parametrize("exception", ["KeyError", "ValueError", "OSError", "IndexError"])
def test_native_exceptions_keep_traceback_and_original_python_failure_exit(
    bound_runtime, exception
):
    script = (
        bound_runtime["native"] / "scripts/parity_diagnostics/checkpoint_audit/audit_tensors.py"
    )
    script.write_text(
        script.read_text().replace(
            "sys.exit(payload.get('exit_code',0))", f"raise {exception}('native-owner-failure')"
        )
    )
    repin(bound_runtime)
    with pytest.raises(HubError, match="audit exited 1"):
        run(bound_runtime)
    receipt = json.loads((bound_runtime["output"] / "execution/audit/receipt.json").read_text())
    assert receipt["exit_code"] == 1
    assert "Traceback (most recent call last)" in receipt["stderr"]
    assert exception in receipt["stderr"] and "native-owner-failure" in receipt["stderr"]


@pytest.mark.parametrize("role", ["audit", "evaluation"])
def test_native_python_import_path_has_normal_owner_entrypoint_first(bound_runtime, role):
    script = bound_runtime["native"] / (
        "scripts/parity_diagnostics/checkpoint_audit/audit_tensors.py"
        if role == "audit"
        else "oellm/posttrain_retention.py"
    )
    code = script.read_text()
    assertion = (
        f"import sys,pathlib\nassert {str(Path(runtime.__file__).parent)!r} not in sys.path\n"
    )
    assertion += (
        f"assert sys.path[0] == {str(script.parent)!r}\n"
        if role == "audit"
        else "assert sys.path[0] == str(pathlib.Path.cwd())\n"
    )
    script.write_text(assertion + code)
    repin(bound_runtime)
    assert run(bound_runtime)["status"] == "complete"


def test_a_second_pinned_prime_tree_cannot_supply_selected_helper(bound_runtime, tmp_path):
    import shutil

    other = tmp_path / "other-prime"
    shutil.copytree(bound_runtime["native"] / "prime_rl", other / "prime_rl")
    marker = tmp_path / "wrong-initializer-ran"
    (other / "prime_rl/__init__.py").write_text(f"from pathlib import Path\nPath({str(marker)!r}).touch()\n")
    bound_runtime["profile"]["source_roots"][str(other)] = entry._inventory(other)
    bound_runtime["profile"]["site"]["environment"]["PYTHONPATH"] = (
        str(other) + ":" + str(bound_runtime["native"])
    )
    save(bound_runtime["bindings"], bound_runtime["profile"])
    with pytest.raises(HubError, match="readback exited 2"):
        run(bound_runtime)
    receipt = json.loads((bound_runtime["output"] / "execution/readback/receipt.json").read_text())
    assert "selected decision/evaluator source" in receipt["stderr"]
    assert not marker.exists()
    assert not (bound_runtime["output"] / "postrun/readback/report.json").exists()


def test_two_complete_evaluator_owners_are_ambiguous_before_submission(bound_runtime, tmp_path):
    other = tmp_path / "other-evaluator"
    target = other / "src/oellm/posttrain_retention.py"
    target.parent.mkdir(parents=True)
    target.write_text("# another pinned owner")
    bound_runtime["profile"]["source_roots"][str(other)] = entry._inventory(other)
    save(bound_runtime["bindings"], bound_runtime["profile"])
    with pytest.raises(HubError, match="exactly one.*evaluation"):
        run(bound_runtime)
    assert not bound_runtime["output"].exists()


def test_evaluator_src_layout_and_inventoried_prime_package_links_remain_supported(
    bound_runtime, tmp_path
):
    evaluator, prime = tmp_path / "evaluator", tmp_path / "linked-prime"
    (evaluator / "src").mkdir(parents=True)
    prime.mkdir()
    (bound_runtime["native"] / "oellm").rename(evaluator / "src/oellm")
    (bound_runtime["native"] / "prime_rl").rename(prime / "prime_rl")
    (bound_runtime["native"] / "prime_rl").symlink_to(prime / "prime_rl", target_is_directory=True)
    roots = bound_runtime["profile"]["source_roots"]
    roots[str(evaluator)] = entry._inventory(evaluator)
    roots[str(prime)] = entry._inventory(prime)
    roots[str(bound_runtime["native"])] = entry._inventory(
        bound_runtime["native"], links=True, source_roots=roots
    )
    bound_runtime["profile"]["site"]["environment"]["PYTHONPATH"] = (
        str(evaluator / "src") + ":" + str(bound_runtime["native"])
    )
    save(bound_runtime["bindings"], bound_runtime["profile"])
    assert run(bound_runtime)["status"] == "complete"
    retained = json.loads((bound_runtime["output"] / "inputs.json").read_text())
    assert retained["owner_roots"]["evaluation"] == str(evaluator / "src")
    assert retained["native_source_root"] == str(bound_runtime["native"])


@pytest.mark.parametrize("fault", ["cache", "attribute", "index"])
def test_slurm_consumer_failure_always_retains_reason_receipt_and_terminal(
    bound_runtime, tmp_path, monkeypatch, fault
):
    configure_cluster(bound_runtime, tmp_path, monkeypatch)
    if fault == "index":

        def malformed(*args):
            raise IndexError("malformed proof index")

        monkeypatch.setattr(entry, "_verify_runtime", malformed)
    else:
        script = (
            bound_runtime["native"] / "scripts/parity_diagnostics/checkpoint_audit/audit_tensors.py"
        )
        mutation = (
            "value=[]"
            if fault == "attribute"
            else "value=json.loads(report.read_text());value['cache_environment']['HOME']='/shared/wrong'"
        )
        script.write_text(
            script.read_text().replace("sys.exit(payload.get('exit_code',0))", "")
            + "\nreport=pathlib.Path.cwd()/'runtime/runtime.json'\n"
            + mutation
            + "\nreport.write_text(json.dumps(value))\n"
        )
        repin(bound_runtime)
    with pytest.raises(HubError):
        run(bound_runtime, allocation="42")
    stage = bound_runtime["output"] / "execution/audit"
    assert (stage / "failure.json").is_file()
    assert (stage / "receipt.json").is_file() and (stage / "terminal.json").is_file()
    assert (bound_runtime["output"] / "postrun/audit-execution.json").is_file()
    assert (bound_runtime["output"] / "postrun/audit-terminal.json").is_file()
    assert not (bound_runtime["output"] / "result.json").exists()


def test_shared_uv_cache_requires_a_real_offline_uv_contract(tmp_path):
    for prefix in (
        ["UV_CACHE_DIR=/shared/cache", "/bin/python", "--offline"],
        ["UV_CACHE_DIR=/shared/cache", "UV_OFFLINE=0"],
    ):
        with pytest.raises(ValueError, match="escapes"):
            runtime._cache_assignments(prefix, tmp_path, [])
    for prefix in (
        ["UV_CACHE_DIR=/shared/cache", "/bin/uv", "run", "--offline", "/bin/python"],
        ["UV_CACHE_DIR=/shared/cache", "UV_OFFLINE=1"],
        ["UV_CACHE_DIR=/shared/cache/../offline-cache", "UV_OFFLINE=1"],
    ):
        runtime._cache_assignments(prefix, tmp_path, [])
