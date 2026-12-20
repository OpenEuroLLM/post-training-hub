"""Exercise public Hub postrun with actual native CPU resident-weight checks.

Requires bubblewrap, existing CPU HF/native evaluation dependencies and Hub dev dependencies.
Uses the repository's supplied pytest fixture builders for simulated training,
optimizer audit and sampler readback. Model loading, CPU forwards, native scoring,
resident-weight checks and normalization are real. No installations or site calls.

Example:
  python qualification/native_eval/hub_resident.py --hub . --native /path/oellm-eval \
      --python /path/cpu/bin/python --output /tmp/fresh-postrun-qualification

The internal worker records one deliberate device override: the native retention
owner currently fixes cuda:0, so this simulated fixture changes only that to cpu.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys


def pin(path):
    path = Path(path)
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"sha256": "sha256:" + digest, "bytes": path.stat().st_size}


def inventory(root):
    result = {}
    for path in sorted(Path(root).rglob("*")):
        if path.is_symlink():
            raise ValueError(f"Qualification source/evidence must not contain symlinks: {path}")
        if path.is_file() and "__pycache__" not in path.parts:
            result[path.relative_to(root).as_posix()] = pin(path)
    return result


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def cpu_environment():
    return {
        "PYTHONDONTWRITEBYTECODE": "1",
        "CUDA_VISIBLE_DEVICES": "",
        "HF_HUB_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "OMP_NUM_THREADS": "1",
        "TOKENIZERS_PARALLELISM": "false",
    }


def cache_environment(output):
    return {
        name: str(output / "cache" / directory)
        for name, directory in {
            "HF_HOME": "huggingface",
            "HF_DATASETS_CACHE": "datasets",
            "XDG_CACHE_HOME": "xdg",
            "TORCH_HOME": "torch",
            "TMPDIR": "tmp",
        }.items()
    }


def controller_state(hub):
    return {"controller": inventory(hub / "src/prelude_hub"), "hub_launcher": pin(hub / "hub")}


def isolated_run(command, output, cwd, env, stdout, stderr, timeout=240):
    """Own the complete PID namespace, including stages that create new sessions."""
    bubblewrap = shutil.which("bwrap")
    if not bubblewrap:
        raise ValueError("bubblewrap is required; unconfined execution is never a fallback")
    argv = [
        bubblewrap,
        "--unshare-pid",
        "--unshare-net",
        "--die-with-parent",
        "--new-session",
        "--ro-bind",
        "/",
        "/",
        "--bind",
        str(output),
        str(output),
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        *command,
    ]
    process = subprocess.Popen(
        argv,
        cwd=cwd,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=stdout,
        stderr=stderr,
        start_new_session=True,
    )
    try:
        return process.wait(timeout=timeout)
    finally:
        # Timeout and operator interruption must also reap detached stage sessions.
        if process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()


def worker(argv):
    parser = argparse.ArgumentParser(description="Private CPU qualification worker")
    parser.add_argument(
        "--fixture-fault", choices=["none", "missing-report", "changed-journal"], required=True
    )
    parser.add_argument("--fixture-preserve", type=Path, required=True)
    parser.add_argument("--fixture-native", type=Path, required=True)
    args, native = parser.parse_known_args(argv)
    if (
        native[:3] != ["-m", "oellm.posttrain_retention", "evaluate"]
        or "--simulation" not in native
    ):
        raise ValueError("CPU qualification only wraps explicitly simulated retention evaluate")
    from oellm import posttrain_hf_runtime, posttrain_resident, posttrain_retention
    from oellm import posttrain_routes, posttrain_runtime

    modules = [
        posttrain_retention,
        posttrain_routes,
        posttrain_hf_runtime,
        posttrain_runtime,
        posttrain_resident,
    ]
    origins = {module.__name__: Path(module.__file__).resolve() for module in modules}
    if any(not path.is_relative_to(args.fixture_native.resolve()) for path in origins.values()):
        raise ValueError("Native evaluator imports escaped the retained source snapshot")
    output = Path(native[native.index("--output") + 1]).resolve()
    original_bind = posttrain_retention.bind

    def bind_cpu(source, inputs, **choices):
        if choices.get("simulation") is not True:
            raise ValueError("CPU device override requires permanent simulation ancestry")
        case = original_bind(source, inputs, **choices)
        original = json.loads(json.dumps(case))
        if case["device"] != "cuda:0":
            raise ValueError("Native device default changed; review this fixture override")
        case["device"] = "cpu"
        Path(inputs, "case.json").write_text(json.dumps(case, indent=2) + "\n")
        save(
            output / "cpu-fixture-override.json",
            {
                "simulation": True,
                "override": {"device": {"before": "cuda:0", "after": "cpu"}},
                "authored_native_case": original,
                "effective_case": case,
                "all_other_case_fields_unchanged": {
                    k: v for k, v in original.items() if k != "device"
                }
                == {k: v for k, v in case.items() if k != "device"},
                "native_sources": {
                    name: {"path": str(path), **pin(path)} for name, path in origins.items()
                },
                "model_loading_scoring_and_proof_shimmed": False,
            },
        )
        return case

    # This deliberate, retained fixture override never replaces model/scoring/proof code.
    posttrain_retention.bind = bind_cpu
    status = posttrain_retention.main(native[2:])
    if status:
        return status
    candidate = json.loads((output / "candidate.json").read_text())
    if candidate["simulation"] is not True or candidate["runtime_model_verified"] is not False:
        raise ValueError("Synthetic ancestry was promoted by native evaluation")
    if args.fixture_fault != "none":
        original = inventory(output)
        shutil.copytree(output, args.fixture_preserve)
        if inventory(args.fixture_preserve) != original:
            raise ValueError("Pristine native copy changed before fault injection")
        job = output / "attempt/job-000"
        target = job / (
            "runtime-report.json"
            if args.fixture_fault == "missing-report"
            else "runtime-calls.jsonl"
        )
        before = pin(target)
        if args.fixture_fault == "missing-report":
            target.unlink()
        else:
            with target.open("ab") as stream:
                stream.write(b"\n")
        save(
            output / "fixture-fault.json",
            {
                "simulation": True,
                "fault": args.fixture_fault,
                "target": str(target),
                "original_pin": before,
                "pristine_directory": str(args.fixture_preserve),
                "pristine_inventory": original,
                "native_exit_before_fault": 0,
                "process_exit_after_fault": 0,
                "boundary": "after successful native normalization, before Hub collection",
            },
        )
    return 0


def prepare(args):
    """Freeze native sources and assemble the existing explicitly synthetic ports."""
    args.output.mkdir(parents=True, exist_ok=False)
    for directory in cache_environment(args.output).values():
        Path(directory).mkdir(parents=True, exist_ok=True)
    native = args.output / "native-source"
    before = inventory(args.native / "oellm")
    shutil.copytree(
        args.native / "oellm", native / "oellm", ignore=shutil.ignore_patterns("__pycache__")
    )
    if before != inventory(args.native / "oellm") or before != inventory(native / "oellm"):
        raise ValueError("Native source changed while copying")
    helper_source = args.native / "qualification/native_resident.py"
    helper = native / "qualification/native_resident.py"
    helper.parent.mkdir()
    shutil.copy2(helper_source, helper)
    if pin(helper) != pin(helper_source):
        raise ValueError("Native qualification helper changed while copying")
    sys.path[:0] = [str(native), str(args.hub / "src"), str(args.hub / "tests")]
    from test_prime_rl_postrun_entrypoint import assembled
    from prelude_hub import prime_rl_postrun_entrypoint as entry
    from prelude_hub.pinned_files import file_entry
    from oellm import posttrain_model, posttrain_routes
    import yaml

    spec = importlib.util.spec_from_file_location("native_resident_fixture", helper)
    fixture = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixture)
    request = fixture.fixture(args.output / "model-fixture", architecture="qwen3", dtype="bfloat16")
    workspace = args.output / "workspace"
    workspace.mkdir()
    case = assembled.__wrapped__(workspace)  # Deliberate reuse of Hub dev/test fixtures.
    shutil.copytree(request["model"], case["case"]["export"], dirs_exist_ok=True)
    shutil.rmtree(case["native"] / "oellm")  # Remove the old fake evaluator package.
    (case["native"] / "evaluation-payload.json").unlink()
    payload = case["native"] / "audit-payload.json"
    value = json.loads(payload.read_text())
    for name, report in value["files"].items():
        if Path(name).name == "report.json":
            report["hf_export_files"] = posttrain_model.inventory(case["case"]["export"])["files"]
            report["simulation"] = True
    payload.write_text(json.dumps(value, indent=2) + "\n")
    source = case["source"] / "resident-cpu"
    source.mkdir()
    shutil.copy2(args.output / "model-fixture/task-inputs/data.jsonl", source / "test.jsonl")
    task = yaml.load(
        (args.output / "model-fixture/task-inputs/task.yaml").read_text(),
        Loader=posttrain_routes._TaskLoader,
    )
    task.pop("process_results")  # Retention uses the unchanged native built-in MCQ scorer.
    template = source / "native-template.yaml"
    template.write_text(yaml.safe_dump(task, sort_keys=False))
    manifest = {
        "schema_version": 1,
        "simulation": True,
        "population": "development-source-windows",
        "origin": "six synthetic offline rows; no benchmark-quality claim",
        "tasks": {
            "resident-cpu": {
                "dataset": "synthetic-local/resident-cpu",
                "revision": None,
                "config": "local",
                "language": "en",
                "num_fewshot": 0,
                "native_template_sha256": pin(template)["sha256"],
                "splits": {"test": {"rows": 6, "sha256": pin(source / "test.jsonl")["sha256"]}},
            }
        },
    }
    (case["source"] / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    case["evaluation_options"].write_text(
        json.dumps(
            [
                "--source",
                str(case["source"]),
                "--candidate",
                "synthetic-qwen3-postrun",
                "--round-id",
                "cpu-resident",
                "--subset-items",
                "2",
                "--seed",
                "464",
                "--runtime-verification",
                "hf-resident-v1",
            ],
            indent=2,
        )
        + "\n"
    )
    adapter = args.output / "adapter/hub_resident.py"
    adapter.parent.mkdir()
    shutil.copy2(__file__, adapter)
    profile = case["profile"]
    profile["site"]["environment"] = {
        **cpu_environment(),
        **cache_environment(args.output),
        "PYTHONPATH": str(native) + ":" + str(case["native"]),
    }
    profile["source_roots"] = {
        str(path): entry._inventory(path) for path in [case["native"], native, adapter.parent]
    }
    profile["pinned_files"][str(adapter)] = file_entry(adapter)
    for stage in profile["stages"].values():
        stage["resources"].update(cpus=1, gpus=0, memory_mb=2048)
        stage["timeout_seconds"] = 180
        if "native_timeout_seconds" in stage:
            stage["native_timeout_seconds"] = 120
    save(
        args.output / "scope.json",
        {
            "simulation": True,
            "gpu_used": False,
            "site_accessed": False,
            "real": [
                "Hub CLI/execution/evidence collection",
                "native Qwen3 CPU loading/forwards/scoring",
                "resident proof and native normalization",
            ],
            "shimmed": [
                "training controls",
                "optimizer audit",
                "sampler/readback",
                "cuda:0 device selection changed to cpu",
            ],
            "hub_head": git(args.hub, "rev-parse", "HEAD"),
            "native_head": git(args.native, "rev-parse", "HEAD"),
            "native_status": git(args.native, "status", "--short"),
            "packages": {
                name: importlib.metadata.version(name)
                for name in [
                    "lm_eval",
                    "torch",
                    "transformers",
                    "safetensors",
                    "tokenizers",
                    "accelerate",
                    "datasets",
                ]
            },
            "native_source_files": inventory(native),
            "qualifier": {"path": str(adapter), **pin(adapter)},
            "interpreter": {"path": str(args.python), **pin(args.python)},
            "lifecycle_isolation": "bubblewrap PID/network namespaces; source paths unchanged; only output writable",
            "dev_fixture_sources": {
                name: pin(args.hub / "tests" / name)
                for name in [
                    "test_prime_rl_postrun.py",
                    "test_prime_rl_postrun_entrypoint.py",
                    "readback_fixture.py",
                ]
            },
        },
    )
    return case, native, adapter


def run_case(args, case, native, adapter, expected_source, label, fault):
    from oellm import posttrain_routes

    record = args.output / "cli" / label
    record.mkdir(parents=True)
    profile = json.loads(json.dumps(case["profile"]))
    pristine = args.output / "pristine" / label
    pristine.parent.mkdir(exist_ok=True)
    profile["stages"]["evaluation"]["argv_prefix"] = [
        str(args.python),
        "-B",
        str(adapter),
        "_worker",
        "--fixture-fault",
        fault,
        "--fixture-preserve",
        str(pristine),
        "--fixture-native",
        str(native),
    ]
    bindings = args.output / "profiles" / (label + ".json")
    save(bindings, profile)
    outputs = args.output / "workspace/outputs"
    outputs.mkdir(exist_ok=True)
    output = outputs / label
    before = inventory(outputs)
    source = controller_state(args.hub)
    if source != expected_source:
        raise ValueError("Controller source changed since qualification began")
    shutil.copytree(
        args.hub / "src/prelude_hub",
        record / "source-controller",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    command = [
        str(args.hub / "hub"),
        "prime-rl",
        "postrun",
        str(case["attempt"]),
        "--bindings",
        str(bindings),
        "--evaluation-options",
        str(case["evaluation_options"]),
        "--output",
        str(output),
        "--json",
    ]
    if inventory(record / "source-controller") != source["controller"]:
        raise ValueError("Controller source changed while copying")
    shutil.copy2(args.hub / "hub", record / "hub-launcher")
    save(record / "command.json", command)
    if (
        pin(record / "hub-launcher") != source["hub_launcher"]
        or controller_state(args.hub) != source
    ):
        raise ValueError("Public launcher or controller changed while copying")
    save(
        record / "source-state.json",
        {
            **source,
            "hub_status": git(args.hub, "status", "--short"),
            "hub_head": git(args.hub, "rev-parse", "HEAD"),
        },
    )
    started = datetime.now(timezone.utc).isoformat()
    try:
        with (
            (record / "stdout.log").open("wb") as stdout,
            (record / "stderr.log").open("wb") as stderr,
        ):
            exit_code = isolated_run(
                command,
                args.output,
                outputs.parent,
                {
                    **os.environ,
                    **cpu_environment(),
                    **cache_environment(args.output),
                    "PATH": str(args.python.parent) + ":" + os.environ["PATH"],
                },
                stdout,
                stderr,
            )
    finally:
        observed_source = controller_state(args.hub)
        save(
            record / "source-state-after.json",
            {**observed_source, "unchanged": observed_source == source},
        )
    if observed_source != source:
        raise ValueError("Public launcher or controller changed during invocation")
    result = {
        "simulation": True,
        "fault": fault,
        "cli_exit_code": exit_code,
        "started_at": started,
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "output": str(output),
    }
    save(record / "process.json", result)
    after = inventory(outputs)
    if any(after.get(path) != value for path, value in before.items()):
        raise ValueError("A fresh attempt changed previous evidence")
    if fault == "none":
        if exit_code != 0:
            raise ValueError(f"Public postrun failed; inspect {record / 'stderr.log'}")
        accepted = json.loads((output / "result.json").read_text())
        candidate = json.loads((output / "postrun/evaluation/candidate.json").read_text())
        if (
            accepted["simulation"] is not True
            or accepted["runtime_model_verified"] is not False
            or accepted["release_eligible"] is not False
            or accepted["descendant_reuse_allowed"] is not False
            or candidate["runtime_evidence"]["status"] != "verified_simulated_fixture"
            or accepted["runtime_evidence"] != candidate["runtime_evidence"]
        ):
            raise ValueError("Hub changed or promoted the native simulated evidence")
        if posttrain_routes.normalize(output / "postrun/evaluation/attempt") != candidate:
            raise ValueError("Native normalization did not reproduce the accepted candidate")
        result["status"] = "passed"
    else:
        execution = json.loads((output / "postrun/evaluation-execution.json").read_text())
        if exit_code != 2 or execution["exit_code"] != 0 or (output / "result.json").exists():
            raise ValueError(
                f"Hub failed to reject proof drift after native exit zero; inspect {record}"
            )
        if posttrain_routes.normalize(pristine / "attempt") != json.loads(
            (pristine / "candidate.json").read_text()
        ):
            raise ValueError("Pristine native candidate changed")
        try:
            posttrain_routes.normalize(output / "postrun/evaluation/attempt")
        except (ValueError, OSError) as error:
            result["native_rejection"] = {"type": type(error).__name__, "message": str(error)}
        else:
            raise ValueError("Native owner accepted missing/changed resident evidence")
        result.update(status="rejected_by_hub_after_native_exit_zero", native_evaluation_exit=0)
    save(record / "qualification.json", result)
    return {
        **result,
        "receipt": {
            "path": str(record / "qualification.json"),
            **pin(record / "qualification.json"),
        },
    }


def qualify(args):
    os.environ.update(cpu_environment())
    os.environ.update(cache_environment(args.output))
    expected_source = controller_state(args.hub)
    case, native, adapter = prepare(args)
    cases = [
        run_case(args, case, native, adapter, expected_source, label, fault)
        for label, fault in [
            ("success", "none"),
            ("missing-report", "missing-report"),
            ("changed-journal", "changed-journal"),
            ("recovery", "none"),
        ]
    ]
    receipt = {
        "schema_version": 1,
        "status": "passed",
        "simulation": True,
        "site_accessed": False,
        "gpu_used": False,
        "runtime_model_verified": False,
        "release_eligible": False,
        "cases": cases,
        "scope": "Real CPU evaluator resident proof; training/optimizer/sampler ports remain simulated.",
    }
    save(args.output / "qualification.json", receipt)
    print(json.dumps(receipt, indent=2))
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["_worker"]:
        return worker(argv[1:])
    inside = argv[:1] == ["_qualify"]
    if inside:
        argv = argv[1:]
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    for name in ["hub", "native", "output", "python"]:
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args(argv)
    for name in ["hub", "native", "output", "python"]:
        setattr(args, name, getattr(args, name).absolute())
    if not shutil.which("bwrap"):
        parser.error("bubblewrap is required; unconfined execution is never a fallback")
    if (args.python.parent / "python3").resolve() != args.python.resolve():
        parser.error(
            "The public Hub launcher's python3 must resolve to the selected CPU interpreter"
        )
    if inside:
        return qualify(args)
    os.execve(
        args.python,
        [str(args.python), "-B", str(Path(__file__).resolve()), "_qualify", *argv],
        {**os.environ, **cpu_environment()},
    )


if __name__ == "__main__":
    raise SystemExit(main())
