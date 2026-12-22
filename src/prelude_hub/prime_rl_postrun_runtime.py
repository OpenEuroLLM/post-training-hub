"""Pinned, stateless container adapter for native RL and postrun commands.

The outer process owns fresh scratch directories and forwards scheduler bindings.
The inner bootstrap verifies the actual interpreter and owner source before the
native command runs. This module deliberately depends only on the standard library.
"""
import argparse
import hashlib
import importlib.machinery
import importlib.util
import json
import os
from pathlib import Path
import re
import runpy
import site
import subprocess
import sys
import tomllib

_SELECTORS = ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL")
_CACHE_NAMES = {"HF_HOME": "huggingface", "XDG_CACHE_HOME": "xdg", "TORCH_HOME": "torch", "TORCH_EXTENSIONS_DIR": "torch-extensions",
                "TRITON_CACHE_DIR": "triton", "VLLM_CACHE_ROOT": "vllm", "MIOPEN_USER_DB_PATH": "miopen",
                "MIOPEN_CUSTOM_CACHE_DIR": "miopen", "AMD_COMGR_CACHE_DIR": "comgr", "UV_CACHE_DIR": "uv",
                "HF_HUB_CACHE": "huggingface/hub", "HUGGINGFACE_HUB_CACHE": "huggingface/hub", "HF_DATASETS_CACHE": "huggingface/datasets"}


def _need(condition, message):
    if not condition:
        raise ValueError("Native postrun runtime: " + message)


def _sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _save(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def _parser():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--stage", choices=("training", "recovery", "audit", "readback", "evaluation"), required=True)
    parser.add_argument("--stage-directory", required=True)
    parser.add_argument("--inputs")
    parser.add_argument("--interpreter", required=True)
    parser.add_argument("--interpreter-sha256", required=True)
    parser.add_argument("--worker-launcher-sha256")
    parser.add_argument("--inside", action="store_true")
    parser.add_argument("argv", nargs=argparse.REMAINDER)
    return parser


def deferred_binding(prefix, stage):
    """Identify only this known adapter's explicitly deferred container namespace."""
    scripts = [index for index, token in enumerate(prefix) if Path(token).name == Path(__file__).name]
    if not scripts:
        return None
    _need(len(scripts) == 1 and _sha(prefix[scripts[0]]) == _sha(__file__), "Use the pinned shipped runtime adapter.")
    host = prefix[:scripts[0]]
    _need(host and Path(host[0]).is_absolute() and re.fullmatch(r"python(?:\d+(?:\.\d+)*)?", Path(host[0]).name)
          and host[1:] in ([], ["-B"]), "Start the runtime adapter with absolute Python and optional -B only; no host wrappers or environment overrides.")
    args = _parser().parse_args(prefix[scripts[0] + 1:])
    _need(args.stage == stage and args.stage_directory == "{stage_directory}" and not args.inside and args.inputs is None,
          "Runtime stage and fresh stage-directory placeholder must match the assembled job.")
    _need(Path(args.interpreter).is_absolute() and re.fullmatch(r"(?:sha256:)?[0-9a-f]{64}", args.interpreter_sha256),
          "Declare an absolute container interpreter and its reviewed SHA256.")
    options = prefix[scripts[0] + 1:prefix.index("--")]
    _need(not any("{task_directory}" in token for token in prefix[:prefix.index("--")]),
          "Task-directory substitution belongs only to the inner training runtime prefix.")
    _expand_prefix(args.argv, stage, Path("/stage"), Path("/stage/tasks/0"))
    _need(sum(token.split("=", 1)[0] == "--worker-launcher-sha256" for token in options) <= 1,
          "Declare the worker launcher SHA256 only once.")
    launcher = worker_launcher_binding(args.argv, args.worker_launcher_sha256)
    return {"interpreter": args.interpreter, "worker_launcher": launcher}


def deferred_interpreter(prefix, stage):
    binding = deferred_binding(prefix, stage)
    return None if binding is None else binding["interpreter"]


def component_runtime(manifest):
    """Bind component task proofs to the pinned native handoff, including one host."""
    expected = manifest.get("component_plan_sha256")
    attempt = manifest.get("attempt")
    if expected is None and attempt is None:
        return False
    _need(isinstance(attempt, str) and bool(attempt), "Component runtime requires its prepared attempt path.")
    path = Path(attempt) / "handoff.json"
    _need(path.is_absolute() and path == path.resolve(), "Component handoff path must be canonical.")
    data = path.read_bytes()
    retained = manifest["pins"].get(str(path))
    _need(retained == {"bytes": len(data), "sha256": "sha256:" + hashlib.sha256(data).hexdigest()},
          "Component runtime handoff differs from its retained input pin.")
    handoff = json.loads(data)
    _need(isinstance(handoff, dict), "Component runtime handoff must be an object.")
    if expected is None:
        if handoff.get("schema_version") == 2:
            plan = handoff.get("plan")
            _need(isinstance(plan, dict) and plan.get("layout") != "single_node"
                  and type(plan.get("nodes")) is int and plan["nodes"] > 1,
                  "Single-node component runtime needs its pinned plan digest.")
        return False
    _need(handoff.get("schema_version") == 2 and type(handoff["schema_version"]) is int
          and handoff.get("kind") == "prime_rl_component_preparation"
          and isinstance(handoff.get("plan"), dict)
          and expected == hashlib.sha256(json.dumps(handoff["plan"], sort_keys=True,
              separators=(",", ":"), allow_nan=False).encode()).hexdigest(),
          "Component runtime mode differs from the pinned native plan.")
    return True


def runtime_directories(stage_directory, resources, *, component_tasks=False):
    """Use task proof roots for components; preserve the combined-run paths."""
    count = resources.get("nodes", 1)
    _need(type(count) is int and count > 0, "Runtime node count must be a positive integer.")
    stage = Path(stage_directory)
    _need(count == 1 and not component_tasks or stage.name == "training", "Per-task runtime directories are training-only.")
    return [stage] if count == 1 and not component_tasks else [stage / "tasks" / str(index) for index in range(count)]


def training_resources(manifest):
    return manifest.get("resolved_resources", manifest["bindings"]["stages"]["training"]["resources"])


def component_rendezvous(environment, prefix=()):
    """Require the native operational port without deriving or rewriting it."""
    name = "PRIME_RL_TRAINER_RDZV_PORT"
    value = environment.get(name)
    _need(isinstance(value, str) and value.isascii() and value.isdecimal() and 1024 <= int(value) <= 65535,
          "Component training requires explicit site.environment.PRIME_RL_TRAINER_RDZV_PORT in 1024..65535.")
    _need(all(token.partition("=")[2] == value for token in prefix if token.partition("=")[0] == name),
          "Runtime prefix cannot replace the selected trainer rendezvous port.")
    return value


def _expand_prefix(prefix, stage, stage_directory, task_directory):
    result = []
    for token in prefix:
        _need(stage == "training" or "{task_directory}" not in token, "Task-directory substitution is training-only.")
        token = token.replace("{stage_directory}", str(stage_directory)).replace("{task_directory}", str(task_directory))
        _need("{" not in token and "}" not in token, "Only literal stage_directory and task_directory placeholders are supported.")
        result.append(token)
    return result


def preflight_prefix(prefix, stage, interpreter, manifest, stage_directory, resources, *, worker_launcher=None,
                     component_tasks=False):
    """Validate every expanded inner runtime prefix without claiming any paths."""
    directories = runtime_directories(stage_directory, resources, component_tasks=component_tasks)
    return [_runtime_files(_expand_prefix(prefix, stage, stage_directory, directory), interpreter, manifest,
                           directory, worker_launcher=worker_launcher, task_local=directory != Path(stage_directory))
            for directory in directories]


def _task_identity(environment, resources, allocation, simulation):
    count = resources.get("nodes", 1)
    _need(type(count) is int and count > 0, "Runtime node count must be a positive integer.")
    numbers = {key: environment.get(key, "0" if key == "SLURM_RESTART_COUNT" else "") for key in
               ("SLURM_JOB_ID", "SLURM_STEP_ID", "SLURM_NODEID", "SLURM_PROCID", "SLURM_LOCALID",
                "SLURM_STEP_NUM_NODES", "SLURM_STEP_NUM_TASKS", "SLURM_RESTART_COUNT", "SLURM_CPUS_PER_TASK")}
    _need(all(isinstance(value, str) and re.fullmatch(r"0|[1-9][0-9]*", value) for value in numbers.values()),
          "Per-task runtime requires exact numeric Slurm identity before creating paths.")
    task = int(numbers["SLURM_PROCID"])
    _need(numbers["SLURM_JOB_ID"] == allocation and int(allocation) > 0 and 0 <= task < count
          and numbers["SLURM_NODEID"] == str(task) and numbers["SLURM_LOCALID"] == "0"
          and numbers["SLURM_STEP_NUM_NODES"] == numbers["SLURM_STEP_NUM_TASKS"] == str(count)
          and numbers["SLURM_CPUS_PER_TASK"] == str(resources["cpus"]),
          "Per-task runtime Slurm topology differs from the retained allocation/resources.")
    host = environment.get("SLURMD_NODENAME", "")
    hostname = os.uname().nodename
    _need(re.fullmatch(r"[A-Za-z0-9_.-]+", host) and (simulation is True or hostname.split(".")[0] == host.split(".")[0]),
          "Actual runtime hostname differs from its Slurm node.")
    return {"task": task, "node": task, "local_rank": 0, "nodes": count, "allocation_id": allocation,
            "step_id": numbers["SLURM_STEP_ID"], "restart_count": int(numbers["SLURM_RESTART_COUNT"]),
            "node_name": host, "hostname": hostname}


def runtime_step(receipt):
    """Project the single-node scheduler observation into the common task view."""
    step = receipt["scheduler"]["step"]
    if receipt["resources"].get("nodes", 1) > 1:
        return step
    restart = receipt["scheduler"]["allocation"].get("restart_count")
    _need(type(restart) is int and restart >= 0,
          "Component task proof needs the independently observed allocation restart count.")
    node = {"node_id": 0, "node_name": step["node_list"], "cpus": step["cpus"],
            "gpu_ids": step["gpu_ids"], "observation_sha256": step["observation_sha256"]}
    return {"job_id": step["job_id"], "step_id": step["step_id"], "node_list": step["node_list"],
            "node_count": 1, "nodes": [node], "restart_count": restart,
            "observation_sha256": step["observation_sha256"]}


def verify_task_runtime(report, launch, completed, manifest, task, receipt, terminal):
    """Join a worker's own inner observation to independently collected Slurm facts."""
    resources = receipt["resources"]
    count = resources.get("nodes", 1)
    _need(type(count) is int and count > 0, "Runtime node count must be a positive integer.")
    _need(type(task) is int and 0 <= task < count, "Invalid runtime proof task index.")
    identity = report.get("task_identity")
    fields = {"task", "node", "local_rank", "nodes", "allocation_id", "step_id", "restart_count", "node_name", "hostname"}
    _need(all(isinstance(record.get("task_identity"), dict) and set(record["task_identity"]) == fields
              and all(type(record["task_identity"][name]) is int for name in ("task", "node", "local_rank", "nodes", "restart_count"))
              for record in (report, launch, completed)) and type(completed.get("exit_code")) is int,
          "Runtime proof needs a complete exact task identity.")
    step = runtime_step(receipt)
    node = step["nodes"][task]
    expected = {"task": task, "node": task, "local_rank": 0, "nodes": count,
                "allocation_id": step["job_id"], "step_id": step["step_id"], "restart_count": step["restart_count"],
                "node_name": node["node_name"], "hostname": identity["hostname"]}
    _need(identity == expected and launch.get("task_identity") == identity and completed.get("task_identity") == identity
          and identity["allocation_id"] == manifest["allocation"] and node["node_id"] == task
          and isinstance(identity["hostname"], str) and re.fullmatch(r"[A-Za-z0-9_.-]+", identity["hostname"])
          and (manifest["simulation"] is True or identity["hostname"].split(".")[0] == node["node_name"].split(".")[0]),
          "Runtime task/host/step/restart differs from the observed scheduler worker.")
    _need(terminal["job_id"] == identity["allocation_id"] and terminal["step_id"] == identity["step_id"]
          and terminal["restart_count"] == identity["restart_count"] and identity["node_name"] in terminal["node_names"],
          "Runtime task differs from its terminal scheduler certificate.")
    scheduler = report.get("scheduler")
    expected_environment = {"SLURM_JOB_ID": identity["allocation_id"], "SLURM_STEP_ID": identity["step_id"],
                            "SLURM_PROCID": str(task), "SLURM_NODEID": str(task), "SLURM_LOCALID": "0",
                            "SLURM_STEP_NUM_NODES": str(count), "SLURM_STEP_NUM_TASKS": str(count),
                            "SLURMD_NODENAME": identity["node_name"], "SLURM_CPUS_PER_TASK": str(node["cpus"]),
                            "SLURM_STEP_GPUS": ",".join(node["gpu_ids"])}
    _need(isinstance(scheduler, dict) and scheduler == launch["binding"]["scheduler"]
          and all(scheduler.get(key) == value for key, value in expected_environment.items())
          and scheduler.get("SLURM_RESTART_COUNT", "0") == str(identity["restart_count"])
          and all(report["inherited_selectors"].get(key) == launch["binding"]["forwarded_selectors"].get(key) for key in _SELECTORS),
          "Inner runtime scheduler/device observation differs from its worker launch or Slurm resources.")
    port = component_rendezvous(manifest["bindings"]["site"]["environment"])
    _need(report.get("component_rendezvous_port") == launch["binding"].get("component_rendezvous_port") == port,
          "Runtime trainer rendezvous port differs from the immutable site binding.")


def worker_launcher_binding(argv, expected_hash):
    if expected_hash is None:
        return None
    runtime = argv[1:] if argv[:1] == ["--"] else argv
    _need(runtime and Path(runtime[0]).name in {"apptainer", "singularity"}
          and re.fullmatch(r"(?:sha256:)?[0-9a-f]{64}", expected_hash),
          "Worker launcher deferral needs a top-level apptainer/singularity and an explicit reviewed SHA256.")
    _container_destination(runtime[0])
    return {"path": runtime[0], "sha256": "sha256:" + expected_hash.removeprefix("sha256:")}


def verify_worker_namespace(path, manifest):
    def lexical(value):
        return Path("/" + os.path.normpath(str(value)).lstrip("/"))

    path = lexical(path)
    _need(all(path != lexical(name) for name in manifest["pins"])
          and not any(path.is_relative_to(lexical(root)) for root in manifest["source_roots"]),
          "Worker launcher conflicts with a shared/controller pin or source root; omit that pin and retain the login observation separately.")


def verify_worker_launcher(record, binding):
    if binding is None:
        _need(record is None, "Unexpected worker launcher proof without an authored worker binding.")
        return
    _need(isinstance(record, dict) and set(record) == {"namespace", "path", "resolved_path", "sha256", "bytes"}
          and record["namespace"] == "worker" and record["path"] == binding["path"]
          and record["sha256"] == binding["sha256"] and type(record["bytes"]) is int and record["bytes"] > 0,
          "Worker launcher proof is missing or differs from its authored path/SHA256.")
    _container_destination(record["resolved_path"])


def observe_worker_launcher(binding, manifest):
    resolved = Path(binding["path"]).resolve(strict=True)
    verify_worker_namespace(resolved, manifest)
    verify_worker_namespace(resolved, {"pins": {str(Path(name).resolve()): pin for name, pin in manifest["pins"].items()},
                                      "source_roots": {str(Path(root).resolve()): files for root, files in manifest["source_roots"].items()}})
    return {"namespace": "worker", "path": binding["path"], "resolved_path": str(resolved),
            "sha256": "sha256:" + _sha(resolved), "bytes": resolved.stat().st_size}


def _owned(path, manifest):
    path = Path(path).resolve()
    expected = manifest["pins"].get(str(path))
    for root, files in manifest["source_roots"].items():
        if path.is_relative_to(Path(root)):
            expected = files.get(path.relative_to(Path(root)).as_posix(), expected)
    _need(isinstance(expected, dict) and expected.get("sha256") == "sha256:" + _sha(path)
          and expected.get("bytes") == path.stat().st_size, "Executed runtime/source file lacks its exact retained pin: " + str(path))
    return {"path": str(path), "sha256": expected["sha256"], "bytes": expected["bytes"]}


def _split(stage, argv):
    if stage == "training":
        candidates = [index for index in range(len(argv) - 1) if argv[index:index + 2] == ["-m", "prime_rl.utils.run_prepared"]]
    elif stage == "recovery":
        candidates = [index for index, token in enumerate(argv) if Path(token).name == "prime_rl_recovery_worker.py"]
    elif stage == "evaluation":
        candidates = [index for index in range(len(argv) - 2) if argv[index:index + 3] == ["-m", "oellm.posttrain_retention", "evaluate"]]
    else:
        suffix = "/scripts/parity_diagnostics/" + ("checkpoint_audit/audit_tensors.py" if stage == "audit" else "sampler_readback.py")
        candidates = [index for index, token in enumerate(argv) if token.endswith(suffix)]
    _need(len(candidates) == 1, "Exactly one native owner command must follow the runtime prefix.")
    return argv[:candidates[0]], argv[candidates[0]:]


def _container_destination(value):
    _need(Path(value).is_absolute() and value == os.path.normpath(value) and not value.startswith("//"),
          "Use a canonical absolute container destination: one leading slash, no '.', '..', repeated or trailing separators: " + value)
    return Path(value)


def _runtime_files(prefix, interpreter, manifest, stage_directory, *, worker_launcher=None, task_local=False):
    _need(prefix and Path(prefix[0]).is_absolute(), "Runtime command needs an explicit executable.")
    _need(not any("=" not in token and Path(token).name in {"apptainer", "singularity"} for token in prefix[1:]),
          "Nested container launchers are unsupported; apptainer/singularity must be the runtime executable.")
    required = []
    if worker_launcher is None:
        required.append(prefix[0])
    else:
        _need(worker_launcher == worker_launcher_binding(prefix, worker_launcher["sha256"]),
              "Worker launcher binding differs from the first runtime executable.")
        verify_worker_namespace(prefix[0], manifest)
    tail = prefix[:-1] if prefix[-1:] == ["-B"] else prefix
    _need(tail[-1:] == [interpreter], "Runtime prefix must end at the declared Python interpreter, optionally followed by -B.")
    for index, token in enumerate(prefix):
        assignment = token.lstrip("-").split("=", 1)[0]
        _need(not (assignment in _SELECTORS or assignment == "SLURMD_NODENAME" or assignment.startswith(("SLURM_", "APPTAINERENV_", "SINGULARITYENV_"))),
              "Runtime argv cannot replace inherited scheduler/device bindings.")
        if index == 0 and worker_launcher is not None:
            continue
        if token != interpreter and Path(token).is_absolute() and Path(token).is_file():
            required.append(token)
    for index, token in enumerate(prefix):
        if "=" not in token and Path(token).name == "env":
            cursor = index + 1
            while cursor < len(prefix) and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*=.*", prefix[cursor]):
                cursor += 1
            _need(cursor < len(prefix) and Path(prefix[cursor]).is_absolute(),
                  "The env wrapper supports explicit NAME=value arguments followed by an absolute executable; no env options or shell text.")
    binds, homes = [], []
    if Path(prefix[0]).name in {"apptainer", "singularity"}:
        _need(prefix[1:2] == ["exec"], "Use the container exec command.")
        index = 2
        while index < len(prefix) and prefix[index].startswith("--"):
            option, equal, value = prefix[index].partition("=")
            if option in {"--cleanenv", "--rocm", "--nv"}:
                _need(not equal, "Flag does not take a value: " + option)
            else:
                _need(option in {"--overlay", "--pwd", "--bind", "--home"}, "Unsupported container option: " + option)
                if not equal:
                    index += 1
                    _need(index < len(prefix), "Missing container option value.")
                    value = prefix[index]
                if option == "--overlay":
                    overlay, separator, mode = value.partition(":")
                    _need(separator and mode == "ro" and Path(overlay).is_absolute(), "Use a pinned absolute read-only overlay.")
                    required.append(overlay)
                elif option in {"--bind", "--home"}:
                    for binding in value.split(","):
                        paths = binding.split(":")
                        _need(1 <= len(paths) <= 3 and all(Path(path).is_absolute() for path in paths[:2]), "Use absolute container bind paths.")
                        binds.append((_container_destination(paths[1] if len(paths) > 1 else paths[0]), Path(paths[0])))
                        if option == "--home":
                            fresh_home = Path(stage_directory) / "runtime/home"
                            _need(len(paths) == 2 and Path(paths[0]).resolve() == fresh_home.resolve(),
                                  "Container --home must explicitly bind this fresh stage's runtime/home to an absolute target.")
                            homes.append(paths[1])
                else:
                    _container_destination(value)  # --pwd is also in the container namespace.
            index += 1
        _need(index < len(prefix) and Path(prefix[index]).is_absolute(), "Container image needs an explicit absolute path.")
        required.append(prefix[index])
        _need(len(homes) == 1, "Container execution requires exactly one explicit fresh --home source:target binding.")
    # Each declared path has one content check in this invocation. Keep distinct
    # aliases separate: _owned still resolves and checks every declared owner.
    for path in dict.fromkeys(required):
        _owned(path, manifest)
    _fresh_binds(binds, stage_directory)
    _need(all(not token.startswith("PYTHONNOUSERSITE=") or token == "PYTHONNOUSERSITE=1" for token in prefix),
          "Native interpreter startup requires PYTHONNOUSERSITE=1.")
    _cache_assignments(prefix, stage_directory, binds, allow_shared_uv=not task_local)
    fresh = Path(stage_directory) / "runtime"
    defaults = [*[key + "=" + str(fresh / "cache" / name) for key, name in _CACHE_NAMES.items()],
                "HOME=" + str(fresh / "home"), "TMPDIR=" + str(fresh / "tmp")]
    _cache_assignments(defaults, stage_directory, binds)
    expected = _cache_environment(fresh)
    if homes:
        expected["HOME"] = homes[0]
    expected.update({key: value for token in prefix for key, equal, value in [token.partition("=")]
                     if equal and key in expected})
    return expected


def _fresh_binds(binds, stage_directory):
    fresh = (Path(stage_directory) / "runtime").resolve()
    roots = [fresh / name for name in ("home", "cache", "tmp")]
    protected = [(root, root) for root in roots]
    for target, source in binds:
        source = source.resolve()
        if source.is_relative_to(fresh):
            protected.append((target, source))
        else:
            protected.extend((target / root.relative_to(source), root) for root in roots if root.is_relative_to(source))
    for target, source in binds:
        source = source.resolve()
        _need(not any(target.is_relative_to(root) for root, _ in protected) or source.is_relative_to(fresh),
              "Container bind escapes this fresh stage's home/cache/tmp: " + str(target))
        for root, origin in protected:
            _need(source.is_relative_to(fresh) or not root.is_relative_to(target)
                  or (source / root.relative_to(target)).resolve() == origin,
                  "Container ancestor bind shadows a fresh runtime path: " + str(target))


def _cache_environment(directory):
    return {**{key: str(directory / "cache" / name) for key, name in _CACHE_NAMES.items()},
            "HOME": str(directory / "home"), "TMPDIR": str(directory / "tmp"), "VLLM_RPC_BASE_PATH": str(directory / "tmp")}


def _offline_uv(prefix):
    settings = {key: value for token in prefix for key, equal, value in [token.partition("=")] if equal}
    return settings.get("UV_OFFLINE") == "1" or any("=" not in token and Path(token).name == "uv"
        and prefix[index + 1:index + 2] == ["run"] and "--offline" in prefix[index + 2:]
        for index, token in enumerate(prefix))


def _cache_assignments(prefix, stage_directory, binds, *, allow_shared_uv=True):
    directory = Path(stage_directory) / "runtime"
    for token in prefix:
        key, equal, value = token.partition("=")
        if equal and key in {*_CACHE_NAMES, "HOME", "TMPDIR", "VLLM_RPC_BASE_PATH"}:
            _need(Path(value).is_absolute(), "Cache/home/tmp overrides must use explicit absolute paths.")
            if key == "UV_CACHE_DIR" and allow_shared_uv and _offline_uv(prefix):
                continue  # Explicit shared dependency cache; this is not an immutable-cache claim.
            path = _container_destination(value)
            for target, source in sorted(binds, key=lambda pair: len(str(pair[0])), reverse=True):
                if path.is_relative_to(target):
                    path = source / path.relative_to(target)
                    break
            expected = directory / ("home" if key == "HOME" else "tmp" if key in {"TMPDIR", "VLLM_RPC_BASE_PATH"} else "cache")
            _need(path.resolve().is_relative_to(expected.resolve()), "Runtime cache/home/tmp override escapes this fresh stage: " + key)


def _environment(stage, directory, inherited, simulation, *, expected_environment=None, expected_resources=None,
                 component_tasks=False):
    assigned = inherited.get("SLURM_STEP_GPUS", "")
    selectors = {key: inherited[key] for key in _SELECTORS if key in inherited}
    scheduled = inherited.get("SLURM_JOB_ID") is not None
    _need(scheduled or simulation is True, "Real runtime execution needs a scheduler-owned step.")
    if scheduled:
        _need(inherited["SLURM_JOB_ID"].isdigit() and inherited.get("SLURM_STEP_ID", "").isdigit(), "Invalid scheduler identity.")
        if stage == "training":
            count = (expected_resources or {}).get("gpus")
            _need(type(count) is int and count > 0, "Training needs a positive GPU count in its retained resource binding.")
            devices = assigned.split(",")
            _need(all(devices) and len(devices) == len(set(devices)) == count,
                  "Training GPU assignment differs from its retained resource binding.")
        elif stage == "recovery":
            count = (expected_resources or {}).get("gpus")
            _need(type(count) is int and count in (0, 1)
                  and len([value for value in assigned.split(",") if value]) == count,
                  "Recovery needs its explicitly authored zero or one GPU resource binding.")
        else:
            _need(len([value for value in assigned.split(",") if value]) == (0 if stage == "audit" else 1),
                  "Audit uses zero GPUs; readback and evaluation require one assigned GPU.")
        _need(stage == "audit" or stage == "recovery" and count == 0 or any(selectors.values()), "GPU stage lacks inherited scheduler visibility.")
    overwritten = {*_cache_environment(directory), "PYTHONDONTWRITEBYTECODE", "PYTHONNOUSERSITE", "HUB_POSTRUN_INPUTS_SHA256"} - {"HOME"}
    for key in inherited:
        _need(not any(key == prefix + name for prefix in ("APPTAINERENV_", "SINGULARITYENV_") for name in (*_SELECTORS, "SLURM_JOB_ID", "SLURM_STEP_ID")),
              "Preconfigured container variables cannot replace scheduler visibility.")
        if key.startswith(("APPTAINER_", "SINGULARITY_")):
            # Host image-tool cache/temp locations do not qualify any inner training cache.
            _need(key.split("_", 1)[1] in {"CACHEDIR", "TMPDIR"},
                  "Unsupported inherited container setting " + key + "; declare supported settings explicitly in the runtime profile.")
            _need(Path(inherited[key]).is_absolute(), "Inherited container image cache/temp paths must be absolute: " + key)
        if key.startswith(("APPTAINERENV_", "SINGULARITYENV_")):
            _need(key.split("ENV_", 1)[1] in overwritten,
                  "Unsupported inherited container forwarding " + key + "; declare supported settings explicitly in the runtime profile.")
    environment = dict(inherited)
    dynamic = {key: value for key, value in inherited.items() if key.startswith("SLURM_") or key == "SLURMD_NODENAME" or key in _SELECTORS}
    component_port = component_rendezvous(inherited) if stage == "training" and (component_tasks or (expected_resources or {}).get("nodes", 1) > 1) else None
    if component_port is not None:
        dynamic["PRIME_RL_TRAINER_RDZV_PORT"] = component_port
    if stage == "audit" or stage == "recovery" and (expected_resources or {}).get("gpus") == 0:
        dynamic.update({key: "" for key in _SELECTORS})
    dynamic.update(_cache_environment(directory))
    dynamic.update(PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1", HUB_POSTRUN_INPUTS_SHA256=inherited["HUB_POSTRUN_INPUTS_SHA256"])
    expected = _cache_environment(directory) if expected_environment is None else expected_environment
    environment.update(dynamic)
    for key, value in dynamic.items():
        for prefix in ("APPTAINERENV_", "SINGULARITYENV_"):
            if key != "HOME":  # Apptainer owns HOME through its explicit --home bind.
                environment[prefix + key] = expected.get(key, value)
    return environment, {"expected_cache_environment": expected, "scheduler": {key: value for key, value in dynamic.items() if key.startswith("SLURM_") or key == "SLURMD_NODENAME"},
                         "inherited_selectors": selectors, "forwarded_selectors": {key: dynamic.get(key) for key in _SELECTORS},
                         "device_identity_verified": False,
                         **({"component_rendezvous_port": component_port} if component_port is not None else {})}


def verify_import_chain(chain, manifest):
    _need(isinstance(chain, dict) and chain, "Retain the actual owner import chain.")
    for record in chain.values():
        if "namespace" in record:
            _need(set(record) == {"namespace"} and record["namespace"], "Retain complete namespace package paths.")
            for value in record["namespace"]:
                path = Path(value).resolve()
                _need(path.is_dir() and any(path.is_relative_to(Path(root)) for root in manifest["source_roots"]),
                      "Namespace package path lies outside the completely pinned source roots.")
        else:
            _need(_owned(record["path"], manifest) == record, "Package source differs from its retained import origin.")


def _module_origin(name, manifest):
    search, chain, spec = None, {}, None
    for index, part in enumerate(name.split(".")):
        fullname = ".".join(name.split(".")[:index + 1])
        spec = importlib.machinery.PathFinder.find_spec(part, search)
        _need(spec is not None, "Native module is unavailable: " + fullname)
        search = list(spec.submodule_search_locations) if spec.submodule_search_locations is not None else None
        chain[fullname] = _owned(spec.origin, manifest) if spec.origin is not None else {"namespace": search}
    verify_import_chain(chain, manifest)
    _need(spec.origin is not None, "Native owner needs a regular source module: " + name)
    stage = {"prime_rl.utils.run_prepared": "training", "prime_rl.utils.checkpoint_recovery": "recovery", "prime_rl.utils.prepare_components": "recovery", "inspect_optimizer": "audit", "prime_rl.utils.sampler_readback": "readback", "oellm.posttrain_retention": "evaluation"}[name]
    origins = {name: _owned(spec.origin, manifest)}
    if stage in {"audit", "readback"}:
        script = "checkpoint_audit/audit_tensors.py" if stage == "audit" else "sampler_readback.py"
        origins["script"] = _owned(Path(manifest["native_source_root"]) / "scripts/parity_diagnostics" / script, manifest)
    # Reject a different pinned owner before importlib can execute its initializer.
    verify_owner_origins(stage, origins, chain, manifest)
    actual = importlib.util.find_spec(name)
    _need(actual is not None and actual.origin == spec.origin, "Package initialization changed the selected native owner module.")
    return spec.origin, chain


def _prime_namespace_companion(native, owner, manifest):
    """Recognize Prime's declared config wheel, never an arbitrary pinned source."""
    companion = native / "packages/prime-rl-configs"
    documents = []
    for directory in (native, companion):
        path = directory / "pyproject.toml"
        _need(path.is_file(), "Split Prime namespace requires its retained package declarations.")
        record = _owned(path, manifest)
        _need(Path(record["path"]) == path and directory.resolve() == directory,
              "Split Prime namespace declaration redirects away from its selected source.")
        documents.append(tomllib.loads(path.read_text()))
    primary, config = documents
    try:
        binding = primary["tool"]["uv"]["sources"]["prime-rl-configs"]
        declared = (binding == {"path": "packages/prime-rl-configs", "editable": True}
                    and binding["editable"] is True
                    and primary["tool"]["hatch"]["build"]["targets"]["wheel"]["packages"]
                    == [(owner.relative_to(native) / "prime_rl").as_posix()]
                    and config["project"]["name"] == "prime-rl-configs"
                    and config["tool"]["hatch"]["build"]["targets"]["wheel"]["packages"] == ["src/prime_rl"])
    except (KeyError, TypeError):
        declared = False
    _need(declared, "Selected Prime source does not declare the expected split namespace packages.")
    root = companion / "src"
    _need(root.resolve() == root, "Split Prime namespace root redirects away from its selected source.")
    return root


def verify_owner_origins(stage, origins, chain, manifest):
    if stage == "recovery":
        verify_recovery_origins(origins, chain, manifest)
        return
    native = Path(manifest["native_source_root"])
    owner = Path(manifest["owner_roots"][stage])
    module = {"training": "prime_rl.utils.run_prepared", "audit": "inspect_optimizer", "readback": "prime_rl.utils.sampler_readback", "evaluation": "oellm.posttrain_retention"}[stage]
    expected = {module: owner / (module.replace(".", "/") + ".py")}
    if stage in {"audit", "readback"}:
        script = "checkpoint_audit/audit_tensors.py" if stage == "audit" else "sampler_readback.py"
        expected["script"] = native / "scripts/parity_diagnostics" / script
    _need(set(origins) == set(expected) and all(Path(origins[name]["path"]).resolve() == path.resolve()
          for name, path in expected.items()), "Native owner origins differ from the selected decision/evaluator source.")
    companion = None
    for name, record in chain.items():
        path = owner / name.replace(".", "/")
        if "namespace" in record:
            observed = {Path(value).resolve() for value in record["namespace"]}
            additional = observed - {path.resolve()}
            expected_companion = native / "packages/prime-rl-configs/src" / name.replace(".", "/")
            _need(path.resolve() in observed and (not additional or stage in {"training", "readback"} and additional == {expected_companion}),
                  "Native namespace differs from its selected owner source.")
            if additional and companion is None:
                companion = _prime_namespace_companion(native, owner, manifest)
        else:
            target = path.with_suffix(".py") if name == module else path / "__init__.py"
            _need(Path(record["path"]).resolve() == target.resolve(), "Native package chain mixes selected and unrelated source roots.")


def verify_recovery_origins(origins, chain, manifest):
    """Bind both native recovery owners and the tiny pinned delegation script."""
    native = Path(manifest["native_source_root"])
    owner = Path(manifest["owner_roots"]["recovery"])
    companion = _prime_namespace_companion(native, owner, manifest)
    adapters = [Path(token) for token in manifest["bindings"]["stages"]["recovery"]["argv_prefix"]
                if Path(token).name == Path(__file__).name]
    _need(len(adapters) == 1, "Recovery needs its one pinned runtime adapter.")
    expected = {"prime_rl.utils.checkpoint_recovery": owner / "prime_rl/utils/checkpoint_recovery.py",
                "prime_rl.utils.prepare_components": companion / "prime_rl/utils/prepare_components.py",
                "script": adapters[0].with_name("prime_rl_recovery_worker.py")}
    _need(set(origins) <= set(expected) and bool(origins)
          and all(Path(value["path"]).resolve() == expected[name].resolve() for name, value in origins.items()),
          "Recovery must use its pinned native seal/preparation owners and Hub delegation script.")
    for name, record in chain.items():
        if name in expected:
            _need(Path(record["path"]).resolve() == expected[name].resolve(), "Recovery owner import changed.")
        else:
            paths = {root / name.replace(".", "/") for root in (owner, companion)}
            _need("namespace" in record and {Path(value).resolve() for value in record["namespace"]} == paths,
                  "Recovery needs the selected native and declared config package namespace.")


def _inside(args, owner, manifest, directory, task_identity=None):
    interpreter = Path(sys.executable).resolve()
    _need(_sha(interpreter) == args.interpreter_sha256.removeprefix("sha256:")
          and interpreter == Path(args.interpreter).resolve(), "Actual container interpreter differs from the reviewed pin.")
    launch = json.loads((directory / "launch.json").read_text())
    verify_worker_launcher(launch.get("worker_launcher"), manifest.get("worker_launchers", {}).get(args.stage))
    binding = launch["binding"]
    if task_identity is not None:
        _need(json.dumps(launch.get("task_identity"), sort_keys=True) == json.dumps(task_identity, sort_keys=True),
              "Inner runtime task/host/step/restart identity differs from its outer launch.")
        port = component_rendezvous(manifest["bindings"]["site"]["environment"])
        _need(os.environ.get("PRIME_RL_TRAINER_RDZV_PORT") == binding.get("component_rendezvous_port") == port,
              "Inner trainer rendezvous port differs from the immutable site binding.")
    _need(all(os.environ.get(key) == value for key, value in binding["forwarded_selectors"].items())
          and all(os.environ.get(key) == value for key, value in binding["scheduler"].items()),
          "Container runtime changed an inherited scheduler/device binding.")
    observed_cache = {key: os.environ.get(key) for key in _cache_environment(directory)}
    _need(observed_cache == binding["expected_cache_environment"], "Actual inner HOME/cache/tmp differ from the validated stage bindings.")
    _need(os.environ.get("PYTHONNOUSERSITE") == "1" and site.ENABLE_USER_SITE is not True,
          "Native interpreter startup must disable user site-packages.")
    sys.path[0] = str(directory / "home" if args.stage == "recovery" else
                      Path.cwd() if args.stage in {"training", "evaluation"} else Path(owner[0]).parent)
    origins = {}
    if args.stage in {"training", "evaluation"}:
        name = "prime_rl.utils.run_prepared" if args.stage == "training" else "oellm.posttrain_retention"
        _need(owner[:2] == ["-m", name], "Native module command differs from the selected stage owner.")
        origin, chain = _module_origin(name, manifest)
        origins[name] = _owned(origin, manifest)
    elif args.stage == "recovery":
        origins["script"] = _owned(owner[0], manifest)
        chain = {}
        for name in ("prime_rl.utils.checkpoint_recovery", "prime_rl.utils.prepare_components"):
            origin, observed_chain = _module_origin(name, manifest)
            origins[name] = _owned(origin, manifest)
            chain.update(observed_chain)
    else:
        origins["script"] = _owned(owner[0], manifest)
        name = "prime_rl.utils.sampler_readback" if args.stage == "readback" else "inspect_optimizer"
        origin, chain = _module_origin(name, manifest)
        origins[name] = _owned(origin, manifest)
    verify_owner_origins(args.stage, origins, chain, manifest)
    configured = {}
    if args.stage == "readback":
        config = Path(owner[owner.index("--config") + 1])
        _owned(config, manifest)
        configured = {key: value for key, value in tomllib.loads(config.read_text()).get("env_vars", {}).items() if key in _SELECTORS}
        if "ROCR_VISIBLE_DEVICES" in configured:
            _need(configured["ROCR_VISIBLE_DEVICES"] == os.environ.get("ROCR_VISIBLE_DEVICES"),
                  "Native configuration cannot replace the scheduler's physical ROCr visibility mask.")
    _save(directory / "runtime.json", {"simulation": manifest["simulation"], "interpreter": str(interpreter), "declared_interpreter": args.interpreter, "interpreter_sha256": _sha(interpreter),
         "owner_origins": origins, "import_chain": chain, "user_site_disabled": True, "cache_environment": observed_cache, "inherited_selectors": {key: os.environ[key] for key in _SELECTORS if key in os.environ},
         "native_configured_selectors": configured, "device_identity_verified": False,
         **({"task_identity": task_identity, "component_rendezvous_port": port,
             "scheduler": {key: value for key, value in os.environ.items() if key.startswith("SLURM_") or key == "SLURMD_NODENAME"}} if task_identity is not None else {})})


def _native(stage, owner):
    if stage in {"training", "evaluation"}:
        sys.argv = owner[1:]
        runpy.run_module(owner[1], run_name="__main__", alter_sys=True)
    else:
        sys.argv = owner
        runpy.run_path(owner[0], run_name="__main__")
    return 0


def execute(args, *, dispatch=True):
    stage = Path(args.stage_directory).resolve()
    _need((args.inside or stage == Path.cwd().resolve()) and stage.name == args.stage and stage.parent.name == "execution", "Run within the fresh assembled stage directory.")
    inputs = stage.parent.parent / "inputs.json"
    _need(getattr(args, "inputs", None) is None or args.inside and Path(args.inputs) == inputs,
          "The inner runtime must use the common immutable input manifest.")
    _need(os.environ.get("HUB_POSTRUN_INPUTS_SHA256") == "sha256:" + _sha(inputs), "Generated runtime input manifest changed.")
    manifest = json.loads(inputs.read_text())
    _need(args.stage != "training" or isinstance(manifest.get("attempt"), str)
          and stage.parent.parent == Path(manifest["attempt"]),
          "Task runtime must remain under its common prepared attempt.")
    resources = (training_resources(manifest) if args.stage == "training" else
                 manifest["resolved_resources"] if args.stage == "recovery" else {})
    component_tasks = args.stage == "training" and component_runtime(manifest)
    directories = runtime_directories(stage, resources, component_tasks=component_tasks)
    identity = _task_identity(os.environ, resources, manifest.get("allocation"), manifest["simulation"]) if directories != [stage] else None
    task = directories[identity["task"]] if identity is not None else stage
    _need(task.resolve() == task, "Runtime task directory must not follow a symlink.")
    directory = task / "runtime"
    argv = args.argv[1:] if args.argv[:1] == ["--"] else args.argv
    if args.inside:
        _inside(args, argv, manifest, directory, identity)
        return _native(args.stage, argv) if dispatch else argv
    runtime, owner = _split(args.stage, argv)
    runtime = _expand_prefix(runtime, args.stage, stage, task)
    if identity is not None:
        port = component_rendezvous(manifest["bindings"]["site"]["environment"], runtime)
        _need(os.environ.get("PRIME_RL_TRAINER_RDZV_PORT") == port,
              "Outer trainer rendezvous port differs from the immutable site binding.")
    launcher = worker_launcher_binding(runtime, args.worker_launcher_sha256)
    _need(launcher == manifest.get("worker_launchers", {}).get(args.stage), "Worker launcher argument differs from the immutable stage binding.")
    expected = _runtime_files(runtime, args.interpreter, manifest, task, worker_launcher=launcher, task_local=identity is not None)
    observed = observe_worker_launcher(launcher, manifest) if launcher is not None else None
    verify_worker_launcher(observed, launcher)
    environment, binding = _environment(args.stage, directory, os.environ, manifest["simulation"], expected_environment=expected, expected_resources=resources,
                                        component_tasks=component_tasks)
    if identity is not None:
        (stage / "tasks").mkdir(mode=0o700, exist_ok=True)
        task.mkdir(mode=0o700)
    directory.mkdir()
    for name in ("home", "cache", "tmp"):
        (directory / name).mkdir()
    bootstrap = [str(Path(__file__).resolve()), "--inside", "--stage", args.stage, "--stage-directory", str(stage),
                 "--inputs", str(inputs), "--interpreter", args.interpreter, "--interpreter-sha256", args.interpreter_sha256, "--", *owner]
    argv = [*runtime, *bootstrap]
    task_record = {"task_identity": identity} if identity is not None else {}
    _save(directory / "launch.json", {"argv": argv, "binding": binding, "worker_launcher": observed, "simulation": manifest["simulation"], **task_record})
    completed = subprocess.run(argv, env=environment, check=False)
    try:
        after = observe_worker_launcher(launcher, manifest) if launcher is not None else None
    except Exception as exc:
        _save(directory / "exit.json", {"exit_code": completed.returncode, "simulation": manifest["simulation"], "worker_launcher_error": str(exc), **task_record})
        if completed.returncode:
            return completed.returncode
        raise
    result = {"exit_code": completed.returncode, "simulation": manifest["simulation"], "worker_launcher": after, **task_record}
    if after != observed:
        result["worker_launcher_error"] = "Worker launcher changed during runtime execution; preserve its raw exit and launch proofs."
    _save(directory / "exit.json", result)
    if completed.returncode:
        return completed.returncode
    _need(after == observed, result.get("worker_launcher_error"))
    return completed.returncode


def main(argv=None):
    args = _parser().parse_args(argv)
    try:
        result = execute(args, dispatch=False)
    except (OSError, ValueError, KeyError, IndexError, RuntimeError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    return _native(args.stage, result) if args.inside else result


if __name__ == "__main__":
    raise SystemExit(main())
