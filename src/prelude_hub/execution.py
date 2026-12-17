"""Execution sites are independent of scientific configuration.

Local and shim backends execute CPU processes. The explicit Slurm backend runs
steps inside an existing, owned allocation; it never creates an allocation.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from decimal import Decimal
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import threading
from typing import Any, Protocol
from uuid import uuid4

from .errors import HubError
from .identity import bytes_digest, digest


def _fail(message: str, location: str, hint: str = "Correct the site or job specification.") -> None:
    raise HubError("execution_config", message, location, hint)


def _environment(env: dict[str, str]) -> dict[str, str]:
    if not isinstance(env, dict):
        _fail("Environment must be a mapping of names to strings.", "environment")
    for key, value in env.items():
        if not isinstance(key, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
            _fail("Invalid environment variable name.", "environment")
        if key != "TOKENIZERS_PARALLELISM" and re.search(r"SECRET|PASSWORD|TOKEN|API_KEY|CREDENTIAL|PRIVATE_KEY", key, re.I):
            _fail("Credentials cannot be placed in recorded environment configuration.", f"environment.{key}",
                  "Configure credentials through your real execution adapter's secret provider.")
        if not isinstance(value, str) or "\x00" in value or "\n" in value:
            _fail("Environment values must be single-line strings.", f"environment.{key}")
    return dict(env)


def _resources(values: dict[str, Any]) -> dict[str, int]:
    defaults = {"cpus": 1, "gpus": 0, "memory_mb": 1024}
    if not isinstance(values, dict) or set(values) - set(defaults):
        _fail("Supported resources are cpus, gpus and memory_mb.", "resources")
    result = defaults | values
    for key, value in result.items():
        if type(value) is not int or value < (0 if key == "gpus" else 1):
            _fail("Resource values must be integers within their positive range.", f"resources.{key}")
    return result


@dataclass(frozen=True)
class Site:
    name: str
    work_root: Path
    storage_root: Path
    scheduler: str = "local"
    environment: dict[str, str] = field(default_factory=dict)
    resources: dict[str, int] = field(default_factory=dict)
    partition: str | None = None
    account: str | None = None
    modules: tuple[str, ...] = ()
    container: str | None = None
    qos: str | None = None
    module_init: str | None = None
    container_options: tuple[str, ...] = ()
    container_binds: tuple[str, ...] = ()
    container_runtime: str = "apptainer"

    @classmethod
    def local(cls, directory: Path) -> "Site":
        return cls("local-cpu", Path(directory).resolve(), Path(directory).resolve())

    @classmethod
    def from_dict(cls, config: dict[str, Any], base: Path | None = None) -> "Site":
        allowed = {"schema_version", "name", "scheduler", "work_root", "storage_root",
                   "environment", "resources", "partition", "account", "modules", "container",
                   "qos", "module_init", "container_options", "container_binds", "container_runtime"}
        if not isinstance(config, dict) or set(config) - allowed:
            _fail("Unknown site fields.", "site", "Use only fields in the site schema.")
        if type(config.get("schema_version")) is not int or config["schema_version"] != 1:
            _fail("Site schema_version must be 1.", "site.schema_version")
        for name in ("name", "work_root", "storage_root"):
            if not isinstance(config.get(name), str) or not config[name]:
                _fail(f"Site requires a nonempty {name}.", f"site.{name}")
        scheduler = config.get("scheduler", "local")
        if not isinstance(scheduler, str) or scheduler not in {"local", "slurm", "slurm-shim"}:
            _fail("Unknown scheduler.", "site.scheduler", "Choose local, slurm-shim, or allocation-bound slurm.")
        for key in ("name", "partition", "account", "qos"):
            value = config.get(key)
            if value is not None and (not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", value)):
                _fail("Use letters, digits, dots, underscores or hyphens.", f"site.{key}")
        modules = config.get("modules", [])
        if not isinstance(modules, list) or any(not isinstance(m, str) or not re.fullmatch(r"[A-Za-z0-9_./-]+", m) for m in modules):
            _fail("Modules must be a list of module names.", "site.modules")
        container = config.get("container")
        if container is not None and (not isinstance(container, str) or not container or any(c in container for c in "\n\x00")):
            _fail("Container must be a nonempty, single-line image path.", "site.container")
        container_runtime = config.get("container_runtime", "apptainer")
        if container_runtime not in ("apptainer", "singularity") or container_runtime != "apptainer" and not container:
            _fail("Use apptainer or singularity with an explicit container image.", "site.container_runtime")
        module_init = config.get("module_init")
        if module_init is not None and (not isinstance(module_init, str) or not Path(module_init).is_absolute()
                                        or any(c in module_init for c in "\n\x00") or not modules):
            _fail("module_init must be an absolute shell initialization path used with modules.", "site.module_init")
        options = config.get("container_options", [])
        if (not isinstance(options, list) or any(option not in ("--rocm", "--nv") for option in options)
                or len(options) > 1 or options and not container):
            _fail("Container options accept one device binding: --rocm or --nv, with a container.", "site.container_options")
        binds = config.get("container_binds", [])
        if (not isinstance(binds, list) or any(not isinstance(path, str) or len(path.split(":")) > 2
                                              or any(not Path(part).is_absolute() for part in path.split(":"))
                                              or any(char in path for char in ",\n\x00") for path in binds)
                or binds and not container):
            _fail("Container binds must be absolute paths or absolute source:target pairs, without commas or newlines, with a container.", "site.container_binds")
        if scheduler == "local" and (modules or container or config.get("partition") or config.get("account") or config.get("qos")):
            _fail("Local sites do not support modules, containers, partition, account or qos.", "site.scheduler",
                  "Use a Slurm site for rendering; CPU shims need no cluster software.")
        root = Path.cwd() if base is None else Path(base)
        return cls(config["name"], (root / config["work_root"]).resolve(),
                   (root / config["storage_root"]).resolve(), scheduler,
                   _environment(config.get("environment", {})), _resources(config.get("resources", {})),
                   config.get("partition"), config.get("account"), tuple(modules), container,
                   config.get("qos"), module_init, tuple(options), tuple(binds), container_runtime)

    def identity(self) -> str:
        values = asdict(self)
        values["work_root"], values["storage_root"] = str(Path(self.work_root).resolve()), str(Path(self.storage_root).resolve())
        values["resources"] = _resources(self.resources)
        # Preserve identities of existing CPU and render-only site bindings.
        for key in ("qos", "module_init", "container_options", "container_binds"):
            if not values[key]:
                del values[key]
        if values["container_runtime"] == "apptainer":
            del values["container_runtime"]
        return digest(values)


@dataclass(frozen=True)
class JobSpec:
    argv: tuple[str, ...]
    cwd: Path
    env: dict[str, str] = field(default_factory=dict)
    timeout_seconds: float = 30
    resources: dict[str, int] = field(default_factory=dict)
    input_ids: tuple[str, ...] = ()
    expected_outputs: tuple[str, ...] = ()
    simulation: bool = True

    def validate(self) -> None:
        if not isinstance(self.argv, (list, tuple)) or not self.argv or any(not isinstance(a, str) or not a or "\x00" in a or "\n" in a for a in self.argv):
            _fail("argv must contain nonempty single-line strings.", "job.argv")
        if type(self.timeout_seconds) not in (int, float) or not 0 < self.timeout_seconds <= 86400:
            _fail("Timeout must be greater than zero and no more than 86400 seconds.", "job.timeout_seconds")
        if not isinstance(self.cwd, (str, Path)) or not Path(self.cwd).is_dir():
            _fail("Working directory does not exist.", "job.cwd", "Create an isolated attempt directory first.")
        _environment(self.env)
        _resources(self.resources)
        if type(self.simulation) is not bool:
            _fail("Simulation must be an explicit boolean.", "job.simulation")
        if not isinstance(self.input_ids, (list, tuple)) or any(not isinstance(value, str) or not value for value in self.input_ids):
            _fail("Input IDs must be a list of nonempty artifact identifiers.", "job.input_ids")
        if not isinstance(self.expected_outputs, (list, tuple)) or any(not isinstance(name, str) for name in self.expected_outputs):
            _fail("Expected outputs must be a list of relative filenames.", "job.expected_outputs")
        for name in self.expected_outputs:
            path = Path(name)
            if not name or path.is_absolute() or ".." in path.parts:
                _fail("Output paths must be relative and contained in the attempt.", "job.expected_outputs")


class ExecutionBackend(Protocol):
    def run(self, job: JobSpec) -> dict[str, Any]: ...


def _bound(job: JobSpec, site: Site) -> tuple[dict[str, str], dict[str, int]]:
    job.validate()
    # Validate programmatically constructed sites too, not only YAML inputs.
    values = asdict(site)
    values.update(schema_version=1, work_root=str(site.work_root), storage_root=str(site.storage_root),
                  modules=list(site.modules), container_options=list(site.container_options), container_binds=list(site.container_binds))
    Site.from_dict(values)
    if not Path(job.cwd).resolve().is_relative_to(site.work_root.resolve()):
        _fail("Attempt directory is outside this site's work_root.", "job.cwd")
    overlap = set(job.env) & set(site.environment)
    if any(job.env[key] != site.environment[key] for key in overlap):
        _fail("Job and site specify conflicting environment values.", "job.env",
              "Make the override explicit in one layer; scientific settings belong in the lock.")
    env = _environment(site.environment | job.env)
    resources = _resources(site.resources | job.resources)
    return env, resources


def render_slurm(job: JobSpec, site: Site) -> str:
    """Render a fully quoted script without executing sbatch or a container."""
    env, resources = _bound(job, site)
    if site.scheduler not in {"slurm", "slurm-shim"}:
        _fail("Slurm rendering requires a Slurm site.", "site.scheduler")
    lines = ["#!/usr/bin/env bash", "# Generated by Prelude Hub; inspect before real submission.", "#SBATCH --no-requeue", "#SBATCH --export=NONE",
             f"#SBATCH --cpus-per-task={resources['cpus']}", f"#SBATCH --mem={resources['memory_mb']}M",
             f"#SBATCH --time={max(1, int((job.timeout_seconds + 59) // 60))}",
             f"#SBATCH --job-name=hub-{digest(list(job.argv))[7:19]}"]
    for key in ("partition", "account", "qos"):
        value = getattr(site, key)
        if value:
            lines.append(f"#SBATCH --{key}={value}")
    if resources["gpus"]:
        lines.append(f"#SBATCH --gpus={resources['gpus']}")
    lines += ["set -euo pipefail", "unset BASH_ENV ENV", f"cd -- {shlex.quote(str(Path(job.cwd).resolve()))}"]
    if site.module_init:
        lines.append(f"source {shlex.quote(site.module_init)}")
    for module in site.modules:
        lines.append(f"module load {shlex.quote(module)}")
    argv = list(job.argv)
    if site.container:
        forwarded = [part for key, value in sorted(env.items()) for part in ("--env", f"{key}={value}")]
        binds = [part for path in site.container_binds for part in ("--bind", path)]
        argv = [site.container_runtime, "exec", "--cleanenv", *site.container_options, *binds, *forwarded, site.container, *argv]
    explicit = [f"{key}={value}" for key, value in sorted(env.items())]
    # Modules intentionally extend PATH/library settings after Slurm's clean
    # export boundary. For module-free jobs use an exact empty environment.
    command = "exec /usr/bin/env " if site.modules else "exec /usr/bin/env -i PATH=/usr/bin:/bin LANG=C.UTF-8 "
    lines.append(command + shlex.join(explicit + argv))
    return "\n".join(lines) + "\n"


@dataclass
class _Process:
    job: JobSpec
    process: subprocess.Popen[str]
    started: str
    environment: dict[str, str]
    resources: dict[str, int]
    state: str = "running"
    receipt: dict[str, Any] | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)
    submitted_argv: tuple[str, ...] | None = None
    script_digest: str | None = None
    scheduler: dict[str, Any] | None = None
    scheduler_capture: Path | None = None


class LocalBackend:
    """Subprocess boundary with explicit environment and per-process isolation."""

    def __init__(self, site: Site | None = None):
        self.site = site
        self._processes: dict[str, _Process] = {}

    def submit(self, job: JobSpec) -> str:
        site = self.site or Site.local(Path(job.cwd))
        env, resources = _bound(job, site)
        if site.scheduler == "slurm":
            _fail("Real Slurm requires an explicitly allocation-bound backend.", "site.scheduler",
                  "Use SlurmAllocationBackend with an owned allocation ID, or choose slurm-shim for CPU execution.")
        if resources["gpus"] or site.modules or site.container:
            _fail("CPU execution cannot honor GPUs, modules or containers.", "site.resources",
                  "Use render_slurm for these bindings; use zero GPUs and no modules/container for the shim.")
        environment = {"PATH": os.defpath, "LANG": "C.UTF-8", **env}
        started = datetime.now(timezone.utc).isoformat()
        try:
            process = subprocess.Popen(job.argv, cwd=job.cwd, env=environment, text=True,
                                       stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True,
                                       encoding="utf-8", errors="replace")
        except OSError as exc:
            raise HubError("execution_start", f"Could not start command: {exc}", "job.argv[0]",
                           "Check the executable path and permissions.") from exc
        job_id = f"{'slurm-shim' if site.scheduler == 'slurm-shim' else 'local'}-{uuid4().hex}"
        self._processes[job_id] = _Process(job, process, started, environment, resources)
        return job_id

    def _get(self, job_id: str) -> _Process:
        if job_id not in self._processes:
            raise HubError("unknown_job", "Job ID is not owned by this backend.", job_id,
                           "Use the backend that submitted this job or its saved execution receipt.")
        return self._processes[job_id]

    def status(self, job_id: str) -> str:
        task = self._get(job_id)
        if task.state == "running" and task.process.poll() is not None:
            return "completed" if task.process.returncode == 0 else "failed"
        return task.state

    def cancel(self, job_id: str) -> bool:
        task = self._get(job_id)
        if task.process.poll() is not None:
            return False
        previous = task.state
        task.state = "cancelled"
        try:
            self._stop(task)
        except ProcessLookupError:
            task.state = previous
            return False
        return True

    def _stop(self, task: _Process) -> None:
        os.killpg(task.process.pid, signal.SIGKILL)

    def _collect_stopped(self, task: _Process) -> tuple[str, str]:
        return task.process.communicate()

    def wait(self, job_id: str) -> dict[str, Any]:
        task = self._get(job_id)
        with task.lock:
            if task.receipt is not None:
                return task.receipt
            try:
                stdout, stderr = task.process.communicate(timeout=task.job.timeout_seconds)
            except subprocess.TimeoutExpired:
                try:
                    self._stop(task)
                except ProcessLookupError:
                    pass  # The child may finish between timeout detection and the signal.
                stdout, stderr = self._collect_stopped(task)
                task.state = "timed_out"
            if task.state == "running":
                task.state = "completed" if task.process.returncode == 0 else "failed"
            task.receipt = self._receipt(task, job_id, stdout, stderr)
            return task.receipt

    def _receipt(self, task: _Process, job_id: str, stdout: str, stderr: str) -> dict[str, Any]:
        root = Path(task.job.cwd).resolve()
        missing = [name for name in task.job.expected_outputs
                   if not (root / name).is_file() or (root / name).is_symlink()
                   or not (root / name).resolve().is_relative_to(root)]
        if missing and task.state == "completed":
            task.state = "invalid_output"
        receipt = {
            "schema_version": 2, "kind": "execution_receipt", "job_id": job_id,
            "backend": job_id.rsplit("-", 1)[0], "simulation": task.job.simulation,
            "state": task.state, "exit_code": task.process.returncode,
            "argv": list(task.submitted_argv or task.job.argv), "executed_argv": list(task.job.argv),
            "script_sha256": task.script_digest, "cwd": str(Path(task.job.cwd).resolve()),
            "environment_digest": digest(task.environment), "environment_names": sorted(task.environment),
            "resources": task.resources, "site_id": (self.site or Site.local(task.job.cwd)).identity(),
            "resource_enforcement": "local_process_without_cpu_or_memory_reservation",
            "input_ids": list(task.job.input_ids), "started_at": task.started,
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "stdout": stdout, "stderr": stderr, "missing_outputs": missing,
        }
        from .execution_evidence import observed_allocation
        receipt["allocation"] = observed_allocation(receipt)
        return receipt

    def run(self, job: JobSpec) -> dict[str, Any]:
        return self.wait(self.submit(job))


class SlurmShimBackend(LocalBackend):
    """Same CPU processes, with inspectable submission script and scheduler IDs."""

    def __init__(self, site: Site):
        if site.scheduler != "slurm-shim":
            _fail("SlurmShimBackend requires scheduler: slurm-shim.", "site.scheduler")
        super().__init__(site)

    def submit(self, job: JobSpec) -> str:
        script = render_slurm(job, self.site)
        # Execute the rendered script locally, so quoting/cd/environment errors
        # fail qualification. SBATCH directives are inert comments to bash.
        script_path = Path(job.cwd).resolve() / f"submission-{uuid4().hex}.sh"
        script_path.write_text(script)
        identity = super().submit(replace(job, argv=("/bin/bash", str(script_path))))
        task = self._get(identity)
        task.submitted_argv = job.argv
        task.script_digest = bytes_digest(script.encode())
        return identity


_DEVICE_ENVIRONMENT = ("CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL")
_SLURM_ENVIRONMENT = ("SLURM_JOB_ID", "SLURM_STEP_ID", "SLURM_JOB_NODELIST", "SLURM_STEP_NODELIST",
                      "SLURM_STEP_NUM_NODES",
                      "SLURMD_NODENAME", "SLURM_CPUS_PER_TASK", "SLURM_PROCID", "SLURM_LOCALID",
                      "SLURM_NODEID", "SLURM_NTASKS", "SLURM_JOB_GPUS", "SLURM_STEP_GPUS")


def _allocation_id(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[1-9][0-9]*", value):
        _fail("An explicit numeric allocation ID is required.", "execution.allocation_id",
              "Bind one existing allocation owned by the current user; this backend never requests nodes.")
    return value


def render_slurm_step(job: JobSpec, site: Site, allocation_id: str, capture: Path) -> str:
    """Compile one worker step, including scheduler checks before worker execution."""
    allocation_id = _allocation_id(allocation_id)
    env, resources = _bound(job, site)
    if site.scheduler != "slurm":
        _fail("Allocation steps require scheduler: slurm.", "site.scheduler")
    if any(key.startswith("SLURM_") or key in _DEVICE_ENVIRONMENT for key in env):
        _fail("Worker environment cannot override scheduler identity or device visibility.", "job.env")
    capture = Path(capture).resolve()
    if not capture.is_relative_to(Path(job.cwd).resolve()):
        _fail("Scheduler capture must be inside the attempt directory.", "execution.capture")
    variables = ("SLURM_JOB_ID", "SLURM_STEP_ID", "SLURMD_NODENAME", "SLURM_CPUS_PER_TASK", "SLURM_STEP_GPUS")
    lines = ["#!/bin/bash", "set -euo pipefail", "unset BASH_ENV ENV",
             "printf '%s\\n' " + " ".join('"${' + key + ':-}"' for key in variables)
             + " > " + shlex.quote(str(capture) + ".tmp"),
             "mv -- " + shlex.quote(str(capture) + ".tmp") + " " + shlex.quote(str(capture)),
             f'[[ "${{SLURM_JOB_ID:-}}" == {allocation_id} && "${{SLURM_STEP_ID:-}}" =~ ^[0-9]+$'
             f' && -n "${{SLURMD_NODENAME:-}}" && "${{SLURM_CPUS_PER_TASK:-}}" == {resources["cpus"]} ]]'
             ' || { echo "Missing or mismatched Slurm step identity/CPU allocation" >&2; exit 97; }',
             'step_gpus=(); IFS=, read -r -a step_gpus <<< "${SLURM_STEP_GPUS:-}"',
             f'[[ "${{#step_gpus[@]}}" == {resources["gpus"]} ]]'
             ' || { echo "Missing or mismatched Slurm step GPU allocation" >&2; exit 97; }',
             "scheduler_env=()",
             "for key in " + " ".join((*_SLURM_ENVIRONMENT, *_DEVICE_ENVIRONMENT)) + "; do",
             '  if [[ -v "$key" ]]; then scheduler_env+=("$key=${!key}"); fi', "done",
             f"cd -- {shlex.quote(str(Path(job.cwd).resolve()))}"]
    if site.modules:
        for key, value in sorted(env.items()):
            lines.append("export " + shlex.quote(f"{key}={value}"))
    if site.module_init:
        lines.append(f"source {shlex.quote(site.module_init)}")
    for module in site.modules:
        lines.append(f"module load {shlex.quote(module)}")
    argv = list(job.argv)
    if site.container:
        lines += ['container_env=(); for binding in "${scheduler_env[@]}"; do container_env+=(--env "$binding"); done']
        forwarded = [part for key, value in sorted(env.items()) for part in ("--env", f"{key}={value}")]
        binds = [part for path in site.container_binds for part in ("--bind", path)]
        command = shlex.join([site.container_runtime, "exec", "--cleanenv", *site.container_options, *binds, *forwarded])
        command += ' "${container_env[@]}" ' + shlex.join([site.container, *argv])
    else:
        command = shlex.join(argv)
    explicit = shlex.join([f"{key}={value}" for key, value in sorted(env.items())])
    prefix = "exec /usr/bin/env " if site.modules else 'exec /usr/bin/env -i PATH=/usr/bin:/bin LANG=C.UTF-8 "${scheduler_env[@]}" '
    lines.append(prefix + ("" if site.modules else explicit + " ") + command)
    return "\n".join(lines) + "\n"


def _slurm_allocation(stdout: str, allocation_id: str, site: Site, requested: dict[str, int]) -> dict[str, Any]:
    """Read scheduler facts; the request itself never stands in for allocation."""
    fields = re.findall(r"(?:^|\s)([A-Za-z][A-Za-z0-9_]*)=(\S*)", stdout)
    facts = dict(fields)
    if len(facts) != len(fields):
        _fail("Slurm allocation facts contain ambiguous repeated fields.", "execution.allocation",
              "Remove key=value text from the job comment or name before retrying; scheduler facts must be unambiguous.")
    uid = re.fullmatch(r"[^()]+\(([0-9]+)\)", facts.get("UserId", ""))
    if (facts.get("JobId") != allocation_id or uid is None or int(uid[1]) != os.getuid()
            or facts.get("JobState") != "RUNNING" or facts.get("NumNodes") != "1"
            or facts.get("NodeList", "(null)") in ("(null)", "None", "")):
        _fail("Allocation must be running, owned by the current user, and contain exactly one node.", "execution.allocation")
    tres = dict(part.split("=", 1) for part in facts.get("AllocTRES", "").split(",") if "=" in part)
    memory = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)([KMGT]?)", tres.get("mem", ""))
    gpu_counts = [value for key, value in tres.items() if key.startswith("gres/gpu:")]
    if "gres/gpu" in tres:
        gpu_counts = [tres["gres/gpu"]]
    if (not tres.get("cpu", "").isdigit() or memory is None
            or any(not value.isdigit() for value in gpu_counts)):
        _fail("Slurm did not report usable CPU, memory and GPU allocation facts.", "execution.allocation.AllocTRES")
    memory_mb = int(Decimal(memory[1]) * {"": 1, "K": Decimal(1) / 1024, "M": 1, "G": 1024, "T": 1048576}[memory[2]])
    resources = {"cpus": int(tres["cpu"]), "gpus": sum(map(int, gpu_counts)), "memory_mb": memory_mb}
    if facts.get("NumCPUs") != str(resources["cpus"]) or any(requested[key] > resources[key] for key in requested):
        _fail("Requested resources exceed or disagree with Slurm's actual allocation.", "execution.allocation.resources")
    for key in ("partition", "account", "qos"):
        if getattr(site, key) and facts.get({"partition": "Partition", "account": "Account", "qos": "QOS"}[key]) != getattr(site, key):
            _fail(f"Allocation {key} differs from this site's binding.", f"execution.allocation.{key}")
    return {"job_id": allocation_id, "user_id": int(uid[1]), "state": facts["JobState"],
            "node_count": 1, "node_list": facts["NodeList"], "resources": resources,
            "partition": facts.get("Partition"), "account": facts.get("Account"), "qos": facts.get("QOS"),
            "observed_at": datetime.now(timezone.utc).isoformat(), "observation_sha256": bytes_digest(stdout.encode())}


class SlurmAllocationBackend(LocalBackend):
    """Native srun steps in one explicit owned allocation, with step-only cancellation.

    Run the controller on the cluster with the attempt directory on shared
    storage. Allocation creation and release belong to the caller. This class
    never runs sbatch/salloc or cancels an allocation, even after worker failure.
    """

    def __init__(self, site: Site, allocation_id: str, *, controller_environment: dict[str, str] | None = None):
        if site.scheduler != "slurm":
            _fail("SlurmAllocationBackend requires scheduler: slurm.", "site.scheduler")
        super().__init__(site)
        self.allocation_id = _allocation_id(allocation_id)
        supplied = _environment({} if controller_environment is None else controller_environment)
        if set(supplied) - {"PATH", "LD_LIBRARY_PATH", "SLURM_CONF", "SLURM_CONF_SERVER", "MUNGE_SOCKET"}:
            _fail("Unsupported controller environment variable.", "execution.controller_environment")
        self.controller_environment = {"PATH": os.defpath, "LANG": "C.UTF-8", **supplied}

    def _control(self, argv: list[str]) -> subprocess.CompletedProcess[str]:
        try:
            return subprocess.run(argv, env=self.controller_environment, text=True, encoding="utf-8", errors="replace",
                                  stdin=subprocess.DEVNULL, capture_output=True, timeout=10, check=False)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise HubError("slurm_control", f"Slurm control command failed: {exc}", argv[0],
                           "Run the controller on the cluster with its Slurm client configured.") from exc

    def submit(self, job: JobSpec) -> str:
        env, resources = _bound(job, self.site)
        identifier = f"slurm-allocation-{uuid4().hex}"
        capture = Path(job.cwd).resolve() / f"{identifier}.step"
        script = render_slurm_step(job, self.site, self.allocation_id, capture)
        observed = self._control(["scontrol", "--oneliner", "show", "job", self.allocation_id])
        if observed.returncode:
            raise HubError("slurm_allocation", "Slurm could not inspect the requested allocation.", self.allocation_id,
                           "Check that the allocation exists and is visible to the current user.")
        allocation = _slurm_allocation(observed.stdout, self.allocation_id, self.site, resources)
        script_path = capture.with_suffix(".sh")
        script_path.write_text(script)
        argv = ("srun", "--jobid", self.allocation_id, "--nodes=1", "--ntasks=1", "--exact",
                "--kill-on-bad-exit=1", "--quit-on-interrupt", "--export=ALL",
                f"--cpus-per-task={resources['cpus']}", f"--gpus={resources['gpus']}",
                f"--mem={resources['memory_mb']}M", f"--time={max(1, int((job.timeout_seconds + 59) // 60))}",
                f"--job-name={identifier}", "/bin/bash", str(script_path))
        started = datetime.now(timezone.utc).isoformat()
        try:
            process = subprocess.Popen(argv, cwd=job.cwd, env=self.controller_environment, text=True,
                                       stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                       start_new_session=True, encoding="utf-8", errors="replace")
        except OSError as exc:
            raise HubError("execution_start", f"Could not start srun: {exc}", "srun",
                           "Check the Slurm client path and retain this attempt before retrying.") from exc
        task = _Process(replace(job, argv=argv), process, started, {"PATH": os.defpath, "LANG": "C.UTF-8", **env}, resources,
                        submitted_argv=job.argv, script_digest=bytes_digest(script.encode()), scheduler_capture=capture,
                        scheduler={"name": "slurm", "simulation": False, "allocation_id": self.allocation_id,
                                   "allocation": allocation, "step": None, "step_error": None, "cancellation": None})
        self._processes[identifier] = task
        return identifier

    def _step(self, task: _Process) -> tuple[dict[str, Any] | None, str | None]:
        path = task.scheduler_capture
        if path.is_symlink() or not path.is_file():
            return None, "Worker did not retain a regular scheduler observation file."
        try:
            raw = path.read_bytes()
            fields = raw.decode("utf-8").splitlines()
        except (OSError, UnicodeError):
            return None, "Worker scheduler observation could not be read."
        if len(fields) != 5:
            return None, "Worker scheduler observation has an invalid shape."
        job_id, step_id, node, cpus, gpus = fields
        gpu_ids = gpus.split(",") if gpus else []
        if (job_id != self.allocation_id or not re.fullmatch(r"[0-9]+", step_id)
                or node != task.scheduler["allocation"]["node_list"] or cpus != str(task.resources["cpus"])
                or len(gpu_ids) != task.resources["gpus"] or len(set(gpu_ids)) != len(gpu_ids)
                or any(not re.fullmatch(r"[A-Za-z0-9_.:-]+", value) for value in gpu_ids)):
            return None, "Worker scheduler identity or allocated resources differ from the requested step."
        return {"job_id": job_id, "step_id": step_id, "node_list": node, "cpus": int(cpus),
                "gpu_ids": gpu_ids, "observation_sha256": bytes_digest(raw)}, None

    def _stop(self, task: _Process) -> None:
        step, _ = self._step(task)
        cancellation = {"method": "srun_interrupt", "target": None, "error": None}
        if step is not None:
            target = f"{self.allocation_id}.{step['step_id']}"
            cancellation.update(method="scancel_step", target=target)
            try:
                result = self._control(["scancel", "--signal=KILL", target])
                if result.returncode:
                    cancellation["error"] = f"scancel exited {result.returncode}; srun interrupt also requested."
            except HubError as exc:
                cancellation["error"] = str(exc)
        task.scheduler["cancellation"] = cancellation
        os.killpg(task.process.pid, signal.SIGINT)

    def _collect_stopped(self, task: _Process) -> tuple[str, str]:
        try:
            return task.process.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            # This process group contains this backend's srun, never the allocation.
            try:
                os.killpg(task.process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            task.scheduler["cancellation"]["controller_forced_kill"] = True
            return task.process.communicate()

    def _receipt(self, task: _Process, job_id: str, stdout: str, stderr: str) -> dict[str, Any]:
        task.scheduler["step"], task.scheduler["step_error"] = self._step(task)
        if task.scheduler["step_error"] and task.state == "completed":
            task.state = "invalid_scheduler_evidence"
        receipt = super()._receipt(task, job_id, stdout, stderr)
        receipt.update(backend="slurm-allocation", resource_enforcement="slurm_job_step", scheduler=task.scheduler,
                       environment_basis="explicit_worker_environment_before_site_modules_and_scheduler_bindings")
        from .execution_evidence import observed_slurm_allocation
        receipt["allocation"] = observed_slurm_allocation(receipt)
        return receipt
