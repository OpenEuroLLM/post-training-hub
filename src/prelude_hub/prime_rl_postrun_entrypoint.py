"""Assemble existing native postrun commands in an explicit operational profile.

This is a filesystem/subprocess adapter, not a new scientific workflow. Native
owners still select, audit, read back and evaluate their own artifacts.
"""
from dataclasses import asdict, replace
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re

from .errors import HubError
from .execution import JobSpec, LocalBackend, Site, SlurmAllocationBackend, SlurmShimBackend, _bound
from .execution_logs import fresh_directory, owned_path
from .identity import bytes_digest, canonical_json, digest
from .native_config_io import _pairs
from .pinned_files import file_entry
from . import prime_rl_postrun as service
from .store import _read_regular

_ROLES = {"audit", "readback", "evaluation"}
_OPTIONS = {"--source", "--candidate", "--round-id", "--subset-items", "--seed"}
_OPTIONAL_OPTIONS = {"--runtime-verification"}
_NATIVE_FLAGS = _OPTIONS | _OPTIONAL_OPTIONS | {"--model", "--output", "--config", "--checkpoint", "--export", "--step", "--simulation", "--timeout-seconds"}


def _need(condition, message, location="postrun entrypoint"):
    if not condition:
        raise HubError("PRIME_POSTRUN_INPUT", message, str(location),
                       "Retain the original attempt; correct the named input and choose a fresh output directory.")


def _fields(value, allowed, required, location):
    _need(isinstance(value, dict), "Expected a mapping.", location)
    _need(not (set(value) - allowed or required - set(value)),
          f"Unknown fields: {sorted(set(value) - allowed)}; missing fields: {sorted(required - set(value))}.", location)


def _merge_pins(target, additions, location):
    _need(all(key not in target or target[key] == value for key, value in additions.items()),
          "Overlapping retained input pins disagree; do not replace the original scientific input identity.", location)
    target.update(additions)


def _read(path):
    raw = _read_regular(Path(path))
    return raw, {"sha256": bytes_digest(raw), "bytes": len(raw)}


def _json(path):
    raw, pin = _read(path)
    try:
        value = json.loads(raw, object_pairs_hook=_pairs)
        canonical_json(value)
        return value, pin
    except (ValueError, UnicodeError) as exc:
        raise HubError("PRIME_POSTRUN_INPUT", "Expected a retained JSON document.", str(path)) from exc


def _save(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False, default=str)
        stream.write("\n")


def _inventory(root, *, links=False, source_roots=()):
    root = Path(root)
    _need(root.is_dir() and not root.is_symlink(), "Expected a retained directory, not a symlink.", root)
    entries = sorted(root.rglob("*"))
    result = {}
    for path in entries:
        name = path.relative_to(root).as_posix()
        if path.is_symlink():
            _need(links, "Symbolic links are not supported for model or evaluation inputs.", path)
            try:
                resolved = path.resolve(strict=True)
            except (OSError, RuntimeError) as exc:
                raise HubError("PRIME_POSTRUN_INPUT", "Source symlink target is missing or cyclic.", str(path)) from exc
            _need(any(resolved.is_relative_to(Path(allowed).resolve()) for allowed in (root, *source_roots)),
                  "Source symlink escapes the completely inventoried source directories.", path)
            target = os.readlink(path)
            raw = os.fsencode(target)
            result[name] = {"kind": "symlink", "target": target, "sha256": bytes_digest(raw), "bytes": len(raw)}
        elif not path.is_dir():
            result[name] = file_entry(path)
    _need(result and entries == sorted(root.rglob("*")), "Input directory is empty or changed during inventory.", root)
    return result


def _verify(pins, roots):
    for name, expected in pins.items():
        _need(file_entry(Path(name)) == expected, "Pinned input changed.", name)
    for name, expected in roots.items():
        _need(_inventory(Path(name), links=True, source_roots=roots) == expected, "Source or input directory changed.", name)


def _options(path):
    argv, pin = _json(path)
    _need(isinstance(argv, list) and len(argv) % 2 == 0
          and all(isinstance(value, str) and value and not any(c in value for c in "\n\x00") for value in argv),
          "Evaluation options must be a JSON argv list of option/value pairs with source, candidate, round-id, subset-items and seed; runtime-verification is optional.", path)
    names = set(argv[::2])
    _need(_OPTIONS <= names <= _OPTIONS | _OPTIONAL_OPTIONS and len(names) == len(argv[::2])
          and all(not value.startswith("--") for value in argv[1::2]),
          "Use each supported native evaluation option exactly once; model, output and timeouts are assembled separately.", path)
    choices = dict(zip(argv[::2], argv[1::2], strict=True))
    _need("--runtime-verification" not in choices or choices["--runtime-verification"] == "hf-resident-v1",
          "Runtime verification must be hf-resident-v1 when requested; omit the option for an unverified run.", path)
    _need(re.fullmatch(r"[0-9]+", choices["--subset-items"]) and int(choices["--subset-items"]) > 0
          and re.fullmatch(r"-?[0-9]+", choices["--seed"]), "Subset-items must be positive and seed must be an integer.", path)
    source = (Path(path).parent / choices["--source"]).resolve()
    _need(source.is_dir(), "Retained evaluation source directory is missing.", source)
    original = list(argv)
    argv = list(argv)
    argv[argv.index("--source") + 1] = str(source)
    return argv, pin, source, original


def _positive(value, name):
    _need(type(value) in (int, float) and math.isfinite(value) and value > 0,
          "Timeouts must be finite positive seconds.", name)


def _profile(path, *, readback, training=False, recovery=False):
    profile, pin = _json(path)
    required = {"schema_version", "site", "controller_environment", "pinned_files", "source_roots", "stages"}
    _fields(profile, required, required, str(path))
    _need(type(profile["schema_version"]) is int and profile["schema_version"] == 1, "Use operational profile schema_version: 1.")
    site = Site.from_dict(profile["site"], base=Path(path).parent)
    roles = {"recovery", "training"} if recovery else {"training"} if training else _ROLES if readback else _ROLES - {"readback"}
    _fields(profile["stages"], _ROLES | {"training", "recovery"}, roles, "stages")
    for role, spec in profile["stages"].items():
        required = {"argv_prefix", "resources", "timeout_seconds"}
        if role not in {"audit", "recovery"}:
            required.add("native_timeout_seconds")
        _fields(spec, required | ({"node_names"} if role == "recovery" else set()), required, role)
        prefix = spec["argv_prefix"]
        _need(isinstance(prefix, list) and prefix and all(isinstance(arg, str) and arg
              and not any(char in arg for char in "\n\x00") for arg in prefix), "Use an explicit argv prefix, not shell text.", role)
        _need(not any(arg.split("=", 1)[0] in _NATIVE_FLAGS for arg in prefix)
              and not any(Path(arg).name in {"sh", "bash", "dash", "zsh", "fish"} for arg in prefix)
              and "-c" not in prefix, "Runtime prefixes cannot contain shell commands or native scientific selectors.", role)
        _need(Path(prefix[0]).is_absolute(), "Runtime prefixes need an absolute executable path.", role)
        for arg in prefix:
            rest = arg.replace("{stage_directory}", "")
            if role == "training":
                rest = rest.replace("{task_directory}", "")
            _need("{" not in rest and "}" not in rest,
                  "Only {stage_directory} and training-only {task_directory} are supported in runtime prefixes.", role)
        _positive(spec["timeout_seconds"], role)
        if role not in {"audit", "recovery"}:
            _positive(spec["native_timeout_seconds"], role)
            _need(spec["native_timeout_seconds"] < spec["timeout_seconds"], "Native timeout must leave time for stage shutdown and evidence.", role)
    for key in ("pinned_files", "source_roots"):
        value = profile[key]
        _need(isinstance(value, dict) and value and all(isinstance(name, str) and Path(name).is_absolute() for name in value),
              "Supply explicit absolute input pins and complete source directory inventories.", key)
    from .prime_rl_postrun_runtime import verify_worker_namespace
    for role, spec in profile["stages"].items():
        binding = _runtime(spec["argv_prefix"], role)
        if binding is not None and binding["worker_launcher"] is not None:
            verify_worker_namespace(binding["worker_launcher"]["path"], {"pins": profile["pinned_files"], "source_roots": profile["source_roots"]})
    _verify(profile["pinned_files"], profile["source_roots"])
    return profile, pin, site, roles


def _runtime(prefix, role):
    from .prime_rl_postrun_runtime import deferred_binding
    try:
        return deferred_binding(prefix, role)
    except (ValueError, SystemExit) as exc:
        raise HubError("PRIME_POSTRUN_INPUT", "Invalid pinned native runtime adapter prefix.", role) from exc


def _verify_runtime(directory, role, interpreter, expected_hash, simulation, worker_launcher=None, *,
                    inputs_path=None, task=None, receipt=None, terminal=None, publish=True):
    from .prime_rl_postrun_runtime import _owned, _runtime_files, _expand_prefix, component_runtime, runtime_directories, runtime_step, training_resources, verify_task_runtime, verify_import_chain, verify_owner_origins, verify_worker_launcher, verify_worker_namespace
    inputs_path = directory.parent.parent / "inputs.json" if inputs_path is None else Path(inputs_path)
    manifest = json.loads(inputs_path.read_text())
    report, pin = _json(directory / "runtime/runtime.json")
    completed, exit_pin = _json(directory / "runtime/exit.json")
    launch, launch_pin = _json(directory / "runtime/launch.json")
    _need(manifest.get("worker_launchers", {}).get(role) == worker_launcher, "Worker launcher binding changed after assembly.", directory)
    verify_worker_launcher(launch.get("worker_launcher"), worker_launcher)
    verify_worker_launcher(completed.get("worker_launcher"), worker_launcher)
    _need(launch.get("worker_launcher") == completed.get("worker_launcher"), "Worker launcher proof changed during execution.", directory)
    if worker_launcher is not None:
        _need(launch.get("argv", [])[:1] == [worker_launcher["path"]], "Worker launcher proof refers to another runtime executable.", directory)
        verify_worker_namespace(launch["worker_launcher"]["resolved_path"], manifest)
    _need(report.get("simulation") is simulation and completed.get("simulation") is simulation and launch.get("simulation") is simulation
          and completed.get("exit_code") == 0 and report.get("device_identity_verified") is False
          and report.get("interpreter_sha256") == expected_hash.removeprefix("sha256:")
          and report.get("declared_interpreter") == interpreter,
          "Runtime interpreter/source verification is incomplete or refers to another execution.", directory)
    _need(report.get("cache_environment") == launch["binding"]["expected_cache_environment"]
          and report.get("user_site_disabled") is True, "Runtime HOME/cache/tmp or user-site proof differs from the launch bindings.", directory)
    verification = {"interpreter_source_verified": True, "device_identity_verified": False,
                    "simulation": simulation, "report": {"path": str(directory / "runtime/runtime.json"), **pin}}
    component_tasks = role == "training" and component_runtime(manifest)
    _need(not component_tasks or task is not None, "Component runtime requires its scheduler task proof.", directory)
    if task is not None:
        _need(role == "training" and inputs_path == Path(manifest["attempt"]) / "inputs.json",
              "Task proofs require the common native training input manifest.", directory)
        stage = inputs_path.parent / "execution/training"
        resources = training_resources(manifest)
        directories = runtime_directories(stage, resources, component_tasks=component_tasks)
        _need(type(task) is int and directories != [stage] and 0 <= task < len(directories)
              and directory == directories[task] and directory.resolve() == directory,
              "Runtime proof directory differs from its exact task index.", directory)
        _need(all(receipt["resources"].get(key) == value for key, value in resources.items()),
              "Runtime task resources differ from the immutable profile.", directory)
        verify_task_runtime(report, launch, completed, manifest, task, receipt, terminal)
        prefix = manifest["bindings"]["stages"]["training"]["argv_prefix"]
        expanded = _expand_prefix(prefix[prefix.index("--") + 1:], role, stage, directory)
        expected = _runtime_files(expanded, interpreter, manifest, directory, worker_launcher=worker_launcher, task_local=True)
        _need(report["cache_environment"] == expected and launch["argv"][:len(expanded)] == expanded,
              "Runtime task prefix/cache differs from its immutable profile.", directory)
        verification.update(task_identity=report["task_identity"], inputs={"path": str(inputs_path), **file_entry(inputs_path)},
                            scheduler_observation=runtime_step(receipt)["nodes"][task]["observation_sha256"],
                            terminal_observation=terminal["observation_sha256"])
    required = {"evaluation": {"oellm.posttrain_retention"}, "audit": {"script", "inspect_optimizer"},
                "readback": {"script", "prime_rl.utils.sampler_readback"},
                "training": {"prime_rl.utils.run_prepared"},
                "recovery": {"script", "prime_rl.utils.checkpoint_recovery", "prime_rl.utils.prepare_components"}}[role]
    origins = report.get("owner_origins", {})
    _need(set(origins) == required and all(_owned(value["path"], manifest) == value for value in origins.values()),
          "Runtime owner origins do not match the complete retained source pins.", directory)
    chain = report.get("import_chain", {})
    verify_import_chain(chain, manifest)
    expected_chain = {"evaluation": {"oellm", "oellm.posttrain_retention"}, "audit": {"inspect_optimizer"},
                      "readback": {"prime_rl", "prime_rl.utils", "prime_rl.utils.sampler_readback"},
                      "training": {"prime_rl", "prime_rl.utils", "prime_rl.utils.run_prepared"},
                      "recovery": {"prime_rl", "prime_rl.utils", "prime_rl.utils.checkpoint_recovery", "prime_rl.utils.prepare_components"}}[role]
    _need(set(chain) == expected_chain, "Runtime import chain omits an owner package.", directory)
    verify_owner_origins(role, origins, chain, manifest)
    if publish:
        _save(directory / "runtime-verification.json", verification)
    else:
        retained, _ = _json(directory / "runtime-verification.json")
        _need(retained == verification, "Accepted runtime verification no longer matches its worker evidence.", directory)
    return {str(directory / "runtime/runtime.json"): pin, str(directory / "runtime/exit.json"): exit_pin,
            str(directory / "runtime/launch.json"): launch_pin,
            str(directory / "runtime-verification.json"): file_entry(directory / "runtime-verification.json")}


def _runtime_failure(directory, receipt, *, component_tasks=False):
    count = receipt.get("resources", {}).get("nodes", 1)
    if directory.name == "training" and type(count) is int and count > 0 and (count > 1 or component_tasks):
        failures = {str(task): _runtime_failure(directory / "tasks" / str(task), receipt)[1] for task in range(count)}
        return ("Training runtime failed; preserve every task's runtime/exit.json and worker logs. Native outcome is unverified.",
                {"adapter_exit_code": receipt.get("exit_code"), "adapter_state": receipt.get("state"),
                 "native_outcome_verified": False, "failure_attribution": "task_runtimes", "task_failures": failures})
    details = {"adapter_exit_code": receipt.get("exit_code"), "adapter_state": receipt.get("state"), "runtime_exit_code": None, "native_outcome_verified": False}
    path = directory / "runtime/exit.json"
    try:
        completed, pin = _json(path)
        _need(isinstance(completed, dict) and type(completed.get("exit_code")) is int
              and ("worker_launcher_error" not in completed or isinstance(completed["worker_launcher_error"], str)),
              "Malformed runtime exit record; expected an integer exit_code and optional launcher error text.", path)
        details.update(runtime_exit_code=completed["exit_code"], runtime_exit_record={"path": str(path), **pin})
        if "worker_launcher_error" in completed:
            details["worker_launcher_error"] = completed["worker_launcher_error"]
    except Exception as exc:
        details["runtime_exit_record_error"] = str(exc)
    runtime_exit = details["runtime_exit_code"]
    launcher = details.get("worker_launcher_error")
    if runtime_exit is None:
        details["failure_attribution"] = "adapter_unknown_runtime_exit"
        message = f"Runtime adapter {directory.name} exited {details['adapter_exit_code']} ({details['adapter_state']}); runtime process exit is unavailable."
    elif runtime_exit != 0:
        details["failure_attribution"] = "runtime_process"
        message = f"Runtime process for {directory.name} exited {runtime_exit}; outer adapter exited {details['adapter_exit_code']} ({details['adapter_state']})."
    else:
        details["failure_attribution"] = "runtime_provenance" if launcher else "adapter"
        message = f"Runtime {'provenance verification' if launcher else 'adapter'} failed for {directory.name}; runtime process exited 0, outer adapter exited {details['adapter_exit_code']} ({details['adapter_state']})."
    if launcher:
        message += " Worker launcher verification: " + launcher
    return message + " Native outcome is unverified. Inspect the retained receipt, runtime/exit.json and worker logs.", details


def _check_allocation_time(backend, job):
    if isinstance(backend, SlurmAllocationBackend):
        observed = backend._control(["scontrol", "--oneliner", "show", "job", backend.allocation_id])
        found = re.findall(r"(?:^|\s)EndTime=(\S+)", observed.stdout)
        _need(observed.returncode == 0 and len(found) == 1, "Live allocation end time is unavailable; do not launch an unbounded stage.")
        try:
            end = datetime.fromisoformat(found[0]).replace(tzinfo=timezone.utc)
        except ValueError as exc:
            raise HubError("PRIME_POSTRUN_INPUT", "Slurm allocation end time is not a timestamp.") from exc
        _need((end - datetime.now(timezone.utc)).total_seconds() > job.timeout_seconds,
              "Allocation has insufficient time for this stage and shutdown.")


class _CheckedBackend:
    """Retain raw receipts even when a post-execution input check rejects them."""
    def __init__(self, backend, pins, roots, directory, interpreter=None, interpreter_sha256=None, worker_launcher=None, failure_output=None,
                 component_tasks=False):
        self.backend, self.pins, self.roots, self.directory = backend, pins, roots, directory
        self.interpreter, self.interpreter_sha256 = interpreter, interpreter_sha256
        self.worker_launcher = worker_launcher
        self.failure_output = failure_output
        self.component_tasks = component_tasks
        self.terminal = None
        self.proofs = {}

    def run(self, job):
        tag = "[prime-rl run]" if self.directory.name == "training" else "[postrun]"
        stage = self.directory.name
        location = (f"logs={job.log_directory}" if job.log_directory is not None
                    else f"receipt={self.directory / 'receipt.json'}")
        service._progress(f"{tag} {stage}: verifying inputs before submission; simulation={job.simulation}; {location}")
        _need(job.resources.get("nodes", 1) == 1 and not self.component_tasks or self.interpreter is not None,
              "Multi-task training requires the pinned runtime adapter.", self.directory)
        _verify(self.pins, self.roots)
        _check_allocation_time(self.backend, job)
        service._progress(f"{tag} {stage}: submitting worker and waiting for return; "
                          f"startup may include runtime checks; {location}")
        receipt = self.backend.run(job)
        _save(self.directory / "receipt.json", receipt)
        service._progress(f"{tag} {stage}: worker returned; verifying receipt and runtime/source evidence; "
                          f"receipt={self.directory / 'receipt.json'}")
        failure_details = {}
        runtime_message = None
        runtime_failed = self.interpreter is not None and (receipt.get("exit_code") != 0 or receipt.get("state") != "completed")
        try:
            if isinstance(self.backend, SlurmAllocationBackend):
                self.terminal = (receipt["job_id"], self.backend.wait_terminal_step(receipt["job_id"]))
                _save(self.directory / "terminal.json", self.terminal[1])
            _verify(self.pins, self.roots)
            if self.interpreter is not None:
                if runtime_failed:
                    runtime_message, failure_details = _runtime_failure(self.directory, receipt, component_tasks=self.component_tasks)
                    raise HubError("PRIME_POSTRUN_INPUT", runtime_message, str(self.directory / "receipt.json"))
                from .prime_rl_postrun_runtime import runtime_directories
                directories = runtime_directories(self.directory, job.resources, component_tasks=self.component_tasks)
                if directories != [self.directory]:
                    service.require_execution(receipt, simulation=job.simulation,
                                              terminal=self.terminal[1] if self.terminal is not None else None)
                    _need(set((self.directory / "tasks").iterdir()) == set(directories)
                          and not (self.directory / "runtime").exists(), "Runtime proofs must cover exactly the declared task set.", self.directory)
                for task, directory in enumerate(directories):
                    self.proofs.update(_verify_runtime(directory, self.directory.name, self.interpreter, self.interpreter_sha256,
                        job.simulation, self.worker_launcher, inputs_path=self.directory.parent.parent / "inputs.json",
                        task=task if directories != [self.directory] else None, receipt=receipt,
                        terminal=self.terminal[1] if self.terminal is not None else None))
                if directories != [self.directory] and not job.simulation:
                    hosts = [_json(directory / "runtime/runtime.json")[0]["task_identity"]["hostname"] for directory in directories]
                    _need(len(set(hosts)) == len(directories), "Runtime task proofs reuse an actual worker hostname.", self.directory)
                self.pins.update(self.proofs)
                _verify(self.pins, self.roots)
        except (HubError, OSError, ValueError, KeyError, TypeError, AttributeError, IndexError) as exc:
            if runtime_failed and runtime_message is None:
                runtime_message, failure_details = _runtime_failure(self.directory, receipt, component_tasks=self.component_tasks)
            error = exc
            if runtime_message is not None and isinstance(exc, HubError) and exc.code == "execution_terminal_timeout":
                failure_details["terminal_observation_error"] = exc.as_dict()
                error = HubError("PRIME_POSTRUN_INPUT", runtime_message + " Terminal observation remains incomplete.",
                                 str(self.directory / "receipt.json"), exc.hint)
            _save(self.directory / "failure.json", {"error": str(error), "backend": receipt.get("backend"), **failure_details})
            output = self.failure_output or self.directory.parent.parent / "postrun"
            _save(output / f"{self.directory.name}-execution.json", receipt)
            if self.terminal is not None:
                _save(output / f"{self.directory.name}-terminal.json", self.terminal[1])
            if error is not exc:
                raise error from exc
            raise
        return receipt

    def terminal_step(self, job_id):
        _need(self.terminal is not None and self.terminal[0] == job_id, "Retained terminal belongs to another worker step.")
        _verify(self.pins, self.roots)
        return self.terminal[1]


def _owner_roots(source, roots, roles):
    selected = {}
    if "audit" in roles:
        selected["audit"] = str(source / "scripts/parity_diagnostics/checkpoint_audit")
    for role, name, candidates in (("training", "prime_rl/utils/run_prepared.py", [source]),
                                    ("recovery", "prime_rl/utils/checkpoint_recovery.py", [source]),
                                    ("readback", "prime_rl/utils/sampler_readback.py", [source]),
                                    ("evaluation", "oellm/posttrain_retention.py", [Path(root) for root in roots])):
        if role not in roles:
            continue
        matches = {str((root / prefix / name.split("/")[0]).resolve()): root / prefix for root in candidates
                   for prefix in (".", "src") if (root / prefix / name).is_file()}
        _need(len(matches) == 1, "Select exactly one completely inventoried native owner source for " + role + ".")
        selected[role] = str(next(iter(matches.values())))
    return selected


def _completed_run(attempt, training):
    """Native completion cannot override the Hub's failed or unfinished run checks."""
    execution = attempt / "execution"
    failure = execution / "failure.json"
    _need(not (failure.exists() or failure.is_symlink()),
          "Hub rejected this training attempt. Preserve it and prepare a fresh run.", failure)
    accepted, accepted_pin = _json(execution / "result.json")
    _need(accepted.get("kind") == "native_prime_run" and accepted.get("status") == "completed"
          and accepted.get("prepared") == str(attempt) and accepted.get("execution") == str(execution)
          and accepted.get("simulation") is training["simulation"]
          and accepted.get("qualification") == "unassessed"
          and accepted.get("release_eligible") is False and accepted.get("descendant_reuse_allowed") is False,
          "Hub training acceptance is incomplete or refers to another attempt.", execution / "result.json")
    pins = {str(execution / "result.json"): accepted_pin}
    for key, path in (("completion", attempt / "run-completion.json"), ("inputs", attempt / "inputs.json"),
                      ("receipt", execution / "receipt.json")):
        pin = file_entry(path)
        _need(accepted.get(key) == {"path": str(path), **pin},
              "Accepted training evidence changed after the Hub run completed.", path)
        pins[str(path)] = pin
    proofs = accepted.get("runtime_proofs")
    _need(isinstance(proofs, dict) and accepted.get("runtime_provenance_verified") is bool(proofs)
          and (training["simulation"] or bool(proofs)),
          "Real training requires the accepted runtime provenance proofs.", execution / "result.json")
    if proofs:
        from .prime_rl_postrun_runtime import component_runtime, runtime_directories, training_resources
        manifest, _ = _json(attempt / "inputs.json")
        resources = training_resources(manifest)
        directories = runtime_directories(execution / "training", resources, component_tasks=component_runtime(manifest))
        expected = {str(directory / name) for directory in directories for name in
                    ("runtime/runtime.json", "runtime/launch.json", "runtime/exit.json", "runtime-verification.json")}
        _need(set(proofs) == expected, "Accepted training runtime proof set is incomplete.", execution)
        _verify(proofs, {})
        if directories != [execution / "training"]:
            receipt, _ = _json(execution / "receipt.json")
            terminal, terminal_pin = _json(execution / "terminal.json")
            service.require_execution(receipt, simulation=training["simulation"], terminal=terminal)
            _need(set((execution / "training/tasks").iterdir()) == set(directories)
                  and not (execution / "training/runtime").exists(), "Accepted task proof population changed.", execution)
            prefix = manifest["bindings"]["stages"]["training"]["argv_prefix"]
            binding = _runtime(prefix, "training")
            _need(binding is not None, "Multi-task execution requires a pinned runtime adapter.", execution)
            for task, directory in enumerate(directories):
                _verify_runtime(directory, "training", binding["interpreter"], prefix[prefix.index("--interpreter-sha256") + 1],
                                training["simulation"], binding["worker_launcher"], inputs_path=attempt / "inputs.json",
                                task=task, receipt=receipt, terminal=terminal, publish=False)
            if not training["simulation"]:
                hosts = [_json(directory / "runtime/runtime.json")[0]["task_identity"]["hostname"] for directory in directories]
                _need(len(set(hosts)) == len(directories), "Accepted task proofs reuse an actual worker hostname.", execution)
            pins[str(execution / "terminal.json")] = terminal_pin
        _merge_pins(pins, proofs, execution)
    _merge_pins(training["pins"], pins, execution)


def _run_native_postrun(attempt, *, bindings, evaluation_options, output, allocation=None, inference=None):
    """Run the retained reference attempt's native postrun using frozen inputs.

    ``output`` is a new evidence directory. Retrying means choosing another new
    directory and rerunning all stages; this function does not retrain or resume.
    """
    service._progress("[postrun] checking retained attempt and runtime inputs")
    attempt, bindings, evaluation_options = map(lambda value: Path(value).resolve(), (attempt, bindings, evaluation_options))
    ordinary = (attempt / "handoff.json").exists() or (attempt / "run-completion.json").exists()
    _need(attempt.is_dir() and (ordinary or attempt.parent.name == "attempts"),
          "Select a native prepared run, or ROOT/attempts/NAME from the retained diagnostic layout.", attempt)
    execution = attempt / "execution" if ordinary else attempt.parent.parent / "execution" / attempt.name
    paths = ({"completion_path": attempt / "run-completion.json"} if ordinary else
             {"decision_path": attempt / "ordinary-bound/decision.AUTHORIZED.json", "config_path": attempt / "configs/rl.toml",
              "supervisor_path": attempt / "ordinary-supervisor.json"})
    paths["training_receipt_path"] = execution / "receipt.json"
    if ordinary:
        from .prime_rl_completion import require_successful_completion
        completion, _ = _json(paths["completion_path"])
        if completion.get("status") != "completed":
            require_successful_completion(completion)
    receipt, _ = _json(paths["training_receipt_path"])
    paths["terminal_path"] = execution / "terminal.json" if receipt.get("backend") == "slurm-allocation" else None
    if ordinary:
        from .prime_rl_completion import plan_completion
        training = plan_completion(attempt, paths["training_receipt_path"], paths["terminal_path"])
        _completed_run(attempt, training)
    else:
        training = service.load_training(**paths)
    pins = dict(training["pins"])
    selected, simulation = training["selected"], training["simulation"]
    config_path = training["config_path"]
    fp32 = training["config"].get("trainer", {}).get("model", {}).get("compute_dtype") == "float32"
    _need(not ordinary or inference is None,
          "Prepared runs use the native producer's readback configuration; omit --inference.")
    default_inference = training["inference"] if ordinary else attempt / "configs/final-readback.toml"
    inference = Path(inference).resolve() if inference is not None else default_inference if fp32 else None
    _need(not fp32 or inference is not None, "FP32 prepared runs need the native producer's supported readback configuration.")
    if inference is not None:
        _, pins[str(inference)] = _read(inference)
    service._progress(f"[postrun] verifying runtime profile and assets on controller "
                      f"(may take several minutes); bindings={bindings}")
    profile, pins[str(bindings)], site, roles = _profile(bindings, readback=inference is not None)
    _need((site.scheduler == "slurm") == (allocation is not None), "Supply --allocation only for a Slurm site; it must name an existing owned allocation.")
    _need(site.scheduler == "slurm" or simulation, "Real native evidence cannot run through a local or shim backend.")
    eval_argv, pins[str(evaluation_options)], eval_source, original_options = _options(evaluation_options)
    roots = dict(profile["source_roots"])
    _merge_pins(roots, {str(eval_source): _inventory(eval_source)}, eval_source)
    source = training["source_root"]
    _need(source.is_absolute() and str(source) in roots, "The executed native source needs a complete pinned source inventory.")
    native_paths = {"audit": source / "scripts/parity_diagnostics/checkpoint_audit/audit_tensors.py",
                    "readback": source / "scripts/parity_diagnostics/sampler_readback.py"}
    _need(all(path.is_file() for role, path in native_paths.items() if role in roles), "Pinned native audit/readback entrypoint is missing.", source)
    _merge_pins(pins, profile["pinned_files"], bindings)
    controller_pins = {str(path): file_entry(path) for path in sorted(Path(__file__).parent.glob("*.py"))}
    _merge_pins(pins, controller_pins, __file__)
    _need("HUB_POSTRUN_INPUTS_SHA256" not in site.environment, "The generated input-manifest identity belongs to the controller.")
    deferred = {}
    for role in roles:
        prefix = profile["stages"][role]["argv_prefix"]
        deferred[role] = _runtime(prefix, role)
        _need(simulation or deferred[role] is not None, "Real postrun stages require the pinned runtime adapter and inner interpreter/source proof.", role)
        _need(deferred[role] is None or site.container is None, "Choose container ownership in the runtime adapter; Site.container cannot wrap it again.", role)
        _need(Path(prefix[0]).is_file(), "Runtime executable is missing.", prefix[0])
        boundary = prefix.index("--") if "--" in prefix else len(prefix)
        interpreter = deferred[role]["interpreter"] if deferred[role] is not None else None
        launcher = deferred[role]["worker_launcher"] if deferred[role] is not None else None
        for index, token in enumerate(prefix):
            if token == interpreter and (index > boundary or index and prefix[index - 1] == "--interpreter"):
                continue
            if launcher is not None and index == boundary + 1:
                continue
            path = Path(token)
            if path.is_absolute() and path.is_file():
                path = path.resolve()
                covered = str(path) in pins or any(path.is_relative_to(Path(root))
                    and path.relative_to(Path(root)).as_posix() in inventory for root, inventory in roots.items())
                _need(covered, "Runtime executable/adapter must have a retained input pin.", path)
    owner_roots = _owner_roots(source, roots, {role for role in roles if deferred[role] is not None})
    if ordinary:
        # Plan against the completed artifact identity. The service reloads and
        # validates current artifact bytes before starting any postrun worker.
        service._progress(f"[postrun] planning with completed export inventory; export={selected['export']}")
        export_files = training["artifact_files"]["export"]
    else:
        service._progress(f"[postrun] verifying checkpoint export; export={selected['export']}")
        files = _inventory(selected["export"])
        export_files = {name: {**entry, "sha256": entry["sha256"].removeprefix("sha256:")} for name, entry in files.items()}
    model_id = digest({"format": "hf", "files": export_files})
    service._progress("[postrun] assembling jobs and checking runtime inputs")
    output = owned_path(site.work_root, output)
    _need(output.parent.is_dir() and not output.exists(), "Output must be fresh with an existing parent.", output)
    _need(not any(output.is_relative_to(Path(root).resolve()) for root in (*roots, str(selected["export"]), str(selected["checkpoint"]))),
          "Keep postrun output outside the retained source, evaluation data, checkpoint and export directories.", output)
    postrun = output / "postrun"
    commands = {
        "audit": (str(native_paths["audit"]), "--checkpoint", str(selected["checkpoint"]), "--export", str(selected["export"]),
                  "--config", str(config_path), "--output", str(postrun / "audit")),
        "evaluation": ("-m", "oellm.posttrain_retention", "evaluate", *eval_argv, "--model", str(selected["export"]),
                       "--output", str(postrun / "evaluation"), "--timeout-seconds", str(profile["stages"]["evaluation"]["native_timeout_seconds"]),
                       *(("--simulation",) if simulation else ())),
    }
    if inference is not None:
        commands["readback"] = (str(native_paths["readback"]), "--config", str(inference), "--export", str(selected["export"]),
            "--step", str(selected["updates"]), "--output", str(postrun / "readback"), "--timeout-seconds", str(profile["stages"]["readback"]["native_timeout_seconds"]))
    backend = SlurmAllocationBackend(site, allocation, controller_environment=profile["controller_environment"]) if allocation is not None else SlurmShimBackend(site) if site.scheduler == "slurm-shim" else LocalBackend(site)
    jobs, backends = {}, {}
    for role in sorted(roles):
        spec = profile["stages"][role]
        directory = output / "execution" / role
        prefix = tuple(arg.replace("{stage_directory}", str(directory)) for arg in spec["argv_prefix"])
        job = JobSpec((*prefix, *commands[role]), directory, env={"PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1"}, resources=spec["resources"],
                      timeout_seconds=spec["timeout_seconds"], input_ids=tuple(sorted({entry["sha256"] for entry in pins.values()} | {digest(roots), model_id})),
                      simulation=simulation, log_directory=directory / "logs" if allocation is not None else None)
        _, resources = _bound(replace(job, cwd=site.work_root), site)
        _need(site.scheduler == "slurm" or not (resources["gpus"] or site.modules or site.container),
              "Local and shim profiles require CPU resources without modules or containers.", role)
        jobs[role] = job
        interpreter = deferred[role]["interpreter"] if deferred[role] is not None else None
        launcher = deferred[role]["worker_launcher"] if deferred[role] is not None else None
        interpreter_hash = prefix[prefix.index("--interpreter-sha256") + 1] if interpreter is not None else None
        if interpreter is not None:
            from .prime_rl_postrun_runtime import _runtime_files
            _runtime_files(list(prefix[prefix.index("--") + 1:]), interpreter, {"pins": pins, "source_roots": roots}, directory, worker_launcher=launcher)
        backends[role] = _CheckedBackend(backend, pins, roots, directory, interpreter, interpreter_hash, launcher)
    _verify(pins, roots)
    fresh_directory(site.work_root, output)
    try:
        manifest = {"kind": "native_prime_postrun_inputs", "simulation": simulation,
                    **({"qualification": "unassessed"} if ordinary else {"classification": "UNQUALIFIED_DIAGNOSTIC"}),
                    "attempt": str(attempt), "pins": pins, "source_roots": roots, "export_inventory": export_files, "allocation": allocation,
                    "bindings": profile, "evaluation_options": original_options, "adapter_source": controller_pins,
                    "worker_launchers": {role: backend.worker_launcher for role, backend in backends.items()},
                    "native_source_root": str(source), "owner_roots": owner_roots}
        _save(output / "inputs.json", manifest)
        pins[str(output / "inputs.json")] = file_entry(output / "inputs.json")
        input_id = pins[str(output / "inputs.json")]["sha256"]
        jobs = {role: replace(job, env={**job.env, "HUB_POSTRUN_INPUTS_SHA256": input_id}, input_ids=(*job.input_ids, input_id))
                for role, job in jobs.items()}
        for job in jobs.values():
            job.cwd.mkdir(parents=True)
        _save(output / "jobs.json", {role: asdict(job) for role, job in jobs.items()})
        result = service.run_postrun(**paths, output=postrun, audit_job=jobs["audit"], evaluation_job=jobs["evaluation"],
                                    audit_backend=backends["audit"], evaluation_backend=backends["evaluation"],
                                    readback_job=jobs.get("readback"), readback_backend=backends.get("readback"))
        service._progress(f"[postrun] verifying final postrun evidence; output={output}")
        _verify(pins, roots)
        summary = {**result, "kind": "native_prime_postrun", "output": str(output), "result_path": str(output / "result.json"),
                   "native_result": {"path": str(postrun / "result.json"), **file_entry(postrun / "result.json")},
                   "runtime_proofs": {role: backend.proofs for role, backend in backends.items()},
                   "runtime_provenance_verified": all(backend.proofs for backend in backends.values()), "device_identity_verified": False}
        _save(output / "result.json", summary)
    except BaseException as error:
        try:
            _save(output / "failure.json", {"status": "failed", "error": str(error), "type": type(error).__name__,
                  "simulation": simulation,
                  **({"qualification": "unassessed"} if ordinary else {"classification": "UNQUALIFIED_DIAGNOSTIC"}),
                  "next": "Preserve this output; correct the named inputs and rerun postrun with a fresh --output."})
        except Exception as retention_error:
            error.add_note(f"Could not save failure.json; inspect the retained postrun directory: {retention_error}")
        raise
    service._progress(f"[postrun] postrun accepted; result={output / 'result.json'}")
    return summary


def run_native_postrun(attempt, *, bindings, evaluation_options, output, allocation=None, inference=None):
    """Assemble and execute native postrun, retaining failure evidence in a fresh output."""
    try:
        return _run_native_postrun(attempt, bindings=bindings, evaluation_options=evaluation_options,
                                   output=output, allocation=allocation, inference=inference)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, IndexError) as exc:
        raise HubError("PRIME_POSTRUN_INPUT", f"Cannot assemble retained native postrun: {exc}", str(attempt),
                       "Check the retained control files and operational profile; preserve any reserved output before retrying.") from exc
