"""Launch one native prepared run using the existing execution and runtime ports."""
from dataclasses import asdict, replace
from pathlib import Path

from .errors import HubError
from .execution import JobSpec, LocalBackend, SlurmAllocationBackend, SlurmShimBackend, _bound
from .execution_logs import owned_path
from .identity import digest
from .pinned_files import _safe_name, file_entry
from . import prime_rl_postrun_entrypoint as entry
from . import prime_rl_postrun as service


def run_prepared(prepared, *, bindings, allocation=None):
    """Claim PREP/execution once; the native owner controls training and shutdown."""
    prepared, bindings = Path(prepared).resolve(), Path(bindings).resolve()
    try:
        return _run(prepared, bindings, allocation)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, IndexError) as error:
        raise HubError("PRIME_RUN_INPUT", f"Cannot execute prepared native run: {error}", str(prepared),
                       "Keep this attempt and its logs. Correct the inputs and prepare a fresh directory before retrying.") from error


def _run(prepared, bindings, allocation):
    service._progress("[prime-rl run] checking preparation")
    handoff, handoff_pin = entry._json(prepared / "handoff.json")
    component_plan = None
    if type(handoff.get("schema_version")) is int and handoff["schema_version"] == 2:
        from .prime_rl_component_completion import preparation
        component_plan = preparation(handoff, prepared)
    else:
        entry._need(handoff.get("schema_version") == 1 and handoff.get("status") == "native_combined_config_validated"
                and handoff.get("scope") == "configuration_only" and handoff.get("run_dir") == str(prepared / "run")
                and "parent.json" in handoff.get("files", {}),
                "Prepare a fresh native run with its explicit parent pinned before launch.", prepared)
    pins = {str(prepared / "handoff.json"): handoff_pin}
    from .prime_rl_recovery_evidence import accepted_preparation
    pins.update(accepted_preparation(prepared, handoff_pin))
    for name, expected in handoff["files"].items():
        entry._need(_safe_name(name), "Unsafe native preparation file name.", name)
        pin = file_entry(prepared / name)
        entry._need(pin["sha256"] == "sha256:" + expected, "Native preparation changed before launch.", name)
        pins[str(prepared / name)] = pin
    service._progress(f"[prime-rl run] verifying runtime profile and assets on controller "
                      f"(may take several minutes); bindings={bindings}")
    profile, pins[str(bindings)], site, roles = entry._profile(bindings, readback=False, training=True)
    entry._need((site.scheduler == "slurm") == (allocation is not None),
                "Supply an existing owned --allocation for Slurm execution only.")
    prepared = owned_path(site.work_root, prepared)
    entry._need(not any((prepared / name).exists() for name in ("execution", "inputs.json", "run", "run-completion.json")),
                "This prepared bundle has already been attempted. Preserve it and prepare a fresh run.", prepared)
    simulation = site.scheduler != "slurm"
    roots = dict(profile["source_roots"])
    parent, _ = entry._json(prepared / "parent.json")
    entry._need(not any(prepared.is_relative_to(Path(root).resolve()) for root in (*roots, parent["directory"])),
                "Keep prepared execution outside retained native source, data and parent artifact directories.", prepared)
    candidates = {Path(root) for root in roots for prefix in (".", "src")
                  if (Path(root) / prefix / "prime_rl/utils/run_prepared.py").is_file()}
    entry._need(len(candidates) == 1, "Select exactly one pinned native prepared-run owner.")
    source = next(iter(candidates))
    owner_roots = entry._owner_roots(source, roots, roles)
    entry._merge_pins(pins, profile["pinned_files"], bindings)
    entry._merge_pins(pins, {str(path): file_entry(path) for path in Path(__file__).parent.glob("*.py")}, __file__)
    entry._need("HUB_POSTRUN_INPUTS_SHA256" not in site.environment,
                "The generated native input-manifest identity belongs to the controller.")
    spec = profile["stages"]["training"]
    directory = prepared / "execution/training"
    prefix = tuple(arg.replace("{stage_directory}", str(directory)) for arg in spec["argv_prefix"])
    runtime = entry._runtime(spec["argv_prefix"], "training")
    entry._need(simulation or runtime is not None, "Real training requires the pinned runtime adapter and source proof.")
    entry._need(runtime is None or site.container is None, "Choose container ownership in the runtime adapter.")
    entry._need(Path(prefix[0]).is_file(), "Runtime executable is missing.", prefix[0])
    interpreter = runtime["interpreter"] if runtime is not None else None
    launcher = runtime["worker_launcher"] if runtime is not None else None
    boundary = prefix.index("--") if "--" in prefix else len(prefix)
    for index, token in enumerate(prefix):
        if token == interpreter and (index > boundary or index and prefix[index - 1] == "--interpreter"):
            continue
        if launcher is not None and index == boundary + 1:
            continue
        path = Path(token)
        if path.is_absolute() and path.is_file():
            path = path.resolve()
            entry._need(str(path) in pins or any(path.is_relative_to(Path(root))
                       and path.relative_to(Path(root)).as_posix() in files for root, files in roots.items()),
                       "Runtime executable/adapter must have a retained input pin.", path)
    command = ("-m", "prime_rl.utils.run_prepared", str(prepared), "--timeout-seconds", str(spec["native_timeout_seconds"]))
    job = JobSpec((*prefix, *command), directory, env={"PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1"},
                  resources=spec["resources"], timeout_seconds=spec["timeout_seconds"],
                  input_ids=tuple(sorted({p["sha256"] for p in pins.values()} | {digest(roots)})), simulation=simulation,
                  log_directory=directory / "logs" if allocation is not None else None)
    _, resources = _bound(replace(job, cwd=site.work_root), site)
    if component_plan is not None:
        entry._need(resources.get("nodes", 1) == component_plan["nodes"]
                    and resources["gpus"] == component_plan["gpus_per_node"],
                    "Execution resources differ from the native component layout; correct the site binding before launch.")
        entry._need(site.scheduler == "slurm" and runtime is not None,
                    "Native component runs require the observed Slurm runtime.")
        from .prime_rl_postrun_runtime import component_rendezvous
        component_rendezvous(site.environment, prefix[boundary + 1:])
        job = replace(job, resources=resources)
        service._progress(f"[prime-rl run] follow native trainer and policy progress after startup; "
                          f"logs={prepared / 'component-execution/tasks'}/*/*.log")
    entry._need(site.scheduler == "slurm" or not (resources["gpus"] or site.modules or site.container),
                "Local and shim profiles require CPU resources without modules or containers.")
    if interpreter is not None:
        from .prime_rl_postrun_runtime import preflight_prefix
        preflight_prefix(list(prefix[prefix.index("--") + 1:]), "training", interpreter,
                         {"pins": pins, "source_roots": roots}, directory, resources,
                         worker_launcher=launcher, component_tasks=component_plan is not None)
    entry._verify(pins, roots)
    backend = (SlurmAllocationBackend(site, allocation, controller_environment=profile["controller_environment"])
               if allocation is not None else SlurmShimBackend(site) if site.scheduler == "slurm-shim" else LocalBackend(site))
    try:
        entry._check_allocation_time(backend, job)
    except HubError as error:
        raise HubError(error.code, error.message, str(prepared),
                       "Preparation was not claimed. Resolve the allocation check above, then rerun this same PREP "
                       "with an allocation whose remaining time exceeds training.timeout_seconds.") from error
    execution = prepared / "execution"
    manifest = {"kind": "native_prime_run_inputs", "simulation": simulation, "qualification": "unassessed",
                "attempt": str(prepared), "pins": pins, "source_roots": roots, "allocation": allocation,
                "bindings": profile, "native_source_root": str(source), "owner_roots": owner_roots,
                "worker_launchers": {"training": launcher}}
    if component_plan is not None:
        manifest["resolved_resources"] = resources
        manifest["component_plan_sha256"] = service._native_digest(component_plan)
    from .prime_rl_postrun_runtime import component_runtime
    component_tasks = component_runtime(manifest)
    entry._need(component_tasks is (component_plan is not None),
                "Runtime task mode must match the pinned native preparation before claiming this attempt.")
    execution.mkdir()  # Atomic ownership: a second controller cannot reuse this preparation.
    try:
        entry._save(prepared / "inputs.json", manifest)
        manifest_pin = file_entry(prepared / "inputs.json")
        pins[str(prepared / "inputs.json")] = manifest_pin
        job = replace(job, env={**job.env, "HUB_POSTRUN_INPUTS_SHA256": manifest_pin["sha256"]},
                      input_ids=(*job.input_ids, manifest_pin["sha256"]))
        directory.mkdir()
        entry._save(execution / "job.json", asdict(job))
        interpreter_hash = prefix[prefix.index("--interpreter-sha256") + 1] if interpreter is not None else None
        checked = entry._CheckedBackend(backend, pins, roots, directory, interpreter, interpreter_hash, launcher,
                                        failure_output=execution, component_tasks=component_tasks)
        receipt = checked.run(job)
        entry._save(execution / "receipt.json", receipt)
        terminal_path = None
        if checked.terminal is not None:
            terminal_path = execution / "terminal.json"
            entry._save(terminal_path, checked.terminal[1])
        service.require_execution(receipt, simulation=simulation,
                                  terminal=checked.terminal[1] if checked.terminal is not None else None)
        entry._need(receipt.get("argv") == list(job.argv) and receipt.get("input_ids") == list(job.input_ids)
                    and Path(receipt["cwd"]) == directory
                    and all(receipt.get("resources", {}).get(key) == value for key, value in job.resources.items()),
                    "Training receipt differs from the submitted native run or requested resources.")
        service._progress(f"[prime-rl run] verifying native completion and artifacts; evidence={execution}")
        training = service.load_training(completion_path=prepared / "run-completion.json",
                                         training_receipt_path=execution / "receipt.json", terminal_path=terminal_path)
        entry._verify(pins, roots)
        resume_step = ((component_plan or {}).get("recovery") or {}).get("resume_step") or 0
        result = {"kind": "native_prime_run", "status": "completed", "qualification": "unassessed", "simulation": simulation,
                  "prepared": str(prepared), "execution": str(execution),
                  "completion": {"path": str(prepared / "run-completion.json"), **file_entry(prepared / "run-completion.json")},
                  "inputs": {"path": str(prepared / "inputs.json"), **manifest_pin},
                  "receipt": {"path": str(execution / "receipt.json"), **file_entry(execution / "receipt.json")},
                  "optimizer_updates_observed": training["selected"]["updates"] - resume_step,
                  "training_observation_status": training["summary"]["training_observation_status"],
                  "optimizer_checkpoint_audit_completed": False, "release_eligible": False, "descendant_reuse_allowed": False,
                  "runtime_proofs": checked.proofs, "runtime_provenance_verified": bool(checked.proofs),
                  "device_identity_verified": False}
        if resume_step:
            recovery = training["summary"]["recovery"]
            result["recovery"] = {"source": recovery["document"]["restore"]["source"]["directory"],
                                  "step": resume_step, "manifest_sha256": recovery["plan"]["sha256"],
                                  "original_update_horizon": training["selected"]["updates"]}
        entry._save(execution / "result.json", result)
        service._progress(f"[prime-rl run] run accepted; result={execution / 'result.json'}")
        return result
    except BaseException as error:
        for name in ("receipt.json", "terminal.json"):
            if (directory / name).is_file() and not (execution / name).exists():
                try:
                    value, _ = entry._json(directory / name)
                    entry._save(execution / name, value)
                except Exception as retention_error:
                    error.add_note(f"Could not copy {name}; inspect the retained training directory: {retention_error}")
        try:
            entry._save(execution / "failure.json", {"status": "failed", "error": str(error), "type": type(error).__name__,
                        "qualification": "unassessed", "simulation": simulation,
                        "next": "Preserve this attempt; correct the inputs and prepare a fresh directory."})
        except Exception as retention_error:
            error.add_note(f"Could not save failure.json; inspect the retained training directory: {retention_error}")
        raise
