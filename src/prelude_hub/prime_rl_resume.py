"""Prepare an explicit native recovery in its runtime, then use ordinary run."""
from dataclasses import asdict, replace
from pathlib import Path
import re

from .errors import HubError
from .execution import JobSpec, LocalBackend, SlurmAllocationBackend, SlurmShimBackend, _bound
from .execution_logs import owned_path
from .identity import digest
from .pinned_files import _safe_name, file_entry
from . import prime_rl_postrun_entrypoint as entry
from . import prime_rl_postrun as service


def resume_prepared(prepared, *, step, output, bindings, allocation=None, placement=None):
    """Keep the stopped source and retain preparation evidence beside NEW_PREP."""
    prepared, output, bindings = (Path(value).resolve() for value in (prepared, output, bindings))
    try:
        operation = _prepare(prepared, step, output, bindings, allocation, placement)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, IndexError) as error:
        raise HubError("PRIME_RESUME_INPUT", f"Cannot prepare native recovery: {error}", str(output),
                       "Preserve PREP and NEW_PREP.recovery evidence. Use an explicit saved step and a fresh output.") from error
    from .prime_rl_run import run_prepared
    try:
        return run_prepared(output, bindings=bindings, allocation=allocation)
    except BaseException as error:
        entry._save(operation / "run-failure.json", {"status": "failed", "stage": "training", "error": str(error),
                    "prepared": str(output), "next": "Inspect the new preparation with hub prime-rl status."})
        raise


def _prepare(prepared, step, output, bindings, allocation, placement=None):
    from .prime_rl_component_completion import preparation
    service._progress("[prime-rl resume] checking explicit recovery source and runtime profile")
    handoff, handoff_pin = entry._json(prepared / "handoff.json")
    plan = preparation(handoff, prepared)
    entry._need("recovery" in plan and type(step) is int and 0 < step < plan["max_steps"],
                "Select an explicit saved step from a recovery-enabled native preparation.")
    profile, profile_pin, site, roles = entry._profile(bindings, readback=False, recovery=True)
    site = _recovery_site(site, profile["stages"]["recovery"])
    entry._need((site.scheduler == "slurm") == (allocation is not None),
                "Supply an existing owned --allocation for Slurm execution only.")
    operation = output.with_name(output.name + ".recovery")
    for path in (output, operation):
        owned_path(site.work_root, path)
        entry._need(not path.exists() and not path.is_symlink()
                    and not path.is_relative_to(prepared) and not prepared.is_relative_to(path),
                    "Resume needs a fresh output and adjacent .recovery evidence directory, separate from PREP.", path)
    pins = {str(bindings): profile_pin, str(prepared / "handoff.json"): handoff_pin}
    placement = (prepared / "bindings.json") if placement is None else Path(placement).resolve()
    _, pins[str(placement)] = entry._json(placement)
    for name, expected in handoff["files"].items():
        entry._need(_safe_name(name), "Unsafe native preparation file name.", name)
        pin = file_entry(prepared / name)
        entry._need(pin["sha256"] == "sha256:" + expected, "Native recovery preparation changed.", name)
        pins[str(prepared / name)] = pin
    parent, _ = entry._json(prepared / "parent.json")
    roots = dict(profile["source_roots"])
    entry._need(all(not path.is_relative_to(Path(root).resolve()) for path in (output, operation)
                    for root in (*roots, parent["directory"])),
                "Keep recovery output outside retained source, data and parent directories.")
    candidates = {Path(root) for root in roots for prefix in (".", "src")
                  if (Path(root) / prefix / "prime_rl/utils/checkpoint_recovery.py").is_file()}
    entry._need(len(candidates) == 1, "Select exactly one pinned native recovery owner.")
    source = next(iter(candidates))
    owner_roots = entry._owner_roots(source, roots, roles)
    entry._merge_pins(pins, profile["pinned_files"], bindings)
    entry._merge_pins(pins, {str(path): file_entry(path) for path in Path(__file__).parent.glob("*.py")}, __file__)
    entry._need("HUB_POSTRUN_INPUTS_SHA256" not in site.environment,
                "The generated native input-manifest identity belongs to the controller.")
    spec, directory = profile["stages"]["recovery"], operation / "execution/recovery"
    prefix = tuple(arg.replace("{stage_directory}", str(directory)) for arg in spec["argv_prefix"])
    runtime = entry._runtime(spec["argv_prefix"], "recovery")
    simulation = site.scheduler != "slurm"
    entry._need(simulation or runtime is not None, "Real recovery requires the pinned runtime adapter and source proof.")
    entry._need(runtime is None or site.container is None, "Choose container ownership in the runtime adapter.")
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
                       "Recovery runtime executable/adapter must have a retained input pin.", path)
    shipped = Path(__file__).with_name("prime_rl_recovery_worker.py")
    worker = shipped if runtime is None else next(Path(token).with_name(shipped.name) for token in prefix
        if Path(token).name == "prime_rl_postrun_runtime.py")
    entry._need(file_entry(worker) == file_entry(shipped)
                and (str(worker) in pins or any(worker.is_relative_to(Path(root))
                     and worker.relative_to(Path(root)).as_posix() in files for root, files in roots.items())),
                "Pin the matching recovery worker beside the selected runtime adapter before launching.", worker)
    job = JobSpec((*prefix, str(worker), str(operation / "request.json")), directory,
                  env={"PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1"}, resources=spec["resources"],
                  timeout_seconds=spec["timeout_seconds"], simulation=simulation,
                  log_directory=directory / "logs" if allocation is not None else None)
    _, resources = _bound(replace(job, cwd=site.work_root), site)
    entry._need(resources.get("nodes", 1) == 1 and resources["gpus"] in (0, 1),
                "Recovery preparation uses one node and an explicitly authored zero or one GPU runtime.")
    entry._need(site.scheduler == "slurm" or not (resources["gpus"] or site.modules or site.container),
                "Local and shim recovery profiles require CPU resources without modules or containers.")
    if interpreter is not None:
        from .prime_rl_postrun_runtime import preflight_prefix
        preflight_prefix(list(prefix[boundary + 1:]), "recovery", interpreter, {"pins": pins, "source_roots": roots},
                         directory, resources, worker_launcher=launcher)
    entry._verify(pins, roots)
    backend = (SlurmAllocationBackend(site, allocation, controller_environment=profile["controller_environment"])
               if allocation is not None else SlurmShimBackend(site) if site.scheduler == "slurm-shim" else LocalBackend(site))
    entry._check_allocation_time(backend, replace(job, timeout_seconds=(
        spec["timeout_seconds"] + profile["stages"]["training"]["timeout_seconds"])))
    operation.mkdir()  # Atomic claim; native preparation itself requires NEW_PREP absent.
    try:
        entry._save(operation / "request.json", {"prepared": str(prepared), "output": str(output),
                    "step": step, "judge": "judge" in plan, "placement": str(placement)})
        pins[str(operation / "request.json")] = file_entry(operation / "request.json")
        manifest = {"kind": "native_prime_recovery_inputs", "simulation": simulation, "qualification": "unassessed",
                    "attempt": str(operation), "pins": pins, "source_roots": roots, "allocation": allocation,
                    "bindings": profile, "native_source_root": str(source), "owner_roots": owner_roots,
                    "worker_launchers": {"recovery": launcher}, "resolved_resources": resources,
                    "recovery_node_names": list(site.node_names) if site.node_names is not None else None}
        entry._save(operation / "inputs.json", manifest)
        pins[str(operation / "inputs.json")] = file_entry(operation / "inputs.json")
        job = replace(job, resources=resources,
                      env={**job.env, "HUB_POSTRUN_INPUTS_SHA256": pins[str(operation / "inputs.json")]["sha256"]},
                      input_ids=tuple(sorted({pin["sha256"] for pin in pins.values()} | {digest(roots)})))
        directory.mkdir(parents=True)
        entry._save(operation / "job.json", asdict(job))
        interpreter_hash = prefix[prefix.index("--interpreter-sha256") + 1] if interpreter is not None else None
        checked = entry._CheckedBackend(backend, pins, roots, directory, interpreter, interpreter_hash, launcher,
                                        failure_output=operation)
        receipt = checked.run(job)
        service.require_execution(receipt, simulation=simulation,
                                  terminal=checked.terminal[1] if checked.terminal is not None else None)
        entry._need(receipt.get("argv") == list(job.argv) and receipt.get("input_ids") == list(job.input_ids)
                    and Path(receipt["cwd"]) == directory
                    and all(receipt.get("resources", {}).get(key) == value for key, value in resources.items()),
                    "Recovery receipt differs from its requested command, inputs or resources.")
        new_handoff, new_pin = entry._json(output / "handoff.json")
        new_plan = preparation(new_handoff, output)
        recovery, _ = entry._json(output / "recovery.json")
        sealed, _ = entry._json(operation / "recovery.json")
        new_parent, _ = entry._json(output / "parent.json")
        entry._need(new_plan["recovery"] == {"sha256": service._native_digest(sealed), "resume_step": step}
                    and recovery == sealed and new_parent == parent,
                    "Native recovery preparation selected another manifest, step or pinned parent.")
        entry._verify(pins, roots)
        entry._save(operation / "result.json", {"kind": "native_prime_recovery_preparation", "status": "prepared",
                    "qualification": "unassessed", "simulation": simulation, "source": str(prepared), "step": step,
                    "prepared": str(output), "handoff": {"path": str(output / "handoff.json"), **new_pin},
                    "runtime_proofs": checked.proofs})
        return operation
    except BaseException as error:
        entry._save(operation / "failure.json", {"status": "failed", "stage": "recovery", "error": str(error),
                    "qualification": "unassessed", "simulation": simulation,
                    "next": "Preserve source, output and .recovery evidence; retry with a fresh output."})
        raise


def _recovery_site(site, spec):
    """Select one explicitly authored host without changing the training Site."""
    selected = spec.get("node_names")
    if selected is None:
        entry._need(site.node_names is None,
                    "A profile with site.node_names needs explicit recovery.node_names containing one selected host.")
        return site
    entry._need(site.scheduler == "slurm" and isinstance(selected, list) and len(selected) == 1
                and isinstance(selected[0], str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", selected[0])
                and (site.node_names is None or set(selected) <= set(site.node_names)),
                "recovery.node_names must select one literal Slurm host within the authored training Site selection.")
    return replace(site, node_names=tuple(selected))
