"""Read retained Prime-RL controls; never launch, lock or contact a scheduler."""

import hashlib
import json
from pathlib import Path
import re
import shlex

from .errors import HubError
from .native_config_io import _pairs
from .store import _read_regular


def _bytes(path):
    if path != path.resolve():
        raise ValueError("Retained evidence must not traverse symlinks.")
    return _read_regular(path)


def _native_state(value):
    if not value:
        return "not_recorded"
    known = (type(value.get("schema_version")) is int and value["schema_version"] in (1, 2)
             and value.get("kind") == "prime_rl_run_completion")
    if known:
        status, failure = value.get("status"), value.get("failure")
        if status == "completed" and failure is None:
            return "completed_recorded"
        if status == "failed" and isinstance(failure, str) and failure.strip():
            return "failed_recorded"
        if status in ("failed", "incomplete") and failure is None and value.get("lifecycle") is None:
            return "provisional"
    return "unknown"


def _scheduler(training, records, read, notes):
    handles, sources = set(), []

    def add(value, source):
        job, step = value.get("job_id"), value.get("step_id")
        if not (isinstance(job, str) and re.fullmatch(r"[0-9]+", job)
                and isinstance(step, str) and re.fullmatch(r"[0-9]+", step)):
            notes.append(f"{source}: no valid exact numeric scheduler step.")
            return
        handles.add((job, step))
        sources.append({"path": str(source), "job_id": job, "step_id": step,
                        "restart_count": value.get("restart_count")})

    for path, record in records:
        if "scheduler" in record:
            scheduler = record["scheduler"]
            step = scheduler.get("step") if isinstance(scheduler, dict) else None
            if isinstance(step, dict) and step.get("job_id") == scheduler.get("allocation_id"):
                add(step, path)
            elif step is not None:
                notes.append(f"{path}: scheduler step differs from its allocation.")
        elif path.name == "terminal.json" and record:
            add(record, path)
    for path in sorted(training.glob("*.submission.json")):
        submission = read(path, notes)
        capture = path.with_name(path.name.removesuffix(".submission.json") + ".step")
        if (submission.get("kind") != "slurm_submission" or submission.get("capture") != str(capture)
                or submission.get("cwd") != str(training)):
            notes.append(f"{path}: submission does not identify its local capture.")
            continue
        captures = sorted(training.glob(capture.name + ".*"))
        if capture.exists() or capture.is_symlink():
            captures.append(capture)
        for observed in captures:
            try:
                fields = _bytes(observed).decode("utf-8").splitlines()
                if len(fields) != (5 if observed == capture else 11) or fields[0] != submission.get("allocation_id"):
                    raise ValueError("Capture is incomplete or differs from the submitted allocation.")
                add({"job_id": fields[0], "step_id": fields[1],
                     "restart_count": fields[9] if len(fields) == 11 else None}, observed)
            except (OSError, ValueError, HubError) as error:
                notes.append(f"{observed}: {error}")
    if len(handles) > 1:
        notes.append("Conflicting retained scheduler handles; inspect the records before querying a step.")
    restarts = {str(source["restart_count"]) for source in sources if source["restart_count"] is not None}
    if len(restarts) > 1 or any(not re.fullmatch(r"[0-9]+", restart) for restart in restarts):
        notes.append("Retained scheduler restart counts are invalid or conflicting.")
    # Any malformed scheduler evidence prevents offering a potentially wrong command.
    command = None
    if len(handles) == 1 and not notes:
        job, step = next(iter(handles))
        command = ["sacct", "--noheader", "--parsable2", f"--jobs={job}.{step}",
                   "--format=JobIDRaw,State%40,ExitCode,End,NodeList,NNodes,NTasks"]
    return {"observations": sources, "query_argv": command,
            "query_command": shlex.join(command) if command else None}


def status_prepared(prepared):
    """Inspect small retained metadata, not model/data payloads or live workers."""
    prepared = Path(prepared).resolve()
    execution, notes, raw = prepared / "execution", [], {}

    def read(path, issues=notes):
        try:
            data = _bytes(path)
            value = json.loads(data, object_pairs_hook=_pairs)
            if not isinstance(value, dict):
                raise ValueError("Expected a JSON object.")
            # Reject nonfinite values without importing optional config dependencies.
            json.dumps(value, allow_nan=False)
            raw[path] = data
            return value
        except FileNotFoundError:
            return {}
        except (OSError, ValueError, HubError) as error:
            issues.append(f"{path}: {error}")
            return {}

    handoff = read(prepared / "handoff.json")
    operation = prepared.with_name(prepared.name + ".recovery")
    if (operation / "request.json").is_file():
        acceptance = read(operation / "result.json")
        handoff_bytes = raw.get(prepared / "handoff.json")
        accepted_handoff = ({"path": str(prepared / "handoff.json"), "bytes": len(handoff_bytes),
                             "sha256": "sha256:" + hashlib.sha256(handoff_bytes).hexdigest()}
                            if handoff_bytes is not None else None)
        if (not handoff or (operation / "failure.json").exists() or (operation / "failure.json").is_symlink()
                or acceptance.get("status") != "prepared" or acceptance.get("handoff") != accepted_handoff):
            return _recovery_status(prepared, operation, read, notes)
    if (type(handoff.get("schema_version")) is not int or handoff["schema_version"] not in (1, 2)
            or handoff.get("status") != {1: "native_combined_config_validated", 2: "native_component_plan_validated"}[handoff["schema_version"]]):
        raise HubError("PRIME_STATUS_INPUT", " ".join(["Select a native preparation with a readable handoff.json.", *notes]),
                       str(prepared), "Check the PREP path; status does not create or repair evidence.")
    inputs = read(prepared / "inputs.json")
    completion = read(prepared / "run-completion.json")
    lifecycle = read(prepared / "run-lifecycle.json")
    result = read(execution / "result.json")
    failure = read(execution / "failure.json")
    training = execution / "training"
    scheduler_notes = []
    records = [(path, read(path, scheduler_notes)) for path in (execution / "receipt.json", training / "receipt.json",
                                               execution / "terminal.json", training / "terminal.json")]
    native = _native_state(completion)
    acceptance = "not_recorded"
    if result:
        valid = (result.get("kind") == "native_prime_run" and result.get("status") == "completed"
                 and result.get("prepared") == str(prepared) and result.get("execution") == str(execution)
                 and native == "completed_recorded" and not (execution / "failure.json").exists()
                 and not (execution / "failure.json").is_symlink()
                 and inputs.get("simulation") is result.get("simulation"))
        for name, path in (("inputs", prepared / "inputs.json"), ("completion", prepared / "run-completion.json"),
                           ("receipt", execution / "receipt.json")):
            data, pin = raw.get(path), result.get(name)
            valid = valid and isinstance(pin, dict) and data is not None and pin == {
                "path": str(path), "bytes": len(data), "sha256": "sha256:" + hashlib.sha256(data).hexdigest()}
        acceptance = "recorded" if valid else "inconsistent"
        if not valid:
            notes.append("Hub result does not match its retained completion, inputs and receipt, or conflicts with failure.")
    scheduler = _scheduler(training, records, read, scheduler_notes)
    if inputs.get("allocation") is not None and any(
            source["job_id"] != inputs["allocation"] for source in scheduler["observations"]):
        scheduler_notes.append("Retained scheduler step differs from the input manifest's allocation.")
    if result and inputs.get("simulation") is not result.get("simulation"):
        notes.append("Hub result and input manifest disagree about simulation lineage.")
    if scheduler_notes:
        scheduler.update(query_argv=None, query_command=None)
    notes.extend(scheduler_notes)
    attempted = any((prepared / name).exists() or (prepared / name).is_symlink() for name in
                    ("execution", "inputs.json", "run", "run-completion.json", "run-lifecycle.json", "component-execution"))
    if acceptance == "recorded":
        status = "completed"
        next_action = "Run hub prime-rl postrun --help to audit and evaluate this export. Qualification remains unassessed."
    elif failure or native == "failed_recorded":
        status = "failed"
        next_action = ("Preserve this attempt. Confirm the owning process and exact scheduler step have stopped, "
                       "then resolve the failure and prepare a fresh directory. Native RL resume is unavailable for preparations without recovery capture.")
    else:
        status = "incomplete" if attempted or notes else "prepared"
        next_action = ("Inspect retained logs and the owning process/step before deciding recovery. "
                       "Do not relaunch a claimed PREP; native RL resume is unavailable for preparations without recovery capture." if status == "incomplete"
                       else "Use hub prime-rl run --help to launch this fresh preparation.")
    simulation = inputs.get("simulation", result.get("simulation"))
    recovery = handoff.get("plan", {}).get("recovery")
    if isinstance(recovery, dict) and status in {"failed", "incomplete"}:
        next_action = ("Confirm the owning process and exact scheduler step have stopped and resolve the failure. "
                       f"Use hub prime-rl resume {shlex.quote(str(prepared))} --step N --output NEW_PREP --bindings PROFILE --allocation JOB. "
                       "Native validation requires every stopped-task record and a complete explicit saved checkpoint; "
                       "keep the original preparation and all failed recovery evidence.")
    return {"kind": "native_prime_status", "status": status, "prepared": str(prepared),
            "execution": str(execution), "observation_scope": "retained_metadata_only", "liveness": "unknown",
            "hub_acceptance": acceptance, "native_completion": native,
            "recovery_capture": isinstance(recovery, dict), "recovery": result.get("recovery"),
            "native_status_recorded": completion.get("status"),
            "native_owned_processes_stopped_recorded": lifecycle.get("owned_processes_stopped"),
            "process_records": [{"path": str(path), "state": record.get("state"), "exit_code": record.get("exit_code")}
                                for path, record in records if path.name == "receipt.json" and record],
            "terminal_states_recorded": [record.get("state") for path, record in records if path.name == "terminal.json" and record],
            "failure": failure.get("error", completion.get("failure")),
            "simulation": simulation if type(simulation) is bool else None,
            "qualification": "unassessed", "release_eligible": False, "descendant_reuse_allowed": False,
            "logs": [str(training), str(prepared / "run"), str(prepared / "component-execution/tasks")],
            "scheduler": scheduler, "notes": notes, "next": next_action}


def _recovery_status(prepared, operation, read, notes):
    """Expose failures before native preparation could create its handoff."""
    request = read(operation / "request.json")
    if request.get("output") != str(prepared):
        raise HubError("PRIME_STATUS_INPUT", "Recovery request belongs to another output.", str(operation))
    failure = read(operation / "failure.json")
    stage = operation / "execution/recovery"
    records = [(path, read(path)) for path in (stage / "receipt.json", stage / "terminal.json")]
    scheduler = _scheduler(stage, records, read, notes)
    return {"kind": "native_prime_recovery_status", "status": "failed" if failure else "incomplete",
            "prepared": str(prepared), "operation": str(operation), "failure": failure.get("error"),
            "liveness": "unknown", "qualification": "unassessed", "logs": str(stage),
            "scheduler": scheduler, "notes": notes,
            "next": "Inspect recovery logs and the exact process/step. Preserve this evidence and retry with a fresh output."}
