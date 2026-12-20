"""One explicit native SFT attempt in an existing owned Slurm allocation.

The native producer owns preparation and training. This service only sequences
the qualified boundaries and retains their evidence. It never allocates nodes.
"""

from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import os
from pathlib import Path
import re
import stat
import time
from uuid import uuid4

from .errors import HubError
from .execution import JobSpec, Site, SlurmAllocationBackend
from .identity import bytes_digest, canonical_json, digest
from .native_config_io import load_mapping

_PATHS = {"post_training_checkout", "model_path", "tokenizer_path", "train_data",
          "chat_template", "output_root", "site_config"}
_SOURCE = Path(__file__).parent
_WORKER_SHELL = '''#!/bin/bash
set -euo pipefail
source "$1"
export PATH="$2" PYTHONPATH="$3" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
exec "$4" -m prelude_hub.sft_worker "$5"
'''
_MEGATRON_WORKER_SHELL = _WORKER_SHELL.replace('PYTHONPATH="$3"', 'PYTHONPATH="$3${PYTHONPATH:+:$PYTHONPATH}"')


def _megatron(meta):
    return meta.get("implementation") == "megatron-prelude"


def _worker_shell(meta):
    return _MEGATRON_WORKER_SHELL if _megatron(meta) else _WORKER_SHELL


def _verify_native_site(meta, manifest):
    if _megatron(meta):
        for name, key in (("image", "image"), ("environment", "env_file")):
            _need(_file_pin(Path(meta["site"]["container"][key])) == manifest["site_pins"][name],
                  "Selected native container image or environment file changed after preparation.", key)


def _need(condition, message, location=""):
    if not condition:
        raise HubError("SFT_EXECUTION", message, str(location))


def _read(path):
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(descriptor, "rb") as stream:
        _need(stat.S_ISREG(os.fstat(stream.fileno()).st_mode), "Use a regular retained file.", path)
        return stream.read()


def _file_pin(path):
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    checksum, size = hashlib.sha256(), 0
    with os.fdopen(descriptor, "rb") as stream:
        _need(stat.S_ISREG(os.fstat(stream.fileno()).st_mode), "Use a regular retained file.", path)
        while chunk := stream.read(1024 * 1024):
            checksum.update(chunk)
            size += len(chunk)
    return {"bytes": size, "sha256": "sha256:" + checksum.hexdigest()}


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name("." + path.name + "." + uuid4().hex)
    with pending.open("xb") as stream:
        stream.write(value if isinstance(value, bytes) else canonical_json(value))
        stream.flush()
        os.fsync(stream.fileno())
    try:
        os.link(pending, path)
    finally:
        pending.unlink()


def _save_record(path, value):
    raw = canonical_json(value)
    pin = Path(str(path) + ".sha256")
    if pin.exists():
        _need(_read(pin) == bytes_digest(raw).encode(), "Interrupted evidence publication has a different content pin.", path)
    else:
        _write(pin, bytes_digest(raw).encode())
    _write(path, raw)


def _record(path):
    _need(_read(Path(str(path) + ".sha256")).decode() == bytes_digest(_read(path)),
          "Retained attempt evidence changed.", path)
    return load_mapping(path)


@contextmanager
def _lock(attempt):
    descriptor = os.open(attempt / "controller.lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise HubError("SFT_ATTEMPT_BUSY", "Another controller owns this attempt.", str(attempt)) from exc
        yield
    finally:
        os.close(descriptor)


def _source_files(root):
    return sorted(p for p in root.rglob("*") if "__pycache__" not in p.parts and p.suffix != ".pyc" and not p.is_dir())


def _snapshot_source(attempt, source=_SOURCE):
    files = {}
    target = attempt / "source/prelude_hub"
    for path in _source_files(source):
        name = path.relative_to(source).as_posix()
        raw = _read(path)
        _write(target / name, raw)
        files[name] = bytes_digest(raw)
    _write(attempt / "source.json", files)
    _verify_source(attempt)


def _verify_source(attempt):
    expected = load_mapping(attempt / "source.json")
    root = attempt / "source/prelude_hub"
    actual = {p.relative_to(root).as_posix(): bytes_digest(_read(p)) for p in _source_files(root)}
    _need(actual == expected and "sft_worker.py" in actual, "Retained worker source changed.", root)


def _configuration(bindings, data, *, implementation="post-training-trl"):
    from .sft_megatron import PATHS as MEGATRON_PATHS

    value = load_mapping(bindings)
    paths = MEGATRON_PATHS if implementation == "megatron-prelude" else _PATHS
    extra = {"master_port"} if implementation == "megatron-prelude" else set()
    required = paths - {"train_data"} if data is not None else paths
    _need(set(value) <= {"schema_version", *paths, *extra, "native_python", "simulation", "continuation", "resume_handoff"}
          and set(value) >= {"schema_version", *required} and type(value["schema_version"]) is int and value["schema_version"] == 2,
          "Use the existing version 2 native binding profile.", bindings)
    _need(value.get("continuation", "fresh") == "fresh" and "resume_handoff" not in value,
          "Use sft resume with an explicit attempt; fresh runs do not accept continuation bindings.")
    _need("simulation" not in value or value["simulation"] is True
          or implementation == "megatron-prelude" and value["simulation"] is False,
          "Megatron inputs use explicit simulation: true/false; omit the field for unknown."
          if implementation == "megatron-prelude" else "Fixtures use simulation: true; otherwise omit the field.")
    if data is not None:
        value["train_data"] = str(Path(data).resolve())
    for key in paths:
        _need(isinstance(value[key], str) and bool(value[key]), "Bind an explicit local path.", key)
        value[key] = str((bindings.parent / value[key]).resolve())
    _need(Path(value["train_data"]).is_file() and Path(value["train_data"]).suffix == ".jsonl",
          "Choose an existing conversational JSONL data file.", value["train_data"])
    output_root = Path(value["output_root"])
    _need(not output_root.exists() or output_root.is_dir(),
          "The bound output_root is a file; choose a directory or a new path.", output_root)
    site = load_mapping(value["site_config"])
    _need(set(site) == {"container", "slurm"} and all(isinstance(site[key], dict) for key in site),
          "Use the existing native container/slurm site file.")
    for key in ("image", "env_file"):
        path = site["container"].get(key)
        _need(isinstance(path, str) and Path(path).is_absolute() and Path(path).is_file(),
              "Bind an existing absolute container " + key + ".")
    return value, site


def _sites(attempt, meta):
    native = meta["site"]
    slurm, container = native["slurm"], native["container"]
    _need(not any(slurm.get(key) for key in ("modules", "module_purge", "exclude", "cpus_per_gpu")),
          "This runner supports explicit per-task resources without module/exclude overrides; use the lower-level handoff for this site.")
    memory = re.fullmatch(r"([1-9][0-9]*)([MG])", str(slurm.get("mem", "")))
    clock = re.fullmatch(r"(?:([0-9]+)-)?([0-9]+):([0-5][0-9]):([0-5][0-9])", str(slurm.get("wall_time", "")))
    _need(memory is not None and clock is not None, "Set site mem in M/G and wall_time as H+:MM:SS or D-HH:MM:SS.")
    _need(clock[1] is None or int(clock[2]) < 24, "With a day prefix, use hours from 00 through 23.")
    timeout = int(clock[1] or 0) * 86400 + int(clock[2]) * 3600 + int(clock[3]) * 60 + int(clock[4])
    _need(timeout > 0, "Set a positive site wall_time for each execution step.")
    resources = {"nodes": slurm.get("num_nodes"), "gpus": slurm.get("gpus_per_node"),
                 "cpus": slurm.get("cpus_per_task"), "memory_mb": int(memory[1]) * (1024 if memory[2] == "G" else 1)}
    common = {"schema_version": 1, "name": "native-sft", "scheduler": "slurm",
              "work_root": meta["bindings"]["output_root"], "storage_root": str(attempt),
              "account": slurm.get("account"), "partition": slurm.get("partition"), "qos": slurm.get("qos"),
              "resources": resources, "environment": {"PYTHONDONTWRITEBYTECODE": "1"}}
    container_fields = {
        "container": container["image"], "container_runtime": container.get("runtime", "apptainer"),
        "container_options": [container.get("gpu_flag", "--rocm")],
        "container_binds": container.get("bind_mounts", [])}
    outer = Site.from_dict({**common, **(container_fields if _megatron(meta) else {})})
    worker = Site.from_dict({**common, **container_fields, "resources": {**resources, "nodes": 1, "gpus": 1}})
    return outer, worker, timeout


def _metadata(attempt):
    meta = load_mapping(attempt / "attempt.json")
    _need(type(meta.get("schema_version")) is int and meta["schema_version"] == 1 and meta.get("kind") == "native_sft_attempt"
          and meta.get("attempt_id") == digest({k: v for k, v in meta.items() if k != "attempt_id"})
          and meta.get("attempt") == str(attempt), "Retain the intact attempt metadata at its original path.", attempt)
    _need(load_mapping(attempt / "bindings.json") == meta["bindings"]
          and load_mapping(attempt / "site.json") == meta["site"]
          and _read(attempt / "worker.sh") == _worker_shell(meta).encode(),
          "Generated bindings, site or worker command changed; retain the original attempt.", attempt)
    return meta


def _new(bindings, site, run, allocation, *, parent=None, site_profile=None, implementation="post-training-trl"):
    attempt = Path(bindings["output_root"]) / ".hub-sft-attempts" / uuid4().hex
    attempt.mkdir(parents=True)
    # A single frozen site file serves both the controller and native producer.
    site_profile = site_profile or bindings["site_config"]
    bindings = dict(bindings, site_config=str(attempt / "site.json"))
    body = {"schema_version": 1, "kind": "native_sft_attempt", "attempt": str(attempt),
        "created_at": datetime.now(timezone.utc).isoformat(), "run": str(run),
        "parent": str(parent) if parent else None, "bindings": bindings, "site": site, "allocation": allocation,
        "selected": {"model": bindings["model_path"], "data": bindings["train_data"],
                     "site": site_profile, "account": site["slurm"].get("account"),
                     "partition": site["slurm"].get("partition"), "nodes": site["slurm"].get("num_nodes"),
                     "gpus_per_node": site["slurm"].get("gpus_per_node"), "wall_time": site["slurm"].get("wall_time")}}
    if implementation == "megatron-prelude":
        body["implementation"] = implementation
        body["selected"]["implementation"] = implementation
    _write(attempt / "attempt.json", {**body, "attempt_id": digest(body)})
    _write(attempt / "bindings.json", bindings)
    _write(attempt / "site.json", site)
    _write(attempt / "worker.sh", _worker_shell(body).encode())
    return attempt


def _progress(attempt, phase, callback):
    events = attempt / "events"
    events.mkdir(exist_ok=True)
    _write(events / (str(len(list(events.iterdir()))).zfill(6) + ".json"),
           {"phase": phase, "time": datetime.now(timezone.utc).isoformat()})
    if callback:
        callback(phase, attempt)


def _worker(attempt, allocation, action, progress, *, run=None):
    meta = _metadata(attempt)
    _, site, timeout = _sites(attempt, meta)
    _verify_source(attempt)
    stage = attempt / "workers" / (action + "-" + uuid4().hex)
    stage.mkdir(parents=True)
    output = attempt / "collections" / uuid4().hex if action == "collect" else None
    request = {"action": action, "attempt": str(attempt), "run": str(run),
               "output": str(output), "result": str(stage / "result.json")}
    _write(stage / "request.json", request)
    container = meta["site"]["container"]
    argv = ("/bin/bash", str(attempt / "worker.sh"), container["env_file"],
            container.get("path", "/usr/local/bin:/usr/bin:/bin"), str(attempt / "source"),
            meta["bindings"].get("native_python", "python3"), str(stage / "request.json"))
    _progress(attempt, action, progress)
    backend = SlurmAllocationBackend(site, allocation)
    identifier = backend.submit(JobSpec(argv, stage, resources=site.resources, timeout_seconds=timeout,
        simulation=meta["bindings"].get("simulation") is True, log_directory=stage / "logs"))
    _write(stage / "submission.json", backend.submission(identifier))
    receipt = _wait(backend, identifier)
    _write(stage / "execution.json", receipt)
    _need(receipt["state"] == "completed" and receipt["exit_code"] == 0,
          action + " failed; inspect the retained worker logs.", stage)
    result = load_mapping(stage / "result.json")
    _need(result.get("result_id") == digest(result.get("result")), "Worker result identity differs.", stage)
    return result["result"]


def _wait(backend, identifier):
    try:
        return backend.wait(identifier)
    except KeyboardInterrupt:
        backend.cancel(identifier)
        return backend.wait(identifier)


def _handoff(attempt, *, verify_files=True):
    manifest = load_mapping(attempt / "handoff/manifest.json")
    _need(manifest.get("schema_version") == 2 and manifest.get("kind") == "native_campaign_handoff"
          and manifest.get("handoff_id") == digest({k: v for k, v in manifest.items() if k != "handoff_id"}),
          "Prepared handoff identity differs.", attempt)
    if verify_files:
        for name, pin in manifest["files"].items():
            path = Path(name)
            _need(not path.is_absolute() and ".." not in path.parts, "Unsafe handoff file reference.")
            _need(pin == _file_pin(attempt / "handoff" / name), "Prepared handoff file changed.", name)
    return manifest


def _terminal(attempt, backend, receipt):
    if (attempt / "terminal.json").exists():
        terminal = _record(attempt / "terminal.json")
        scheduler = receipt["scheduler"]
        _need(terminal["job_id"] == scheduler["allocation_id"]
              and terminal["step_id"] == scheduler["step"]["step_id"]
              and terminal["restart_count"] == scheduler["allocation"]["restart_count"],
              "Retained terminal observation belongs to a different step.", attempt)
        return terminal
    index = 0
    while True:
        output = attempt / "observations" / uuid4().hex
        output.parent.mkdir(exist_ok=True)
        try:
            terminal = backend.terminal_from_receipt(receipt, output)
        except HubError as exc:
            _write(attempt / "observation-errors" / (uuid4().hex + ".json"), exc.as_dict())
            if index == 2:
                raise HubError("SFT_ACCOUNTING_PENDING", "Terminal step evidence is unavailable; no training will be relaunched.",
                               str(attempt), "Run hub sft finish " + str(attempt) + " --allocation " + _metadata(attempt)["allocation"] + " to retry observation and collection.") from exc
            index += 1
            time.sleep(1)
        else:
            _save_record(attempt / "terminal.json", terminal)
            return terminal


def _finish(attempt, allocation, progress):
    if (attempt / "result.json").exists():
        return status_sft(attempt)
    _need((attempt / "training-receipt.json").is_file(),
          "No retained training process receipt. Inspect the owned step before repairing evidence; finish never relaunches training.", attempt)
    meta = _metadata(attempt)
    manifest = _handoff(attempt)
    outer, _, _ = _sites(attempt, meta)
    receipt = _record(attempt / "training-receipt.json")
    _progress(attempt, "observe", progress)
    # Observe the original step even when collection uses a replacement allocation.
    backend = SlurmAllocationBackend(outer, receipt["scheduler"]["allocation_id"])
    terminal = _terminal(attempt, backend, receipt)
    process = {"schema_version": 3, "kind": "native_process_result",
            "handoff_id": manifest["handoff_id"], "run_directory": manifest["run_directory"],
            "exit_code": receipt["exit_code"], "simulation": manifest.get("simulation"), "scheduler": terminal}
    if (attempt / "process-result.json").exists():
        _need(_record(attempt / "process-result.json") == process, "Retained process result differs from this handoff/step.", attempt)
    else:
        _save_record(attempt / "process-result.json", process)
    _verify_native_site(meta, manifest)
    report = _worker(attempt, allocation, "collect", progress)
    _need(report.get("handoff_id") == manifest["handoff_id"] and report.get("execution") is not None,
          "Collection does not belong to this attempt.", attempt)
    _save_record(attempt / "result.json", {"status": report["status"], "collection": report["output"],
        "collection_id": report["collection_id"], "run_directory": manifest["run_directory"]})
    _progress(attempt, "collected", progress)
    return status_sft(attempt)


def _execute(attempt, allocation, progress, run):
    _worker(attempt, allocation, "prepare", progress, run=run)
    manifest = _handoff(attempt)
    command = load_mapping(attempt / "handoff/command.json")
    meta = _metadata(attempt)
    _verify_native_site(meta, manifest)
    site, _, timeout = _sites(attempt, meta)
    _progress(attempt, "train", progress)
    backend = SlurmAllocationBackend(site, allocation)
    identifier = backend.submit(JobSpec(tuple(command["argv"]), Path(command["cwd"]), resources=site.resources,
        timeout_seconds=timeout, simulation=manifest.get("simulation") is True, log_directory=attempt / "training-logs"))
    _write(attempt / "training-submission.json", backend.submission(identifier))
    receipt = _wait(backend, identifier)
    _save_record(attempt / "training-receipt.json", receipt)
    return _finish(attempt, allocation, progress)


def run_sft(path, bindings, allocation_id, *, data=None, progress=None):
    from .sft_run import check_sft_run
    from .sft_implementation import require_preparation

    selected = check_sft_run(path)["implementation"]
    require_preparation(selected)
    bindings = Path(bindings).resolve()
    values, site = _configuration(bindings, data, implementation=selected["name"])
    attempt = _new(values, site, Path(path).absolute(), allocation_id, implementation=selected["name"])
    with _lock(attempt):
        _progress(attempt, "created", progress)
        _snapshot_source(attempt)
        return _execute(attempt, allocation_id, progress, Path(path).absolute())


def finish_sft(attempt, allocation_id, *, progress=None):
    attempt = Path(attempt).resolve()
    with _lock(attempt):
        return _finish(attempt, allocation_id, progress)


def resume_sft(attempt, allocation_id, *, progress=None):
    parent = Path(attempt).resolve()
    with _lock(parent):
        meta = _metadata(parent)
        _need(not _megatron(meta), "Native Megatron resume is unsupported; retain this attempt and author a fresh run.", parent)
        status = status_sft(parent)
        _need(status["status"] in {"failed", "partial", "not_started"} and status.get("collection"),
              "Resume a collected unfinished attempt. Finish missing evidence first; completed runs need a new scientific run.", parent)
        _handoff(parent)
        _verify_source(parent)
        authored = load_mapping(parent / "authored.json")
        values = dict(meta["bindings"], continuation="resume", resume_handoff=str(parent / "handoff"))
        run = parent / "authored" / authored["run"]
        child = _new(values, meta["site"], run, allocation_id, parent=parent, site_profile=meta["selected"]["site"])
        with _lock(child):
            _progress(child, "created", progress)
            _snapshot_source(child, parent / "source/prelude_hub")
            return _execute(child, allocation_id, progress, run)


def status_sft(attempt):
    attempt = Path(attempt).resolve()
    meta = _metadata(attempt)
    result = _record(attempt / "result.json") if (attempt / "result.json").exists() else {}
    simulation = meta["bindings"].get("simulation")
    if _megatron(meta) and (attempt / "handoff/manifest.json").exists():
        simulation = _handoff(attempt, verify_files=False).get("simulation")
    if result:
        report = load_mapping(Path(result["collection"]) / "report.json")
        _need(report.get("collection_id") == result["collection_id"]
              and report["collection_id"] == digest({k: v for k, v in report.items() if k != "collection_id"})
              and report.get("status") == result["status"]
              and report.get("handoff_id") == _handoff(attempt, verify_files=False)["handoff_id"],
              "Retained collection differs from this attempt result.", attempt)
    events = sorted((attempt / "events").glob("*.json"))
    phase = load_mapping(events[-1])["phase"] if events else "created"
    active = False
    if (attempt / "controller.lock").exists():
        descriptor = os.open(attempt / "controller.lock", os.O_RDONLY | os.O_NOFOLLOW)
        try:
            try:
                fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                active = True
        finally:
            os.close(descriptor)
    if result.get("status") == "completed":
        next_step = "Review the retained collection and evaluate the selected checkpoint."
    elif result:
        next_step = ("Megatron resume is unsupported; inspect the retained failure and author a fresh run."
                     if _megatron(meta) else f"hub sft resume {attempt} --allocation {meta['allocation']}")
    elif (attempt / "training-receipt.json").exists():
        next_step = f"hub sft finish {attempt} --allocation {meta['allocation']}"
    else:
        next_step = "Inspect the retained logs and owned step; missing process evidence must be repaired before continuation."
    return {"kind": "native_sft_attempt", "attempt": str(attempt), "status": result.get("status", "incomplete"),
            "phase": phase, "selected": meta["selected"], "parent": meta["parent"],
            "handoff": str(attempt / "handoff"), **result,
            "controller_active": active, "outcome_known": bool(result), "next": next_step,
            "verification": "metadata",
            "allocation": meta["allocation"],
            "logs": {"training": str(attempt / "training-logs"),
                     "workers": [str(p) for p in sorted((attempt / "workers").glob("*/logs"))]},
            "simulation": simulation, "release_eligible": False,
            "claim": "Native attempt evidence; no automatic model-quality or release approval."}
