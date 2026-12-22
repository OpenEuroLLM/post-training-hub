"""Optional native communication diagnosis; finish observes and collects only."""

from pathlib import Path
import re
import shlex
from uuid import uuid4

from .errors import HubError
from .execution import JobSpec, SlurmAllocationBackend
from .execution_evidence import observed_slurm_allocation, validate_terminal_step
from .identity import digest
from .native_config_io import load_mapping
from .sft_communication_source import PIN, reconstruct, verify_files, verify_preparation_files
from .sft_execution import (_file_pin, _lock, _need, _read, _record, _save_record,
                            _site_configuration, _sites, _snapshot_source,
                            _verify_native_site, _verify_source, _wait, _write,
                            handoff_manifest)

SHELL = '''#!/bin/bash
set -euo pipefail
source "$1"
export PATH="$2" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
shift 2
exec "$@"
'''


def _parent(handoff):
    manifest = handoff_manifest(handoff)
    _need(manifest.get("implementation") == "megatron-prelude"
          and manifest.get("training_owner") == load_mapping(PIN)["training_owner"],
          "Communication currently requires a pinned megatron-prelude handoff.", handoff)
    _need({p.relative_to(handoff).as_posix() for p in handoff.rglob("*") if p.is_symlink() or not p.is_dir()}
          == {*manifest["files"], "manifest.json"}, "The immutable handoff has unlisted files.", handoff)
    verify_files(handoff, manifest["files"])
    native = Path(manifest["native_prepared"])
    _need(native.is_absolute() and native == native.resolve(), "Retain the original native preparation path.")
    prepared = load_mapping(native / "preparation.json")
    _need(prepared == load_mapping(handoff / "native-preparation.json")
          and prepared["prepared"] == str(native)
          and prepared["preparation_id"] == manifest["native_preparation_id"]
          == digest({k: v for k, v in prepared.items() if k != "preparation_id"})[7:]
          and digest(prepared["parent"]) == manifest["model_parent"]["native_parent_identity"]
          and prepared["python"] == manifest["native_python"]
          and prepared.get("simulation") is manifest.get("simulation"),
          "Native preparation, immutable parent or interpreter differs from its handoff.")
    verify_preparation_files(native, prepared["files"])
    site_path = Path(manifest["local_paths"]["site_config"])
    _need(_file_pin(site_path) == manifest["site_pins"]["configuration"], "Original site binding changed.", site_path)
    site = _site_configuration(site_path)
    _verify_native_site({"site": site, "implementation": "megatron-prelude"}, manifest)
    command = load_mapping(handoff / "command.json")
    _need(command["argv"] == ["/bin/bash", str(handoff / "train.sh"), site["container"]["env_file"],
          site["container"].get("path", "/usr/local/bin:/usr/bin:/bin"), manifest["native_python"],
          str(handoff / "producer/workflows/components/workers/prelude_sft_prepare.py"), str(native)]
          and command["cwd"] == manifest["run_directory"] == str(native / "run"),
          "Handoff moved or its original native command changed.", handoff)
    return manifest, prepared, site


def _metadata(check, *, verify=False):
    meta = _record(check / "check.json")
    _need(meta.get("kind") == "native_communication_check" and meta.get("check") == str(check)
          and meta.get("check_id") == digest({k: v for k, v in meta.items() if k != "check_id"}),
          "Retain the intact communication check at its original path.", check)
    if verify:
        _need(_read(check / "worker.sh") == SHELL.encode()
              and _file_pin(check / "source.json") == meta["controller_source"], "Communication controller snapshot changed.")
        _verify_source(check)
        _need(load_mapping(check / "native-source.json") == meta["native_source"], "Native source metadata changed.")
        verify_files(check / "probe-source/workflows/components/workers", meta["native_source"]["files"])
        manifest, prepared, site = _parent(Path(meta["handoff"]))
        _need(_file_pin(Path(meta["handoff"]) / "manifest.json") == meta["handoff_pin"]
              and site == meta["site"] and manifest["handoff_id"] == meta["handoff_id"]
              and _file_pin(Path(prepared["prepared"]) / "preparation.json") == meta["native_preparation"],
              "Communication parent or original site changed.")
    return meta


def _request(check, meta):
    path = check / "diagnostic/request.json"
    request = load_mapping(path)
    if (check / "prepared.json").exists():
        _need(_record(check / "prepared.json")["request"] == _file_pin(path), "Retained native diagnostic request changed.")
    _need(request.get("diagnostic_id") == digest({k: v for k, v in request.items() if k != "diagnostic_id"})[7:]
          and request["diagnostic"] == str(check / "diagnostic") and request["parent"] == meta["native_prepared"]
          and request["parent_preparation_id"] == meta["native_preparation_id"]
          and request["python"] == meta["native_python"] and request.get("simulation") is meta["simulation"]
          and request["exchanges"] == meta["exchanges"] and request["expected_monitor"] == meta["expected_monitor"]
          and request["observe_monitor"] is bool(meta["observe_monitor"] or meta["expected_monitor"])
          and request["workers"] == {name: {"sha256": value["sha256"][7:], "bytes": value["bytes"]}
                                     for name, value in meta["native_source"]["files"].items()},
          "Native diagnostic request differs from this communication check.", path)
    verify_files(check / "diagnostic", meta["native_source"]["files"])
    return request


def _argv(check, meta, worker, arguments):
    container = meta["site"]["container"]
    return ("/bin/bash", str(check / "worker.sh"), container["env_file"],
            container.get("path", "/usr/local/bin:/usr/bin:/bin"), meta["native_python"], "-B", str(worker), *arguments)


def _submit(check, meta, action, allocation, worker, arguments, stage):
    outer, single, timeout = _sites(check, meta)
    site = outer if action == "launch" else single
    argv = _argv(check, meta, worker, arguments)
    stage.mkdir(parents=True)
    _save_record(stage / "command.json", {"argv": list(argv), "cwd": str(stage), "allocation": allocation})
    backend = SlurmAllocationBackend(site, allocation)
    identifier = backend.submit(JobSpec(argv, stage, resources=site.resources, timeout_seconds=timeout,
        simulation=meta["simulation"] is True, log_directory=stage / "logs"))
    _save_record(stage / "submission.json", backend.submission(identifier))
    receipt = _wait(backend, identifier)
    _save_record(stage / "execution.json", receipt)
    return receipt


def _collect(check, meta, allocation):
    stage = check / "collections" / f"{len(list((check / 'collections').glob('*'))):08d}-{uuid4().hex}"
    receipt = _submit(check, meta, "collect", allocation, check / "diagnostic/prelude_sft_communication.py",
        ("collect", "--diagnostic", str(check / "diagnostic"), "--execution-receipt", str(check / "native-execution.json"),
         "--output", str(stage / "native")), stage)
    _need(receipt["state"] == "completed" and receipt["exit_code"] == 0,
          "Native communication collection failed; preserve logs and use finish for a fresh collection.", stage)
    report = load_mapping(stage / "native/report.json")
    request = _request(check, meta)
    _need(report["diagnostic_id"] == request["diagnostic_id"] and report["simulation"] is request["simulation"]
          and report["request"] == {"sha256": _file_pin(check / "diagnostic/request.json")["sha256"][7:],
                                   "bytes": _file_pin(check / "diagnostic/request.json")["bytes"]}
          and report["status"] in {"passed", "failed", "incomplete", "unsupported-layout"},
          "Native collection report identity or status differs.", stage)
    if report["status"] != "incomplete" or "execution_receipt" in report:
        execution = _file_pin(check / "native-execution.json")
        _need(report.get("execution_receipt") == {**execution, "sha256": execution["sha256"][7:]},
              "Native report does not bind this exact original rank execution.")
    _save_record(stage / "result.json", {"status": report["status"], "report": str(stage / "native/report.json"),
                                        "report_pin": _file_pin(stage / "native/report.json")})
    return status_communication(check)


def _finish(check, allocation):
    meta = _metadata(check, verify=True)
    request = _request(check, meta)
    retained = status_communication(check)
    if request["status"] == "unsupported-layout":
        return status_communication(check)
    launch = check / "launch/execution.json"
    _need(launch.is_file(), "No retained rank execution receipt; inspect the owned step. Finish never launches ranks.", check)
    receipt = _record(launch)
    observed_slurm_allocation(receipt)
    command = _record(check / "launch/command.json")
    outer = _sites(check, meta)[0]
    expected = list(_argv(check, meta, check / "diagnostic/prelude_sft_communication.py",
                         ("launch", "--diagnostic", str(check / "diagnostic"))))
    _need(receipt["argv"] == command["argv"] == expected
          and receipt["cwd"] == command["cwd"] == str(check / "launch")
          and receipt["scheduler"]["allocation_id"] == command["allocation"] == meta["allocation"]
          and receipt["site_id"] == outer.identity() and receipt["resources"] == outer.resources
          and receipt["simulation"] is (meta["simulation"] is True),
          "Retained rank execution differs from its submitted native command.")
    if receipt["scheduler"]["step"] is None or "restart_count" not in receipt["scheduler"]["allocation"]:
        return retained
    if (check / "terminal.json").exists():
        terminal = _record(check / "terminal.json")
    else:
        backend = SlurmAllocationBackend(outer, receipt["scheduler"]["allocation_id"])
        try:
            terminal = backend.terminal_from_receipt(receipt, check / "observations" / uuid4().hex)
        except HubError as exc:
            errors = check / "observation-errors"
            _save_record(errors / f"{len(list(errors.glob('*.json'))):08d}-{uuid4().hex}.json", exc.as_dict())
            return status_communication(check)
        _save_record(check / "terminal.json", terminal)
    validate_terminal_step(terminal)
    step = receipt["scheduler"]["step"]
    _need(all(terminal[key] == step[key] for key in ("job_id", "step_id"))
          and terminal["restart_count"] == receipt["scheduler"]["allocation"]["restart_count"]
          and ("restart_count" not in step or terminal["restart_count"] == step["restart_count"]),
          "Original communication terminal identity changed.")
    native = {"schema_version": 1, "kind": "prelude_native_communication_process",
              "preparation_id": request["diagnostic_id"], "simulation": request["simulation"],
              "exit_code": receipt["exit_code"], "scheduler": terminal, "worker_step": step}
    if (check / "native-execution.json").exists():
        _need(_record(check / "native-execution.json") == native, "Native communication execution receipt changed.")
    else:
        _save_record(check / "native-execution.json", native)
    if retained["status"] == "passed":
        return retained
    return _collect(check, meta, allocation)


def run_communication(handoff, output, allocation, *, exchanges=2, observe_monitor=False, expected_monitor=None):
    handoff, check = Path(handoff).resolve(), Path(output).absolute()
    _need(isinstance(allocation, str) and re.fullmatch(r"[1-9][0-9]*", allocation) is not None,
          "Supply an existing owned Slurm allocation with a numeric job ID.")
    _need(type(exchanges) is int and exchanges > 0, "Use a positive exchange count.")
    _need(expected_monitor in {None, "memhooks", "userfaultfd", "kdreg2"}, "Use a supported native monitor expectation.")
    manifest, prepared, site = _parent(handoff)
    protected = [handoff, Path(manifest["native_prepared"]),
                 *(Path(manifest["local_paths"][key]) for key in ("model_path", "tokenizer_path", "megatron_checkpoint"))]
    _need(not check.exists() and not check.is_symlink() and check == check.resolve()
          and not any(check.is_relative_to(path) or path.is_relative_to(check) for path in protected),
          "Choose a fresh communication output separate from its immutable inputs.", check)
    meta = {"schema_version": 1, "kind": "native_communication_check", "check": str(check),
        "handoff": str(handoff), "handoff_pin": _file_pin(handoff / "manifest.json"), "handoff_id": manifest["handoff_id"],
        "native_prepared": manifest["native_prepared"], "native_preparation_id": manifest["native_preparation_id"],
        "native_preparation": _file_pin(Path(manifest["native_prepared"]) / "preparation.json"),
        "native_python": manifest["native_python"], "site": site, "bindings": {"output_root": str(check)},
        "implementation": "megatron-prelude", "allocation": allocation, "simulation": manifest.get("simulation"),
        "exchanges": exchanges, "observe_monitor": observe_monitor, "expected_monitor": expected_monitor}
    _sites(check, meta)
    check.mkdir(parents=True)
    with _lock(check):
        _snapshot_source(check)
        meta["controller_source"] = _file_pin(check / "source.json")
        meta["native_source"] = reconstruct(handoff, check)
        _save_record(check / "check.json", {**meta, "check_id": digest(meta)})
        _write(check / "worker.sh", SHELL.encode())
        worker = check / "probe-source/workflows/components/workers/prelude_sft_communication.py"
        arguments = ["prepare", "--prepared", manifest["native_prepared"], "--output", str(check / "diagnostic"),
                     "--exchanges", str(exchanges)]
        if observe_monitor:
            arguments.append("--observe-monitor")
        if expected_monitor is not None:
            arguments.extend(("--expect-monitor", expected_monitor))
        receipt = _submit(check, meta, "prepare", allocation, worker, arguments, check / "prepare")
        _need(receipt["state"] == "completed" and receipt["exit_code"] == 0,
              "Native communication preparation failed; retain this check and inspect its logs.", check)
        _metadata(check, verify=True)
        request = _request(check, meta)
        _save_record(check / "prepared.json", {"request": _file_pin(check / "diagnostic/request.json")})
        if request["status"] == "unsupported-layout":
            return status_communication(check)
        _need(request["status"] == "prepared", "Native communication preparation did not produce a supported request.")
        _submit(check, meta, "launch", allocation, check / "diagnostic/prelude_sft_communication.py",
                ("launch", "--diagnostic", str(check / "diagnostic")), check / "launch")
        return _finish(check, allocation)


def finish_communication(check, allocation):
    check = Path(check).resolve()
    _need(isinstance(allocation, str) and re.fullmatch(r"[1-9][0-9]*", allocation) is not None,
          "Supply an existing owned Slurm allocation with a numeric job ID for collection.")
    with _lock(check):
        return _finish(check, allocation)


def status_communication(check):
    """Read small retained metadata only; never lock, hash payloads or observe Slurm."""
    check = Path(check).resolve()
    meta = _metadata(check)
    launch = _record(check / "launch/execution.json") if (check / "launch/execution.json").is_file() else None
    result = {"kind": "native_communication_check", "check": str(check), "status": "incomplete",
        "implementation": meta["implementation"], "native_source": meta["native_source"]["revision"],
        "handoff": meta["handoff"], "site": meta["site"], "simulation": meta["simulation"],
        "execution_simulation": launch["simulation"] if launch is not None else None,
        "runtime_qualified": False, "model_training_executed": False, "numerical_model_parity": False,
        "performance_qualified": False, "release_eligible": False,
        "next": f"hub sft communication finish {shlex.quote(str(check))} --allocation JOB_ID"}
    if launch is None:
        result.update(reason="No retained rank process receipt.",
                      next="Inspect prepare/launch logs and the owned step; a new rank launch requires a fresh CHECK.")
    elif launch["scheduler"]["step"] is None or "restart_count" not in launch["scheduler"]["allocation"]:
        result.update(reason=launch["scheduler"]["step_error"] or "Original allocation restart identity is unavailable.",
                      next="Inspect the owned step manually; a new rank launch requires a fresh CHECK.")
    errors = sorted((check / "observation-errors").glob("*.json"))
    if errors and not (check / "terminal.json").is_file():
        error = _record(errors[-1])
        result["reason"] = error["code"] + ": " + error["message"]
        if error["code"] != "execution_terminal_pending":
            result["next"] = "Inspect retained accounting observations and the owned step; resolve the reported error before finish."
    request_path = check / "diagnostic/request.json"
    if request_path.is_file():
        request = load_mapping(request_path)
        if (check / "prepared.json").is_file():
            _need(_record(check / "prepared.json")["request"] == _file_pin(request_path),
                  "Retained native diagnostic request changed.")
        result.update(topology=request["effective_layout"], shape=request["shape"], exchanges=request["exchanges"],
                      expected_monitor=request["expected_monitor"], unsupported_reasons=request["unsupported_reasons"])
        if request["status"] == "unsupported-layout":
            result.update(status="unsupported-layout", next="Use a supported native layout and a fresh CHECK directory.")
    reports = sorted((check / "collections").glob("*/result.json"))
    if reports:
        _need(request_path.is_file(), "Retained native diagnostic request is missing.")
        retained = _record(reports[-1])
        _need(Path(retained["report"]) == reports[-1].parent / "native/report.json"
              and _file_pin(Path(retained["report"])) == retained["report_pin"], "Retained native communication report changed.")
        report = load_mapping(retained["report"])
        _need(report["diagnostic_id"] == request["diagnostic_id"] and report["simulation"] is meta["simulation"]
              and report["status"] == retained["status"], "Retained report belongs to a different communication check.")
        result.update(status=retained["status"], report=retained["report"],
            payload_checks=sum(row["payload_checks"] for row in report["ranks"]) if "ranks" in report else None,
            cross_host_edges=sum(edge["cross_host"] for edge in report["edges"]) if "edges" in report else None,
            original_step_terminal=report.get("original_step_terminal", False),
            library_identity_status=report.get("library_identity_status", "incomplete"),
            monitor_observations=[row["monitor_observations"] for row in report.get("ranks", [])],
            reason=report.get("reason"))
        if retained["status"] == "passed":
            result["next"] = "Communication payload checks passed; model, runtime and performance qualification remain separate."
    if (check / "native-execution.json").is_file():
        execution = _record(check / "native-execution.json")
        if execution["exit_code"] != 0 or execution["scheduler"]["state"] != "COMPLETED":
            result["next"] = "Original ranks failed; inspect retained logs. A new rank launch requires a fresh CHECK."
    result["logs"] = str(check)
    return result
