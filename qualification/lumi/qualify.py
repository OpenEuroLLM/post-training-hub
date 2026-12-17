"""Exercise the shared Slurm backend inside an existing owned allocation.

The controller needs Python 3.11 and this repository's standard-library-only
execution modules. PyTorch and optional training packages stay in the image.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re

from prelude_hub.execution import JobSpec, Site, SlurmAllocationBackend


def file_fact(path):
    with path.open("rb") as stream:
        return {"bytes": path.stat().st_size,
                "sha256": "sha256:" + hashlib.file_digest(stream, "sha256").hexdigest()}


def bind_worker(attempt, execution, journal):
    worker = json.loads((attempt / "gpu-smoke.json").read_text())
    step = execution.get("scheduler", {}).get("step", {})
    scheduler = worker.get("scheduler", {})
    checks = {
        "worker_source": worker.get("worker_sha256") == journal["worker_sha256"],
        "image": worker.get("image") == journal["image"],
        "allocation": scheduler.get("SLURM_JOB_ID") == journal["allocation_id"] == step.get("job_id"),
        "step": bool(step.get("step_id")) and scheduler.get("SLURM_STEP_ID") == step["step_id"],
        "real_execution": worker.get("real_gpu_execution") is True and execution.get("simulation") is False,
        "weights_changed": worker.get("weights_changed") is True,
        "checkpoint_roundtrip": worker.get("checkpoint_roundtrip_equal") is True,
        "python_not_optimized": type(worker.get("python_optimize")) is int and worker["python_optimize"] == 0,
    }
    return checks


def qualify(site_path, allocation, output, source_commit, backend_type=SlurmAllocationBackend):
    if not re.fullmatch(r"[0-9a-f]{40}", source_commit):
        raise ValueError("Retain the exact source commit.")
    site = Site.from_dict(json.loads(site_path.read_text()))
    if site.scheduler != "slurm" or site.resources["gpus"] != 1 or not site.container:
        raise ValueError("Use a real Slurm site with one GPU per step and an explicit container.")
    output = output.resolve()
    if not output.is_relative_to(site.work_root):
        raise ValueError("Qualification output must stay inside the owned site work root.")
    backend = backend_type(site, allocation)
    output.mkdir(parents=True, exist_ok=False)
    worker = Path(__file__).with_name("smoke.py").resolve()
    result = {"schema_version": 1, "scope": "synthetic_execution_smoke", "status": "running",
              "source_commit": source_commit, "site_id": site.identity(),
              "site_sha256": "sha256:" + hashlib.sha256(site_path.read_bytes()).hexdigest(),
              "worker_sha256": "sha256:" + hashlib.sha256(worker.read_bytes()).hexdigest(),
              "allocation_id": allocation, "stages": []}
    journal = output / "qualification.json"
    # Pin the host image before launching any GPU process. The independently
    # measured worker image must match this identity after each successful step.
    try:
        result["image"] = file_fact(Path(site.container))
    except OSError as exc:
        result.update(status="failed", error={"type": type(exc).__name__, "message": str(exc)})
        journal.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        return result
    journal.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    for name in ("gpu-smoke", "timeout", "recovery"):
        attempt = output / name
        attempt.mkdir()
        if name == "timeout":
            argv, expected, timeout = ("python3", "-c", "import time; time.sleep(60)"), (), 5
        else:
            argv = ("python3", str(worker), "--output", "gpu-smoke.json")
            argv += ("--image", site.container)
            expected, timeout = ("gpu-smoke.json", "gpu-smoke.pt"), 300
        try:
            receipt = backend.run(JobSpec(argv, attempt, resources=site.resources,
                                          timeout_seconds=timeout, expected_outputs=expected, simulation=False))
        except Exception as exc:
            result["status"] = "failed"
            result["stages"].append({"name": name, "passed": False,
                                     "error": {"type": type(exc).__name__, "message": str(exc)}})
            journal.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
            return result
        execution_path = attempt / "execution.json"
        execution_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
        target_state = "timed_out" if name == "timeout" else "completed"
        stage = {"name": name, "state": receipt["state"], "expected_state": target_state,
                 "passed": receipt["state"] == target_state,
                 "execution_sha256": file_fact(execution_path)["sha256"], "outputs": {}}
        try:
            stage["outputs"] = {path: file_fact(attempt / path)["sha256"]
                                for path in expected if (attempt / path).is_file()}
            if stage["passed"] and name != "timeout":
                stage["worker_binding"] = bind_worker(attempt, receipt, result)
                stage["passed"] = all(stage["worker_binding"].values()) and set(stage["outputs"]) == set(expected)
        except (OSError, ValueError, TypeError, AttributeError) as exc:
            stage.update(passed=False, error={"type": type(exc).__name__, "message": str(exc)})
        result["stages"].append(stage)
        result["status"] = "running" if stage["passed"] else "failed"
        journal.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        if not stage["passed"]:
            return result
    result["status"] = "completed"
    result["allocation_survived_step_timeout"] = True
    journal.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", type=Path, required=True)
    parser.add_argument("--allocation", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-commit", required=True)
    args = parser.parse_args()
    result = qualify(args.site, args.allocation, args.output, args.source_commit)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["status"] == "completed" else 1)
