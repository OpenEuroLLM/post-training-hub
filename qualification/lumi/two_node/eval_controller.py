"""Run one bounded native evaluation in an existing owned allocation; no allocation lifecycle."""

import argparse
import hashlib
import json
from pathlib import Path
import time

from prelude_hub.errors import HubError
from prelude_hub.execution import JobSpec, Site, SlurmAllocationBackend


def save(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)


def observe_terminal(backend, identifier, output):
    for attempt in range(13):
        try:
            result = backend.terminal_step(identifier)
        except HubError as error:
            save(output / f"terminal-observation-{attempt:02d}.json", {"error": str(error)})
            if attempt == 12:
                raise
            time.sleep(5)
        else:
            save(output / "terminal.json", result)
            return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "hub", "handoff", "site", "runtime-pins", "eval-source"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--allocation", required=True)
    parser.add_argument("--attempt", required=True)
    args = parser.parse_args()
    if args.attempt != Path(args.attempt).name or args.attempt in ("", ".", ".."):
        parser.error("Use a fresh simple attempt name")
    root = args.root.resolve()
    scripts = Path(__file__).resolve().parent
    source = args.eval_source.resolve()
    site_value = json.loads(args.site.read_text())
    site = Site.from_dict(site_value)
    if (
        site.scheduler != "slurm"
        or site.resources.get("nodes", 1) != 1
        or site.resources.get("gpus") != 1
    ):
        parser.error("Evaluation site needs one node and exactly one GPU")
    pins = json.loads(args.runtime_pins.read_text())
    if site.container != pins["image"]["path"]:
        parser.error("Pinned image path differs from site container")
    if site.environment.get("SINGULARITY_OVERLAY") != pins["overlay"]["path"] + ":ro":
        parser.error("Bind the pinned overlay read-only through site SINGULARITY_OVERLAY")
    evidence = root / "evidence" / args.attempt
    evidence.mkdir(parents=True, exist_ok=False)
    save(evidence / "site.json", site_value)
    save(evidence / "runtime-pins.json", pins)
    save(
        evidence / "controller-request.json",
        {
            "allocation": args.allocation,
            "handoff": str(args.handoff.resolve()),
            "hub": str(args.hub.resolve()),
            "eval_source": str(source),
            "simulation": True,
            "real_gpu_execution_requested": True,
            "controller_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        },
    )
    host_value = {
        key: value
        for key, value in site_value.items()
        if key not in ("container", "container_options", "container_binds", "container_runtime")
    }
    host_value["environment"] = {"PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1"}
    host_site = Site.from_dict(host_value)

    def stage(label, argv, worker_site, timeout):
        output = evidence / label
        output.mkdir()
        backend = SlurmAllocationBackend(worker_site, args.allocation)
        identifier = backend.submit(
            JobSpec(
                tuple(argv),
                output,
                resources=worker_site.resources,
                timeout_seconds=timeout,
                simulation=True,
            )
        )
        print(label, "submitted", identifier, flush=True)
        receipt = backend.wait(identifier)
        save(output / "execution.json", receipt)
        print(
            label,
            receipt["state"],
            receipt["stdout"][-1600:],
            receipt["stderr"][-2400:],
            flush=True,
        )
        terminal = observe_terminal(backend, identifier, output)
        if (
            receipt["state"] != "completed"
            or receipt["exit_code"] != 0
            or terminal["state"] != "COMPLETED"
            or terminal["exit_code"] != {"status": 0, "signal": 0}
        ):
            raise RuntimeError(f"{label} failed; retain execution and terminal evidence")
        return receipt, terminal

    stage(
        "runtime-check",
        [
            "python3",
            str(scripts / "eval_runtime_check.py"),
            "--pins",
            str(evidence / "runtime-pins.json"),
            "--source",
            str(source),
            "--source-pins",
            str(scripts / "eval-source-files.json"),
            "--output",
            str(evidence / "runtime-verified.json"),
        ],
        host_site,
        600,
    )
    verified = json.loads((evidence / "runtime-verified.json").read_text())
    if verified["status"] != "passed":
        raise RuntimeError("Runtime verification did not pass")
    receipt, terminal = stage(
        "evaluation",
        [
            "python3",
            str(scripts / "trained_native_eval_v3.py"),
            "--handoff",
            str(args.handoff.resolve()),
            "--output",
            str(evidence / "result"),
        ],
        site,
        600,
    )
    result = json.loads((evidence / "result/qualification.json").read_text())
    manifest = json.loads((args.handoff / "manifest.json").read_text())
    if (
        result.get("status") != "passed"
        or result.get("real_gpu_execution") is not True
        or result.get("simulation") is not True
        or result.get("items") != 2
        or result.get("model_evidence_kind") != "local_files"
        or result.get("training_handoff_id") != manifest["handoff_id"]
    ):
        raise RuntimeError("Missing or inconsistent evaluation qualification")
    source_pins = json.loads((scripts / "eval-source-files.json").read_text())["files"]
    for label, name in (
        ("routes", "oellm/posttrain_routes.py"),
        ("model_identity", "oellm/posttrain_model.py"),
    ):
        if result.get("source", {}).get(label) != "sha256:" + source_pins[name]:
            raise RuntimeError("Evaluator imported source other than the pinned source")
    if (
        result.get("source", {}).get("qualifier")
        != "sha256:"
        + hashlib.sha256((scripts / "trained_native_eval_v3.py").read_bytes()).hexdigest()
    ):
        raise RuntimeError("Evaluator qualifier source differs")
    for role in ("image", "overlay"):
        item = verified["files"][role]
        stat = Path(item["path"]).stat()
        if item["stat"] != [stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]:
            raise RuntimeError(f"{role} changed after runtime verification")
    save(
        evidence / "controller-result.json",
        {
            "status": "completed",
            "simulation": True,
            "real_gpu_execution": True,
            "training_handoff_id": manifest["handoff_id"],
            "model_identity": result["model_identity"],
            "items": result["items"],
            "terminal": terminal,
            "runtime_files_verified": True,
            "release_eligible": False,
            "cross_environment_parity": False,
        },
    )
    print("Native GPU evaluation qualification complete:", evidence, flush=True)


if __name__ == "__main__":
    main()
