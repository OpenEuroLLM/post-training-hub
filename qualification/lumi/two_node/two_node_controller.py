"""Bounded real Slurm qualification; never allocates or releases cluster jobs.

Preparation/collection run in one training-image worker. Native launch owns the
two-node distributed/container layer. A scheduler observation retry never
relaunches training. Any failed collection stops before resume preparation.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import time

from prelude_hub.errors import HubError
from prelude_hub.execution import JobSpec, Site, SlurmAllocationBackend


def save(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")


def observe_terminal(backend, identifier, output, *, tries=13, interval=5):
    """Keep every failed observation; retry accounting only for at most a minute."""
    for attempt in range(tries):
        try:
            result = backend.terminal_step(identifier)
        except HubError as exc:
            save(
                output / f"terminal-observation-{attempt:02d}.json",
                {"error_type": type(exc).__name__, "error": str(exc)},
            )
            if attempt + 1 == tries:
                raise
            time.sleep(interval)
        else:
            save(output / "terminal.json", result)
            return result


def lock_exit(lock):
    return subprocess.run(
        ["flock", "--exclusive", "--nonblock", "--conflict-exit-code", "73", str(lock), "true"],
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    ).returncode


def complete_fingerprints(checkpoint, ranks):
    """A visible directory is insufficient: require parseable files on every rank."""
    try:
        state = json.loads((checkpoint / "trainer_state.json").read_text())
        fingerprints = [
            json.loads((checkpoint / "resume_check" / f"rank{i}.json").read_text())
            for i in range(ranks)
        ]
    except (FileNotFoundError, ValueError):
        return None
    if not all(
        isinstance(rank, list) and rank and any(row.get("state") for row in rank)
        for rank in fingerprints
    ):
        return None
    return {"trainer_state": state, "rank_fingerprints": fingerprints}


def main():
    parser = argparse.ArgumentParser()
    for name in ("root", "hub", "retained", "site"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--allocation", required=True)
    parser.add_argument("--attempt", default="trial-01")
    parser.add_argument("--checkpoint-step", type=int, default=1000)
    parser.add_argument("--postflight", type=Path)
    args = parser.parse_args()
    root, hub = args.root.resolve(), args.hub.resolve()
    if args.attempt != Path(args.attempt).name or args.attempt in ("", ".", ".."):
        parser.error("Use a fresh simple attempt directory name.")
    # JSON is a YAML subset. Retain this one binding file in JSON syntax so the
    # stdlib-only login-node controller and native YAML reader share its bytes.
    native = json.loads(args.site.read_text())
    slurm = native["slurm"]
    if (slurm["num_nodes"], slurm["gpus_per_node"]) != (2, 1):
        parser.error("Site must request two nodes and one GPU per node.")
    target = root / args.attempt
    evidence = root / "evidence" / args.attempt
    evidence.mkdir(parents=True, exist_ok=False)
    common = {
        "schema_version": 1,
        "name": "two-node-native",
        "scheduler": "slurm",
        "work_root": str(root),
        "storage_root": str(root / "evidence"),
        "partition": slurm["partition"],
        "account": slurm["account"],
    }
    resources = {"cpus": 7, "gpus": 1, "memory_mb": 65536}
    environment = {
        "HF_HOME": str(root / "cache/huggingface"),
        "XDG_CACHE_HOME": str(root / "cache"),
        "TRITON_CACHE_DIR": str(root / "cache/triton"),
        "TORCH_EXTENSIONS_DIR": str(root / "cache/torch-extensions"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "TMPDIR": "/hub-tmp",
        "TOKENIZERS_PARALLELISM": "false",
        "PYTHONPATH": str(hub / "src"),
        "HF_HUB_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "WANDB_MODE": "disabled",
    }
    worker_site = Site.from_dict(
        {
            **common,
            "resources": resources,
            "environment": environment,
            "container_runtime": native["container"]["runtime"],
            "container": native["container"]["image"],
            "container_options": [native["container"]["gpu_flag"]],
            "container_binds": native["container"]["bind_mounts"],
        }
    )
    outer_site = Site.from_dict(
        {
            **common,
            "resources": {**resources, "nodes": 2},
            "environment": {"PYTHONDONTWRITEBYTECODE": "1"},
        }
    )
    save(
        evidence / "controller-request.json",
        {
            "allocation": args.allocation,
            "root": str(root),
            "hub": str(hub),
            "site": str(args.site.resolve()),
            "simulation": True,
            "real_gpu_execution_requested": True,
            "checkpoint_step": args.checkpoint_step,
            "resources": outer_site.resources,
        },
    )

    def stage(label, argv, *, site=worker_site, cwd=None, timeout=420, terminal=False):
        out = evidence / label
        out.mkdir()
        backend = SlurmAllocationBackend(site, args.allocation)
        identifier = backend.submit(
            JobSpec(
                tuple(argv),
                out if cwd is None else cwd,
                resources=site.resources,
                timeout_seconds=timeout,
                simulation=True,
            )
        )
        receipt = backend.wait(identifier)
        save(out / "execution.json", receipt)
        print(
            label,
            receipt["state"],
            receipt["stdout"][-1600:],
            receipt["stderr"][-2400:],
            flush=True,
        )
        scheduler = observe_terminal(backend, identifier, out) if terminal else None
        return receipt, scheduler

    def require_stage(label, argv, **kwargs):
        receipt, terminal = stage(label, argv, **kwargs)
        if receipt["state"] != "completed" or receipt["exit_code"] != 0:
            raise RuntimeError(
                f"{label} failed; retain this attempt and inspect its execution.json"
            )
        return receipt, terminal

    scripts = Path(__file__).resolve().parent
    require_stage(
        "prepare",
        [
            "python3",
            str(scripts / "prepare_two_node.py"),
            "--root",
            str(target),
            "--hub",
            str(hub),
            "--retained",
            str(args.retained),
            "--site",
            str(args.site.resolve()),
            "--checkpoint-step",
            str(args.checkpoint_step),
        ],
    )
    manifest = json.loads((target / "handoff/manifest.json").read_text())
    command = json.loads((target / "handoff/command.json").read_text())
    run = Path(manifest["run_directory"])
    checkpoint = run / "checkpoints" / f"checkpoint-{args.checkpoint_step}"
    first_out = evidence / "first"
    first_out.mkdir()
    backend = SlurmAllocationBackend(outer_site, args.allocation)
    identifier = backend.submit(
        JobSpec(
            tuple(command["argv"]),
            Path(command["cwd"]),
            resources=outer_site.resources,
            timeout_seconds=900,
            simulation=True,
        )
    )
    print("first training submitted", identifier, "checkpoint", str(checkpoint), flush=True)
    interruption = {"requested": False}
    cancellation_sent = False
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(backend.wait, identifier)
        try:
            deadline = time.monotonic() + 840
            while not future.done() and time.monotonic() < deadline:
                fingerprints = complete_fingerprints(checkpoint, 2)
                if fingerprints is not None:
                    if fingerprints["trainer_state"].get("global_step") != args.checkpoint_step:
                        raise RuntimeError(
                            "Checkpoint global step differs from the selected interruption point"
                        )
                    contender = lock_exit(command["ownership_lock"])
                    save(first_out / "checkpoint-fingerprints.json", fingerprints)
                    interruption = {
                        "requested": True,
                        "checkpoint": str(checkpoint),
                        "worker_lease_contender_exit": contender,
                    }
                    cancellation_sent = True
                    backend.cancel(identifier)
                    break
                time.sleep(0.1)
        finally:
            if not future.done() and not cancellation_sent:
                backend.cancel(identifier)
            receipt = future.result()
            save(first_out / "execution.json", receipt)
            save(first_out / "interruption.json", interruption)
    terminal = observe_terminal(backend, identifier, first_out)
    if not interruption["requested"] or receipt["state"] != "cancelled":
        raise RuntimeError(
            "Training did not undergo the planned interruption; no resume qualification"
        )
    after_stop = lock_exit(command["ownership_lock"])
    save(
        first_out / "worker-ownership.json",
        {
            "while_workers_active": interruption["worker_lease_contender_exit"],
            "after_terminal_scheduler_evidence": after_stop,
        },
    )
    if interruption["worker_lease_contender_exit"] != 73 or after_stop != 0:
        raise RuntimeError("Native worker ownership did not persist/release as required")

    def process_receipt(label, handoff, receipt, scheduler):
        native_manifest = json.loads((handoff / "manifest.json").read_text())
        path = evidence / (label + "-process.json")
        save(
            path,
            {
                "schema_version": 3,
                "kind": "native_process_result",
                "handoff_id": native_manifest["handoff_id"],
                "run_directory": native_manifest["run_directory"],
                "exit_code": receipt["exit_code"],
                "simulation": True,
                "scheduler": scheduler,
            },
        )
        return path

    first_process = process_receipt("first", target / "handoff", receipt, terminal)
    require_stage(
        "collect-first",
        [
            "python3",
            "-m",
            "prelude_hub",
            "sft",
            "collect",
            str(target / "handoff"),
            "--execution-receipt",
            str(first_process),
            "--output",
            str(evidence / "first-collection"),
        ],
    )
    first_report = json.loads((evidence / "first-collection/report.json").read_text())
    if (
        not first_report["attempt_workers"]["terminal_step_verified"]
        or not first_report["native_frozen_source_matches"]
    ):
        raise RuntimeError("Collection did not establish a stopped, pinned parent")
    # The resumed native launcher would select the highest complete checkpoint.
    # Stop if training raced to a later checkpoint; never claim step-N resume.
    visible = [
        int(p.name.split("-")[1])
        for p in (run / "checkpoints").glob("checkpoint-*")
        if p.is_dir() and p.name.split("-")[1].isdigit()
    ]
    if max(visible, default=-1) != args.checkpoint_step:
        raise RuntimeError(
            "Interruption missed the selected checkpoint; preserve evidence and use a fresh trial"
        )
    require_stage(
        "prepare-resume",
        [
            "python3",
            str(scripts / "prepare_two_node.py"),
            "--resume",
            "--root",
            str(target),
            "--hub",
            str(hub),
            "--retained",
            str(args.retained),
            "--site",
            str(args.site.resolve()),
            "--checkpoint-step",
            str(args.checkpoint_step),
        ],
    )
    command = json.loads((target / "resume-handoff/command.json").read_text())
    receipt, terminal = stage(
        "resume",
        command["argv"],
        site=outer_site,
        cwd=Path(command["cwd"]),
        timeout=900,
        terminal=True,
    )
    resumed_process = process_receipt("resume", target / "resume-handoff", receipt, terminal)
    require_stage(
        "collect-resume",
        [
            "python3",
            "-m",
            "prelude_hub",
            "sft",
            "collect",
            str(target / "resume-handoff"),
            "--execution-receipt",
            str(resumed_process),
            "--output",
            str(evidence / "resume-collection"),
        ],
    )
    report = json.loads((evidence / "resume-collection/report.json").read_text())
    if receipt["state"] != "completed" or report["status"] != "completed":
        raise RuntimeError("Resumed training or its collection did not complete")
    expected = (
        f"resume_check PASSED at step {args.checkpoint_step}: weights and optimizer state "
        "match on all 2 ranks."
    )
    if expected not in receipt["stdout"] + "\n" + receipt["stderr"]:
        raise RuntimeError("Missing native weight/optimizer fingerprint validation")
    if args.postflight:
        require_stage(
            "postflight",
            [
                "python3",
                str(args.postflight.resolve()),
                "--handoff",
                str(target / "resume-handoff"),
                "--base",
                str(args.retained / "work/native-smoke-final/model"),
                "--output",
                str(evidence / "checkpoint-postflight"),
                "--resume-execution",
                str(evidence / "resume/execution.json"),
                "--world-size",
                "2",
                "--resume-step",
                str(args.checkpoint_step),
            ],
        )
    save(
        evidence / "controller-result.json",
        {
            "status": "completed",
            "simulation": True,
            "real_gpu_execution": True,
            "distinct_worker_hosts": terminal["node_names"],
            "native_resume_check": expected,
            "postflight_requested": bool(args.postflight),
            "evaluation_completed": False,
            "release_eligible": False,
            "resume_claim": "Native weight/optimizer fingerprints matched within native tolerances",
            "resume_unverified": ["byte-identical tensors", "scheduler", "RNG", "sampler"],
        },
    )


if __name__ == "__main__":
    main()
