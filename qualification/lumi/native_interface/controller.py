"""Qualify the public native SFT interface in a caller-owned allocation.

Python 3.11 standard library only. Never allocates, constructs process receipts,
calls execution internals, edits attempts, or reads old receipt stdout as logs.
"""

import argparse
import hashlib
import json
from pathlib import Path
import signal
import subprocess
import time


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")


def pin(path):
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
            size += len(chunk)
    return {"bytes": size, "sha256": "sha256:" + digest.hexdigest()}


def identity(value):
    raw = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def inventory(root):
    return {str(path.relative_to(root)): pin(path) for path in sorted(root.rglob("*")) if path.is_file()}


def verify_source(hub, manifest):
    wanted = manifest["files"]
    actual = {str(path.relative_to(hub)) for path in hub.rglob("*") if path.is_file()
              and ".git" not in path.relative_to(hub).parts and "__pycache__" not in path.parts and path.suffix != ".pyc"}
    require(actual == set(wanted), "Candidate source membership differs from the frozen Git tree.")
    require(all(pin(hub / name) == expected for name, expected in wanted.items()), "Candidate source bytes changed.")
    require(len(manifest["commit"]) == 40, "Retain the exact candidate Git commit.")


def checkpoint_ready(checkpoint, step):
    try:
        trainer = read(checkpoint / "trainer_state.json")
        fingerprints = [read(checkpoint / "resume_check" / f"rank{rank}.json") for rank in range(2)]
    except (OSError, ValueError):
        return False
    return trainer.get("global_step") == step and all(
        isinstance(rank, list) and rank and any(row.get("state") for row in rank) for rank in fingerprints)


def training_manifest(attempt):
    """Preparation files may be visible before complete; wait for actual launch."""
    if not (attempt / "training-submission.json").is_file():
        return None
    try:
        return read(attempt / "handoff/manifest.json")
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def inspect_collection(attempt, expected_status):
    result = read(attempt / "result.json")
    report = read(Path(result["collection"]) / "report.json")
    require(report["collection_id"] == result["collection_id"] == identity(
        {key: value for key, value in report.items() if key != "collection_id"}), "Collection identity differs.")
    require(report["status"] == expected_status and report["simulation"] is True
            and report["release_eligible"] is False, "Unexpected collection outcome or scope.")
    require(report["native_frozen_source_matches"] is True
            and report["attempt_workers"]["terminal_step_verified"] is True, "Missing source or worker terminal verification.")
    receipt = read(attempt / "training-receipt.json")
    terminal = read(attempt / "terminal.json")
    require(receipt["resources"]["nodes"] == 2 and receipt["resources"]["gpus"] == 1,
            "Requested training topology differs.")
    require(len(set(terminal["node_names"])) == 2
            and terminal["job_id"] == receipt["scheduler"]["allocation_id"]
            and terminal["step_id"] == receipt["scheduler"]["step"]["step_id"], "Need two physical hosts and the same terminal step.")
    require(report["execution"]["scheduler"] == terminal
            and report["execution"]["exit_code"] == receipt["exit_code"], "Collection process evidence differs from wait evidence.")
    if expected_status == "completed":
        require(receipt["state"] == "completed" and receipt["exit_code"] == 0
                and terminal["state"] == "COMPLETED" and report["attempt_workers"]["all_nodes_completed"],
                "Resumed workers did not all complete.")
    else:
        require(receipt["state"] == "cancelled" and receipt["exit_code"] != 0, "First attempt was not interrupted.")
    for name, expected in report["retained_files"].items():
        require(pin(Path(result["collection"]) / name) == expected, "Retained collection file changed: " + name)
    return report, receipt, terminal


def inspect_logs(attempt, marker=None):
    candidates = list((attempt / "observations").glob("*/logs.json"))
    require(len(candidates) == 1, "Need one finalized training log observation.")
    logs = read(candidates[0])
    require(logs["finalized"] is True and logs["complete"] is True and not logs["missing"], "Worker logs are incomplete.")
    directory = attempt / "training-logs"
    require(Path(logs["directory"]) == directory, "Logs belong to another attempt.")
    receipt = read(attempt / "training-receipt.json")
    expected = {f"{channel}-{node['node_name']}-{node['node_id']}.log"
                for node in receipt["scheduler"]["step"]["nodes"] for channel in ("stdout", "stderr")}
    require(len(expected) == 4 and set(logs["files"]) == expected, "Logs must cover stdout/stderr on both observed nodes.")
    require(set(logs["files"]) == {path.name for path in directory.iterdir()}, "Worker log membership changed.")
    contents = []
    for name, recorded in logs["files"].items():
        path = directory / name
        require(pin(path) == {key: recorded[key] for key in ("bytes", "sha256")}, "Finalized worker log changed.")
        contents.append(path.read_text(errors="replace"))
    if marker is not None:
        require(marker in "\n".join(contents), "New worker logs lack native weight/optimizer restoration evidence.")
    return logs


class Trial:
    def __init__(self, hub, root, allocation, source, *, timeout=780):
        self.hub, self.root, self.allocation, self.source = hub, root, allocation, source
        self.evidence = root / "interface-evidence"
        self.evidence.mkdir(exist_ok=False)
        self.timeout = timeout
        self.serial = 0

    def command(self, action, path, *, extra=(), interrupt=False):
        label = f"{self.serial:02d}-{action}"
        self.serial += 1
        argv = [str(self.hub / "hub"), "--json", "sft", action, str(path), *extra]
        if action != "status":
            argv += ["--allocation", self.allocation]
        save(self.evidence / (label + ".command.json"), argv)
        output, errors = self.evidence / (label + ".stdout"), self.evidence / (label + ".stderr")
        with output.open("x") as out, errors.open("x") as err:
            # Background shell launchers may inherit SIGINT=SIG_IGN. Give this
            # deliberately interruptible child the normal foreground behavior.
            previous_handler = signal.signal(signal.SIGINT, signal.default_int_handler)
            try:
                process = subprocess.Popen(argv, cwd=self.hub, stdout=out, stderr=err, start_new_session=True)
            finally:
                signal.signal(signal.SIGINT, previous_handler)
            sent = False
            try:
                if interrupt:
                    deadline = time.monotonic() + self.timeout
                    while process.poll() is None and time.monotonic() < deadline:
                        attempts = list((self.root / "outputs/.hub-sft-attempts").glob("*"))
                        manifest = training_manifest(attempts[0]) if len(attempts) == 1 else None
                        if manifest is not None:
                            attempt = attempts[0]
                            run = Path(manifest["run_directory"])
                            checkpoint = run / "checkpoints" / f"checkpoint-{self.step}"
                            if checkpoint_ready(checkpoint, self.step):
                                live = inventory(attempt / "training-logs")
                                require(any(item["bytes"] for item in live.values()), "No live training output before interruption.")
                                _, status = self.command("status", attempt)
                                require(status["result"]["controller_active"] is True, "Public status did not identify active controller.")
                                save(self.evidence / "interruption.json", {"attempt": str(attempt), "checkpoint": str(checkpoint),
                                    "live_logs": live, "signal": "SIGINT", "target": "owned public CLI process"})
                                process.send_signal(signal.SIGINT)
                                sent = True
                                break
                        time.sleep(0.05)
                    require(sent, "Run stopped or deadline elapsed before both rank fingerprints were ready.")
                code = process.wait(timeout=180 if interrupt else self.timeout)
            finally:
                if process.poll() is None:
                    if not sent:
                        process.send_signal(signal.SIGINT)
                    # Leave the allocation intact. Its owner must investigate if drain stalls.
                    process.wait(timeout=180)
        save(self.evidence / (label + ".exit.json"), {"exit_code": code})
        value = read(output)
        return code, value

    def settle(self, attempt, response):
        for _ in range(13):
            if response.get("ok"):
                return response["result"]
            require(response.get("error", {}).get("code") == "SFT_ACCOUNTING_PENDING", "Public command failed; inspect its retained output.")
            time.sleep(5)
            _, response = self.command("finish", attempt)
        raise RuntimeError("Accounting remains pending; no training was relaunched.")

    def run(self):
        verify_source(self.hub, self.source)
        save(self.evidence / "source.json", self.source)
        self.step = read(self.root / "fixture.json")["checkpoint_step"]
        bindings = self.root / "bindings.json"
        _, response = self.command("run", self.root / "sft", extra=("--bindings", str(bindings)), interrupt=True)
        attempts = list((self.root / "outputs/.hub-sft-attempts").glob("*"))
        require(len(attempts) == 1, "The first command must create exactly one attempt.")
        first = attempts[0]
        self.settle(first, response)
        report, _, _ = inspect_collection(first, "failed")
        inspect_logs(first)
        run = Path(report["run_directory"])
        checkpoints = {path.name for path in (run / "checkpoints").glob("checkpoint-*")}
        require(checkpoints == {f"checkpoint-{self.step}"}, "Interruption raced to a later checkpoint; preserve this failed qualification.")
        checkpoint = run / "checkpoints" / f"checkpoint-{self.step}"
        before = inventory(checkpoint)
        save(self.evidence / "resume-parent-checkpoint.json", before)
        parent_result = pin(first / "result.json")
        # Explicit public finish also exercises the completed-collection no-op.
        submissions = list((self.root / "outputs").rglob("*.submission.json"))
        code, finished = self.command("finish", first)
        require(code == 1 and finished["result"]["status"] == "failed", "Finish changed the failed outcome.")
        require(submissions == list((self.root / "outputs").rglob("*.submission.json")), "Finish unexpectedly submitted work.")
        _, response = self.command("resume", first)
        children = [path for path in (self.root / "outputs/.hub-sft-attempts").glob("*") if path != first]
        require(len(children) == 1, "Resume must create exactly one fresh child attempt.")
        child = children[0]
        resumed = self.settle(child, response)
        require(resumed["parent"] == str(first) and resumed["status"] == "completed", "Resume did not preserve parent lineage.")
        final, receipt, terminal = inspect_collection(child, "completed")
        wanted = f"resume_check PASSED at step {self.step}: weights and optimizer state match on all 2 ranks."
        inspect_logs(child, wanted)
        require(checkpoint_ready(run / "checkpoints" / f"checkpoint-{2 * self.step}", 2 * self.step), "Final checkpoint lacks complete rank fingerprints.")
        require(inventory(checkpoint) == before and pin(first / "result.json") == parent_result,
                "Resume changed its checkpoint parent or failed result.")
        require(final["parent_handoff_id"] == report["handoff_id"] and final["run_directory"] == report["run_directory"], "Native continuation lineage differs.")
        _, status = self.command("status", child)
        require(status["result"]["status"] == "completed" and not status["result"]["controller_active"], "Final public status differs.")
        verify_source(self.hub, self.source)
        result = {"status": "completed", "candidate_commit": self.source["commit"], "simulation": True,
            "real_gpu_execution": True, "first_attempt": str(first), "resumed_attempt": str(child),
            "distinct_physical_hosts": terminal["node_names"], "native_resume_check": wanted,
            "checkpoint_parent_unchanged": True, "source_unchanged": True, "public_commands": ["run", "status", "finish", "resume"],
            "resume_claim": "Native aggregate weight/optimizer fingerprints matched within native tolerances",
            "unverified": ["tensor-byte restoration", "in-memory scheduler/RNG/sampler restoration", "quality", "evaluation", "cross-cluster parity"],
            "release_eligible": False, "final_collection_id": final["collection_id"], "training_job_id": receipt["job_id"]}
        save(self.evidence / "result.json", result)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("hub", "root", "source-pins"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--allocation", required=True)
    args = parser.parse_args()
    result = Trial(args.hub.resolve(), args.root.resolve(), args.allocation, read(args.source_pins)).run()
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
