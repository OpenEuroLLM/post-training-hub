"""Qualify the public native SFT interface in a caller-owned allocation.

Python 3.11 standard library only. Never allocates, constructs process receipts,
calls execution internals, edits attempts, or reads old receipt stdout as logs.
"""

import argparse
import hashlib
import json
from pathlib import Path
import re
import signal
import subprocess
import time


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def positive(value, name):
    require(type(value) is int and value > 0, name + " must be a positive integer.")
    return value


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
    require(bool(re.fullmatch("[0-9a-f]{40}", manifest["commit"])), "Retain the exact candidate Git commit.")
    if (hub / ".git").exists():
        def git(*args):
            return subprocess.check_output(["git", "-C", str(hub), *args]).decode()
        require(git("rev-parse", "HEAD").strip() == manifest["commit"], "Candidate Git commit differs.")
        actual = set(git("ls-files", "-z").strip("\0").split("\0"))
        require(not git("ls-files", "--others", "--exclude-standard", "-z"), "Candidate source membership has untracked files.")
    else:
        actual = {str(path.relative_to(hub)) for path in hub.rglob("*") if path.is_file()
                  and "__pycache__" not in path.parts and path.suffix != ".pyc"}
    require(actual == set(wanted), "Candidate source membership differs from the frozen Git tree.")
    require(all(pin(hub / name) == expected for name, expected in wanted.items()), "Candidate source bytes changed.")


def checkpoint_ready(checkpoint, step, world_size=2):
    try:
        trainer = read(checkpoint / "trainer_state.json")
        fingerprints = [read(checkpoint / "resume_check" / f"rank{rank}.json") for rank in range(world_size)]
    except (OSError, ValueError):
        return False
    return isinstance(trainer, dict) and trainer.get("global_step") == step and all(
        isinstance(rank, list) and rank and all(isinstance(row, dict) for row in rank)
        and any(row.get("state") for row in rank) for rank in fingerprints)


def training_manifest(attempt):
    """Preparation files may be visible before complete; wait for actual launch."""
    if not (attempt / "training-submission.json").is_file():
        return None
    try:
        return read(attempt / "handoff/manifest.json")
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def inspect_collection(attempt, expected_status, *, nodes=2, gpus_per_node=1, simulation=True):
    result = read(attempt / "result.json")
    report = read(Path(result["collection"]) / "report.json")
    require(report["collection_id"] == result["collection_id"] == identity(
        {key: value for key, value in report.items() if key != "collection_id"}), "Collection identity differs.")
    require("simulation" in report and report["status"] == expected_status and report["simulation"] is simulation
            and report["release_eligible"] is False, "Unexpected collection outcome or scope.")
    require(report["native_frozen_source_matches"] is True
            and report["attempt_workers"]["terminal_step_verified"] is True, "Missing source or worker terminal verification.")
    receipt = read(attempt / "training-receipt.json")
    terminal = read(attempt / "terminal.json")
    require(receipt["resources"]["nodes"] == nodes and receipt["resources"]["gpus"] == gpus_per_node,
            "Requested training topology differs.")
    require(len(terminal["node_names"]) == len(set(terminal["node_names"])) == nodes
            and terminal["job_id"] == receipt["scheduler"]["allocation_id"]
            and terminal["step_id"] == receipt["scheduler"]["step"]["step_id"], "Need the requested distinct physical hosts and the same terminal step.")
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


def inspect_logs(attempt, marker=None, *, nodes=2):
    candidates = list((attempt / "observations").glob("*/logs.json"))
    require(len(candidates) == 1, "Need one finalized training log observation.")
    logs = read(candidates[0])
    require(logs["finalized"] is True and logs["complete"] is True and not logs["missing"], "Worker logs are incomplete.")
    directory = attempt / "training-logs"
    require(Path(logs["directory"]) == directory, "Logs belong to another attempt.")
    receipt = read(attempt / "training-receipt.json")
    step = receipt["scheduler"]["step"]
    if nodes == 1:
        require(isinstance(step.get("node_list"), str) and bool(step["node_list"]),
                "Single-node receipt must identify its observed host.")
        observed = [{"node_name": step["node_list"], "node_id": 0}]
    else:
        observed = step["nodes"]
    require([node["node_name"] for node in observed] == read(attempt / "terminal.json")["node_names"],
            "Worker logs and terminal observation identify different hosts.")
    expected = {f"{channel}-{node['node_name']}-{node['node_id']}.log"
                for node in observed for channel in ("stdout", "stderr")}
    require(len(expected) == 2 * nodes and set(logs["files"]) == expected, "Logs must cover stdout/stderr on all observed nodes.")
    require(set(logs["files"]) == {path.name for path in directory.iterdir()}, "Worker log membership changed.")
    found = False
    for name, recorded in logs["files"].items():
        path = directory / name
        require(pin(path) == {key: recorded[key] for key in ("bytes", "sha256")}, "Finalized worker log changed.")
        if marker is not None:
            with path.open(errors="replace") as stream:
                found = found or any(marker in line for line in stream)
    if marker is not None:
        require(found, "New worker logs lack native weight/optimizer restoration evidence.")
    return logs


class Trial:
    def __init__(self, hub, root, allocation, source, *, timeout=None, drain_timeout=None):
        self.hub, self.root, self.allocation, self.source = hub, root, allocation, source
        self.fixture = read(root / "fixture.json")
        self.nodes = positive(self.fixture.get("nodes", 2), "nodes")
        self.gpus = positive(self.fixture.get("gpus_per_node", 1), "gpus_per_node")
        self.world_size = self.nodes * self.gpus
        self.step = positive(self.fixture["checkpoint_step"], "checkpoint_step")
        self.final_step = positive(self.fixture.get("final_step", 2 * self.step), "final_step")
        require(self.final_step > self.step, "Final step must follow the interrupted checkpoint.")
        self.simulation = self.fixture.get("simulation", True)
        require(self.simulation is None or type(self.simulation) is bool, "simulation must be a boolean or null (unclassified).")
        self.timeout = positive(timeout if timeout is not None else self.fixture.get("timeout_seconds", 780), "timeout_seconds")
        self.drain_timeout = positive(drain_timeout if drain_timeout is not None else self.fixture.get("drain_timeout_seconds", 180), "drain_timeout_seconds")
        self.bindings = Path(self.fixture.get("bindings", root / "bindings.json"))
        self.sft = Path(self.fixture.get("run", root / "sft"))
        self.output_root = Path(self.fixture.get("output_root", root / "outputs"))
        require(all(path.is_absolute() for path in (self.bindings, self.sft, self.output_root)), "Fixture paths must be absolute.")
        self.output_root = self.output_root.resolve()
        require(not list((self.output_root / ".hub-sft-attempts").glob("*")), "Use a fresh output root with no earlier attempts.")
        self.evidence = root / "interface-evidence"
        self.evidence.mkdir(exist_ok=False)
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
                        attempts = list((self.output_root / ".hub-sft-attempts").glob("*"))
                        manifest = training_manifest(attempts[0]) if len(attempts) == 1 else None
                        if manifest is not None:
                            attempt = attempts[0]
                            run = Path(manifest["run_directory"])
                            checkpoint = run / "checkpoints" / f"checkpoint-{self.step}"
                            if checkpoint_ready(checkpoint, self.step, self.world_size):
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
                    require(sent, "Run stopped or deadline elapsed before every rank fingerprint was ready.")
                code = process.wait(timeout=self.drain_timeout if interrupt else self.timeout)
            finally:
                try:
                    if process.poll() is None:
                        if not sent:
                            process.send_signal(signal.SIGINT)
                        # Leave the allocation intact. Its owner must investigate if drain stalls.
                        process.wait(timeout=self.drain_timeout)
                finally:
                    save(self.evidence / (label + ".exit.json"), {"exit_code": process.poll()})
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
        save(self.evidence / "fixture.json", self.fixture)
        _, response = self.command("run", self.sft, extra=("--bindings", str(self.bindings)), interrupt=True)
        attempts = list((self.output_root / ".hub-sft-attempts").glob("*"))
        require(len(attempts) == 1, "The first command must create exactly one attempt.")
        first = attempts[0]
        self.settle(first, response)
        report, _, _ = inspect_collection(first, "failed", nodes=self.nodes, gpus_per_node=self.gpus, simulation=self.simulation)
        inspect_logs(first, nodes=self.nodes)
        run = Path(report["run_directory"])
        checkpoints = {path.name for path in (run / "checkpoints").glob("checkpoint-*")}
        require(checkpoints == {f"checkpoint-{self.step}"}, "Interruption raced to a later checkpoint; preserve this failed qualification.")
        checkpoint = run / "checkpoints" / f"checkpoint-{self.step}"
        before = inventory(checkpoint)
        save(self.evidence / "resume-parent-checkpoint.json", before)
        parent_result = pin(first / "result.json")
        # Explicit public finish also exercises the completed-collection no-op.
        submissions = list(self.output_root.rglob("*.submission.json"))
        code, finished = self.command("finish", first)
        require(code == 1 and finished["result"]["status"] == "failed", "Finish changed the failed outcome.")
        require(submissions == list(self.output_root.rglob("*.submission.json")), "Finish unexpectedly submitted work.")
        _, response = self.command("resume", first)
        children = [path for path in (self.output_root / ".hub-sft-attempts").glob("*") if path != first]
        require(len(children) == 1, "Resume must create exactly one fresh child attempt.")
        child = children[0]
        resumed = self.settle(child, response)
        require(resumed["parent"] == str(first) and resumed["status"] == "completed", "Resume did not preserve parent lineage.")
        final, receipt, terminal = inspect_collection(child, "completed", nodes=self.nodes, gpus_per_node=self.gpus, simulation=self.simulation)
        wanted = f"resume_check PASSED at step {self.step}: weights and optimizer state match on all {self.world_size} ranks."
        inspect_logs(child, wanted, nodes=self.nodes)
        require(checkpoint_ready(run / "checkpoints" / f"checkpoint-{self.final_step}", self.final_step, self.world_size), "Final checkpoint lacks complete rank fingerprints.")
        require(inventory(checkpoint) == before and pin(first / "result.json") == parent_result,
                "Resume changed its checkpoint parent or failed result.")
        require(final["parent_handoff_id"] == report["handoff_id"] and final["run_directory"] == report["run_directory"], "Native continuation lineage differs.")
        _, status = self.command("status", child)
        require(status["result"]["status"] == "completed" and not status["result"]["controller_active"], "Final public status differs.")
        verify_source(self.hub, self.source)
        result = {"status": "completed", "candidate_commit": self.source["commit"], "simulation": self.simulation,
            "nodes": self.nodes, "gpus_per_node": self.gpus, "world_size": self.world_size,
            "checkpoint_step": self.step, "final_step": self.final_step,
            "timeout_seconds": self.timeout, "drain_timeout_seconds": self.drain_timeout,
            "gpu_execution_verified": False, "first_attempt": str(first), "resumed_attempt": str(child),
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
    parser.add_argument("--timeout", type=int, help="Per-command seconds; defaults to fixture or 780")
    parser.add_argument("--drain-timeout", type=int, help="Seconds to wait after interruption; defaults to fixture or 180")
    args = parser.parse_args()
    result = Trial(args.hub.resolve(), args.root.resolve(), args.allocation, read(args.source_pins), timeout=args.timeout, drain_timeout=args.drain_timeout).run()
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
