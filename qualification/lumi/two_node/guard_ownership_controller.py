"""Real two-host guard qualification, isolated from all scientific run state."""
import argparse
import hashlib
import json
from pathlib import Path

from prelude_hub.execution import JobSpec, Site, SlurmAllocationBackend
from prelude_hub.native_guard import WORKER_GUARD
from two_node_controller import observe_terminal, save


def write_fixture(root):
    root.mkdir(parents=True, exist_ok=False)
    (root / "fixture.execution").mkdir()
    (root / "guard.lock").touch()
    (root / "current-attempt").write_text("fixture.execution")
    (root / "worker-guard.sh").write_text(WORKER_GUARD)
    (root / "native-shim.sh").write_text('''#!/bin/bash
set -eu
touch "$1/native-started-$SLURM_NODEID"
for ((i=0; i<3500; i++)); do
  [ ! -f "$1/release-$SLURM_NODEID" ] || exit 0
  sleep 0.02
done
exit 124
''')
    (root / "forbidden-shim.sh").write_text('touch "$1/forbidden-$SLURM_NODEID"\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--site", type=Path, required=True)
    parser.add_argument("--allocation", required=True)
    parser.add_argument("--attempt", default="guard-ownership-01")
    args = parser.parse_args()
    if args.attempt != Path(args.attempt).name or args.attempt in ("", ".", ".."):
        parser.error("Use a fresh simple attempt name")
    root = args.root.resolve()
    output = root / "evidence" / args.attempt
    write_fixture(output)
    native = json.loads(args.site.read_text())
    resources = {"nodes": 2, "cpus": 7, "gpus": 1, "memory_mb": 65536}
    site = Site.from_dict({"schema_version": 1, "name": "guard-ownership", "scheduler": "slurm",
        "work_root": str(root), "storage_root": str(root / "evidence"),
        "partition": native["slurm"]["partition"], "account": native["slurm"]["account"],
        "resources": resources, "environment": {"PYTHONDONTWRITEBYTECODE": "1"}})
    backend = SlurmAllocationBackend(site, args.allocation)
    identifier = backend.submit(JobSpec(("python3", str(Path(__file__).with_name("guard_ownership_worker.py")),
        str(output)), output, resources=resources, timeout_seconds=90, simulation=True))
    receipt = backend.wait(identifier)
    save(output / "execution.json", receipt)
    print(receipt["state"], receipt["stdout"][-5000:], receipt["stderr"][-5000:], flush=True)
    terminal = observe_terminal(backend, identifier, output)
    if (receipt["state"] != "completed" or receipt["exit_code"] != 0 or terminal["state"] != "COMPLETED"
            or terminal["exit_code"] != {"status": 0, "signal": 0}):
        raise RuntimeError("Guard fixture failed; retain evidence and inspect the isolated step")
    workers = [json.loads((output / ("result-" + str(rank) + ".json")).read_text()) for rank in range(2)]
    guard_pin = hashlib.sha256(WORKER_GUARD.encode()).hexdigest()
    worker_pin = hashlib.sha256(Path(__file__).with_name("guard_ownership_worker.py").read_bytes()).hexdigest()
    if ({row["node_name"] for row in workers} != set(terminal["node_names"])
            or len({row["hostname"].split(".")[0] for row in workers}) != 2
            or any(row["status"] != "passed" or row["rank"] != rank or row["hostname"].split(".")[0] != row["node_name"].split(".")[0]
                   or row["scheduler_job"] != terminal["job_id"] or row["scheduler_step"] != terminal["step_id"]
                   or row["guard_sha256"] != guard_pin or row["worker_sha256"] != worker_pin
                   or row["intermediate_parent_exit"] != -9 or row["simulation"] is not True
                   or row["observations"]["duplicate_guard"] != 74
                   or row["observations"]["after_intermediate_parents_killed"] != 73
                   or row["observations"]["after_both_guard_exits"] != 0
                   for rank, row in enumerate(workers))):
        raise RuntimeError("Guard fixture did not cover both distinct allocated hosts")
    save(output / "controller-result.json", {"status": "passed", "simulation": True,
        "native_boundary": "bounded_shell_shim", "real_two_host_shared_filesystem": True,
        "guard_sha256": hashlib.sha256(WORKER_GUARD.encode()).hexdigest(),
        "terminal": terminal, "workers": workers,
        "claim": "Test parent loss, duplicate guard refusal and shared leases verified; no trainer recovery claim."})


if __name__ == "__main__":
    main()
