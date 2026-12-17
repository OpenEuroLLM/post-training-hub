"""Exercise the exact guard on a real host; the native boundary is a shell shim."""
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time


def main():
    root = Path(sys.argv[1]).resolve()
    rank = int(os.environ["SLURM_NODEID"])
    if rank not in (0, 1) or os.environ["SLURM_STEP_NUM_NODES"] != "2":
        raise RuntimeError("Expected one worker on each of two nodes")
    deadline = time.monotonic() + 70

    def wait_file(path):
        while time.monotonic() < deadline:
            if path.is_file():
                return
            time.sleep(0.02)
        raise RuntimeError("Timed out waiting for " + str(path))

    def contender(expected, label):
        attempts = []
        while True:
            completed = subprocess.run(["flock", "--exclusive", "--nonblock",
                "--conflict-exit-code", "73", str(root / "guard.lock"), "true"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=5)
            attempts.append(completed.returncode)
            if completed.returncode == expected or expected != 0 or time.monotonic() >= deadline:
                break
            # The exit marker is written just before the guard exits; allow the
            # actual process to close its lease, retaining every observation.
            time.sleep(0.02)
        observations[label] = completed.returncode
        observations[label + "_attempts"] = attempts
        if completed.returncode != expected:
            raise RuntimeError("Unexpected ownership result for " + label)

    guard = ["/bin/bash", str(root / "worker-guard.sh"), str(root / "guard.lock"),
             str(root / "current-attempt"), str(root / "fixture.execution"), "2",
             "/bin/bash", str(root / "native-shim.sh"), str(root)]
    command = root / ("command-" + str(rank) + ".json")
    command.write_text(json.dumps(guard))
    parent_code = ("import json,pathlib,subprocess,sys; "
        "child=subprocess.Popen(json.loads(pathlib.Path(sys.argv[1]).read_text()),start_new_session=True); "
        "pathlib.Path(sys.argv[2]).write_text(str(child.pid)); child.wait()")
    pid_path = root / ("guard-pid-" + str(rank))
    observations = {}
    log = (root / ("parent-" + str(rank) + ".log")).open("w")
    parent = subprocess.Popen([sys.executable, "-c", parent_code, str(command), str(pid_path)],
                              stdin=subprocess.DEVNULL, stdout=log, stderr=log)
    try:
        for node in range(2):
            wait_file(root / ("native-started-" + str(node)))
        wait_file(pid_path)
        guard_pid = int(pid_path.read_text())
        parent.kill()  # This exact test-owned Popen parent only; never the guard or srun.
        parent.wait(timeout=5)
        if parent.returncode != -9:
            raise RuntimeError("Intermediate test parent did not terminate as requested")
        os.kill(guard_pid, 0)
        (root / ("parent-killed-" + str(rank))).touch()
        for node in range(2):
            wait_file(root / ("parent-killed-" + str(node)))
        contender(73, "after_intermediate_parents_killed")
        duplicate = list(guard)
        duplicate[-2] = str(root / "forbidden-shim.sh")
        result = subprocess.run(duplicate, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=5)
        observations["duplicate_guard"] = result.returncode
        if result.returncode != 74 or (root / ("forbidden-" + str(rank))).exists():
            raise RuntimeError("Duplicate guard admitted its native boundary")
        (root / ("duplicate-rejected-" + str(rank))).touch()
        for node in range(2):
            wait_file(root / ("duplicate-rejected-" + str(node)))
        if rank == 0:
            (root / "release-0").touch()
            wait_file(root / "fixture.execution/claimed-node-0/exit")
            contender(73, "after_rank_zero_exit")
            (root / "rank-zero-exited-lease-held").touch()
            wait_file(root / "fixture.execution/claimed-node-1/exit")
            contender(0, "after_both_guard_exits")
            (root / "rank-zero-final-contender-done").touch()
        else:
            wait_file(root / "rank-zero-exited-lease-held")
            contender(73, "only_rank_one_remaining")
            (root / "release-1").touch()
            wait_file(root / "fixture.execution/claimed-node-1/exit")
            wait_file(root / "rank-zero-final-contender-done")
            contender(0, "after_both_guard_exits")
        for node in range(2):
            code = (root / "fixture.execution" / ("claimed-node-" + str(node)) / "exit").read_text().strip()
            if code != "0":
                raise RuntimeError("A native shim did not exit successfully")
        result = {"schema_version": 1, "status": "passed", "simulation": True,
                  "native_boundary": "bounded_shell_shim", "rank": rank,
                  "hostname": socket.gethostname(), "node_name": os.environ["SLURMD_NODENAME"],
                  "scheduler_job": os.environ["SLURM_JOB_ID"], "scheduler_step": os.environ["SLURM_STEP_ID"],
                  "intermediate_parent_pid": parent.pid, "guard_pid": guard_pid,
                  "intermediate_parent_exit": parent.returncode, "observations": observations,
                  "guard_sha256": hashlib.sha256((root / "worker-guard.sh").read_bytes()).hexdigest(),
                  "worker_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  "claim": "Real worker guard survives only its test-owned intermediate parent loss; native work is shimmed."}
        with (root / ("result-" + str(rank) + ".json")).open("x") as stream:
            json.dump(result, stream, indent=2, sort_keys=True)
        print(json.dumps(result), flush=True)
    finally:
        (root / ("release-" + str(rank))).touch()
        if parent.poll() is None:
            parent.kill()
            parent.wait(timeout=5)
        log.close()


if __name__ == "__main__":
    main()
